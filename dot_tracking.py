import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Shared dot-tracking system used by both the normal-force pipeline (dots
# need to be erased before depth reconstruction -- TouchNet wasn't trained
# on dotted gel) and the shear-force pipeline (dot displacement IS the
# physical signal). Previously each had its own separate detector + optical
# flow tracker doing nearly identical work every frame; this unifies them so
# both readings come from the same tracked points and only one optical-flow
# pass runs per frame.
#
# Detection: SimpleBlobDetector on an illumination-flattened grayscale frame
# (flat-fielding corrects the Mini's lens vignetting and contact shadows so
# detection doesn't lose dots in dim regions).
# Tracking: Lucas-Kanade optical flow frame-to-frame, with periodic
# re-detection to recover dots that were lost (occlusion, low contrast) --
# optical flow matches local texture around each point rather than needing
# an absolute brightness cutoff every frame, so it holds up much better than
# re-detecting from scratch each time.
# ---------------------------------------------------------------------------

# --- Detection (blob detector + flat-field correction) ---
BLOB_MIN_AREA = 30          # px^2, smallest dot to accept
BLOB_MAX_AREA = 200         # px^2, largest dot to accept
BLOB_COLOR = 0              # 0 = detect dark blobs, 255 = light blobs
BLOB_MIN_CIRCULARITY = 0.3  # lower = accept less-round dots (edge/lighting distortion)
BLOB_MIN_DIST_PX = 5        # min separation between blob centers

# The GelSight Mini's illumination falls off toward the frame edges/corners
# (vignetting), and a pressed object adds its own contact shadow. Both make
# background contrast around nearby dots weaker, which can make the blob
# detector drop them and make KLT lose track asymmetrically. FLATFIELD_SIGMA
# controls the Gaussian blur radius used to estimate (and divide out) that
# slow-varying illumination gradient before detection/tracking -- larger
# corrects a broader gradient, smaller risks also flattening the dots
# themselves.
FLATFIELD_SIGMA = 25

# --- Tracking (Lucas-Kanade optical flow) ---
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)
RESEED_INTERVAL = 15     # frames between full re-detection passes
DEDUP_RADIUS_PX = 5.0    # a fresh detection this close to a tracked point is a duplicate

# --- Dot removal (normal-force use: inpaint mask at current positions) ---
DOT_RADIUS_PX = 9        # measure with dot_area_calibrator.py and set from that
INPAINT_RADIUS = 3


def to_gray(frame_bgr):
    """BGR frame -> illumination-corrected grayscale, for both dot detection
    and optical-flow tracking. Always use this (not a raw cv2.cvtColor) so
    every gray frame in the pipeline gets the same correction -- mixing
    corrected and uncorrected frames would throw off KLT's displacement."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=FLATFIELD_SIGMA)
    flat = cv2.divide(gray.astype(np.float32), background.astype(np.float32) + 1e-3)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def make_blob_detector():
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = BLOB_COLOR
    params.filterByArea = True
    params.minArea = BLOB_MIN_AREA
    params.maxArea = BLOB_MAX_AREA
    params.filterByCircularity = True
    params.minCircularity = BLOB_MIN_CIRCULARITY
    params.filterByInertia = False
    params.filterByConvexity = False
    params.minDistBetweenBlobs = BLOB_MIN_DIST_PX
    return cv2.SimpleBlobDetector_create(params)


def detect_dots(gray, detector):
    keypoints = detector.detect(gray)
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return pts.reshape(-1, 1, 2)  # shape (N,1,2), the format cv2's optical flow expects


def _merge_points(tracked, fresh):
    """Adds fresh-detected points to tracked, skipping any fresh point that's
    just a re-detection of a point already being tracked."""
    if len(fresh) == 0:
        return tracked
    if len(tracked) == 0:
        return fresh

    tracked_flat = tracked.reshape(-1, 2)
    keep_fresh = []
    for f in fresh.reshape(-1, 2):
        dists = np.linalg.norm(tracked_flat - f, axis=1)
        if dists.min() >= DEDUP_RADIUS_PX:
            keep_fresh.append(f)

    if not keep_fresh:
        return tracked
    keep_fresh = np.array(keep_fresh, dtype=np.float32).reshape(-1, 1, 2)
    return np.vstack([tracked, keep_fresh])


class DotTracker:
    """Tracks the printed dot grid across frames. One instance serves both
    use cases:

      - Shear force: shear() reports the mean displacement of tracked
        points from their rest (seed-time) positions.
      - Normal force: mask()/remove_dots() build an inpaint mask at the
        *current* tracked positions, to erase dots from the frame before
        depth reconstruction.

    Use one instance per camera stream -- it's stateful across calls."""

    def __init__(self):
        self._detector = make_blob_detector()
        self._prev_gray = None
        self._points = None      # Nx1x2 float32, current tracked positions
        self._origin = None      # Nx1x2 float32, rest positions (for shear)
        self._confirmed = None   # (N,) bool, True for points from seed() -- see shear()
        self._frame_count = 0

    def seed(self, frame_bgr):
        """Detects the dot grid fresh from frame_bgr and resets both current
        and rest (origin) positions to it. Call on a clean, unpressed
        reference frame."""
        gray = to_gray(frame_bgr)
        pts = detect_dots(gray, self._detector)
        self._points = pts
        self._origin = pts.copy()
        self._confirmed = np.ones(len(pts), dtype=bool)
        self._prev_gray = gray
        self._frame_count = 0

    def update(self, frame_bgr):
        """Advances tracking by one frame.

        Returns (cur, origin) as (N,2) arrays of currently tracked
        positions and their corresponding rest positions."""
        gray = to_gray(frame_bgr)

        if self._prev_gray is not None and self._points is not None and len(self._points) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, self._points, None, **LK_PARAMS
            )
            good = status.reshape(-1) == 1
            tracked = next_pts[good].reshape(-1, 1, 2)
            tracked_origin = self._origin[good].reshape(-1, 1, 2)
            tracked_confirmed = self._confirmed[good]
        else:
            tracked = np.empty((0, 1, 2), dtype=np.float32)
            tracked_origin = np.empty((0, 1, 2), dtype=np.float32)
            tracked_confirmed = np.empty(0, dtype=bool)

        need_reseed = len(tracked) == 0 or self._frame_count % RESEED_INTERVAL == 0
        if need_reseed:
            fresh = detect_dots(gray, self._detector)
            before = len(tracked)
            tracked = _merge_points(tracked, fresh)
            if len(tracked) > before:
                # Newly (re)acquired points have no known rest position --
                # use their current position as their own origin, so they
                # read as zero displacement until they move further. They're
                # also NOT "confirmed": a reseed can run while an object is
                # pressed, and a contact shadow's edge or a glare spot can
                # pass the blob detector's filters just as easily as a real
                # dot. Excluding these from shear()'s mean keeps a stray
                # false-positive from skewing the shear reading -- they're
                # still included in mask()/remove_dots() though, since an
                # occasional false-positive inpaint is comparatively harmless.
                new_origin = tracked[before:]
                tracked_origin = np.vstack([tracked_origin, new_origin])
                tracked_confirmed = np.concatenate(
                    [tracked_confirmed, np.zeros(len(tracked) - before, dtype=bool)]
                )

        self._points = tracked
        self._origin = tracked_origin
        self._confirmed = tracked_confirmed
        self._prev_gray = gray
        self._frame_count += 1
        return tracked.reshape(-1, 2), tracked_origin.reshape(-1, 2)

    def shear(self):
        """Mean displacement of currently tracked, *confirmed* points from
        their rest positions (call update() first this frame). Points added
        by a mid-session reseed are excluded, since they may not be real
        dots -- see the note in update().

        Returns (mag, mean_disp, cur, origin)."""
        if self._points is None or not np.any(self._confirmed):
            empty = np.empty((0, 2), dtype=np.float32)
            return 0.0, np.zeros(2, dtype=np.float32), empty, empty
        cur = self._points.reshape(-1, 2)[self._confirmed]
        origin = self._origin.reshape(-1, 2)[self._confirmed]
        disp = cur - origin
        mean_disp = disp.mean(axis=0)
        mag = float(np.hypot(*mean_disp))
        return mag, mean_disp, cur, origin

    def mask(self, frame_shape):
        """Builds an inpaint mask (255 = dot) at the current tracked
        positions (call update() first this frame)."""
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        if self._points is not None:
            for x, y in self._points.reshape(-1, 2):
                cv2.circle(mask, (int(round(x)), int(round(y))), DOT_RADIUS_PX, 255, -1)
        return mask

    def remove_dots(self, frame_bgr):
        """Inpaints dots out of frame_bgr at the current tracked positions
        (call update() first this frame). Returns the inpainted frame."""
        mask = self.mask(frame_bgr.shape)
        if not np.any(mask):
            return frame_bgr
        return cv2.inpaint(frame_bgr, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
