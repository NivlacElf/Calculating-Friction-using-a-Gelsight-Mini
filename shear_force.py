import py3DCal as p3d
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Tuning parameters
# ---------------------------------------------------------------------------
# Blob detector: GelSight markers are dark dots on a lighter gel.
BLOB_MIN_AREA = 30          # px^2, smallest dot to accept
BLOB_MAX_AREA = 200         # px^2, largest dot to accept
BLOB_COLOR = 0              # 0 = detect dark blobs, 255 = light blobs
BLOB_MIN_CIRCULARITY = 0.3  # lower = accept less-round dots (edge/lighting distortion)
BLOB_MIN_DIST_PX = 5        # min separation between blob centers; if dots sit close
                            # together in a dense grid, the default (10px) can merge
                            # or drop neighbors

# KLT (Lucas-Kanade) optical flow
LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)

# Shear reporting
FORCE_GAIN = 100            # scale factor mean-px-displacement -> "force" units
                            # (calibrate against a known load for real Newtons)
DEADBAND_PX = 0.3           # ignore mean displacement below this (noise floor)

# The GelSight Mini's illumination falls off toward the frame corners
# (vignetting). That makes background contrast around corner dots weaker
# than elsewhere, which can make the blob detector drop corner dots (they
# merge into the dim background at the detector's higher threshold steps)
# and can make KLT lose track of low-contrast dots asymmetrically as the
# grid shifts toward/away from a dim region. FLATFIELD_SIGMA controls the
# Gaussian blur radius used to estimate (and divide out) that slow-varying
# lighting gradient before detection/tracking -- larger = corrects a
# broader gradient, smaller = risks also flattening out the dots themselves.
FLATFIELD_SIGMA = 25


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
    return pts.reshape(-1, 1, 2)  # shape (N,1,2) for optical flow


def track_shear(prev_gray, gray, prev_pts, origin_pts):
    """Advance dot tracking by one frame and return the mean shear
    displacement. Reusable by other scripts (e.g. a combined shear+normal
    force script) so the optical-flow logic only lives in one place.

    Returns:
        mag (float): magnitude of the mean displacement, in pixels.
        mean_disp (np.ndarray): (dx, dy) mean displacement, in pixels.
        cur (np.ndarray): (N,2) currently tracked dot positions.
        origin (np.ndarray): (N,2) rest positions for the tracked dots.
    """
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, prev_pts, None, **LK_PARAMS
    )

    good = status.reshape(-1) == 1
    cur = next_pts[good]
    origin = origin_pts[good]

    disp = (cur - origin).reshape(-1, 2)
    mean_disp = disp.mean(axis=0) if len(disp) else np.zeros(2, dtype=np.float32)
    mag = float(np.hypot(*mean_disp))
    return mag, mean_disp, cur, origin


def main():
    gsmini = p3d.GelsightMini()
    gsmini.connect()

    detector = make_blob_detector()

    # --- Capture a reference (undeformed) frame and detect the dot grid ---
    frame = gsmini.capture_image()
    prev_gray = to_gray(frame)
    ref_pts = detect_dots(prev_gray, detector)

    if len(ref_pts) == 0:
        print("No dots detected! Adjust BLOB_MIN_AREA / BLOB_MAX_AREA / BLOB_COLOR.")
        return

    print(f"Reference grid: {len(ref_pts)} dots detected.")
    print("Check the preview window: every detected dot should have a red circle.")
    print("If any dots are missing, close the window, tune BLOB_MIN_AREA /")
    print("BLOB_MAX_AREA / BLOB_MIN_CIRCULARITY / BLOB_MIN_DIST_PX, and rerun.")
    print("Press any key in the preview window to start tracking.\n")

    debug_frame = cv2.drawKeypoints(
        frame, detector.detect(prev_gray), None, (0, 0, 255),
        cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    cv2.imshow("Detected dots (press any key to start)", debug_frame)
    cv2.waitKey(0)
    cv2.destroyWindow("Detected dots (press any key to start)")

    prev_pts = ref_pts.copy()   # positions in the previous frame (for KLT)
    origin_pts = ref_pts.copy()  # rest positions (for total displacement)

    while True:
        frame = gsmini.capture_image()
        gray = to_gray(frame)

        # Track dots from previous frame to this frame
        mag, mean_disp, cur, origin = track_shear(prev_gray, gray, prev_pts, origin_pts)

        # --- Terminal feedback ---
        if mag < DEADBAND_PX:
            print(f"\rshear: ---           (dots {len(cur)})            ", end="")
        else:
            fx, fy = mean_disp * FORCE_GAIN
            angle = np.degrees(np.arctan2(fy, fx))
            print(
                f"\rshear: |F|={mag * FORCE_GAIN:6.2f}  "
                f"dx={fx:+6.2f} dy={fy:+6.2f}  "
                f"dir={angle:+6.1f}deg  (dots {len(cur)})   ",
                end="",
            )

        # --- Optional visualization: draw dots + displacement arrows ---
        for (x, y), (ox, oy) in zip(cur.reshape(-1, 2), origin.reshape(-1, 2)):
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 0), -1)
            cv2.arrowedLine(frame, (int(ox), int(oy)), (int(x), int(y)),
                            (0, 0, 255), 1, tipLength=0.3)
        cv2.imshow("GelSight shear (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Advance: current becomes previous for next iteration
        prev_gray = gray
        prev_pts = cur.reshape(-1, 1, 2)
        origin_pts = origin.reshape(-1, 1, 2)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
