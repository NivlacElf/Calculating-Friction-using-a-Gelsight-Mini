import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import py3DCal as p3d

import shear_force as sf
import normal_force_fast as nf
from dot_tracking import DotTracker

# ---------------------------------------------------------------------------
# Identical to friction_ratio_log.py, but using normal_force_fast (downscaled
# + channels_last TouchNet inference) instead of normal_force, for A/B timing
# comparison. See normal_force_fast.py for what changed and why.
#
# Shear and normal force previously ran two separate dot detectors/trackers
# on the same frame -- one for shear displacement, one that didn't exist at
# all for normal force (it fed the raw, dotted frame straight into
# TouchNet). Both now read from a single shared DotTracker (dot_tracking.py):
# one optical-flow pass per frame instead of two, and the normal-force depth
# reconstruction finally gets a dot-free input too.
# ---------------------------------------------------------------------------

# Folder where CSV logs and plots from this run are saved. Change this to
# point runs at a different folder (created automatically if missing).
OUTPUT_DIR = "angled_fast"

# Base filenames within OUTPUT_DIR for this run's results.
CSV_PATH = os.path.join(OUTPUT_DIR, "friction_log.csv")
PLOT_PATH = os.path.join(OUTPUT_DIR, "friction_plot.png")

# Video preview window is upscaled by this factor for display.
DISPLAY_SCALE = 2.0
WINDOW_NAME = "GelSight shear/normal [FAST] (s=start e=stop q=quit)"


def main():
    gsmini = p3d.GelsightMini()
    gsmini.connect()
    try:
        gsmini.sensor.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue stale frames
    except Exception:
        pass

    tracker = DotTracker()
    model = nf.load_model()
    print(f"Running normal-force inference on: {nf.DEVICE} (downscale={nf.DOWNSCALE})")

    # --- Capture a reference (undeformed) frame, seed dot tracking, and
    # build the dot-free blank tensor for depth reconstruction ---
    frame = gsmini.capture_image()
    tracker.seed(frame)
    cur, _origin = tracker.update(frame)
    blank_tensor = nf.frame_to_tensor(tracker.remove_dots(frame))

    if len(cur) == 0:
        print("No dots detected! Adjust BLOB_MIN_AREA / BLOB_MAX_AREA / BLOB_COLOR in dot_tracking.py.")
        return

    print(f"Reference grid: {len(cur)} dots detected.")
    print("Check the preview window: every detected dot should have a red circle.")
    print("If any dots are missing, close the window, tune BLOB_MIN_AREA /")
    print("BLOB_MAX_AREA / BLOB_MIN_CIRCULARITY / BLOB_MIN_DIST_PX in dot_tracking.py, and rerun.")
    print("Press any key in the preview window to start the exercise.\n")

    debug_frame = frame.copy()
    for x, y in cur:
        cv2.circle(debug_frame, (int(x), int(y)), 4, (0, 0, 255), 1)
    cv2.imshow("Detected dots (press any key to start)", debug_frame)
    cv2.waitKey(0)
    cv2.destroyWindow("Detected dots (press any key to start)")

    # --- Logged data for this exercise ---
    t_log = []
    ratio_log = []
    shear_log = []
    normal_log = []
    align_log = []  # timestamps (relative to t_start) marked "aligned"

    recording = False
    t_start = None
    run_count = 0
    align_flash_until = 0.0  # timestamp until which "ALIGNED" is shown on-screen

    print("Live preview running.")
    print("  's' = start recording   'e' = stop recording & plot   'q' = quit")
    print("  'a' = mark 'aligned' on the plot (while recording)\n")

    h0, w0 = frame.shape[:2]
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, int(w0 * 3 * DISPLAY_SCALE), int(h0 * DISPLAY_SCALE))

    prev_loop_t = time.time()  # for measuring per-iteration loop period below

    while True:
        loop_t = time.time()
        loop_ms = (loop_t - prev_loop_t) * 1000.0
        prev_loop_t = loop_t

        frame = gsmini.capture_image()
        tracker.update(frame)

        # --- Shear: mean dot displacement from rest positions ---
        mag, mean_disp, cur, _origin = tracker.shear()
        shear_force = mag * sf.FORCE_GAIN

        # --- Normal: total deformed gel volume, on the same frame with the
        # tracked dots inpainted out before depth reconstruction ---
        frame_clean = tracker.remove_dots(frame)
        depthmap = nf.compute_depthmap(model, frame_clean, blank_tensor)
        volume = nf.total_deformed_volume_mm3(depthmap)
        normal_force = volume * nf.FORCE_GAIN

        # --- Ratio: shear / normal, an estimated friction coefficient.
        # Zero out shear noise below its own deadband first -- otherwise a
        # near-zero shear_force (mag never lands on exactly 0) divided by a
        # normal_force just barely above DEADBAND_MM3 can spike the ratio
        # even though the display shows shear as "---" (no real shear).
        shear_force_db = shear_force if mag >= sf.DEADBAND_PX else 0.0
        have_ratio = volume >= nf.DEADBAND_MM3
        ratio = shear_force_db / normal_force if have_ratio else 0.0

        if recording:
            t_now = time.time() - t_start
            t_log.append(t_now)
            ratio_log.append(ratio if have_ratio else 0.0)
            shear_log.append(shear_force if mag >= sf.DEADBAND_PX else 0.0)
            normal_log.append(normal_force if have_ratio else 0.0)

        # --- Terminal feedback ---
        status_tag = "REC" if recording else "---"
        shear_str = "---" if mag < sf.DEADBAND_PX else f"{shear_force:6.2f}"
        normal_str = "---" if not have_ratio else f"{normal_force:6.2f}"
        ratio_str = "  ---" if not have_ratio else f"{ratio:5.2f}"
        print(
            f"\r[{status_tag}] shear:{shear_str:>7}   normal:{normal_str:>7}   "
            f"shear/normal:{ratio_str:>6}   (dots {len(cur)})   "
            f"loop:{loop_ms:5.1f}ms   ",
            end="",
        )

        # --- Visualization: 3 panels --
        # 1) unchanged camera feed with tracked dots marked in green
        # 2) camera feed with dots removed, no overlay
        # 3) depthmap
        raw_panel = frame.copy()
        for x, y in cur:
            cv2.circle(raw_panel, (int(x), int(y)), 2, (0, 255, 0), -1)
        banner = "RECORDING" if recording else "press 's' to start"
        banner_color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(raw_panel, banner, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    banner_color, 2)

        ratio_str_disp = f"{ratio:.2f}" if have_ratio else "---"
        cv2.putText(raw_panel, f"friction ratio: {ratio_str_disp}", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if time.time() < align_flash_until:
            cv2.putText(raw_panel, "ALIGNED", (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

        clean_panel = frame_clean.copy()

        depth_vis = cv2.normalize(depthmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
        depth_vis = cv2.resize(depth_vis, (raw_panel.shape[1], raw_panel.shape[0]))
        cv2.putText(depth_vis, "depthmap", (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)

        combined = np.hstack([raw_panel, clean_panel, depth_vis])
        display_frame = cv2.resize(
            combined, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_LINEAR,
        )
        cv2.imshow(WINDOW_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF
        # Normalize to lowercase ascii so Caps Lock / shift-modified codes
        # still match; anything outside printable ascii falls through.
        key_char = chr(key).lower() if 0 <= key < 128 else ""

        if key_char == "s" and not recording:
            recording = True
            t_start = time.time()
            t_log.clear()
            ratio_log.clear()
            shear_log.clear()
            normal_log.clear()
            align_log.clear()
            print("\n>> Recording started.")
        elif key_char == "e" and recording:
            recording = False
            print("\n>> Recording stopped.")
            run_count += 1
            suffix = "" if run_count == 1 else f"_{run_count}"
            save_csv(t_log, ratio_log, shear_log, normal_log, align_log, suffix)
            plot_ratio(t_log, ratio_log, shear_log, normal_log, align_log, suffix)
        elif key_char == "a" and recording:
            t_align = time.time() - t_start
            align_log.append(t_align)
            align_flash_until = time.time() + 0.6
            print(f"\n>> Marked 'aligned' at t={t_align:.2f}s.")
        elif key_char == "q":
            break
        elif key != 255 and key != -1 & 0xFF:
            # 255 means "no key pressed" for this waitKey call. Anything
            # else that didn't match above is an unrecognized keypress --
            # print its code so it's obvious what the window is actually
            # receiving (helps diagnose focus/layout issues).
            print(f"\n(debug) unrecognized key code: {key} ({key_char!r})")

    cv2.destroyAllWindows()
    gsmini.disconnect()
    print("\nDone.")


def save_csv(t_log, ratio_log, shear_log, normal_log, align_log=(), suffix=""):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = CSV_PATH.replace(".csv", f"{suffix}.csv")
    align_set = set(align_log)
    with open(path, "w") as f:
        f.write("time_s,shear_over_normal,shear_force,normal_force,aligned\n")
        for t, ratio, shear, normal in zip(t_log, ratio_log, shear_log, normal_log):
            # Mark the sample closest to each 'a' keypress as the aligned row.
            is_aligned = any(abs(t - a) <= 0.05 for a in align_set)
            f.write(f"{t:.4f},{ratio:.4f},{shear:.4f},{normal:.4f},{int(is_aligned)}\n")
    print(f"Saved log to {path}")


def plot_ratio(t_log, ratio_log, shear_log, normal_log, align_log=(), suffix=""):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = PLOT_PATH.replace(".png", f"{suffix}.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_log, ratio_log, color="#1f77b4", linewidth=1.5, label="shear/normal")
    for i, t_align in enumerate(align_log):
        ax.axvline(t_align, color="green", linestyle="--", linewidth=1.2,
                   label="aligned" if i == 0 else None)
        ax.annotate("aligned", xy=(t_align, ax.get_ylim()[1]),
                    xytext=(3, -12), textcoords="offset points",
                    color="green", fontsize=9, rotation=90, va="top")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Shear / normal (a.u.)")
    ax.set_title("GelSight shear/normal ratio vs. time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved plot to {path}")
    plt.show()


if __name__ == "__main__":
    main()
