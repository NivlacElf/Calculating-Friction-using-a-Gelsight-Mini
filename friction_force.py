import cv2
import numpy as np
import py3DCal as p3d

import shear_force as sf
import normal_force as nf

# ---------------------------------------------------------------------------
# Combines shear_force.py (dot-tracking) and normal_force.py (deformed
# volume) on a single shared camera feed, and reports shear/normal as a
# ratio (an estimated friction coefficient: sideways force over push-down
# force). Reuses each script's functions/constants directly rather than
# duplicating their logic.
# ---------------------------------------------------------------------------


def main():
    gsmini = p3d.GelsightMini()
    gsmini.connect()
    try:
        gsmini.sensor.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue stale frames
    except Exception:
        pass

    detector = sf.make_blob_detector()
    model = nf.load_model()
    print(f"Running normal-force inference on: {nf.DEVICE}")

    # --- Reference (undeformed) frame: dot grid + blank tensor ---
    frame = gsmini.capture_image()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ref_pts = sf.detect_dots(gray, detector)
    blank_tensor = nf.frame_to_tensor(frame)

    if len(ref_pts) == 0:
        print("No dots detected! Adjust BLOB_MIN_AREA / BLOB_MAX_AREA / BLOB_COLOR in shear_force.py.")
        return

    print(f"Reference grid: {len(ref_pts)} dots detected.")
    print("Press the gel to see shear, normal, and shear/normal ratio.")
    print("Press q in the preview window (or Ctrl+C) to quit.\n")

    prev_gray = gray
    prev_pts = ref_pts.copy()
    origin_pts = ref_pts.copy()

    try:
        while True:
            frame = gsmini.capture_image()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # --- Shear: mean dot displacement from rest positions ---
            mag, mean_disp, cur, origin = sf.track_shear(prev_gray, gray, prev_pts, origin_pts)
            shear_force = mag * sf.FORCE_GAIN

            # --- Normal: total deformed gel volume ---
            depthmap = nf.compute_depthmap(model, frame, blank_tensor)
            volume = nf.total_deformed_volume_mm3(depthmap)
            normal_force = volume * nf.FORCE_GAIN

            # --- Ratio: shear / normal, an estimated friction coefficient.
            # Only meaningful once there's real normal force to divide by,
            # so gate it behind the same deadband normal_force.py uses.
            if volume < nf.DEADBAND_MM3:
                ratio_str = "  ---"
            else:
                ratio_str = f"{shear_force / normal_force:5.2f}"

            shear_str = "---" if mag < sf.DEADBAND_PX else f"{shear_force:6.2f}"
            normal_str = "---" if volume < nf.DEADBAND_MM3 else f"{normal_force:6.2f}"

            print(
                f"\rshear:{shear_str:>7}   normal:{normal_str:>7}   "
                f"shear/normal:{ratio_str:>6}   (dots {len(cur)})   ",
                end="",
            )

            # --- Visualization: dots + displacement arrows ---
            for (x, y), (ox, oy) in zip(cur.reshape(-1, 2), origin.reshape(-1, 2)):
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 0), -1)
                cv2.arrowedLine(frame, (int(ox), int(oy)), (int(x), int(y)),
                                (0, 0, 255), 1, tipLength=0.3)
            cv2.imshow("GelSight shear + normal (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # Advance: current becomes previous for next iteration
            prev_gray = gray
            prev_pts = cur.reshape(-1, 1, 2)
            origin_pts = origin.reshape(-1, 1, 2)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        gsmini.disconnect()


if __name__ == "__main__":
    main()
