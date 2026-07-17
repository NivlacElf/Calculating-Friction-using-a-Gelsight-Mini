import cv2
import py3DCal as p3d

import shear_force as sf
import normal_force as nf

# ---------------------------------------------------------------------------
# Live shear/normal monitor: overlays "IN SOCKET" on the video feed whenever
# the shear/normal ratio exceeds SOCKET_THRESHOLD. Reuses shear_force.py's
# dot-tracking and normal_force.py's deformed-volume model, same as
# friction_force.py.
# ---------------------------------------------------------------------------

SOCKET_THRESHOLD = 0.3  # shear/normal ratio above this counts as "in socket"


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
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ref_pts = sf.detect_dots(prev_gray, detector)
    blank_tensor = nf.frame_to_tensor(frame)

    if len(ref_pts) == 0:
        print("No dots detected! Adjust BLOB_MIN_AREA / BLOB_MAX_AREA / BLOB_COLOR in shear_force.py.")
        return

    print(f"Reference grid: {len(ref_pts)} dots detected.")
    print(f"Watching for shear/normal > {SOCKET_THRESHOLD}. Press q to quit.\n")

    prev_pts = ref_pts.copy()
    origin_pts = ref_pts.copy()

    try:
        while True:
            frame = gsmini.capture_image()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # --- Shear: mean dot displacement from rest positions ---
            mag, mean_disp, cur, origin = sf.track_shear(prev_gray, gray, prev_pts, origin_pts)
            shear_force = mag * sf.FORCE_GAIN if mag >= sf.DEADBAND_PX else 0.0

            # --- Normal: total deformed gel volume ---
            depthmap = nf.compute_depthmap(model, frame, blank_tensor)
            volume = nf.total_deformed_volume_mm3(depthmap)
            have_normal = volume >= nf.DEADBAND_MM3
            normal_force = volume * nf.FORCE_GAIN if have_normal else 0.0

            # --- Ratio & socket detection ---
            ratio = shear_force / normal_force if have_normal else 0.0
            in_socket = have_normal and ratio > SOCKET_THRESHOLD

            ratio_str = "  ---" if not have_normal else f"{ratio:5.2f}"
            print(
                f"\rshear/normal:{ratio_str:>6}   "
                f"{'IN SOCKET' if in_socket else '':>10}   (dots {len(cur)})   ",
                end="",
            )

            # --- Visualization: dots + displacement arrows + status banner ---
            for (x, y), (ox, oy) in zip(cur.reshape(-1, 2), origin.reshape(-1, 2)):
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 0), -1)
                cv2.arrowedLine(frame, (int(ox), int(oy)), (int(x), int(y)),
                                (0, 0, 255), 1, tipLength=0.3)

            if in_socket:
                cv2.putText(frame, "IN SOCKET", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)

            cv2.imshow("GelSight socket detection (q to quit)", frame)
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
        print("\nDone.")


if __name__ == "__main__":
    main()
