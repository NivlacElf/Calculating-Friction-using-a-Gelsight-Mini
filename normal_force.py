import time

import cv2
import numpy as np
import torch
import py3DCal as p3d
from py3DCal.model_training.lib.add_coordinate_embeddings import add_coordinate_embeddings
from py3DCal.model_training.lib.fast_poisson import fast_poisson

# ---------------------------------------------------------------------------
# Tuning parameters
# ---------------------------------------------------------------------------
DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)                    # auto-picks GPU acceleration if available, else CPU
WEIGHTS_DIR = "."    # where gsmini_pretrained_weights.pth is stored/downloaded

# fp16 roughly halves the network's compute time on a GPU backend (mps/cuda).
# fp16 is slow on plain CPU, so only use it when we're actually on a GPU.
USE_HALF_PRECISION = DEVICE != "cpu"

# GelSight Mini active sensing area (mm), used to convert the per-pixel
# depthmap into a physical volume. Measure your own sensor's gel window if
# these defaults are off for your unit.
GEL_WIDTH_MM = 18.0
GEL_HEIGHT_MM = 14.0

# Deformed-volume -> "force" scale factor (mean-volume -> arbitrary force
# units, same convention as FORCE_GAIN in shear_force.py). Calibrate against
# a known load for real physical units.
FORCE_GAIN = 1

DEADBAND_MM3 = 1.0   # ignore volumes below this (noise floor)


def load_model():
    model = p3d.models.TouchNet(
        load_pretrained=True,
        sensor_type=p3d.SensorType.GELSIGHTMINI,
        root=WEIGHTS_DIR,
    )
    model.to(DEVICE)
    if USE_HALF_PRECISION:
        model.half()
    model.eval()
    return model


def frame_to_tensor(frame_bgr):
    """OpenCV BGR frame -> normalized RGB float tensor (C,H,W), matching the
    preprocessing py3DCal.get_depthmap() applies to images loaded from disk."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def compute_depthmap(model, frame_bgr, blank_tensor):
    """Run TouchNet + Poisson reconstruction on a live frame in memory
    (py3DCal.get_depthmap() only accepts image file paths)."""
    image = frame_to_tensor(frame_bgr)
    augmented = add_coordinate_embeddings(image - blank_tensor)
    augmented = augmented.unsqueeze(0).to(DEVICE)
    if USE_HALF_PRECISION:
        augmented = augmented.half()

    with torch.inference_mode():
        output = model(augmented)

    output = output.float().squeeze(0).permute(1, 2, 0).cpu().numpy()
    depthmap = fast_poisson(output[:, :, 0], output[:, :, 1])
    depthmap = np.clip(-depthmap, a_min=0, a_max=None)  # mm, per pixel
    return depthmap


def total_deformed_volume_mm3(depthmap):
    h, w = depthmap.shape
    pixel_area_mm2 = (GEL_WIDTH_MM / w) * (GEL_HEIGHT_MM / h)
    return float(depthmap.sum()) * pixel_area_mm2


def main():
    gsmini = p3d.GelsightMini()
    gsmini.connect()
    try:
        gsmini.sensor.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue stale frames
    except Exception:
        pass

    model = load_model()
    print(f"Running inference on: {DEVICE}")

    print("Capturing blank reference frame... keep the gel unpressed.")
    time.sleep(0.5)
    blank_tensor = frame_to_tensor(gsmini.capture_image())
    print("Reference captured. Press the gel to see force output.")
    print("Press q in the preview window (or Ctrl+C) to quit.\n")

    try:
        while True:
            frame = gsmini.capture_image()
            depthmap = compute_depthmap(model, frame, blank_tensor)
            volume = total_deformed_volume_mm3(depthmap)

            if volume < DEADBAND_MM3:
                print(f"\rforce: ---           (volume {volume:8.2f} mm^3)          ", end="")
            else:
                force = volume * FORCE_GAIN
                print(f"\rforce: {force:7.2f}      (volume {volume:8.2f} mm^3)          ", end="")

            depth_vis = cv2.normalize(depthmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_VIRIDIS)
            cv2.imshow("GelSight depth (q to quit)", depth_vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        gsmini.disconnect()


if __name__ == "__main__":
    main()
