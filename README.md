# GelSight Mini friction rig

Tools for reading shear and normal force off a GelSight Mini tactile sensor and combining them into a friction ratio, plus the fixes and speedups that made the readings usable in practice.

## Why a GelSight Mini

Force sensors that sit behind a rigid contact point cannot tell you much about what is actually happening at the surface: whether the contact slipped, whether it is loaded evenly, whether a part is properly seated in a socket. A GelSight Mini gets around that by putting a soft, marker-printed gel in contact with whatever you are pressing on, then photographing the underside of that gel through an internal camera. Push on it and the gel deforms; the deformation is what the camera actually sees. That gives you a full-field picture of contact geometry instead of a single force number, at the cost of turning "measure a force" into an image-processing problem.

We are using it to reconstruct two things from that same video feed: how hard something is pressing straight down (normal force) and how hard it is dragging sideways (shear force). Divide one by the other and you get an estimate of the friction coefficient at the contact, which is the number we actually care about for the assembly task this rig supports.

## Shear force: tracking the dots

The gel's surface has a grid of dark dots printed on it. Under no load, that grid sits at fixed rest positions. Push sideways and the whole grid shears with it. `shear_force.py` finds those dots with OpenCV's blob detector, then follows each one frame to frame with Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`). Averaging every dot's displacement from its rest position, rather than watching a single dot, keeps the estimate stable against noise from any one marker having a bad read on a given frame.

## Normal force: reconstructing depth

Straight-down force does not shift markers sideways, it dents the gel, and dot tracking cannot see a dent. For that we lean on a pretrained CNN (TouchNet, from the py3DCal project) that was trained to turn a raw gel image into a per-pixel surface normal map. `normal_force.py` runs that network, feeds its output through a Poisson solver (`fast_poisson`) to integrate the normals back into an actual depth map, and sums the result into a deformed volume in cubic millimeters. Volume stands in for normal force here: more volume displaced, more force pressing down, scaled by a gain constant that would need calibrating against a known load if you want real Newtons out of it rather than a relative number.

## Getting the dot detector to see the whole grid

Early on, the blob detector would reliably miss the dot closest to one corner of the frame. Tracing it back to the actual sensor image showed the lighting is not uniform: the GelSight Mini's illumination falls off toward the corners, so the background around a corner dot sits darker than the background everywhere else. OpenCV's blob detector binarizes the image across a sweep of thresholds and only keeps a blob that stays cleanly isolated across several of those steps. A corner dot on already-dim background crosses into "merged with the background" at a lower threshold than a center dot does, and gets thrown out as noise.

The fix is a flat-field correction: blur the frame heavily to get an estimate of the lighting gradient alone (a blur that size erases the dots but keeps the broad brightness pattern), then divide the original image by that blurred version. Wherever the lighting was locally dim, dividing boosts it back up; wherever it was locally bright, dividing pulls it back down. Every dot ends up with roughly the same contrast against its immediate surroundings no matter where it sits in the frame. That single change, `shear_force.to_gray()`, took dot detection on a test frame from 61 out of a possible 64 dots to 63, closing the gap at the exact corner where it used to fail, and it now runs ahead of every detection and tracking step so the two never see mismatched images.

## Getting the loop under 100 milliseconds

The combined shear and normal loop was originally running at roughly 500 milliseconds per iteration on an M1 Mac, too slow to feel like a live readout. Profiling each stage separately (camera capture, optical flow, the CNN forward pass, the Poisson solve) put almost the entire cost in one place: the TouchNet forward pass on PyTorch's Metal backend, dominated by its widest middle layers.

Two changes brought that down substantially. Running the network on a half-resolution frame instead of the full 320x240 capture cuts the convolution cost roughly fourfold, since the volume integral already normalizes by whatever pixel count the depth map ends up with. Switching the network's memory layout to `channels_last` gave a further gain on top of that, since Apple's GPU backend handles that layout faster than PyTorch's NCHW default. Together they took the network's forward pass from around 420 milliseconds to about 80, measured on the same M1 hardware. `normal_force_fast.py` and `friction_ratio_log_fast.py` carry those changes; the original, unmodified versions stay in the repo so the two can be run side by side and compared directly rather than taking the speedup on faith.

## Files

- `shear_force.py`: dot detection, illumination correction, and optical-flow tracking. Run directly for a shear-only live view.
- `normal_force.py`: TouchNet inference and depth reconstruction, full resolution. Run directly for a normal-force-only live view.
- `normal_force_fast.py`: same as above, downscaled input and `channels_last` layout for speed.
- `friction_ratio_log.py`: combines shear and normal into a live friction ratio, with recording, CSV export, and plotting.
- `friction_ratio_log_fast.py`: identical workflow, using the fast normal-force path.
- `friction_force.py`: a lighter combined shear/normal live view without the recording and plotting overhead.
- `detect_socket.py`: watches the shear/normal ratio and flags when it crosses a threshold, for detecting whether a part has seated in a socket.

## Running it

Requires a GelSight Mini connected over USB, plus `py3DCal`, `opencv-python`, `torch`, `numpy`, and `matplotlib` installed. The first run of anything that loads TouchNet will download `gsmini_pretrained_weights.pth` automatically if it is not already present.

For the full friction-ratio workflow with logging:

```
python3 friction_ratio_log.py
```

or, for the faster normal-force path:

```
python3 friction_ratio_log_fast.py
```

A window opens showing the detected dot grid; check that every dot has a red circle on it, then press any key to start the live preview. From there:

- `s` starts recording
- `e` stops recording and writes a CSV plus a plot to the output folder (`angled/` or `angled_fast/`)
- `a` marks the current timestamp as "aligned" on the plot, useful for marking a reference point mid-run
- `q` quits

Each recorded run saves as `friction_log.csv` (or `friction_log_2.csv` on a second recording in the same session, and so on) alongside a matching plot PNG.
