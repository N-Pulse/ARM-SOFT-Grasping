# Fusion RGB-D hand pose v0.1.0

This experimental PyTorch checkpoint predicts 20 landmarks on the N-Pulse wrist, palm and five fingers from a single chest-view RGB-D frame. The output gives XYZ in metres in the color camera's optical frame, with X right, Y down and Z forward. The model has 324,368 parameters.

## Run one frame

From the repository root, use a Python environment with NumPy, OpenCV and PyTorch. The reference runner uses the CPU.

```sh
python -m pip install numpy opencv-python-headless torch
python models/fusion-rgbd-hand-v0.1.0/predict.py frame.npz > pose.json
```

Supply the following arrays in the NPZ. The runner resizes the full field of view to 212 × 120 and uses the intrinsics of the original image to recover XYZ.

| Array | Contents |
| --- | --- |
| `rgb` | Rectified H × W × 3 RGB, uint8 |
| `depth_m` | Synchronized H × W floating-point optical-axis depth in metres, registered to the RGB grid. Use zero for missing pixels. |
| `K` | 3 × 3 pinhole intrinsic matrix for the supplied RGB frame, in pixels |

The output JSON names each point. The checkpoint includes the ordered IDs in `keypoint_ids`. The thumb tip is present. The thumb distal joint was excluded from supervision because its CAD attachment needs verification. Predictions for occluded points have no calibrated visibility score.

## Training and evaluation

The dataset contains 6,960 synthetic frames generated from 116 hand poses in Fusion v22. All views of a pose stayed in the same split. Training used 84 poses (5,040 frames), validation 16 (960 frames) and testing 16 (960 frames). The released weights are from epoch 59 of 80, selected by validation error.

| Metric | Result |
| --- | ---: |
| Validation mean 3D joint error | 5.92 mm |
| Held-out synthetic mean 3D joint error | 5.69 mm |
| Held-out synthetic points within 10 mm | 87.01% |
| Held-out synthetic middle fingertip mean error | 13.81 mm |

These results use CAD ground truth. Accuracy on the assembled hand with the D405 is pending. The training calibration in the checkpoint describes the synthetic camera. Use the capture camera's own calibration for real frames.

The SHA-256 of `best.pt` is `74467278bb6e253c8b80c4cc91cf6911829d72709923effc8992becc7bfcd2df`.
