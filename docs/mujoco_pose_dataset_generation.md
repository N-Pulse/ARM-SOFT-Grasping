# MuJoCo synthetic prosthesis-pose dataset

## Purpose

This workflow generates a 17-keypoint mechanical-hand training dataset directly
from the N-Pulse MuJoCo prosthesis model. It is fully synthetic: no real-arm
images are used for generation or evaluation.

The implementation is in
[`tools/generate_mujoco_pose_dataset.py`](../tools/generate_mujoco_pose_dataset.py).

## Source model

The generated smoke and v1 datasets used:

- MuJoCo XML: `../ARM-SOFT-data/derived/sim/arm.xml`
- Fusion export: `../ARM-SOFT-data/raw/arm_export_20261129_123610`
- Fusion document: `Assembly_hand_old_motors v22`
- Actuators: wrist flexion, wrist rotation, four finger motors and two thumb motors

The script makes a temporary randomizable copy of the XML. The original arm XML
is not modified.

## 17-point contract

The labels use the shared repository order:

1. wrist
2. palm_center
3. thumb_base
4. thumb_joint
5. thumb_tip
6. index_base
7. index_joint
8. index_tip
9. middle_base
10. middle_joint
11. middle_tip
12. ring_base
13. ring_joint
14. ring_tip
15. pinky_base
16. pinky_joint
17. pinky_tip

The mapping is currently a body-center approximation:

| Keypoint group | MuJoCo body source |
|---|---|
| Wrist | `forearm` |
| Palm center | `palm` |
| Thumb base/joint/tip | `thumb_base`, `thumb_crank`, `thumb_tip` |
| Index | `finger_a_*` |
| Middle | `finger_b_*` |
| Ring | `finger_c_*` |
| Pinky | `finger_d_*` |
| Each joint/tip | proximal/middle/distal body |

This is a mechanically generated approximation, not anatomical surface-marker
labelling. The body-point locations should be replaced with explicit MuJoCo
`site` objects once the final hardware marker locations are agreed.

## Randomization

Every frame is generated from one MuJoCo state and shared seed.

Randomized factors include:

- Wrist flexion and rotation
- Four independent finger actuator targets
- Thumb flexion and rotation
- Egocentric camera azimuth, elevation and distance
- Key intensity and fill-light position/intensity
- Palm, thumb and four finger palettes
- Palm, metal/gear and board colour variation
- Neutral, low-frequency textured and noisy/cluttered backgrounds
- Three synthetic foreground occlusion boxes
- Three cable segments
- Optional circuit-board visibility
- Exposure, white balance, Gaussian RGB noise and blur
- Distance-scaled depth noise
- Depth dropouts and edge dropouts

The circuit board and cable currently used by the generator are simplified
synthetic geometry. They are useful placeholders but are not a validated copy
of the real assembled cable routing or board placement.

## Reproduce the dataset

Use the Windows repository environment:

```powershell
& .\.venv\Scripts\python.exe tools\generate_mujoco_pose_dataset.py `
  --model C:\npulse_cv\ARM-SOFT-data\derived\sim\arm.xml `
  --out C:\npulse_cv\ARM-SOFT-data\synthetic\mujoco_pose_v1 `
  --frames 240 `
  --sequences 24 `
  --seed 12345
```

The generated output is intentionally stored outside Git:

```text
.../synthetic/mujoco_pose_v1/
  data.yaml
  gallery.png
  manifest.json
  split.json
  validation.json
  images/{train,val,test}/*.png
  labels/{train,val,test}/*.txt
  overlays/*.png
  depth/*.png
  json/*.json
```

## Split policy

Frames are divided by complete MuJoCo pose sequences:

- 70% train sequences
- 15% validation sequences
- 15% test sequences

Near-identical frames from the same generated sequence never cross splits.

## Smoke test

A 24-frame run produced:

- Train: 16 frames
- Val: 4 frames
- Test: 4 frames
- Validation errors: none
- All YOLO-Pose labels contain class + box + 17 keypoints

The smoke gallery and overlays are at:

```text
../ARM-SOFT-data/synthetic/mujoco_pose_smoke/
```

## v1 dataset

The 240-frame v1 run produced:

- Train: 170 frames
- Val: 30 frames
- Test: 40 frames
- Validation errors: none
- Resolution: 848 x 480
- Seed: 12345
- Pose sequences: 24

The v1 result is at:

```text
../ARM-SOFT-data/synthetic/mujoco_pose_v1/
```

The gallery at `../ARM-SOFT-data/synthetic/mujoco_pose_v1/gallery.png` should be
reviewed for pose continuity, camera coverage and keypoint visibility.

## Train with the synthetic dataset

GPU example:

```powershell
& .\.venv\Scripts\python.exe tools\train_mechanical_hand_pose.py `
  --data C:\npulse_cv\ARM-SOFT-data\synthetic\mujoco_pose_v1\data.yaml `
  --model yolo11n-pose.pt `
  --epochs 30 `
  --imgsz 416 `
  --batch 8 `
  --device 0 `
  --project runs/mechanical_hand_pose `
  --name mujoco_pose_v1
```

Record the resulting `weights/best.pt`, training curves and validation metrics.
This run is a synthetic feasibility experiment, not a real-arm acceptance test.

## Initial synthetic training result

A first 30-epoch run completed with an NVIDIA CUDA device:

- Run: `mujoco_pose_v1`
- Base model: `yolo11n-pose.pt`
- Dataset: 170 train / 30 validation / 40 test synthetic frames
- Image size: 416
- Batch: 8
- Checkpoint:
  `runs/pose/runs/mechanical_hand_pose/mujoco_pose_v1/weights/best.pt`
- Final validation box mAP50: 0.14976
- Final validation box mAP50-95: 0.05642
- Final validation pose mAP50: 0.01735
- Final validation pose mAP50-95: 0.00444

The highest pose-mAP50 row was epoch 9:

- Pose mAP50: 0.03935
- Pose mAP50-95: 0.00699
- Pose precision: 0.62815
- Pose recall: 0.03333

This is a feasibility result only. The low keypoint scores are expected from
the small 240-frame dataset and body-center keypoint approximation. They do not
measure real-arm performance. Before interpreting the model, increase dataset
size and replace the body-centre landmarks with explicit, agreed anatomical
sites.

## Known limitations

1. Keypoints are body centres until explicit sites are added.
2. The cable and board geometry are placeholders.
3. The camera is constrained to an egocentric negative-Y view, but its
   intrinsics and chest-mount transform are not calibrated to a real camera.
4. MuJoCo RGB realism is less detailed than a real prosthesis photograph.
5. The depth model is analytic and has not yet been fitted to real D405 statistics.
6. 240 frames is a feasibility batch, not enough evidence for final model quality.

## Scope of the v2 size comparison

The v2 experiment keeps the existing keypoint mapping and egocentric camera
setup fixed, as requested, and varies training-set size. It therefore tests
whether more samples help *conditional on those label and camera assumptions*;
it does not independently validate keypoint semantics, real camera calibration,
or real-arm generalization. Cable and board proxies also remain synthetic.

## Domain-randomized v2 and data-volume experiment

Version 2 extends the renderer with:

- A constrained egocentric camera facing along the forearm toward the hand,
  with modest azimuth, elevation and distance variation.
- Neutral, low-frequency textured and noisy/cluttered backgrounds composited
  behind the segmented MuJoCo geometry.
- Independent randomized palettes for palm, thumb, each finger segment,
  fasteners and board-coloured parts.
- Forearm-attached cable proxies, optional cable visibility, and randomized
  visibility of the Fusion power-board placeholder.
- Randomized foreground occluders, key/fill lighting, exposure, white balance,
  RGB noise, blur and depth degradation.
- Silhouette-derived object boxes and renderer-derived projection intrinsics.

Occlusion audit: partial landmark occlusions occur, but all 5,000 rendered
frames retain some arm-silhouette pixels. This dataset does not contain
verified full-arm-occlusion negatives.

Generate 5,000 frames from 500 complete pose sequences:

```powershell
& .\.venv\Scripts\python.exe tools\generate_mujoco_pose_dataset.py `
  --model C:\npulse_cv\ARM-SOFT-data\derived\sim\arm.xml `
  --out C:\npulse_cv\ARM-SOFT-data\synthetic\mujoco_pose_v2_5000 `
  --frames 5000 `
  --sequences 500 `
  --seed 20261219
```

The v2 dataset has been generated and validated with no label errors:

- Train: 3,500 frames
- Validation: 750 frames
- Test: 750 frames
- Total: 5,000 frames in 500 pose sequences
- Resolution: 848 x 480
- Seed: 20261219

The manifest confirms the sampled visual ranges: egocentric camera distance
0.32–0.80 m, azimuth 74.0–106.0 degrees, elevation -20.0 to -3.0 degrees,
exposure 0.65–1.35, and five blur settings from none to sigma 1.2. It contains
1,728 neutral, 2,049 textured and 1,223 noisy backgrounds; the board is visible
in 4,058 frames and cable proxies in 4,266 frames.

Train scale runs on this *same* dataset and with the same validation split.
The `--fraction` option uses the first fraction of the sorted training images;
because frames are numbered in sequence order, the subsets are nested and
cover contiguous pose groups (the final group may be partial). Validation and
test images are unchanged between runs.

```powershell
# Small-data run (~5% of the v2 training split)
& .\.venv\Scripts\python.exe tools\train_mechanical_hand_pose.py `
  --data C:\npulse_cv\ARM-SOFT-data\synthetic\mujoco_pose_v2_5000\data.yaml `
  --fraction 0.05 --model yolo11n-pose.pt --epochs 30 --imgsz 416 --batch 8 `
  --device 0 --project runs/mechanical_hand_pose --name mujoco_v2_5pct

# Medium-data run (~20%)
& .\.venv\Scripts\python.exe tools\train_mechanical_hand_pose.py `
  --data C:\npulse_cv\ARM-SOFT-data\synthetic\mujoco_pose_v2_5000\data.yaml `
  --fraction 0.20 --model yolo11n-pose.pt --epochs 30 --imgsz 416 --batch 8 `
  --device 0 --project runs/mechanical_hand_pose --name mujoco_v2_20pct

# Full-data run (100%)
& .\.venv\Scripts\python.exe tools\train_mechanical_hand_pose.py `
  --data C:\npulse_cv\ARM-SOFT-data\synthetic\mujoco_pose_v2_5000\data.yaml `
  --fraction 1.0 --model yolo11n-pose.pt --epochs 30 --imgsz 416 --batch 8 `
  --device 0 --project runs/mechanical_hand_pose --name mujoco_v2_full
```

Compare validation pose mAP50, pose mAP50-95, precision and recall across these
runs. Each run uses the same base checkpoint, hyperparameters, seed defaults
and validation/test images. The larger subsets receive more optimizer updates
at the same epoch count, so this is a practical data-scaling comparison rather
than a fixed-compute experiment. A consistent improvement with more training
frames would support data volume as one limiting factor. If metrics remain
poor, inspect per-image predictions and label overlays; this synthetic-only
experiment cannot establish real-arm generalization.

## v2 results

Dataset generation completed successfully with the counts above and no
validation errors. The scale runs use the same 750 validation images:

| Training fraction | Training images | Best epoch | Pose precision | Pose recall | Pose mAP50 | Pose mAP50-95 |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 175 | 28 | 0.70513 | 0.69867 | 0.61327 | 0.16399 |
| 20% | 700 | 30 | 0.94941 | 0.94800 | 0.92463 | 0.63738 |
| 100% | 3,500 | 30 | 0.99063 | 0.98648 | 0.98351 | 0.83594 |

These are validation metrics from each run's best pose mAP50-95 epoch, not
real-arm results. The monotonic improvement is a strong synthetic-domain
scaling signal. The full-data checkpoint scored 0.98867 pose precision, 0.98800
recall, 0.98405 pose mAP50 and 0.83655 pose mAP50-95 on the fixed 750-frame
synthetic test split. Neither split establishes real-arm performance.
