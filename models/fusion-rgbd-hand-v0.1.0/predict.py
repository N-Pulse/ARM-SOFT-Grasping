"""Run the Fusion v22 five-finger checkpoint on one calibrated RGB-D frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

IMAGE_WH = (212, 120)


def conv(source, channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(source, channels, 3, stride, 1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(),
    )


class HeatmapPose(nn.Module):
    """Predict image location and depth correction relative to the rendered front surface."""

    def __init__(self, count, calibration):
        super().__init__()
        self.stem = nn.Sequential(conv(5, 24, 2), conv(24, 32, 2), conv(32, 32))
        self.mid = nn.Sequential(conv(32, 48, 2), conv(48, 48))
        self.deep = nn.Sequential(conv(48, 80, 2), conv(80, 80), conv(80, 80))
        self.decode = nn.Sequential(conv(32 + 48 + 80, 64), conv(64, 48))
        self.output = nn.Conv2d(48, count * 2, 1)
        intrinsics = calibration["K"]
        w, h = calibration["resolution_wh"]
        cols, rows = IMAGE_WH[0] // 4, IMAGE_WH[1] // 4
        v, u = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        self.register_buffer("u", u.float().flatten())
        self.register_buffer("v", v.float().flatten())
        self.fx = intrinsics[0][0] * cols / w
        self.fy = intrinsics[1][1] * rows / h
        self.cx = (intrinsics[0][2] + 0.5) * cols / w - 0.5
        self.cy = (intrinsics[1][2] + 0.5) * rows / h - 0.5

    def outputs(self, image):
        depth = image[:, 3:4]
        valid = (depth > 0).to(depth.dtype)
        mean = depth.sum((2, 3), keepdim=True) / valid.sum(
            (2, 3), keepdim=True
        ).clamp_min(1)
        fine = self.stem(
            torch.cat([image[:, :3], (depth - mean) * valid * 10, valid], 1)
        )
        mid = self.mid(fine)
        deep = self.deep(mid)
        fused = torch.cat(
            [
                fine,
                F.interpolate(
                    mid, size=fine.shape[-2:], mode="bilinear", align_corners=False
                ),
                F.interpolate(
                    deep, size=fine.shape[-2:], mode="bilinear", align_corners=False
                ),
            ],
            1,
        )
        logits, offset = self.output(self.decode(fused)).chunk(2, dim=1)
        logits = logits.flatten(2)
        weights = logits.softmax(-1)
        density = F.avg_pool2d(valid, 4)
        surface = torch.where(
            density > 0, F.avg_pool2d(depth, 4) / density.clamp_min(1e-6), mean
        )
        z = (weights * (surface.flatten(2) + 0.05 * offset.flatten(2))).sum(-1)
        x = ((weights * self.u).sum(-1) - self.cx) * z / self.fx
        y = ((weights * self.v).sum(-1) - self.cy) * z / self.fy
        return torch.stack((x, y, z), -1), logits

    def forward(self, image):
        return self.outputs(image)[0]


def image_tensor(rgb, depth_m):
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or depth_m.shape != rgb.shape[:2]
        or depth_m.size == 0
    ):
        raise ValueError("Expected uint8 H x W x 3 RGB and aligned H x W depth")
    if (
        not np.issubdtype(depth_m.dtype, np.floating)
        or not np.isfinite(depth_m).all()
        or (depth_m < 0).any()
    ):
        raise ValueError(
            "Depth must contain finite optical-axis distances in metres, with 0 for missing pixels"
        )
    color = cv2.resize(rgb, IMAGE_WH, interpolation=cv2.INTER_AREA)
    z = cv2.resize(
        depth_m.astype(np.float32), IMAGE_WH, interpolation=cv2.INTER_NEAREST
    )
    if not (z > 0).any():
        raise ValueError("Frame contains no usable depth after resizing")
    image = np.empty((4, *z.shape), dtype=np.float32)
    image[:3] = color.transpose(2, 0, 1) / np.float32(255)
    image[3] = z
    return torch.from_numpy(image)


@torch.inference_mode()
def predict_frame(rgb, depth_m, K):
    K = np.asarray(K, dtype=np.float64)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or K[0, 1] != 0
        or K[1, 0] != 0
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError("Expected pinhole intrinsics for the rectified RGB image")
    image = image_tensor(rgb, depth_m)
    state = torch.load(
        Path(__file__).with_name("best.pt"), map_location="cpu", weights_only=True
    )
    names = state["keypoint_ids"]
    calibration = {"K": K.tolist(), "resolution_wh": rgb.shape[1::-1]}
    net = HeatmapPose(len(names), calibration).eval()
    net.load_state_dict(state["weights"])
    xyz = net(image.unsqueeze(0))[0].numpy()
    points = {
        name: point.tolist() if np.isfinite(point).all() and point[2] > 0 else None
        for name, point in zip(names, xyz)
    }
    return {"frame": "color_optical", "units": "m", "keypoints_xyz": points}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, help="NPZ containing rgb, depth_m and K")
    args = parser.parse_args()
    try:
        with np.load(args.frame, allow_pickle=False) as frame:
            result = predict_frame(frame["rgb"], frame["depth_m"], frame["K"])
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"Invalid RGB-D input: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
