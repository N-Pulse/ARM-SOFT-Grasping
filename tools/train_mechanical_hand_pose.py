#!/usr/bin/env python3
"""Train the custom 17-keypoint YOLO Pose model."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="yolo11n-pose.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="fraction of the training split to use")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", type=Path, default=Path("runs/mechanical_hand_pose"))
    parser.add_argument("--name", default="mechanical_hand_pose_v1")
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"dataset config not found: {args.data}")

    from ultralytics import YOLO
    model = YOLO(args.model)
    if not 0.0 < args.fraction <= 1.0:
        raise SystemExit("--fraction must be in the range (0, 1]")

    result = model.train(
        data=str(args.data), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, fraction=args.fraction, device=args.device, project=str(args.project),
        name=args.name,
    )
    run_dir = Path(result.save_dir)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.data.resolve()), "base_model": args.model,
        "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
        "fraction": args.fraction, "device": args.device,
        "best_weights": str(run_dir / "weights" / "best.pt"),
    }
    (run_dir / "armsoft_training.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pose-train] complete; best weights: {metadata['best_weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
