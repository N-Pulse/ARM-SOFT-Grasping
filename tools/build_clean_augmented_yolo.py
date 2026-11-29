#!/usr/bin/env python3
"""Build YOLO-Seg train/val/test exports from clean approved frames and variants."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from armsoft.object_segmentation.annotations import FrameAnnotation


def safe_link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def polygon_line(class_id: int, polygon: list[list[float]],
                 width: int, height: int) -> str:
    coords = []
    for x, y in polygon:
        coords.extend((min(max(float(x) / width, 0.0), 1.0),
                       min(max(float(y) / height, 0.0), 1.0)))
    values = " ".join(f"{value:.6f}" for value in coords)
    return f"{class_id} {values}"


def session_name(annotation: FrameAnnotation) -> str:
    return Path(annotation.source_session).name


def split_sessions(sessions: list[str], seed: int,
                   train_fraction: float = 0.70,
                   val_fraction: float = 0.15) -> dict[str, str]:
    rng = random.Random(seed)
    shuffled = sorted(sessions)
    rng.shuffle(shuffled)
    train_count = round(len(shuffled) * train_fraction)
    val_count = round(len(shuffled) * val_fraction)
    return {
        name: "train" if index < train_count
        else "val" if index < train_count + val_count
        else "test"
        for index, name in enumerate(shuffled)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path,
                        default=Path(r"C:\npulse_cv\ARM-SOFT-data\annotations\object_segmentation"))
    parser.add_argument("--augmented", type=Path,
                        default=Path(r"C:\npulse_cv\ARM-SOFT-data\augmented\object_segmentation\v1"))
    parser.add_argument("--out", type=Path,
                        default=Path(r"C:\npulse_cv\ARM-SOFT-data\exports\object_segmentation\clean_augmented_v1"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.out.exists():
        raise SystemExit(f"export already exists: {args.out}")
    args.out.mkdir(parents=True)

    approved = []
    source_class_names: dict[int, set[str]] = {}
    all_class_names: set[str] = set()
    session_classes: dict[str, set[int]] = {}
    for path in sorted(args.annotations.glob("*/annotations/*.json")):
        try:
            annotation = FrameAnnotation.load(path)
        except Exception:
            continue
        if annotation.review_status != "approved" or not annotation.objects:
            continue
        name = session_name(annotation)
        session_classes.setdefault(name, set())
        for obj in annotation.objects:
            source_class_names.setdefault(obj.class_id, set()).add(obj.class_name)
            all_class_names.add(obj.class_name)
            session_classes[name].add(obj.class_id)
        approved.append((path, annotation))

    class_names = {
        class_id: sorted(names)[0]
        for class_id, names in source_class_names.items()
    }
    if len(all_class_names) == 0:
        raise SystemExit("no approved objects found")
    remapped_names = sorted(all_class_names)
    class_map = {name: index for index, name in enumerate(remapped_names)}

    assignments = split_sessions(list(session_classes), args.seed)
    if set(assignments.values()) != {"train", "val", "test"}:
        raise SystemExit("split produced no test/val session")

    variant_sources: dict[Path, list[tuple[str, Path]]] = {}
    for source_annotation in sorted(
        args.augmented.rglob("annotations.json")
    ):
        metadata = json.loads(source_annotation.read_text(encoding="utf-8"))
        source = Path(metadata["source_annotation"])
        variant = source_annotation.parent.name
        variant_sources.setdefault(source, []).append((variant, source_annotation.parent))

    for split in ("train", "val", "test"):
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)

    manifest = []
    counts = {"train": 0, "val": 0, "test": 0}
    objects = {"train": 0, "val": 0, "test": 0}
    for annotation_path, annotation in approved:
        name = session_name(annotation)
        split = assignments[name]
        source = Path(annotation.source_session) / annotation.source_color
        image_name = f"{name}__{annotation.frame_id}.png"
        target = args.out / "images" / split / image_name
        safe_link(source, target)
        label = args.out / "labels" / split / f"{target.stem}.txt"
        lines = [polygon_line(class_map[obj.class_name], obj.polygon_xy,
                              annotation.width, annotation.height)
                 for obj in annotation.objects]
        label.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest.append({
            "session": name, "split": split, "image": str(target.relative_to(args.out)),
            "label": str(label.relative_to(args.out)), "source": str(source),
            "objects": len(lines), "augmentation": "none",
        })
        counts[split] += 1
        objects[split] += len(lines)

        for variant, variant_dir in variant_sources.get(annotation_path.resolve(), []):
            variant_metadata = json.loads(
                (variant_dir / "annotations.json").read_text(encoding="utf-8")
            )
            color = variant_dir / "color.png"
            if not color.is_file():
                continue
            image_name = f"{name}__{annotation.frame_id}__{variant}.png"
            target = args.out / "images" / split / image_name
            safe_link(color, target)
            label = args.out / "labels" / split / f"{target.stem}.txt"
            lines = []
            for obj in variant_metadata["objects"]:
                lines.append(polygon_line(
                    class_map[obj["class_name"]], obj["polygon_xy"],
                    variant_metadata["intrinsics"]["width"],
                    variant_metadata["intrinsics"]["height"],
                ))
            label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            manifest.append({
                "session": name, "split": split,
                "image": str(target.relative_to(args.out)),
                "label": str(label.relative_to(args.out)),
                "source": str(annotation_path),
                "objects": len(lines), "augmentation": variant,
            })
            counts[split] += 1
            objects[split] += len(lines)

    names = "\n".join(
        f"  {class_id}: {json.dumps(name)}"
        for class_id, name in enumerate(remapped_names)
    )
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )
    split_sessions_manifest = {
        split: sorted(name for name, value in assignments.items() if value == split)
        for split in ("train", "val", "test")
    }
    split_metadata = {
        "schema": "armsoft.yolo-seg-export.v1",
        "seed": args.seed,
        "splitting": "whole-session, never split frame sequences",
        "approved_only": True,
        "included_original_frames": True,
        "included_augmentations": True,
        "session_assignments": split_sessions_manifest,
        "frame_counts": counts,
        "object_counts": objects,
        "classes": {
            str(class_id): name
            for class_id, name in enumerate(remapped_names)
        },
        "items": manifest,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(split_metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(split_metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
