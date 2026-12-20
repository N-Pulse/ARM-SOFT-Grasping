#!/usr/bin/env python3
"""Generate a varied synthetic 17-keypoint prosthesis-pose dataset with MuJoCo.

The supplied MuJoCo model is the source of truth for pose and geometry.  RGB,
depth and every 2D keypoint are rendered from that one state so the labels stay
consistent.

Example:
  python tools/generate_mujoco_pose_dataset.py \
    --model C:/npulse_cv/ARM-SOFT-data/derived/sim/arm.xml \
    --out C:/npulse_cv/ARM-SOFT-data/synthetic/mujoco_pose_v1 \
    --frames 240 --seed 12345
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mujoco
import numpy as np


KEYPOINT_NAMES = (
    "wrist",
    "palm_center",
    "thumb_base",
    "thumb_joint",
    "thumb_tip",
    "index_base",
    "index_joint",
    "index_tip",
    "middle_base",
    "middle_joint",
    "middle_tip",
    "ring_base",
    "ring_joint",
    "ring_tip",
    "pinky_base",
    "pinky_joint",
    "pinky_tip",
)

BODY_NAMES = (
    "forearm",
    "palm",
    "thumb_base",
    "thumb_crank",
    "thumb_tip",
    "finger_a_proximal",
    "finger_a_middle",
    "finger_a_distal",
    "finger_b_proximal",
    "finger_b_middle",
    "finger_b_distal",
    "finger_c_proximal",
    "finger_c_middle",
    "finger_c_distal",
    "finger_d_proximal",
    "finger_d_middle",
    "finger_d_distal",
)


@dataclass(frozen=True)
class CameraSpec:
    lookat: np.ndarray
    eye: np.ndarray
    forward: np.ndarray
    right: np.ndarray
    up: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float


def camera_spec_from_renderer(
    renderer: mujoco.Renderer,
    width: int,
    height: int,
    lookat: np.ndarray,
) -> CameraSpec:
    rendered_camera = renderer.scene.camera[0]
    eye = np.array(rendered_camera.pos, dtype=np.float64)
    forward = np.array(rendered_camera.forward, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    up = np.array(rendered_camera.up, dtype=np.float64)
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    near = float(rendered_camera.frustum_near)
    fy = height * near / (rendered_camera.frustum_top - rendered_camera.frustum_bottom)
    fx = fy
    return CameraSpec(
        lookat=lookat.copy(),
        eye=eye,
        forward=forward,
        right=right,
        up=up,
        fx=fx,
        fy=fy,
        cx=width / 2.0,
        cy=height / 2.0,
    )


def project_point(camera: CameraSpec, point: np.ndarray) -> tuple[float, float, float]:
    relative = point - camera.eye
    z = float(relative @ camera.forward)
    x = float(relative @ camera.right)
    y = float(relative @ camera.up)
    u = camera.cx + camera.fx * x / z
    v = camera.cy - camera.fy * y / z
    return u, v, z


def split_for_sequence(sequence: int, total_sequences: int) -> str:
    # Put complete pose sequences in one split, in fixed 70/15/15 proportions.
    if sequence < int(round(total_sequences * 0.70)):
        return "train"
    if sequence < int(round(total_sequences * 0.85)):
        return "val"
    return "test"


def pose_sequence(sequence: int, rng: np.random.Generator) -> np.ndarray:
    wrist = rng.uniform(-0.65, 0.65)
    wrist_rotation = rng.uniform(-1.25, 1.25)

    style = sequence % 5
    fingers = rng.uniform(0.05, 1.10, 4)
    if style == 0:
        fingers[:] = rng.uniform(0.0, 0.10)
    elif style == 1:
        fingers[:] = rng.uniform(0.85, 1.10)
    elif style == 2:
        fingers[:] = rng.uniform(0.35, 0.65)
    elif style == 3:
        fingers[0] = rng.uniform(0.75, 1.10)
        fingers[1:] = rng.uniform(0.02, 0.30, 3)
    elif style == 4:
        fingers[0] = rng.uniform(0.05, 0.20)
        fingers[1] = rng.uniform(0.80, 1.10)
        fingers[2:] = rng.uniform(0.25, 0.65, 2)

    thumb_flex = float(rng.uniform(0.05, 1.10))
    thumb_rotation = float(rng.uniform(0.10, 1.40))
    return np.array([wrist, wrist_rotation, *fingers, thumb_flex, thumb_rotation], dtype=np.float64)


def augment_rgb(rgb: np.ndarray, rng: np.random.Generator, exposure: float, blur: float) -> np.ndarray:
    image = rgb.astype(np.float32)
    white_balance = rng.uniform(0.92, 1.08, 3)
    image *= exposure * white_balance
    image += rng.normal(0.0, rng.uniform(0.0, 4.0), image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    if blur > 0.25:
        kernel = 3 if blur < 1.0 else 5
        image = cv2.GaussianBlur(image, (kernel, kernel), float(blur))
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def corrupt_depth(depth_m: np.ndarray, rng: np.random.Generator, camera_distance: float) -> np.ndarray:
    depth_mm = depth_m * 1000.0
    valid = depth_mm > 0
    distance_scale = max(camera_distance, 0.25)
    sigma_mm = 0.8 + 2.5 * ((distance_scale - 0.25) / 0.45) ** 2
    noise = rng.normal(0.0, sigma_mm, depth_mm.shape)
    depth_mm = np.where(valid, depth_mm + noise, 0)

    dropout_probability = rng.uniform(0.005, 0.025)
    dropout = (rng.random(depth_mm.shape) < dropout_probability) & valid
    depth_mm[dropout] = 0

    gradient = np.abs(cv2.Laplacian(depth_mm.astype(np.float32), cv2.CV_32F))
    edge_dropout = (gradient > 40.0) & (rng.random(depth_mm.shape) < 0.35)
    depth_mm[edge_dropout] = 0
    return np.clip(depth_mm, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def augment_mjcf(xml_path: Path, generated: Path) -> Path:
    """Add optional floor, lights, cables and synthetic occluders to a model copy."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    world = root.find("worldbody")
    if world is None:
        raise ValueError("MuJoCo XML has no worldbody")

    existing_names = {element.attrib.get("name") for element in world.iter()}
    if "synthetic_floor" not in existing_names:
        floor = ET.Element(
            "geom",
            name="synthetic_floor",
            type="plane",
            pos="0 0 -0.25",
            size="2 2 0.02",
            rgba="0.75 0.75 0.75 1",
        )
        world.append(floor)

    forearm = root.find(".//body[@name='forearm']")
    if forearm is None:
        raise ValueError("MuJoCo model has no forearm body for cable placement")
    cable = ET.SubElement(forearm, "body", name="synthetic_cable_body", pos="0 0 0")
    cable_routes = (
        "0.024 -0.090 0.018  0.018 -0.038 0.036",
        "0.030 -0.088 0.021  0.024 -0.034 0.040",
        "0.036 -0.086 0.024  0.030 -0.030 0.044",
    )
    for i, route in enumerate(cable_routes):
        ET.SubElement(
            cable,
            "geom",
            name=f"synthetic_cable_{i}",
            type="capsule",
            fromto=route,
            size="0.0025",
            rgba="0.08 0.08 0.08 1",
        )

    for i in range(3):
        occluder = ET.SubElement(world, "body", name=f"synthetic_occluder_{i}_body", pos="2 2 2")
        ET.SubElement(
            occluder,
            "geom",
            name=f"synthetic_occluder_{i}",
            type="box",
            size="0.035 0.025 0.025",
            rgba="0.55 0.55 0.55 1",
        )

    # Keep the existing CAD light and add two independently randomized lights.
    ET.SubElement(world, "light", name="synthetic_light_key", pos="0.5 0.5 1.5", dir="-0.4 -0.4 -1")
    ET.SubElement(world, "light", name="synthetic_light_fill", pos="-0.5 0.2 0.8", dir="0.4 -0.2 -0.8")

    generated.parent.mkdir(parents=True, exist_ok=True)
    tree.write(generated, encoding="utf-8", xml_declaration=True)
    return generated


def geom_rgba_by_name(model: mujoco.MjModel, rng: np.random.Generator) -> None:
    palm_palette = rng.uniform([0.25, 0.25, 0.25], [0.90, 0.90, 0.90])
    thumb_palette = rng.uniform([0.20, 0.20, 0.20], [0.90, 0.90, 0.90])
    finger_palettes = {
        (finger, segment): rng.uniform([0.20, 0.20, 0.20], [0.90, 0.90, 0.90])
        for finger in ("a", "b", "c", "d")
        for segment in ("proximal", "middle", "distal")
    }
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name in {"synthetic_floor"} or name.startswith("synthetic_"):
            continue

        lower = name.lower()
        base = np.array(model.geom_rgba[geom_id], dtype=np.float64)
        if lower.startswith("palm_"):
            base[:3] = np.clip(palm_palette + rng.uniform(-0.04, 0.04, 3), 0.05, 0.95)
        elif match := re.search(r"finger_([a-d])_(proximal|middle|distal)", lower):
            finger_colour = finger_palettes[(match.group(1), match.group(2))]
            base[:3] = np.clip(finger_colour + rng.uniform(-0.05, 0.05, 3), 0.05, 0.95)
        elif "thumb_" in lower:
            base[:3] = np.clip(thumb_palette + rng.uniform(-0.04, 0.04, 3), 0.05, 0.95)
        elif any(part in lower for part in ("gear", "bearing", "fixation", "pin")):
            base[:3] = rng.uniform([0.08, 0.08, 0.08], [0.65, 0.65, 0.65])
        elif any(part in lower for part in ("powerboard", "board")):
            base[:3] = rng.uniform([0.02, 0.08, 0.18], [0.20, 0.55, 0.35])
        else:
            variation = rng.uniform(-0.12, 0.12, 3)
            base[:3] = np.clip(base[:3] + variation, 0.05, 0.95)
        model.geom_rgba[geom_id] = base


def set_randomized_scene(
    model: mujoco.MjModel,
    rng: np.random.Generator,
) -> tuple[float, float, float, bool, bool]:
    geom_rgba_by_name(model, rng)

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "synthetic_floor")
    if floor_id >= 0:
        floor_colours = (
            [0.82, 0.82, 0.82],
            [0.20, 0.32, 0.48],
            [0.48, 0.38, 0.28],
        )
        model.geom_rgba[floor_id, :3] = rng.choice(np.array(floor_colours), axis=0)

    board_visible = rng.random() >= 0.20
    for geom_id in range(model.ngeom):
        geom_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").lower()
        if "powerboard_placeholder" in geom_name:
            model.geom_rgba[geom_id, 3] = float(board_visible)

    cable_visible = rng.random() < 0.85
    for i in range(3):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"synthetic_cable_{i}")
        if geom_id >= 0:
            model.geom_rgba[geom_id, 3] = float(cable_visible)
            model.geom_rgba[geom_id, :3] = rng.uniform([0.03, 0.03, 0.03], [0.35, 0.35, 0.35])

    for i in range(3):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"synthetic_occluder_{i}_body")
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"synthetic_occluder_{i}")
        if body_id >= 0:
            if rng.random() < 0.18:
                model.body_pos[body_id] = rng.uniform([-0.03, -0.08, -0.02], [0.12, 0.10, 0.12])
                model.geom_rgba[geom_id, :3] = rng.uniform(0.15, 0.85, 3)
                model.geom_rgba[geom_id, 3] = 1.0
            else:
                model.body_pos[body_id] = np.array([2.0, 2.0, 2.0])
                model.geom_rgba[geom_id, 3] = 0.0

    light_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "synthetic_light_key")
    light_fill = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "synthetic_light_fill")
    key_intensity = float(rng.uniform(1.5, 5.5))
    fill_intensity = float(rng.uniform(0.2, 2.0))
    if light_key >= 0:
        model.light_pos[light_key] = rng.uniform([-0.8, -0.8, 0.8], [0.8, 0.8, 2.0])
        model.light_castshadow[light_key] = 1
        model.light_ambient[light_key] = rng.uniform([0.03, 0.03, 0.03], [0.20, 0.20, 0.20])
        model.light_diffuse[light_key] = rng.uniform([0.4, 0.4, 0.4], [1.0, 1.0, 1.0])
        model.light_intensity[light_key] = key_intensity
    if light_fill >= 0:
        model.light_pos[light_fill] = rng.uniform([-1.0, -0.5, 0.4], [0.8, 0.8, 1.2])
        model.light_castshadow[light_fill] = 0
        model.light_ambient[light_fill] = rng.uniform([0.02, 0.02, 0.02], [0.15, 0.15, 0.15])
        model.light_diffuse[light_fill] = rng.uniform([0.2, 0.2, 0.2], [0.8, 0.8, 0.8])
        model.light_intensity[light_fill] = fill_intensity

    exposure = float(rng.uniform(0.65, 1.35))
    blur = float(rng.choice([0.0, 0.25, 0.45, 0.8, 1.2], p=[0.55, 0.20, 0.12, 0.08, 0.05]))
    return exposure, blur, key_intensity + fill_intensity, bool(board_visible), bool(cable_visible)


def body_positions(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    return {
        name: data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()
        for name in BODY_NAMES
    }


def egocentric_camera(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> mujoco.MjvCamera:
    arm_points = np.array([data.xpos[i] for i in range(1, model.nbody)])
    key_body_names = ("forearm", "wrist_flex", "palm", "thumb_base")
    key_body_positions = [
        data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]
        for name in key_body_names
    ]
    lookat = np.mean(key_body_positions, axis=0)
    span = float(np.ptp(arm_points, axis=0).max())
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance = float(np.clip(span * rng.uniform(1.05, 1.55), 0.32, 0.80))
    camera.azimuth = float(rng.uniform(74.0, 106.0))
    camera.elevation = float(rng.uniform(-20.0, -3.0))
    return camera


def random_background(height: int, width: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    style = str(rng.choice(["neutral", "textured", "noisy"], p=[0.35, 0.40, 0.25]))
    palette = np.asarray(
        [
            [168, 165, 156],
            [116, 121, 126],
            [196, 187, 169],
            [83, 91, 101],
            [145, 151, 145],
        ],
        dtype=np.uint8,
    )
    base = palette[int(rng.integers(0, len(palette)))][None, None, :]
    image = np.broadcast_to(base, (height, width, 3)).copy()

    if style == "neutral":
        gradient = np.linspace(0.82, 1.12, height, dtype=np.float32)[:, None, None]
        image = np.clip(image.astype(np.float32) * gradient, 0, 255).astype(np.uint8)
    elif style == "textured":
        small = rng.integers(0, 256, size=(max(2, height // 24), max(2, width // 24)), dtype=np.uint8)
        texture = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
        texture = cv2.GaussianBlur(texture, (0, 0), 7).astype(np.float32)
        texture = ((texture - texture.mean()) / 255.0)[:, :, None]
        image = np.clip(image.astype(np.float32) + texture * rng.uniform(30.0, 55.0), 0, 255).astype(np.uint8)
    else:
        noise = rng.normal(0.0, rng.uniform(8.0, 20.0), (height, width, 3))
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        clutter = image.copy()
        for _ in range(int(rng.integers(12, 30))):
            color = tuple(int(c) for c in np.clip(base[0, 0].astype(int) + rng.integers(-45, 46, 3), 0, 255))
            x1 = int(rng.integers(0, width))
            y1 = int(rng.integers(0, height))
            x2 = min(width - 1, x1 + int(rng.integers(8, max(9, width // 7))))
            y2 = min(height - 1, y1 + int(rng.integers(6, max(7, height // 7))))
            cv2.rectangle(clutter, (x1, y1), (x2, y2), color, -1)
        image = cv2.addWeighted(image, 0.78, clutter, 0.22, 0)
    return image, style


def rendered_geom_ids(renderer: mujoco.Renderer) -> np.ndarray:
    renderer.enable_segmentation_rendering()
    segmentation = np.array(renderer.render(), copy=True)
    renderer.disable_segmentation_rendering()
    if segmentation.ndim != 3 or segmentation.shape[2] != 2:
        raise RuntimeError(f"Unexpected MuJoCo segmentation output shape: {segmentation.shape}")
    return segmentation


def arm_pixel_mask(model: mujoco.MjModel, segmentation: np.ndarray) -> np.ndarray:
    arm_geom_ids = []
    for geom_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[geom_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if body_id > 0 and not body_name.startswith("synthetic_"):
            arm_geom_ids.append(geom_id)
    return (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(
        segmentation[:, :, 0], np.asarray(arm_geom_ids, dtype=np.int32)
    )


def composite_background(
    rgb: np.ndarray,
    segmentation: np.ndarray,
    floor_geom_id: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    background, style = random_background(rgb.shape[0], rgb.shape[1], rng)
    composite = background.copy()
    geometry_pixels = segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    # Keep robot, board, cables and occluders; replace empty space and floor.
    keep = geometry_pixels & (segmentation[:, :, 0] != floor_geom_id)
    composite[keep] = rgb[keep]
    return composite, style


def draw_overlay(rgb_bgr: np.ndarray, points: list[dict], keypoint_ids: list[int]) -> np.ndarray:
    canvas = rgb_bgr.copy()
    for kp_id in keypoint_ids:
        point = points[kp_id]
        if point["visibility"] == 0:
            continue
        u = int(round(point["u"]))
        v = int(round(point["v"]))
        color = (0, 220, 80) if point["visibility"] == 2 else (0, 180, 255)
        cv2.circle(canvas, (u, v), 4, color, -1)
        cv2.putText(canvas, str(kp_id), (u + 5, v - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    cv2.putText(canvas, "green=visible  orange=occluded", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return canvas


def write_yolo_label(
    path: Path,
    keypoints: list[dict],
    bbox: tuple[float, float, float, float] | None,
) -> None:
    if bbox is None:
        path.write_text("", encoding="utf-8")
        return
    cx, cy, bw, bh = bbox
    values = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
    values.append(" ".join(f"{point['u_norm']:.6f} {point['v_norm']:.6f} {point['visibility']}" for point in keypoints))
    path.write_text(" ".join(values) + "\n", encoding="utf-8")


def write_gallery(images: Iterable[tuple[str, np.ndarray]], out: Path, width: int = 256, height: int = 144) -> None:
    rows = list(images)
    if not rows:
        return
    columns = 4
    canvas = np.zeros((math.ceil(len(rows) / columns) * (height + 28), columns * width, 3), dtype=np.uint8)
    for index, (title, image) in enumerate(rows):
        row, column = divmod(index, columns)
        tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        top = row * (height + 28)
        x = column * width
        canvas[top:top + height, x:x + width] = tile
        cv2.putText(canvas, title[:46], (x + 5, top + height + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)
    cv2.imwrite(str(out), canvas)


def _seeded_sequence_seed(global_seed: int, sequence: int) -> int:
    digest = hashlib.sha256(f"{global_seed}:{sequence}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def validate_dataset(root: Path) -> dict:
    errors = []
    counts = {}
    seen_groups: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        label_dir = root / "labels" / split
        image_dir = root / "images" / split
        labels = sorted(label_dir.glob("*.txt")) if label_dir.exists() else []
        counts[split] = len(labels)
        for label in labels:
            fields = label.read_text(encoding="utf-8").strip().split()
            image = image_dir / f"{label.stem}.png"
            if not image.is_file():
                errors.append(f"{label}: matching image is missing")
            if not fields:
                continue
            if len(fields) != 1 + 4 + 17 * 3:
                errors.append(f"{label}: expected 56 fields, found {len(fields)}")
                continue
            try:
                values = [float(value) for value in fields]
            except ValueError:
                errors.append(f"{label}: contains a non-numeric field")
                continue
            if values[0] != 0:
                errors.append(f"{label}: expected class id 0")
            if any(not 0.0 <= value <= 1.0 for value in values[1:5]):
                errors.append(f"{label}: bounding box values must be normalized")
            for index in range(17):
                x, y, visibility = values[5 + index * 3:8 + index * 3]
                if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
                    errors.append(f"{label}: keypoint {index} is outside normalized image bounds")
                if visibility not in (0.0, 1.0, 2.0):
                    errors.append(f"{label}: keypoint {index} has invalid visibility {visibility}")

        seen_groups[split] = set()

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for frame in manifest["frames"]:
            group = frame["pose_group"]
            split = frame["split"]
            if group in seen_groups[split]:
                continue
            seen_groups[split].add(group)
        for left in ("train", "val", "test"):
            for right in ("train", "val", "test"):
                if left < right and seen_groups[left] & seen_groups[right]:
                    errors.append(f"pose groups leak between {left} and {right}")
    return {"counts": counts, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--sequences", type=int, default=24)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--width", type=int, default=848)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    if args.frames < args.sequences:
        parser.error("--frames must be at least --sequences")

    model_path = args.model.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
    (output / "overlays").mkdir(parents=True, exist_ok=True)
    (output / "depth").mkdir(parents=True, exist_ok=True)
    (output / "json").mkdir(parents=True, exist_ok=True)

    randomized_xml = augment_mjcf(model_path, output / "model_randomizable.xml")
    model = mujoco.MjModel.from_xml_path(str(randomized_xml))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, args.height, args.width)

    actuator_names = [
        "wrist_flex",
        "wrist_rotation",
        "finger_a_motor",
        "finger_b_motor",
        "finger_c_motor",
        "finger_d_motor",
        "thumb_flex",
        "thumb_rotation",
    ]
    actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in actuator_names]
    if any(actuator_id < 0 for actuator_id in actuator_ids):
        raise RuntimeError("The MuJoCo model is missing one or more required actuators")

    manifest = {
        "dataset": "mujoco_pose_domain_randomized_v2",
        "generator_version": 2,
        "model": str(model_path),
        "randomizable_model": str(randomized_xml),
        "frame_count": args.frames,
        "sequence_count": args.sequences,
        "seed": args.seed,
        "resolution": [args.width, args.height],
        "keypoints": list(KEYPOINT_NAMES),
        "keypoint_bodies": list(BODY_NAMES),
        "frames": [],
        "generation": {
            "pose": "independent/randomized actuator targets, grouped into complete pose sequences",
            "camera": "egocentric view from negative-Y side, looking along the forearm toward the hand; small azimuth/elevation jitter",
            "lighting": "2-3 lights with randomized position/intensity",
            "appearance": "independent palm, thumb, finger-segment and fastener ranges",
            "background": "neutral, procedural textured, and noisy/cluttered backgrounds composited using MuJoCo geom segmentation",
            "occlusion": "up to three randomized foreground boxes with segmentation visibility labels",
            "cables": "three independently randomized synthetic cable segments",
            "board": "randomized synthetic circuit-board visibility and position",
            "sensor": "RGB exposure, white balance, blur, noise; depth noise, dropout and edge dropout",
        },
    }

    samples_per_sequence, remainder = divmod(args.frames, args.sequences)
    frame_number = 0
    gallery_samples: list[tuple[str, np.ndarray]] = []

    for sequence in range(args.sequences):
        split = split_for_sequence(sequence, args.sequences)
        sequence_frames = samples_per_sequence + (1 if sequence < remainder else 0)
        pose_rng = np.random.default_rng(_seeded_sequence_seed(args.seed, sequence))
        pose = pose_sequence(sequence, pose_rng)

        for sequence_frame in range(sequence_frames):
            frame_rng = np.random.default_rng(_seeded_sequence_seed(args.seed * 1009 + sequence, sequence_frame))
            mujoco.mj_resetData(model, data)
            target = pose.copy()
            if sequence_frame > 0:
                target += frame_rng.normal(0.0, [0.025, 0.025, 0.04, 0.04, 0.04, 0.04, 0.035, 0.025])
            target = np.clip(target, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
            data.ctrl[:] = target
            for _ in range(180):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

            exposure, blur, light_intensity, board_visible, cable_visible = set_randomized_scene(model, frame_rng)
            mjv_camera = egocentric_camera(model, data, frame_rng)

            renderer.update_scene(data, camera=mjv_camera)
            rgb = renderer.render()
            segmentation = rendered_geom_ids(renderer)
            camera = camera_spec_from_renderer(
                renderer, args.width, args.height, np.array(mjv_camera.lookat, dtype=np.float64)
            )
            floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "synthetic_floor")
            rgb_with_background, background_style = composite_background(
                rgb, segmentation, floor_geom_id, frame_rng
            )
            rgb_bgr = augment_rgb(rgb_with_background, frame_rng, exposure, blur)

            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=mjv_camera)
            depth_m = np.array(renderer.render(), copy=True)
            renderer.disable_depth_rendering()
            depth_mm = corrupt_depth(depth_m, frame_rng, float(mjv_camera.distance))

            silhouette = arm_pixel_mask(model, segmentation)
            positions = body_positions(model, data)
            keypoints = []
            for kp_name, body_name in zip(KEYPOINT_NAMES, BODY_NAMES):
                u, v, z = project_point(camera, positions[body_name])
                relative = positions[body_name] - camera.eye
                xyz_camera = [
                    float(relative @ camera.right),
                    float(relative @ camera.up),
                    float(z),
                ]
                in_frame = 0 <= u < args.width and 0 <= v < args.height and z > 0
                visibility = 0
                if in_frame:
                    px = int(np.clip(round(u), 0, args.width - 1))
                    py = int(np.clip(round(v), 0, args.height - 1))
                    surface_z = float(depth_m[py, px])
                    if surface_z <= 0:
                        visibility = 1
                    elif abs(surface_z - z) < max(0.012, z * 0.03):
                        visibility = 2
                    else:
                        visibility = 1
                keypoints.append({
                    "name": kp_name,
                    "body": body_name,
                    "u": u,
                    "v": v,
                    "u_norm": float(np.clip(u / args.width, 0.0, 1.0)),
                    "v_norm": float(np.clip(v / args.height, 0.0, 1.0)),
                    "xyz_camera_m": xyz_camera,
                    "depth_z_m": z,
                    "visibility": visibility,
                })

            silhouette_y, silhouette_x = np.where(silhouette)
            if len(silhouette_x):
                padding_x = max(4.0, (silhouette_x.max() - silhouette_x.min()) * 0.04)
                padding_y = max(4.0, (silhouette_y.max() - silhouette_y.min()) * 0.04)
                x1 = max(0.0, float(silhouette_x.min()) - padding_x)
                y1 = max(0.0, float(silhouette_y.min()) - padding_y)
                x2 = min(float(args.width), float(silhouette_x.max()) + padding_x)
                y2 = min(float(args.height), float(silhouette_y.max()) + padding_y)
                bw = x2 - x1
                bh = y2 - y1
                bbox = (
                    ((x1 + x2) / 2.0) / args.width,
                    ((y1 + y2) / 2.0) / args.height,
                    bw / args.width,
                    bh / args.height,
                )
            else:
                bbox = None

            frame_number += 1
            frame_id = f"{frame_number:06d}"
            rgb_path = output / "images" / split / f"{frame_id}.png"
            cv2.imwrite(str(rgb_path), rgb_bgr)
            cv2.imwrite(str(output / "depth" / f"{frame_id}.png"), depth_mm)
            write_yolo_label(output / "labels" / split / f"{frame_id}.txt", keypoints, bbox)

            overlay = draw_overlay(rgb_bgr, keypoints, list(range(17)))
            cv2.imwrite(str(output / "overlays" / f"{frame_id}.png"), overlay)
            frame_json = {
                "frame": frame_id,
                "sequence": sequence,
                "pose_group": f"mujoco_pose_{sequence:03d}",
                "split": split,
                "rgb": str(rgb_path.relative_to(output)).replace("\\", "/"),
                "depth_mm": f"depth/{frame_id}.png",
                "camera": {
                    "eye": camera.eye.tolist(),
                    "lookat": camera.lookat.tolist(),
                    "distance_m": float(mjv_camera.distance),
                    "azimuth_deg": float(mjv_camera.azimuth),
                    "elevation_deg": float(mjv_camera.elevation),
                    "fx": camera.fx,
                    "fy": camera.fy,
                    "cx": camera.cx,
                    "cy": camera.cy,
                },
                "actuator_targets": target.tolist(),
                "light_intensity_sum": light_intensity,
                "background_style": background_style,
                "board_visible": board_visible,
                "cables_visible": cable_visible,
                "exposure": exposure,
                "blur_sigma": blur,
                "arm_silhouette_pixels": int(silhouette.sum()),
                "keypoints": keypoints,
            }
            (output / "json" / f"{frame_id}.json").write_text(
                json.dumps(frame_json, indent=2) + "\n", encoding="utf-8"
            )
            manifest["frames"].append(frame_json)
            if len(gallery_samples) < 24 and (frame_number - 1) % max(1, args.frames // 24) == 0:
                gallery_samples.append((f"{frame_id} {split}", overlay))

    (output / "split.json").write_text(
        json.dumps(
            {
                "train": sorted(set(f["pose_group"] for f in manifest["frames"] if f["split"] == "train")),
                "val": sorted(set(f["pose_group"] for f in manifest["frames"] if f["split"] == "val")),
                "test": sorted(set(f["pose_group"] for f in manifest["frames"] if f["split"] == "test")),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    data_yaml = (
        f"path: {output.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: mechanical_hand\n"
        "kpt_shape: [17, 3]\n"
        "flip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]\n"
        "kpt_oks_sigmas: [0.058824, 0.058824, 0.058824, 0.058824, 0.058824, 0.058824, "
        "0.058824, 0.058824, 0.058824, 0.058824, 0.058824, 0.058824, 0.058824, "
        "0.058824, 0.058824, 0.058824, 0.058824]\n"
        "kpt_names:\n"
        "  0:\n"
        + "".join(f"    - {name}\n" for name in KEYPOINT_NAMES)
    )
    (output / "data.yaml").write_text(data_yaml, encoding="utf-8")
    write_gallery(gallery_samples, output / "gallery.png")

    validation = validate_dataset(output)
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    if validation["errors"]:
        print(json.dumps(validation, indent=2))
        return 2

    print(json.dumps({"output": str(output), "validation": validation}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
