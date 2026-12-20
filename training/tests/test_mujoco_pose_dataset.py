import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "generate_mujoco_pose_dataset.py"
SPEC = importlib.util.spec_from_file_location("mujoco_pose_generator", SCRIPT)
GENERATOR = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = GENERATOR
SPEC.loader.exec_module(GENERATOR)


def test_keypoint_contract():
    assert len(GENERATOR.KEYPOINT_NAMES) == 17
    assert len(GENERATOR.BODY_NAMES) == 17
    assert tuple(GENERATOR.KEYPOINT_NAMES) == (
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


def test_sequence_split_is_leak_safe():
    assert GENERATOR.split_for_sequence(0, 20) == "train"
    assert GENERATOR.split_for_sequence(13, 20) == "train"
    assert GENERATOR.split_for_sequence(14, 20) == "val"
    assert GENERATOR.split_for_sequence(16, 20) == "val"
    assert GENERATOR.split_for_sequence(17, 20) == "test"
    assert GENERATOR.split_for_sequence(18, 20) == "test"
    assert GENERATOR.split_for_sequence(19, 20) == "test"


def test_random_background_has_expected_shape_and_style():
    import numpy as np

    image, style = GENERATOR.random_background(48, 64, np.random.default_rng(42))

    assert image.shape == (48, 64, 3)
    assert image.dtype == np.uint8
    assert style in {"neutral", "textured", "noisy"}
