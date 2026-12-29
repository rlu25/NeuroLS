"""Regression checks for age-classifier inference preprocessing."""

from pathlib import Path
import sys

import numpy as np
import torch
import torchio as tio


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cfg.lifespan_config import get_cfg_defaults  # noqa: E402
from infer import _prepare_age_input  # noqa: E402
from utils import util  # noqa: E402


def _training_validation_reference(scan: np.ndarray, cfg) -> torch.Tensor:
    """Mirror LifespanAgeDataset validation-time transform sequence."""
    data = scan.astype(np.float32).copy()
    data[data < 0] = 0
    data = util.norm_img(data, cfg.data.norm_perc)

    target = 192
    differences = [max(0, target - size) for size in data.shape]
    data = np.pad(
        data,
        tuple((value // 2, value - value // 2) for value in differences),
        mode="constant",
        constant_values=0,
    )
    starts = [max(0, (size - target) // 2) for size in data.shape]
    data = data[
        starts[0]:starts[0] + target,
        starts[1]:starts[1] + target,
        starts[2]:starts[2] + target,
    ]

    subject = tio.Subject(
        image=tio.ScalarImage(tensor=torch.from_numpy(data).unsqueeze(0))
    )
    return tio.Resize(tuple(cfg.data.patch_size))(subject).image.data.unsqueeze(0)


def test_age_inference_matches_training_validation_preprocessing():
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(REPO / "cfg/infer_config.yaml"))
    cfg.freeze()

    rng = np.random.default_rng(7)
    scan = rng.normal(loc=50, scale=20, size=(166, 210, 205)).astype(np.float32)
    original = scan.copy()

    actual = _prepare_age_input(scan, cfg, torch.device("cpu"))
    expected = _training_validation_reference(scan, cfg)

    assert actual.shape == (1, 1, 96, 96, 96)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    np.testing.assert_array_equal(scan, original)


def test_age_inference_rejects_non_3d_input():
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(REPO / "cfg/infer_config.yaml"))
    cfg.freeze()

    try:
        _prepare_age_input(np.zeros((1, 16, 16, 16), dtype=np.float32), cfg, torch.device("cpu"))
    except ValueError as error:
        assert "Expected a 3-D scan" in str(error)
    else:
        raise AssertionError("A non-3-D scan should be rejected")
