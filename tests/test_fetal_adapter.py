"""Check gating, identity at initialization, and continuity across tiles."""
import itertools
import numpy as np
import torch
from infer import GROUPS, MODALITIES
from model.fetal_adapter import FetalDiffusionAdapter, use_adapter


def test_routing():
    active = {(age, m) for age, m in itertools.product(GROUPS, MODALITIES)
              if use_adapter(m, age)}
    assert active == {("fetal", "FA"), ("fetal", "MD")}


def test_tiled_context():
    torch.manual_seed(10)
    x = torch.randn(15, 131, 26, 25)
    s = torch.rand(131, 26, 25)
    x[:, :3] = 0
    head = FetalDiffusionAdapter().eval()
    original = x[14].numpy().copy()
    np.testing.assert_array_equal(head.correct(x.numpy(), s.numpy(), "FA"), original)
    with torch.no_grad():
        head.net[-1].weight.normal_(0, 0.02)
        ids, features = head.features(x, s, "MD")
        expected = x[14].clone()
        expected.view(-1)[ids] += head(features)
        result = head.correct(x.numpy(), s.numpy(), "MD")
        np.testing.assert_allclose(result, expected.numpy(), atol=2e-5)
        np.testing.assert_array_equal(result[:3], 0)
