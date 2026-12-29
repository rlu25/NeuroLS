"""Regression tests with synthetic images and no model downloads."""
import nibabel as nib
import numpy as np
import pytest
import torch

import infer
from data.preprocess import reorient_to_ras, resample_to_spacing


class PatchModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, patch, context, coordinates, modality, age_group):
        assert patch.shape == context.shape == (1, 1, 96, 96, 96)
        assert modality == "T2w" and age_group == "fetal"
        scores = patch.new_zeros((1, 15, 96, 96, 96))
        scores[:, 1] = patch[:, 0] - 0.5
        return scores, None


@pytest.mark.parametrize("shape", [(73, 82, 95), (96, 96, 96), (103, 75, 99)])
@pytest.mark.parametrize("mode", ["real_age", "predict_age"])
def test_routes_restore_voxels_and_geometry(tmp_path, monkeypatch, shape, mode):
    data = np.zeros(shape, np.float32)
    data[5:31, 13:45, 11:39] = 2
    affine = np.array([[0, -0.8, 0, 8], [1.2, 0, 0, 9], [0, 0, -1.5, 7], [0, 0, 0, 1]])
    src = nib.Nifti1Image(data, affine)
    src.set_qform(affine, 1)
    src.set_sform(affine, 2)
    path, out = tmp_path / "scan.nii.gz", tmp_path / "mask.nii.gz"
    nib.save(src, path)
    predictor = infer.LifespanPredictor.__new__(infer.LifespanPredictor)
    predictor.cfg = infer.get_cfg_defaults()
    predictor.cfg.merge_from_file(str(infer.ROOT / "cfg/infer_config.yaml"))
    predictor.seg = PatchModel()
    predictor.device = torch.device("cpu")
    calls = []

    def classifier(tensor, modality_ids):
        calls.append(modality_ids)
        assert tensor.shape == (1, 1, 96, 96, 96)
        return torch.tensor([[1., 0., 0., 0., 0., 0.]])

    predictor.age = classifier
    if mode == "real_age":
        monkeypatch.setattr(infer, "zoom", lambda *a, **kw: pytest.fail("Unexpected zoom"))
    _, group = predictor.predict_nifti(path, "T2w", out, age_mode=mode,
                                       age_group="fetal" if mode == "real_age" else None)
    assert group == "fetal"
    assert calls == (["T2w"] if mode == "predict_age" else [])
    saved = nib.load(out)
    np.testing.assert_array_equal(np.asarray(saved.dataobj), data > 0)
    np.testing.assert_allclose(saved.affine, src.affine)
    for name in ("qform", "sform"):
        np.testing.assert_allclose(getattr(saved, "get_" + name)(), getattr(src, "get_" + name)())
        assert saved.header[name + "_code"] == src.header[name + "_code"]


def test_age_zooms_before_ras():
    data = np.arange(21 * 25 * 33, dtype=np.float32).reshape(21, 25, 33)
    src = nib.Nifti1Image(data, np.diag([-0.8, 1.2, 1.5, 1.]))
    expected = reorient_to_ras(resample_to_spacing(src)).get_fdata(dtype=np.float32)
    np.testing.assert_array_equal(infer._age_ras(src), expected)


def test_route_validation():
    for age, group in zip([0, 0.25, 2, 18, 65], infer.GROUPS[1:]):
        assert infer.select_group("real_age", age_years=age) == group
    with pytest.raises(ValueError):
        infer.select_group("real_age")
    with pytest.raises(ValueError):
        infer.select_group("predict_age", age_group="adult")
