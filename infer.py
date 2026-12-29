"""NeuroLS inference on the acquisition grid. Only the age copy uses 1 mm spacing."""
from pathlib import Path
import hashlib

import nibabel as nib
import numpy as np
import torch
import torchio as tio
from scipy.ndimage import zoom

from cfg.lifespan_config import get_cfg_defaults
from model.segmentation_model import Masked_seg
from model.fetal_adapter import FetalDiffusionAdapter, use_adapter
from model.new_age_prediction_model import NewAgePredictionModel
from utils import util

ROOT = Path(__file__).resolve().parent
GROUPS = ("fetal", "neonatal", "infant", "child", "adult", "elderly")
MODALITIES = ("T1w", "T2w", "FA", "MD")
SEG = "checkpoints/seg/best_model.pth"
AGE = "checkpoints/age/age_prediction.pth"


class NeuroLS(torch.nn.Module):
    """The segmentation student and fetal diffusion adapter."""
    def __init__(self, cfg):
        super().__init__()
        self.student = Masked_seg(cfg)
        self.adapter = FetalDiffusionAdapter()

    def forward(self, local_patch, global_img, coordinates, modality, age_group):
        return self.student(local_patch=local_patch, local_label=None, global_img=global_img,
                            global_label=None, coordinates=coordinates, pseudo=True,
                            modality=modality, age_group=age_group)


def _load(model, path, key, device):
    """Verify the distributed files before deserializing the training checkpoint."""
    expected = {name: digest for digest, name in
                (line.split() for line in (ROOT / "SHA256SUMS").read_text().splitlines())}
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected[key]:
            raise ValueError(f"Unexpected weights at {path}. See SHA256SUMS for {key}.")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    return model.requires_grad_(False).to(device).eval()


def select_group(age_mode, age_group=None, age_years=None):
    if age_mode == "predict_age":
        if age_group is not None or age_years is not None:
            raise ValueError("Remove the supplied age when using predict_age.")
        return None
    if age_mode != "real_age" or (age_group is None) == (age_years is None):
        raise ValueError("real_age requires exactly one age group or postnatal age in years.")
    if age_group is not None:
        if age_group not in GROUPS:
            raise ValueError(f"Expected one of {GROUPS}")
        return age_group
    if not np.isfinite(age_years) or age_years < 0:
        raise ValueError("Use nonnegative postnatal years or the group fetal.")
    return GROUPS[1 + sum(age_years >= limit for limit in (0.25, 2, 18, 65))]


def _age_ras(src):
    # Match the reference order: linear zoom in source axes, then RAS.
    factors = np.asarray(src.header.get_zooms()[:3], dtype=float)
    data = zoom(src.get_fdata().astype(np.float32), factors, order=1, prefilter=False)
    affine = src.affine.copy()
    affine[:3, :3] /= factors
    return nib.orientations.apply_orientation(data, nib.orientations.io_orientation(affine))


def _normalize_scan(data, percentile):
    # Match the training normalizer's rejection of invalid or flat inputs.
    if not np.isfinite(data).all():
        raise ValueError("Scan contains non-finite intensities")
    low = np.min(data)
    scale = np.percentile(data, percentile) - low
    if scale <= 0:
        raise ValueError(f"Insufficient intensity range at percentile {percentile}")
    return np.clip((data - low) / scale, 0, 1)


def _prepare_age_input(
    scan_data: np.ndarray,
    cfg,
    device: torch.device,
) -> torch.Tensor:
    """Apply the validation-time preprocessing used by ``LifespanAgeDataset``.

    The age classifier was trained on scans that were intensity-normalized,
    symmetrically padded and/or center-cropped to 192³, and only then resized
    to ``cfg.data.patch_size`` (96³ in the released configuration).  Keeping
    that order is important for small fetal and neonatal brains because a
    direct whole-volume resize changes their scale relative to the training
    distribution.

    Returns:
        A float32 tensor with shape ``(1, 1, *cfg.data.patch_size)`` on
        ``device``.
    """
    data = np.asarray(scan_data, dtype=np.float32).copy()
    if data.ndim != 3:
        raise ValueError(f"Expected a 3-D scan, received shape {data.shape}")
    data[data < 0] = 0.0

    if cfg.data.normalize:
        data = _normalize_scan(data, cfg.data.norm_perc)

    training_shape = (192, 192, 192)
    padding = []
    for size, target in zip(data.shape, training_shape):
        difference = max(0, target - size)
        padding.append((difference // 2, difference - difference // 2))
    if any(before or after for before, after in padding):
        data = np.pad(data, padding, mode='constant', constant_values=0)

    starts = [
        max(0, (size - target) // 2)
        for size, target in zip(data.shape, training_shape)
    ]
    data = data[
        starts[0]:starts[0] + training_shape[0],
        starts[1]:starts[1] + training_shape[1],
        starts[2]:starts[2] + training_shape[2],
    ]

    subject = tio.Subject(
        image=tio.ScalarImage(
            tensor=torch.from_numpy(data.astype(np.float32, copy=False)).unsqueeze(0)
        )
    )
    subject = tio.Resize(tuple(cfg.data.patch_size))(subject)
    return subject.image.data.unsqueeze(0).to(device)


@torch.inference_mode()
def infer_single_scan(model, cfg, scan_data, modality="T1w", age_group="adult", *, return_logits=False):
    model.eval()
    device = next(model.parameters()).device
    # Preserve the original patch iterator and foreground bounds.
    x, y, z = cfg.data.patch_size

    if cfg.data.normalize:
        scan_data = _normalize_scan(scan_data, cfg.data.norm_perc)

    original_shape = scan_data.shape
    gaps = [max(0, patch - size) for patch, size in zip(cfg.data.patch_size, original_shape)]
    pads = [(gap // 2, gap - gap // 2) for gap in gaps]
    if any(gaps):
        scan_data = np.pad(scan_data, pads, constant_values=1e-4)

    pred = np.zeros((cfg.train.cls_num,) + scan_data.shape)
    tmp_norm = np.zeros(scan_data.shape, dtype=np.uint32)

    scan_patches, _, tmp_idx = util.patch_slicer(
        scan_data, scan_data, cfg.data.patch_size,
        (x - 16, y - 16, z - 16),
        remove_bg=cfg.data.remove_bg, test=True, ori_path=None
    )

    bound = util.get_bounds(torch.from_numpy(scan_data))
    global_scan = torch.unsqueeze(torch.from_numpy(scan_data).to(dtype=torch.float), dim=0)

    for idx, patch in enumerate(scan_patches):
        ipt = torch.from_numpy(patch).to(dtype=torch.float).to(device)
        ipt = ipt.reshape((1, 1,) + ipt.shape)

        patch_idx = tmp_idx[idx]
        location = torch.zeros_like(torch.from_numpy(scan_data)).float()
        location = torch.unsqueeze(location, 0)
        location[:, patch_idx[0]:patch_idx[1],
                    patch_idx[2]:patch_idx[3],
                    patch_idx[4]:patch_idx[5]] = 1

        gx0 = patch_idx[0] if (bound[1] - bound[0] < x) else bound[0]
        gx1 = patch_idx[1] if (bound[1] - bound[0] < x) else bound[1]
        gy0 = patch_idx[2] if (bound[3] - bound[2] < y) else bound[2]
        gy1 = patch_idx[3] if (bound[3] - bound[2] < y) else bound[3]
        gz0 = patch_idx[4] if (bound[5] - bound[4] < z) else bound[4]
        gz1 = patch_idx[5] if (bound[5] - bound[4] < z) else bound[5]

        sbj = tio.Subject(
            one_image=tio.ScalarImage(
                tensor=global_scan[:, gx0:gx1, gy0:gy1, gz0:gz1]
            ),
            a_segmentation=tio.LabelMap(
                tensor=location[:, gx0:gx1, gy0:gy1, gz0:gz1]
            )
        )
        transforms = tio.transforms.Resize(target_shape=(x, y, z))
        sbj = transforms(sbj)
        down_scan = sbj["one_image"].data
        loc = sbj["a_segmentation"].data

        tmp_coor = util.get_bounds(loc)
        coordinates_A = np.array([
            np.floor(tmp_coor[0] / 4), np.ceil(tmp_coor[1] / 4),
            np.floor(tmp_coor[2] / 4), np.ceil(tmp_coor[3] / 4),
            np.floor(tmp_coor[4] / 4), np.ceil(tmp_coor[5] / 4)
        ]).astype(int)
        coordinates_A = torch.unsqueeze(torch.from_numpy(coordinates_A), 0)

        tmp_pred, _ = model(ipt, down_scan.to(device).reshape([1, 1, x, y, z]),
                            coordinates_A, modality=modality, age_group=age_group)

        patch_slice = (slice(0, cfg.train.cls_num),) + (
            slice(patch_idx[0], patch_idx[1]),
            slice(patch_idx[2], patch_idx[3]),
            slice(patch_idx[4], patch_idx[5])
        )
        pred[patch_slice] += torch.squeeze(tmp_pred).detach().cpu().numpy()
        tmp_norm[patch_slice[1:]] += 1

    # Coverage is identical across channels. Keep reference averaging and softmax.
    np.divide(pred, tmp_norm, out=pred, where=tmp_norm > 0)
    crop = tuple(slice(left, left + size) for (left, _), size in zip(pads, original_shape))
    if return_logits:
        return pred[(slice(None),) + crop].astype(np.float32), scan_data[crop].astype(np.float32)
    if use_adapter(modality, age_group):
        pred[14] = model.adapter.correct(pred, scan_data, modality)
    labels = np.empty(scan_data.shape, dtype=np.uint8)
    for start in range(0, labels.shape[0], 16):
        slab = slice(start, start + 16)
        probs = torch.softmax(torch.from_numpy(pred[:, slab]), dim=0)
        labels[slab] = probs.argmax(dim=0).numpy()
    return labels[crop]


def _native_mask(src, labels):
    """Undo only axis permutations and flips, preserving both NIfTI transforms."""
    ras = nib.orientations.axcodes2ornt(("R", "A", "S"))
    original = nib.orientations.io_orientation(src.affine)
    inverse = nib.orientations.ornt_transform(ras, original)
    native = nib.orientations.apply_orientation(labels, inverse)
    if native.shape != src.shape or not native.any() or native.max() > 14:
        raise ValueError("Invalid or empty segmentation on the input grid.")
    header = src.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_intent("label")
    header["cal_min"], header["cal_max"] = 0, 14
    mask = type(src)(np.ascontiguousarray(native), src.affine, header)
    mask.set_qform(src.get_qform(), int(src.header["qform_code"]))
    mask.set_sform(src.get_sform(), int(src.header["sform_code"]))
    mask.header.set_slope_inter(1, 0)
    return mask


class LifespanPredictor:
    """Load segmentation once and load the classifier only for predicted age."""

    def __init__(self, seg_checkpoint=None, age_checkpoint=None, device="cuda"):
        self.device = torch.device(device)
        self.cfg = get_cfg_defaults()
        self.cfg.merge_from_file(str(ROOT / "cfg/infer_config.yaml"))
        self.cfg.freeze()
        self.seg = _load(NeuroLS(self.cfg), seg_checkpoint or ROOT / SEG, SEG, self.device)
        self.age_checkpoint = age_checkpoint or ROOT / AGE
        self.age = None

    def _predict_age_group(self, src, modality):
        if self.age is None:
            self.age = _load(NewAgePredictionModel(self.cfg), self.age_checkpoint,
                             AGE, self.device)
        tensor = _prepare_age_input(_age_ras(src), self.cfg, self.device)
        logits = self.age(tensor, modality_ids=modality)
        if logits.shape != (1, len(GROUPS)) or not torch.isfinite(logits).all():
            raise ValueError("Invalid age classifier output.")
        return GROUPS[logits.argmax().item()]

    @torch.inference_mode()
    def predict_nifti(self, nifti_path, modality="T1w", output_path=None, *,
                      age_mode="predict_age", age_group=None, age_years=None):
        route = select_group(age_mode, age_group, age_years)
        if modality not in MODALITIES:
            raise ValueError(f"Expected one of {MODALITIES}")
        if output_path and Path(output_path).resolve() == Path(nifti_path).resolve():
            raise ValueError("Input and output must be different files.")
        src = nib.squeeze_image(nib.load(str(nifti_path)))
        if len(src.shape) != 3 or not isinstance(src, (nib.Nifti1Image, nib.Nifti2Image)):
            raise ValueError("Expected one 3-D NIfTI image.")
        if src.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise ValueError("Expected NIfTI spatial units in millimetres.")
        if route is None:
            route = self._predict_age_group(src, modality)
        # RAS by reindexing only. No spacing conversion on this branch.
        axes = nib.orientations.io_orientation(src.affine)
        scan = nib.orientations.apply_orientation(src.get_fdata(dtype=np.float32), axes)
        labels = infer_single_scan(self.seg, self.cfg, np.maximum(scan, 0), modality, route)
        mask = _native_mask(src, labels)
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            nib.save(mask, str(output_path))
        return mask, route


if __name__ == "__main__":
    from pipeline import main
    main()
