"""Fit one fetal diffusion residual on a fixed labeled source split."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model.fetal_adapter import FetalDiffusionAdapter


def fit(samples, device, seed=31):
    """Each item contains native RAS averaged logits, normalized image and harmonized GT."""
    torch.manual_seed(seed)
    adapter = FetalDiffusionAdapter().to(device).train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-5, weight_decay=0.01)
    updates = 0
    for i, (modality, scores, image, target) in enumerate(samples, 1):
        logits = torch.as_tensor(scores, device=device, dtype=torch.float32)
        scan = torch.as_tensor(image, device=device, dtype=torch.float32)
        y = torch.as_tensor(target, device=device).flatten().eq(14).float()
        idx, features = adapter.features(logits, scan, modality)
        margin = (logits[14] - logits[:14].amax(0)).flatten()[idx]
        truth = y[idx]
        if truth.sum() != y.sum() or not truth.any():
            raise ValueError("Ventral DC is empty or outside segmentation coverage")
        total = torch.zeros((), device=device)
        for j in torch.randperm(len(idx), device=device).split(4096):
            correction = adapter(features[j])
            adjusted = margin[j] + correction
            prob = adjusted.sigmoid()
            gt = truth[j]
            dice = (2 * (prob * gt).sum() + 1) / (prob.sum() + gt.sum() + 1)
            loss = 1 - dice + 50 * F.binary_cross_entropy_with_logits(adjusted, gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(j)
            updates += 1
        print(i, modality, 'voxels', len(idx), 'updates', updates,
              'loss', float(total / len(idx)), flush=True)
        del features, logits, margin, y, truth
    if not updates:
        raise ValueError("No training pairs")
    return adapter.eval()


def source_samples(root, predictor):
    import nibabel as nib
    from infer import infer_single_scan
    files = []
    for modality in ('FA', 'MD'):
        folder = root/'src_data'/modality
        for p in sorted((folder/f'dhcp_fetal_{modality}_img').glob('*.nii.gz')):
            label = folder/f'dhcp_fetal_{modality}_label'/(p.name[:-7]+'_tissue.nii.gz')
            files.append((modality, p, label))
    for i in np.random.default_rng(31).permutation(len(files)):
        modality, p, label = files[i]
        src, ref = [nib.as_closest_canonical(nib.load(f)) for f in (p, label)]
        if src.shape != ref.shape or not np.allclose(src.affine, ref.affine):
            raise ValueError(f"Grid mismatch for {p.name}")
        y = np.asarray(ref.dataobj)
        if not set(np.unique(y)) <= set(range(16)) or not np.any(y == 15):
            raise ValueError(f"Expected Ventral DC encoded as 15 in {label.name}")
        y = y.astype(np.uint8)
        y[y == 14] = 0
        y[y == 15] = 14
        x = np.maximum(src.get_fdata(dtype=np.float32), 0)
        scores, scan = infer_single_scan(predictor.seg, predictor.cfg, x,
                                         modality, 'fetal', return_logits=True)
        yield modality, scores, scan, y


if __name__ == '__main__':
    import infer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    predictor = infer.LifespanPredictor()
    predictor.seg.requires_grad_(False).eval()
    adapter = fit(source_samples(args.data_root, predictor), predictor.device)
    predictor.seg.adapter.load_state_dict(adapter.state_dict())
    with args.output.open('xb') as f:
        torch.save(predictor.seg.state_dict(), f)
