"""Residual correction of the Ventral DC logit on the fetal diffusion route."""
import torch
from torch import nn
from torch.nn import functional as F


def use_adapter(modality, age_group):
    return age_group == "fetal" and modality in ("FA", "MD")


def box_mean(x, width):
    # A separable, centered box filter in native RAS voxels.
    for axis in range(3):
        size = [1, 1, 1]
        size[axis] = width
        pad = [0, 0, 0]
        pad[axis] = width // 2
        x = F.avg_pool3d(x, size, stride=1, padding=pad)
    return x


class FetalDiffusionAdapter(nn.Module):
    """Learn a local logit residual from frozen predictions and spatial context."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(15 + 2 + 3 * 15, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).squeeze(-1) * 20.0

    @staticmethod
    def features(logits, scan, modality):
        valid = logits.abs().sum(0) > 0
        index = torch.where(valid.flatten())[0]
        probabilities = logits.softmax(0) * valid
        parts = [logits.flatten(1)[:, index] / 10,
                 scan.flatten()[index][None],
                 torch.full_like(scan.flatten()[index][None], float(modality == "MD"))]
        for size in (5, 13, 25):
            context = box_mean(probabilities[None], size)[0]
            parts.append(context.flatten(1)[:, index] * 4)
        return index, torch.cat(parts).T.contiguous()

    @torch.no_grad()
    def correct(self, scores, scan, modality):
        """Return the corrected channel on the original grid, in bounded tiles."""
        device = next(self.parameters()).device
        result = scores[14].copy()
        # Use a 12-voxel halo to compute identical context at tile boundaries.
        for i in range(0, scan.shape[0], 64):
            left, right = max(0, min(i - 12, scan.shape[0] - 25)), min(i + 76, scan.shape[0])
            tile = torch.as_tensor(scores[:, left:right], device=device, dtype=torch.float32)
            image = torch.as_tensor(scan[left:right], device=device, dtype=torch.float32)
            indices, features = self.features(tile, image, modality)
            delta = torch.zeros_like(image, memory_format=torch.contiguous_format)
            for start in range(0, len(indices), 65536):
                sub = slice(start, start + 65536)
                delta.view(-1)[indices[sub]] = self(features[sub])
            result[i:i+64] += delta[i-left:i-left+64].cpu().numpy()
        return result
