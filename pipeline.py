"""Run one NeuroLS scan and report native-grid volumes."""
import argparse
import json
from pathlib import Path

import numpy as np

from model.fetal_adapter import use_adapter
from infer import GROUPS, MODALITIES, LifespanPredictor, select_group

LABEL_NAMES = (
    "Background", "Ventricles", "Gray matter", "White matter", "Hippocampus",
    "Amygdala", "Caudate", "Putamen", "Pallidum", "Thalamus", "Accumbens",
    "Cerebellar cortex", "Cerebellar white matter", "Brainstem", "Ventral DC",
)


class LifespanPipeline:
    def __init__(self, seg_checkpoint=None, age_checkpoint=None, device="cuda"):
        self.predictor = LifespanPredictor(seg_checkpoint, age_checkpoint, device)

    def run(self, input_path, modality="T1w", output_dir=None, *, output_path=None,
            age_mode="predict_age", age_group=None, age_years=None):
        source = Path(input_path)
        if output_dir and output_path:
            raise ValueError("Specify either output_dir or output_path.")
        if output_path is None:
            stem = source.name.removesuffix(".gz").removesuffix(".nii")
            output_path = Path(output_dir or source.parent) / f"{stem}_{age_mode}_seg.nii.gz"
        mask, route = self.predictor.predict_nifti(
            source, modality, output_path, age_mode=age_mode,
            age_group=age_group, age_years=age_years)
        counts = np.bincount(np.asarray(mask.dataobj).ravel(), minlength=len(LABEL_NAMES))
        voxel_mm3 = abs(float(np.linalg.det(mask.affine[:3, :3])))
        volumes = {name: int(counts[i]) * voxel_mm3
                   for i, name in enumerate(LABEL_NAMES) if i}
        total = sum(volumes.values())
        return dict(seg_path=str(output_path), modality=modality, age_mode=age_mode,
                    age_group=route, age_years=age_years,
                    fetal_diffusion_adapter=use_adapter(modality, route),
                    known_group=route if age_mode == "real_age" else None,
                    predicted_group=route if age_mode == "predict_age" else None,
                    volumes=volumes, volumes_pct={k: 100 * v / total for k, v in volumes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, nargs="?", help="Output label NIfTI")
    parser.add_argument("--output-dir", "--output_dir", type=Path)
    parser.add_argument("--modality", choices=MODALITIES, default="T1w")
    parser.add_argument("--age-mode", "--age_mode", choices=("real_age", "predict_age"),
                        default="predict_age")
    ages = parser.add_mutually_exclusive_group()
    ages.add_argument("--age-group", "--age_group", choices=GROUPS)
    ages.add_argument("--age-years", "--age_years", type=float, help="Postnatal years")
    parser.add_argument("--seg-checkpoint", "--seg_checkpoint", type=Path)
    parser.add_argument("--age-checkpoint", "--age_checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    try:
        select_group(args.age_mode, args.age_group, args.age_years)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output and args.output_dir:
        parser.error("Specify either an output filename or --output-dir.")
    pipe = LifespanPipeline(args.seg_checkpoint, args.age_checkpoint, args.device)
    result = pipe.run(args.input, args.modality, args.output_dir, output_path=args.output,
                      age_mode=args.age_mode, age_group=args.age_group, age_years=args.age_years)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
