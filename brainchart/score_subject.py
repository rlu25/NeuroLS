"""Score one NeuroLS scan against the bundled BrainChart references."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
LABELS = ("Ventricles", "Gray matter", "White matter", "Hippocampus", "Amygdala",
          "Caudate", "Putamen", "Pallidum", "Thalamus", "Accumbens",
          "Cerebellar cortex", "Cerebellar white matter", "Brainstem", "Ventral DC")
PAIRED = LABELS[3:10]
DTI = ("FA (Mean)", "FA (Median)", "MD (Mean)", "MD (Median)")


def image(path, mask=False):
    import nibabel as nib
    import numpy as np
    img = nib.load(str(path))
    if len(img.shape) != 3 or img.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"{path} must be a 3D image in mm (unknown units assume mm)")
    a = img.affine
    if not np.isfinite(a).all() or abs(np.linalg.det(a[:3, :3])) < 1e-12:
        raise ValueError(f"Invalid affine in {path}")
    data = np.asarray(img.dataobj)
    if mask:
        if not np.isin(data, range(15)).all() or not data.any():
            raise ValueError(f"{path} must contain a nonempty NeuroLS mask with IDs 0-14")
        data = data.astype(np.uint8)
    return data, a


def read_volumes(path):
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text())
        v = obj["volumes"]
        if set(v) != set(LABELS) or any(type(x) not in (int, float) or
                                       not math.isfinite(x) or x < 0 for x in v.values()):
            raise ValueError("Expected all 14 NeuroLS volumes in mm3")
        if not any(v.values()):
            raise ValueError("All volumes are zero")
        return v
    import numpy as np
    data, a = image(path, mask=True)
    counts = np.bincount(data.ravel(), minlength=15)
    voxel = abs(float(np.linalg.det(a[:3, :3])))
    return {name: int(counts[i]) * voxel for i, name in enumerate(LABELS, 1)}


def structural(v):
    # The reference uses bilateral sums for total subcortical GM and means for regions.
    def total(names):
        # Never score an incomplete sum as a small anatomical compartment.
        return sum(v[k] for k in names) if all(v[k] > 0 for k in names) else "NA"

    return {"GMV": v["Gray matter"], "WMV": v["White matter"],
            "Ventricles": v["Ventricles"], "BS": v["Brainstem"],
            "CBM": total(("Cerebellar cortex", "Cerebellar white matter")),
            "Subcortical": total(PAIRED),
            **{k: v[k] / 2 for k in PAIRED}, "Ventral-DC": v["Ventral DC"] / 2}


def wm_stats(path, mask, scale):
    import numpy as np
    data, a = image(path)
    ids, b = image(mask, mask=True)
    if data.shape != ids.shape or not np.allclose(a, b, atol=1e-4, rtol=0):
        raise ValueError(f"{path} and {mask} must share a voxel grid and affine")
    x = data[ids == 3].astype(float) * scale
    if not x.size or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError(f"Check WM label 3 and scalar values in {path}")
    return float(x.mean()), float(np.median(x))


def diffusion(args):
    if args.adjusted:
        if any((args.fa, args.md, args.fa_seg, args.md_seg, args.md_unit, args.reference_site)):
            raise ValueError("Choose adjusted measurements or reference-site maps")
        d = json.loads(args.adjusted.read_text())
    elif any((args.fa, args.md, args.fa_seg, args.md_seg, args.md_unit, args.reference_site)):
        if not all((args.fa, args.md, args.fa_seg, args.md_seg, args.md_unit, args.reference_site)):
            raise ValueError("Maps require --fa, --md, --fa-seg, --md-seg, --md-unit and confirmed --reference-site")
        fa = wm_stats(args.fa, args.fa_seg, 1)
        md = wm_stats(args.md, args.md_seg, 1000 if args.md_unit == "mm2/s" else 1)
        d = dict(zip(DTI, fa + md))
    else:
        return {}
    if set(d) != set(DTI) or any(type(x) not in (float, int) or not math.isfinite(x)
                                or x <= 0 for x in d.values()):
        raise ValueError("Expected four positive reference-scale FA and MD summaries")
    if max(d[k] for k in DTI[:2]) > 1 or any(not 0.01 < d[k] < 10 for k in DTI[2:]):
        raise ValueError("Check FA (0-1) and MD units (10^-3 mm2/s)")
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seg", type=Path, help="NeuroLS label NIfTI or pipeline JSON")
    p.add_argument("--sex", choices=["F", "M"], required=True)
    age = p.add_mutually_exclusive_group(required=True)
    for k in ("age-years", "ga-weeks", "postconception-days"):
        age.add_argument("--" + k, type=float)
    p.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    p.add_argument("--reference", type=Path, help="Local Step 1 scoring grids (.rds)")
    p.add_argument("--adjusted", type=Path, help="Site-adjusted WM summaries in JSON")
    for k in ("fa", "md", "fa-seg", "md-seg"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--md-unit", choices=["mm2/s", "1e-3mm2/s"])
    p.add_argument("--reference-site", action="store_true", help="Maps already on baseline scale")
    args = p.parse_args()
    days = args.postconception_days
    if args.age_years is not None:
        if args.age_years < 0:
            p.error("Use --ga-weeks for prenatal scans")
        days = 259 + 365 * args.age_years
    if args.ga_weeks is not None:
        days = 7 * args.ga_weeks
    if not math.isfinite(days) or days <= 0:
        p.error("Invalid age")
    try:
        if args.out.exists() and any(args.out.iterdir()):
            p.error("Use a new or empty output directory")
        data = structural(read_volumes(args.seg)) if args.seg else {}
        data.update(diffusion(args))
        if not data:
            p.error("Supply --seg, --adjusted, or paired diffusion maps and masks")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "values.csv"
            with src.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Measure", "Value"])
                writer.writerows(data.items())
            subprocess.run(["Rscript", "--vanilla", str(ROOT / "score_subject.R"),
                            str(src), args.sex, str(days), str(args.out.resolve()),
                            *([str(args.reference)] if args.reference else [])], check=True)
    except (ValueError, TypeError, KeyError, OSError, ImportError, subprocess.CalledProcessError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
