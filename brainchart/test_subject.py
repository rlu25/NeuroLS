"""Run with python -B brainchart/test_subject.py."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from score_subject import LABELS, ROOT


class SubjectTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def score(self, name, *args, error=None):
        out = self.path / name
        run = subprocess.run([sys.executable, ROOT / "score_subject.py", "--out", out,
                              "--sex", "F", *args], capture_output=True, text=True)
        if error:
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(error, run.stderr)
            return
        self.assertEqual(run.returncode, 0, run.stderr)
        with (out / "individual_NDI.csv").open() as f:
            return {row["Domain"]: row["NDI"] for row in csv.DictReader(f)}

    def test_combined(self):
        scores = self.score("example", "--age-years", "25", "--seg", ROOT / "examples/volumes.json",
                            "--adjusted", ROOT / "examples/adjusted.json")
        for k, expected in zip(("Global", "Subcortical", "Diffusion", "Combined"),
                               (1.3419822, 1.5393564, 0.3834265, 1.2829398)):
            self.assertAlmostEqual(float(scores[k]), expected, places=6)
        for kind in ("structural", "diffusion"):
            self.assertTrue((self.path / "example" / (kind + "_normative_curves.pdf")).is_file())

    def test_mask_and_maps(self):
        import nibabel as nib
        import numpy as np
        def save(name, data, voxel=2):
            p = self.path / (name + ".nii.gz")
            nib.save(nib.Nifti1Image(data, np.diag([voxel, voxel, voxel, 1.])), p)
            return p
        ids = np.arange(15, dtype="uint8").reshape(3, 5, 1)
        mask = save("seg", ids)
        fa = save("fa", np.where(ids == 3, .4, 0.))
        md = save("md", np.where(ids == 3, .0008, 0.))
        args = ["--ga-weeks", "32", "--seg", mask, "--md", md, "--fa", fa,
                "--fa-seg", mask, "--md-unit", "mm2/s"]
        self.score("missing_site", *args, "--md-seg", mask, error="--reference-site")
        self.score("mismatch", *args, "--reference-site", "--md-seg", save("bad", ids, 1),
                   error="voxel grid")
        self.score("mask", *args, "--reference-site", "--md-seg", mask)
        with (self.path / "mask/individual_centiles.csv").open() as f:
            rows = {r["Measure"]: float(r["Value"]) for r in csv.DictReader(f)}
        for k, v in {"GMV": 8, "Subcortical": 56, "CBM": 16, "Caudate": 4,
                     "MD (Mean)": .8, "FA (Median)": .4}.items():
            self.assertAlmostEqual(rows[k], v)

    def test_missing_and_age(self):
        p = self.path / "input.json"
        p.write_text(json.dumps({"volumes": {k: (0 if k == "Caudate" else 100) for k in LABELS}}))
        self.score("age", "--ga-weeks", "12", "--seg", p, error="No scorable measures")
        scores = self.score("missing", "--postconception-days", "259", "--seg", p)
        self.assertEqual(scores["Subcortical"], "NA")
        self.assertEqual(scores["Global"], "NA")


if __name__ == "__main__":
    unittest.main()
