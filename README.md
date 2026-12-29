# NeuroLS

NeuroLS segments brain MRI from fetal development through aging. It processes one T1w, T2w, FA or MD image at a time and returns a 14-region segmentation in the original image space, together with regional volumes in mm³.

[BrainChart](brainchart/README.md) plots lifespan reference curves and calculates centiles and normative deviation indices (NDI) from NeuroLS measurements.

![NeuroLS overview](fig1.png)

## Installation

Use Python 3.11 and a CUDA-capable GPU. Run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

Download the weights from [Hugging Face](https://huggingface.co/lrying0128/NeuroLS) and save them at the paths below. Alternatively, download the [checkpoints folder from Google Drive](https://drive.google.com/drive/folders/1vNBBUKNy-SiA-rpz8Rzhq4EukVMo4ohL) into the repository root. The pipeline verifies each file against [SHA256SUMS](SHA256SUMS).

| Download | Save as | Required for |
|---|---|---|
| [Segmentation](https://huggingface.co/lrying0128/NeuroLS/resolve/0040a448e01a3d41892e0a424244d2168754adb8/best_model.pth) | `checkpoints/seg/best_model.pth` | All segmentations |
| [Age classifier](https://huggingface.co/lrying0128/NeuroLS/resolve/0040a448e01a3d41892e0a424244d2168754adb8/age_prediction.pth) | `checkpoints/age/age_prediction.pth` | Automatic age group prediction |

The segmentation checkpoint includes an adapter that automatically refines ventral diencephalon segmentation for fetal FA and MD maps.

## Segment a scan

Use a skull-stripped 3D NIfTI image with spatial units in millimetres. For diffusion MRI, supply an FA or MD map.

### Predict the age group

```bash
python pipeline.py brain.nii.gz --modality T1w --output-dir outputs
```

This saves `outputs/brain_predict_age_seg.nii.gz` and prints a JSON report with the predicted age group and regional volumes. Repeating the command overwrites the mask.

### Use a known age or age group

```bash
python pipeline.py adult.nii.gz --modality T1w --age-mode real_age --age-years 42 --output-dir outputs
python pipeline.py fetal.nii.gz --modality T2w --age-mode real_age --age-group fetal --output-dir outputs
```

Use decimal years since birth for postnatal scans. For prenatal scans, use `--age-group fetal`.

| Group | Age |
|---|---|
| fetal | Before birth |
| neonatal | Birth to under 3 months |
| infant | 3 months to under 2 years |
| child | 2 to under 18 years |
| adult | 18 to under 65 years |
| elderly | 65 years and over |

### Python API

```python
from pipeline import LifespanPipeline

pipeline = LifespanPipeline()
result = pipeline.run("brain.nii.gz", modality="T2w", output_dir="outputs",
                      age_mode="real_age", age_group="neonatal")
print(result["seg_path"], result["age_group"], result["volumes"])
```

## Label map

| ID | Region | ID | Region |
|---|---|---|---|
| 1 | Ventricles | 8 | Pallidum |
| 2 | Cortical gray matter | 9 | Thalamus |
| 3 | Cerebral white matter | 10 | Accumbens |
| 4 | Hippocampus | 11 | Cerebellar cortex |
| 5 | Amygdala | 12 | Cerebellar white matter |
| 6 | Caudate | 13 | Brainstem |
| 7 | Putamen | 14 | Ventral diencephalon |

Label 0 is background. Bilateral structures share a label.

## BrainChart

After installing the [BrainChart dependencies](brainchart/README.md), plot the supplied reference curves.

```bash
Rscript --vanilla brainchart/step2_centile_scoring/brainchart_main.R --reference-only --out outputs/curves
```

To score the first segmentation above, replace the example sex and age with the participant’s recorded values. Use a new output directory for each visit.

```bash
python brainchart/score_subject.py --seg outputs/brain_predict_age_seg.nii.gz --sex F --age-years 25 --out outputs/visit1
```

See the [BrainChart guide](brainchart/README.md) for diffusion measurements, cohort analyses, model fitting and recalibration.

## Training

The [training guide](TRAINING.md) covers data preparation, masked autoencoder pretraining, segmentation training, fetal diffusion adaptation and tests.

## License

The NeuroLS source code is available under the [MIT License](LICENSE).
