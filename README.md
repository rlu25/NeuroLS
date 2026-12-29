# NeuroLS: A Multimodal MRI Foundation Model Unifies Lifespan Brain Charts

[![NeuroLS overview showing multimodal pretraining, segmentation and lifespan brain charts](https://raw.githubusercontent.com/rlu25/NeuroLS/e711481c52eae162c459a9b1351eb4a94869cb82/fig1.png)](fig1.png)

## Table of Contents

- [Model overview](#model-overview)
- [Dataset Links](#dataset-links)
- [Installation](#installation)
- [Checkpoints](#checkpoints)
- [Usage](#usage)
  - [Command line](#command-line)
  - [Python API](#python-api)
- [Normative Analysis](#normative-analysis)
  - [Step 1 — Normative model fitting](#step-1--normative-model-fitting)
  - [Step 2 — Centile scoring and NDI](#step-2--centile-scoring-and-ndi)
- [Training](#training)
  - [1. MAE Pretraining](#1-mae-pretraining)
  - [2. Segmentation Fine-tuning](#2-segmentation-fine-tuning)
- [License](#license)

## Model overview

NeuroLS segments brain MRI from fetal development through aging. It processes one T1w, T2w, FA or MD image at a time. The model combines local image patches with whole-brain context and selects experts according to the modality and developmental stage. You can supply the age group or let NeuroLS predict it from the image.

The output includes a segmentation in the original image space and regional volumes in mm³. [BrainChart](brainchart/README.md) uses these measurements to plot lifespan trajectories, calculate centiles and estimate normative deviation indices (NDI).

### Output labels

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

## Dataset Links

The [dataset spreadsheet](data/reference_tables/dataset_urls.xlsx) lists the source datasets and their download or access request pages.

## Installation

Use Python 3.11 and a CUDA-capable GPU. Clone the repository and install the dependencies.

```bash
git clone https://github.com/rlu25/NeuroLS.git
cd NeuroLS
python -m pip install -r requirements.txt
```

## Checkpoints

Download the weights from [Hugging Face](https://huggingface.co/lrying0128/NeuroLS) and save them at the paths below. Alternatively, download the [checkpoints folder from Google Drive](https://drive.google.com/drive/folders/1vNBBUKNy-SiA-rpz8Rzhq4EukVMo4ohL) into the repository root. The pipeline verifies each file against [SHA256SUMS](SHA256SUMS).

| Download | Save as | Required for |
|---|---|---|
| [Segmentation](https://huggingface.co/lrying0128/NeuroLS/resolve/0040a448e01a3d41892e0a424244d2168754adb8/best_model.pth) | `checkpoints/seg/best_model.pth` | All segmentations |
| [Age classifier](https://huggingface.co/lrying0128/NeuroLS/resolve/0040a448e01a3d41892e0a424244d2168754adb8/age_prediction.pth) | `checkpoints/age/age_prediction.pth` | Automatic age group prediction |

The segmentation checkpoint includes an adapter that automatically refines ventral diencephalon segmentation for fetal FA and MD maps.

## Usage

Use a skull-stripped 3D NIfTI image with spatial units in millimetres. For diffusion MRI, supply an FA or MD map.

### Command line

**Predict the age group**

```bash
python pipeline.py brain.nii.gz --modality T1w --output-dir outputs
```

This saves `outputs/brain_predict_age_seg.nii.gz` and prints a JSON report with the predicted age group and regional volumes. Repeating the command overwrites the mask.

**Use a known age or age group**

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

## Normative Analysis

Install the [BrainChart dependencies](brainchart/README.md) before running the examples. To use the [published reference curves](brainchart/normative_reference/), go directly to Step 2.

### Step 1 — Normative model fitting

Use your own healthy cohort to recalibrate the published curves or fit new models. Choose one of the following commands after preparing the [input data](brainchart/README.md).

```bash
# Recalibrate the published curves
Rscript --vanilla brainchart/step1_normative_fitting/BrainChart_analysis.R calibrate outputs/local.rds healthy_A.csv healthy_B.csv

# Fit new models
Rscript --vanilla brainchart/step1_normative_fitting/BrainChart_analysis.R fit outputs/fitted.rds healthy.csv
```

### Step 2 — Centile scoring and NDI

Plot the published reference curves.

```bash
Rscript --vanilla brainchart/step2_centile_scoring/brainchart_main.R --reference-only --out outputs/curves
```

To score the first segmentation above, replace the example sex and age with the participant’s recorded values. Use a new output directory for each visit.

```bash
python brainchart/score_subject.py --seg outputs/brain_predict_age_seg.nii.gz --sex F --age-years 25 --out outputs/visit1
```

See the [BrainChart guide](brainchart/README.md) for diffusion measurements, cohort analyses, model fitting and recalibration.

## Training

Follow the [training guide](TRAINING.md) to prepare the data and configure the training runs.

```bash
python -m pip install -r requirements-training.txt
```

### 1. MAE Pretraining

```bash
python train_mae_pretraining.py --config cfg/lifespan_mae.yaml
```

### 2. Segmentation Fine-tuning

```bash
python train_segmentation.py --config cfg/lifespan_segmentation.yaml --pretrained MAE_checkpoints/best_mae.pth
```

## License

The NeuroLS source code is available under the [MIT License](LICENSE).
