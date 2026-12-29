# NeuroLS: A Multimodal MRI Foundation Model Unifies Lifespan Brain Charts

<img src="https://github.com/rlu25/NeuroLS/raw/refs/heads/main/fig1.png" alt="NeuroLS model architecture and lifespan brain charts" width="100%">

[Open the full-size overview](https://github.com/rlu25/NeuroLS/blob/main/fig1.png) · [Download the dataset spreadsheet](https://github.com/rlu25/NeuroLS/raw/refs/heads/main/data/reference_tables/dataset_urls.xlsx)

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

[Download the dataset spreadsheet (.xlsx)](https://github.com/rlu25/NeuroLS/raw/refs/heads/main/data/reference_tables/dataset_urls.xlsx)

<details>
<summary>View all 71 datasets and access links</summary>

| Dataset | Access |
|---|---|
| CHOA-Fetal | Restricted access. Contact [Yun Wang](mailto:yun.wang2@emory.edu). |
| CRL-2025 | [dataverse.harvard.edu](<https://dataverse.harvard.edu/dataverse/CRL2025Atlas/>) |
| FIND | [pearlresearch.ca](<https://www.pearlresearch.ca/the-find-study.html>) |
| MOMMA | [psychiatry.duke.edu](<https://psychiatry.duke.edu/duke-momma-study>) |
| HBCD | [hbcd-docs.readthedocs.io](<https://hbcd-docs.readthedocs.io/data_access/>) |
| CHOA-HIE | Restricted access. Contact [Yun Wang](mailto:yun.wang2@emory.edu). |
| BCP | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=2848>) |
| PING | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=2607>) |
| C-MIND | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=2329>) |
| IBIS | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=19>) |
| UNC | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=2384>) |
| LNSP | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=3445>) |
| HBN | [fcon_1000.projects.nitrc.org](<https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/MRI_EEG.html#Direct%20Down>) |
| CANDI | [nitrc.org](<https://www.nitrc.org/projects/candi_share>) |
| ABIDE2 | [fcon_1000.projects.nitrc.org](<https://fcon_1000.projects.nitrc.org/indi/abide/>) |
| HCP-D | [humanconnectome.org](<https://www.humanconnectome.org/study/hcp-lifespan-development>) |
| DESIGNER | [openneuro.org](<https://openneuro.org/datasets/ds007398>) |
| ABIDE | [fcon_1000.projects.nitrc.org](<https://fcon_1000.projects.nitrc.org/indi/abide/>) |
| GENDAAR | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=2804>) |
| ADHD | [fcon_1000.projects.nitrc.org](<http://fcon_1000.projects.nitrc.org/indi/adhd200/>) |
| CHBMP | [chbmp.org](<https://www.chbmp.org/>) |
| ABCD | [nda.nih.gov](<https://nda.nih.gov/general-query.html?q=query=featured-datasets:Adolescent%20Brain%20Cognitive%20Development%20Study%20(ABCD)>) |
| BANDA | [humanconnectome.org](<https://www.humanconnectome.org/study/connectomes-related-anxiety-depression/data-releases>) |
| HCP-EP | [humanconnectome.org](<https://www.humanconnectome.org/study/human-connectome-project-for-early-psychosis/data-releases>) |
| HCP-DCAM | [humanconnectome.org](<https://www.humanconnectome.org/study/crhd-dimensional-connectomics-anxious-misery/data-releases>) |
| HCP-ECP | [humanconnectome.org](<https://www.humanconnectome.org/study/epilepsy-connectome-project>) |
| OASIS-1 | [sites.wustl.edu](<https://sites.wustl.edu/oasisbrains/home/oasis-1/>) |
| SUBMEX_CONN | [openneuro.org](<https://openneuro.org/datasets/ds003346>) |
| SUBMEX_TMS | [openneuro.org](<https://openneuro.org/datasets/ds003037>) |
| SPINS | [nda.nih.gov](<https://nda.nih.gov/edit_collection.html?id=2098>) |
| BOLD_var | [openneuro.org](<https://openneuro.org/datasets/ds005270>) |
| creativity_pred | [openneuro.org](<https://openneuro.org/datasets/ds002330>) |
| HCP-PDC | [humanconnectome.org](<https://www.humanconnectome.org/study/crhd-perturbation-treatment-resistant-depression-connectome-fast-acting-therapies/data-releases>) |
| Functional_CONN | [openneuro.org](<https://openneuro.org/datasets/ds001928>) |
| UCLA_disorder | [openneuro.org](<https://openneuro.org/datasets/ds000030>) |
| HCP-YA | [humanconnectome.org](<https://www.humanconnectome.org/study/hcp-young-adult>) |
| HCP-VFL | [humanconnectome.org](<https://www.humanconnectome.org/study/changes-visual-cortical-connectivity-following-central-visual-field-loss>) |
| Colin | [mcgill.ca](<https://www.mcgill.ca/bic/software/tools-data-analysis/anatomical-mri/atlases/colin-27>) |
| HCP-A | [humanconnectome.org](<https://www.humanconnectome.org/study/hcp-lifespan-aging>) |
| ADNI | [ida.loni.usc.edu](<https://ida.loni.usc.edu/login.jsp?project=ADNI&page=HOME>) |
| PDT-A | [openneuro.org](<https://openneuro.org/datasets/ds004917>) |
| CUD-WM | [openneuro.org](<https://openneuro.org/datasets/ds003599>) |
| ULD-CD-HC | [openneuro.org](<https://openneuro.org/datasets/ds006395>) |
| NeuroCOVID | [openneuro.org](<https://openneuro.org/datasets/ds005364>) |
| FeTA | [synapse.org](<https://www.synapse.org/Synapse:syn23747212/wiki/608434>) |
| dHCP-Fetal | [developingconnectome.org](<https://www.developingconnectome.org/data-release/second-data-release/>) |
| dHCP-Infant | [developingconnectome.org](<https://www.developingconnectome.org/data-release/second-data-release/>) |
| Inter-TVA | [openneuro.org](<https://openneuro.org/datasets/ds001771>) |
| bilingualism | [openneuro.org](<https://openneuro.org/datasets/ds001796>) |
| AOMIC-PIOP1 | [openneuro.org](<https://openneuro.org/datasets/ds002785>) |
| AOMIC-ID1000 | [openneuro.org](<https://openneuro.org/datasets/ds003097>) |
| Project_larynx | [openneuro.org](<https://openneuro.org/datasets/ds002634>) |
| stockholm-sleepybrain | [openneuro.org](<https://openneuro.org/datasets/ds000201>) |
| MPI-Leipzig | [openneuro.org](<https://openneuro.org/datasets/ds000221>) |
| BTC_preop | [openneuro.org](<https://openneuro.org/datasets/ds001226>) |
| TN-MRI | [openneuro.org](<https://openneuro.org/datasets/ds005713>) |
| liege-pd | [brain.labsolver.org](<https://brain.labsolver.org/mds/data-others/disease.html>) |
| Parkinson | [openneuro.org](<https://openneuro.org/datasets/ds005892>) |
| habit | [openneuro.org](<https://openneuro.org/datasets/ds004299>) |
| Infant-PWMI | [github.com](<https://github.com/Kai-Qi/BiP-MFT>) |
| CCNP | [doi.org](<https://doi.org/10.57760/sciencedb.07478>) |
| NTU-90 | [brain.labsolver.org](<https://brain.labsolver.org/ntu_dsi.html>) |
| SRPBS_OPEN | [bicr-resource.atr.jp](<https://bicr-resource.atr.jp/srpbsopen/>) |
| SLIM | [fcon_1000.projects.nitrc.org](<http://fcon_1000.projects.nitrc.org/indi/retro/southwestuni_qiu_index.html>) |
| China_fake_news | [openneuro.org](<https://openneuro.org/datasets/ds005875>) |
| gradCPT | [openneuro.org](<https://openneuro.org/datasets/ds006040>) |
| SRPBS_TS | [bicr-resource.atr.jp](<https://bicr-resource.atr.jp/srpbsts/>) |
| Nigerian | [brainlife.io](<https://brainlife.io/pub/66614215829dd9abdbb3c51c#release.1.data>) |
| M-CRIB | [github.com](<https://github.com/DevelopmentalImagingMCRI/MCRIBS>) |
| QTAB | [openneuro.org](<https://openneuro.org/datasets/ds004146>) |
| QTIM | [openneuro.org](<https://openneuro.org/datasets/ds004169>) |

</details>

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
