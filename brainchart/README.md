# NeuroLS BrainChart

The published curves are in [normative_reference/](normative_reference/).
Step 1 reads these curves for local recalibration. Step 2 and the single-scan
workflow can use the published curves directly, so you can skip Step 1 unless
you want a local reference.

| Published reference | Contents |
|---|---|
| `volume_reference_variables.RData` | Structural reference grids, measurement mappings and domain lists |
| `diffusion_reference_variables.RData` | Four published FA and MD display curves, seven centiles each |
| `diffusion_scoring.rds` | Four diffusion scoring grids, 199 centiles each |

Run commands from the NeuroLS repository root.

| Goal | Entry point |
|---|---|
| View the 14 structural and four diffusion reference curves | [Step 2](step2_centile_scoring/brainchart_main.R) with `--reference-only` |
| Plot clinical groups and compare NDI with healthy controls | [Step 2](step2_centile_scoring/brainchart_main.R) with `--all-examples` or `--clinical` |
| Recalibrate or fit using your own healthy cohorts | [Step 1](step1_normative_fitting/BrainChart_analysis.R) |
| Score one NeuroLS segmentation | [Single scan](score_subject.py) |

The aggregate reference curves are included. Plotting these curves and scoring a single scan require no cohort files. For clinical comparisons, supply your own cases and controls.

## View the published curves and clinical examples

Use R with ggplot2 (3.5 or later), dplyr, tidyr, scales and grid for Step 2.
Step 1 calibration uses base R. Model fitting also uses gamlss and gamlss.dist.

```bash
Rscript --vanilla -e 'install.packages(c("ggplot2","dplyr","tidyr","scales","gamlss","gamlss.dist"), repos="https://cloud.r-project.org")'
Rscript --vanilla brainchart/step2_centile_scoring/brainchart_main.R --reference-only --out outputs/curves
```

The default DWS example and `--all-examples` require two participant-level files distributed separately from the code. If you have authorized access, save `healthy_NDI_reference.RData` and `example_clinical_data.RData` in `brainchart/step2_centile_scoring/` before running these examples. `--all-examples` runs the original
plotting and scoring functions separately for all four groups. Each run produces
structural overlays, a median centile table, global and subcortical NDI tables
and two violin plots per group. Missing structural observations in the AD
example can cause ggplot2 to report omitted points. The displayed healthy
distribution uses all supplied healthy scores. The one-sided median test uses
healthy scores within the clinical group's age range and 10,000 permutations.

| Example | R object | Group |
|---|---|---|
| Dandy–Walker malformation | `example_clinical_data_DWS` | DWS |
| High-risk autism cohort | `example_clinical_data_HighRiskASD` | High Risk ASD |
| Attention-deficit/hyperactivity disorder | `example_clinical_data_ADHD` | ADHD |
| Alzheimer’s disease | `example_clinical_data_AD` | AD |

## Step 1. Recalibrate with your own healthy cohorts

```bash
Rscript --vanilla brainchart/step1_normative_fitting/BrainChart_analysis.R calibrate outputs/local.rds healthy_A.csv healthy_B.csv
```

Provide one or more CSVs. The command pools rows by measurement across files.
For separate site calibrations, run once per site with a different output path.
Each row is one observation. The following rows illustrate the format.
Two rows cannot support a calibration.

```csv
Group,Sex,PostConceptionDays,GMV,WMV,FA (Mean),MD (Mean)
Healthy,F,9384,570000,460000,0.410,0.760
Healthy,M,11209,615000,495000,0.415,0.765
```

- Use `Group=Healthy`, `Sex` coded F/M or Female/Male and positive age in
  days since conception. Use 259 + 365 × postnatal years on the study axis.
- Include only the measures to be updated. Structural columns in mm³ are
  `GMV`, `WMV`, `Ventricles`, `CBM`, `BS`, `Subcortical`, `Hippocampus`,
  `Amygdala`, `Caudate`, `Putamen`, `Pallidum`, `Accumbens`, `Thalamus`
  and `Ventral-DC`. Use bilateral means for the eight paired structures,
  total cerebellum for CBM and the sum of seven bilateral volumes excluding
  ventral DC for Subcortical. Use NA for missing measurements.
- Diffusion columns are `FA (Mean)`, `FA (Median)`, `MD (Mean)` and
  `MD (Median)`. Use white matter summaries, with MD in 10⁻³ mm²/s.
  For calibration, provide site-adjusted values on the reference scale.
- Keep clinical participants and evaluation controls separate from the
  calibration data. Repeated rows contribute repeated observations. Check
  subject identifiers and cohort overlap before pooling.

The [CSV adapter](step1_normative_fitting/local_reference.R) calls the study's
`calibration_breaks()` and `calibrate_region()` functions. They adjust the median
and interquartile range by age and sex. Both sexes need adequate age coverage,
at least four informative age bins and within-bin dispersion. Inspect the fitted
curves before use. Calibration retains published values outside each sex's
observed age span. Unlisted measures retain their published grids.

The output RDS contains aggregate grids and an attribute named `methods`
identifying the updated measures. Choose a new filename. Published references
remain unchanged. Use `--reference outputs/local.rds` in Step 2 or the
single-scan command to apply the new curves.

### Fit models directly

```bash
Rscript --vanilla brainchart/step1_normative_fitting/BrainChart_analysis.R fit outputs/fitted.rds healthy.csv
```

Use the same CSV format. Following the study design, the script fits GAMLSS
models for BS, Subcortical, Accumbens, Thalamus, Ventral-DC and the four
diffusion measures when supplied. Other supplied structural measures use
the published curves with local recalibration. Direct fits are restricted to
the observed age span for each sex. For diffusion fitting, supply unadjusted
summaries and a `Site` column with one site labeled `baseline`. A single
baseline site has no site contrast. A multisite model adjusts the fitting
summaries to baseline. Exported curves alone cannot adjust new scanner data.

The original full-study analysis is retained under the optional `study` mode.
Only researchers with a matching authorized study workspace containing
`volume_data`, `diffusion_data` and `external_reference` can reproduce the
original study-specific figures, bootstrap and statistical tests. This mode
takes a new results directory followed by the workspace path. It is independent
of calibration and clinical scoring. Only load trusted R files.

## Step 2. Plot clinical cohorts

```bash
Rscript --vanilla brainchart/step2_centile_scoring/brainchart_main.R --clinical cases.csv --controls controls.csv --out outputs/clinical
Rscript --vanilla brainchart/step2_centile_scoring/brainchart_main.R --reference outputs/local.rds --reference-only --out outputs/local_curves
Rscript --vanilla brainchart/step2_centile_scoring/brainchart_main.R --reference outputs/local.rds --clinical cases.csv --controls controls.csv --out outputs/local_comparison
```

Supply one CSV with one or more diagnoses in `Group`. The script splits it by
group before plotting. Use a separate output folder for each analysis because
files with the same group name can be replaced. The same cohort schema applies
to independent controls, with `Group=Healthy`. Controls are required for a local
clinical comparison so both groups use the same calibration. With the published
curves, provide `--controls` unless the optional healthy reference file is installed.

Use the original example table schema. These columns differ from the aggregate
measurement columns for Step 1.

- `Subject`, `AnalysisID`, `Source`, `Group`, `PostConceptionDays` and `Sex`
  (F or M). Keep identifiers unique across cohorts. The original NDI code
  groups observations by sex, subject and analysis ID when supplied.
- `Ventricles`, `GM`, `WM`, `CBM_Cortex`, `CBM_WM` and `BS`, in mm³.
- Left and right volumes with prefixes `L_` and `R_` for Hippocampus, Amygdala,
  Caudate, Putamen, Pallidum, Thalamus, Accumbens and Ventral_DC.

The stored plotting ranges cover DWS, Ventri, Chiari, HIE, High Risk ASD, ASD,
ADHD, ANX, MDD, EP, SCZ, BIPOLAR, Epilepsy, MCI, AD, PD and PWMI. Other labels
use the group's observed age span with padding and ticks in days since conception.
This cohort workflow plots structural measurements. The single-scan workflow
below also accepts diffusion measurements.

### Clinical resources in step2_centile_scoring

| File | Contents |
|---|---|
| `healthy_NDI_reference.RData` | Healthy global and subcortical NDI distributions |
| `example_clinical_data.RData` | Four original clinical cohorts |
| `disease_age_range_map.RData` | Disease-specific axis settings |

The published diffusion display curves have additional smoothing. Local
reference plots and single-subject scores use the scoring grids. Keep local
cohort inputs and outputs outside the release.

## Single scan

Run these commands from the NeuroLS repository root. The single-subject workflow
uses Python 3.9+ and base R 4.1+ with `Rscript` on PATH. Reading NIfTI files also
requires NumPy and nibabel, both included in the NeuroLS environment. JSON input
requires no Python packages. No fitting, disease label, example patients or
participant-level reference files are required.

### Try a synthetic example

```bash
python brainchart/score_subject.py --seg brainchart/examples/volumes.json \
  --sex F --age-years 25 --adjusted brainchart/examples/adjusted.json \
  --out outputs/brainchart_demo
```

The two example files contain invented measurements for demonstrating the file
format. Use a new or empty output directory for each run.

### Score one structural segmentation

```bash
python brainchart/score_subject.py --seg subject_seg.nii.gz \
  --sex F --age-years 25 --out outputs/subject_visit1
```

Alternatively, pass the JSON report from `pipeline.py` to `--seg`. The script
reads the `volumes` object in mm³. For NIfTI, use a NeuroLS label mask with
IDs 0–14. Voxel volume is the absolute determinant of the affine's spatial
matrix. Unknown spatial units are interpreted as mm. Check the segmentation
and image geometry before interpreting a score.

Use the recorded age at scan and the reference sex category (`F` or `M`).
Choose exactly one age option.

| Option | Interpretation |
|---|---|
| `--age-years 0.5` | Postnatal years on the study axis, converted to 259 + 365 × years in days |
| `--ga-weeks 32` | Gestational age in weeks, converted to 224 days |
| `--postconception-days 280` | Direct age coordinate in days since conception |

Use the direct day coordinate when it is already available. A predicted
segmentation stage does not supply age at scan.

### Optional white matter diffusion measurements

For site-adjusted measurements, add `--adjusted adjusted.json` to the structural
command. Use the four keys in [the synthetic example](examples/adjusted.json).
FA is unitless and MD is in 10⁻³ mm²/s. Each value must already be on the
reference scale. The site correction in the original analysis applies separately
to the four white matter summaries.

For acquisitions known to be on the model's baseline scale, supply scalar maps
and their matching NeuroLS masks instead. This example assumes MD in mm²/s.

```bash
python brainchart/score_subject.py --seg subject_seg.nii.gz --sex F --age-years 25 \
  --fa fa.nii.gz --fa-seg fa_seg.nii.gz --md md.nii.gz --md-seg md_seg.nii.gz \
  --md-unit mm2/s --reference-site --out outputs/subject_multimodal
```

Use `--md-unit 1e-3mm2/s` for an already scaled MD image. Each map and mask
must have matching dimensions and affine. The script calculates the arithmetic
mean and median over all cerebral white matter voxels (label 3), including
zeros. It rejects negative or nonfinite values in that mask. No registration,
outlier removal or site adjustment is performed. The `--reference-site` flag
confirms baseline compatibility. An unknown scanner requires separate calibration.
A label mask alone cannot provide FA or MD intensities.

Omit `--seg` to score diffusion only. For combined scores, supply structural and
diffusion measurements from the same person and visit.

### Read the results

- `regional_measurements.csv` lists the values used for scoring and their units.
- `individual_centiles.csv` gives centiles from 0 to 1, percentiles from 0 to
  100, normal scores and range flags. Scores saturate at the 0.5th and 99.5th
  percentiles. Values outside the supported age range receive no score.
- `structural_normative_curves.pdf` and `diffusion_normative_curves.pdf` show
  one measure per page for the supplied domains. The dot is the individual's
  measurement. Structural plots use mL and the CSV files use mm³.
- `individual_NDI.csv` reports the root mean square of the normal scores
  within each available domain. The normal score is the inverse standard
  normal CDF of the centile.

| Index | Measurements |
|---|---|
| Global | Cortical GM, cerebral WM, ventricles, whole cerebellum, brainstem and total subcortical GM |
| Subcortical | Hippocampus, amygdala, caudate, putamen, pallidum, accumbens and thalamus |
| Diffusion | Mean and median FA and MD |
| Combined | All 17 normal scores, weighted equally |

For paired structures the regional reference uses the mean of left and right
volumes, so each combined NeuroLS volume is divided by two. Total subcortical
GM sums the seven bilateral volumes before division. Ventral DC receives its
own centile and is excluded from the indices. Cerebellar cortex and white
matter are summed. Missing or zero components invalidate the affected sums.
An incomplete domain receives an NA index. These are single-visit research
measurements. Each invocation scores one structural segmentation at most.

### References and verification

The structural workspace in `normative_reference` contains 14 curves.
`diffusion_scoring.rds` contains the four aggregate diffusion grids from
`centile_reference_grid` in the 37-week BrainChart archive. Both use 199
centiles per age and sex. The individual plots use the same references as
the scores. The separately smoothed Figure 3b display curves are unsuitable
for reproducing individual centiles.

Run `python -B brainchart/test_subject.py` with NumPy and nibabel installed
to check the synthetic examples, masks, units, missing data and input validation.
Keep subject inputs and outputs outside the public release.
