# NeuroLS training and implementation details

Run all commands from the repository root. See the [quick start](README.md) for installation and inference.

## Training

Training requires separately prepared datasets. See the
[dataset access table](data/reference_tables/dataset_urls.xlsx).
Install the extra dependencies with `python -m pip install -r requirements-training.txt`.
Weights & Biases logging is disabled by default.

For MAE pretraining, set the dataset root and domain lists in
[cfg/lifespan_mae.yaml](cfg/lifespan_mae.yaml). Create `cfg/mae_domains.txt`
and `cfg/mae_val_domains.txt` with one dataset directory name per line.
Each dataset contains demographics.csv and Skull-stripped/sub-*/ses-*/anat/
with modality-tagged NIfTIs. ABCD, ADHD and ABIDE have one extra site
directory below Skull-stripped. Optional test exclusions use the columns
`sub_id,ses_id` in `cfg/test_sub_list.csv`.

For segmentation, set the data directories and demographics paths in
[cfg/lifespan_segmentation.yaml](cfg/lifespan_segmentation.yaml).
Use `dataset,sub_id,ses_id,age` columns. Source image directories end
in `_img` and paired label directories in `_label`, with matching
`*_tissue.nii.gz` labels. Target directories end in `_train`.
Validation image and label directories sit directly under `val_data`.
Check the training label mapping against your annotation convention before use.

```bash
python train_mae_pretraining.py --config cfg/lifespan_mae.yaml
python train_segmentation.py --config cfg/lifespan_segmentation.yaml --pretrained MAE_checkpoints/best_mae.pth
```

## Image processing

1. **Classifier only.** Linearly resample a separate copy to 1 mm spacing
   before reorienting to RAS. Clamp negative values, normalize at the 99.5th
   percentile, symmetrically zero-pad short dimensions and center-crop long
   dimensions to 192³. TorchIO then resizes this volume to 96³.
2. **Segmentation.** Reorder and flip the original voxel axes to RAS without
   interpolation. Clamp negative values and normalize independently. For each
   axis shorter than 96, pad with 0.0001 to 96 after normalization. Odd extra
   voxels go on the high side. Use native 96³ patches at stride 80 with the
   reference foreground bounds. Only the network's internal global context
   and patch-location tensors are resized. Average overlapping logits.
3. **Fetal diffusion.** If the selected age group is fetal and the modality is
   FA or MD, add a learned residual to the Ventral DC score before taking
   the winning label. This step uses the normalized map and the frozen
   segmentation logits, with 5, 13 and 25 voxel neighborhoods. The other
   22 routes bypass the adapter. The JSON field `fetal_diffusion_adapter`
   indicates whether it ran. A classifier error can change which route is
   selected. Supply a known group when appropriate.
4. **Output.** Remove the exact padding and undo the RAS permutation and flips.
   The uint8 label map retains the input's spatial shape, affine, qform and
   sform. For comparisons with RAS-oriented reference masks, first reorient
   both to the same axes without interpolation.

## Fetal diffusion adaptation

This update targets a label mismatch in fetal diffusion data. The corrected
source masks encode Ventral DC as 15. In the harmonized output it is 14.
Source label 14 is excluded as extra-axial CSF. Check this convention before
training with another dataset.

The original segmentation weights and classifier were frozen. A residual
network was trained for one epoch on 20 paired fetal dHCP sessions
(20 FA and 20 MD maps) using AdamW, learning rate 0.00001 and weight decay
0.01. Each step used up to 4,096 covered voxels from one scan. The loss
combines soft Dice and weighted binary cross-entropy for the class 14 margin
against the strongest competing logit. Other class scores stay fixed.
The final winning label can change when class 14 overtakes another class.

The supplied split contained no separate fetal FA/MD validation examples.
The following means are **training-set diagnostics** with the fetal group
supplied. They do not estimate generalization.

| Modality | Ventral DC Dice before | Ventral DC Dice after | Mean 14-region Dice before | Mean 14-region Dice after |
|---|---:|---:|---:|---:|
| FA | 0.0025 | 0.8369 | 0.8188 | 0.8783 |
| MD | 0.0054 | 0.8412 | 0.8236 | 0.8832 |

To fit a fresh adapter using your own authorized source data, place matched
images and labels under `src_data/FA/dhcp_fetal_FA_img` and
`src_data/FA/dhcp_fetal_FA_label`, with the equivalent directories for MD.
Pair `name.nii.gz` with `name_tissue.nii.gz`. The fitting script uses all
these pairs and creates no new split. It starts a freshly initialized
adapter on the frozen base logits, bypassing the existing adapter.

```bash
python fit_adapter.py /path/to/dataset my_segmentation.pth
```

For a custom build, keep a separate copy of the repository and update
the segmentation entry in SHA256SUMS for your own trusted file. The distributed checksum only
accepts the official release weights. MRI data are not included.

## Regression tests

The synthetic tests cover age preprocessing, both routes, sub-96 dimensions,
axis permutations, flips and native-grid output. They do not require checkpoints.

```bash
python -m pip install pytest
python -m pytest tests
```
