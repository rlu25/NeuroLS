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
3. **Output.** Remove the exact padding and undo the RAS permutation and flips.
   The uint8 label map retains the input's spatial shape, affine, qform and
   sform. For comparisons with RAS-oriented reference masks, first reorient
   both to the same axes without interpolation.

## Regression tests

The synthetic tests cover age preprocessing, both routes, sub-96 dimensions,
axis permutations, flips and native-grid output. They do not require checkpoints.

```bash
python -m pip install pytest
python -m pytest tests
```
