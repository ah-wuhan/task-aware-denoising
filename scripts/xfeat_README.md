# XFeat registration experiment

This experiment accompanies *Task-Aware Denoiser Selection and Output Mixing
for Downstream Vision*, prepared for *The Visual Computer*.

Use the dependencies and DRUNet checkpoint described in the main
[experiment repository](https://github.com/ah-wuhan/task-aware-denoising).
Install `tqdm` for the upstream XFeat module and use
[XFeat revision e92685f](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a)
with its `weights/xfeat.pt`. Keep the upstream XFeat code and weights in a
separate directory.

Run from the extracted supplementary-material directory with
`sidd_transfer.py` and `xfeat_transfer.py` next to each other:

```bash
python xfeat_transfer.py /path/to/PolyU/CroppedImages group_mapping.csv /path/to/SIDD/validation /path/to/task-aware-denoising/scripts/run_polyu.py /path/to/task-aware-denoising /path/to/accelerated_features output
```

The fifth argument points to the directory with `model_zoo/drunet_color.pth`
and `third_party_drunet/`. The SIDD validation directory must contain the
paired sRGB PNGs in `input/` and `groundtruth/`. Use the same dataset layouts
as in the main repository. The optional `--smoke` flag checks the code on two
PolyU crops and stops before estimates are computed.

The outputs include the PolyU candidate grid and held-out scores, the
configurations frozen on PolyU, and the SIDD per-block scores, summary, and
paired source-image bootstrap intervals. The score is mean corner error
capped at 25 pixels, with 25 assigned when affine estimation fails.
`success_2px` uses the uncapped error and counts failures as unsuccessful.
