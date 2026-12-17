# masv-sim2real-benchmark

Code for **"Synthetic-Only Panoptic Segmentation for Canal Surface Vehicles: A Controlled Synthetic-to-Real Benchmark"**.

The repository trains five panoptic segmentation models only on simulator images of a canal: Panoptic FPN R50, Panoptic-DeepLab R52, MaskFormer Swin-T, Mask2Former Swin-T and Mask2Former R50. Each model is trained with three seeds (42, 123, 2027). It then evaluates the models on 2,250 synthetic test images and 98 real photographs.

## Downloads

- **Images and annotations:** [Zenodo, DOI 10.5281/zenodo.21963898](https://doi.org/10.5281/zenodo.21963898)
- **Weights, results and prepared labels:** [release v1.0](https://github.com/amafaze/masv-sim2real-benchmark/releases/tag/v1.0)

## Environment

Python 3.10, PyTorch 2.1.2, CUDA 11.8 and Detectron2 0.6, in two conda environments (`models/training/environments/*/environment.yml`).

Pinned commits:

- Detectron2 `b4a4a3b`
- MaskFormer `da3e60d`
- Mask2Former `9b0651c`

## Setup

1. Clone the three repositories at the pinned commits:
   - Detectron2 and MaskFormer into `models/training/environments/.runtime/sources/core/`
   - Detectron2 and Mask2Former into `models/training/environments/.runtime/sources/mask2/`
2. Build the environments with `bash models/revised/server/setup_server.sh`.
3. Put the Zenodo data in `image_dataset/` at the repository root.
4. Unzip the two label zips from the release at the repository root.
5. Put the ImageNet initialisation weights in `models/revised/pretrained/`. Their hashes are listed in `SHA256SUMS` there.

## Run

Run these from `models/revised/`, after `export AQUATIC_LABELS=v2`.

```bash
./run.sh mask2former_r50 train.py mask2former_r50 --seed 42          # train (each model and seed)
./run.sh tools lock_selection.py                                     # freeze selection (synthetic val PQ)
./run.sh mask2former_r50 predict.py mask2former_r50 --seed 42 --split test
./run.sh mask2former_r50 predict.py mask2former_r50 --seed 42 --split real_image_test
./run.sh tools evaluate.py --split real_image_test --protocol real_tree_region
./run.sh tools evaluate.py --split test --protocol synthetic_matched_tree_region
./run.sh tools analysis/holm_pairwise.py . real_image_test real_tree_region out/holm_real.json
./run.sh tools analysis/leave_one_cluster_out.py . out/loco_real.json
```

**To skip training:** put each released `<model>_seed<seed>.pth` at `runs_v2/<model>/seed<seed>/model_best.pth` and `selection_lock.json` in `runs_v2/`. Then start from `predict.py`.

## License

The code is MIT. The weights, results and labels are CC BY 4.0.
