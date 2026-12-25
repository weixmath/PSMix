# PSMix: Robust Point Cloud Recognition through Spectral Domain Mixing (ICML 2026)

Official PyTorch implementation of **PSMix** (*PSMix: Robust Point Cloud Recognition through Spectral Domain Mixing*, ICML 2026).

**Authors:** Xin Wei, Qin Yang, Hongji Zhao, Fei Gao, Mingrui Zhu, Nannan Wang*, Xinbo Gao (Xidian University)

## Overview

PSMix improves the out-of-distribution robustness of 3D point cloud recognition models via spectral-domain mixing:
- **Patch-wise Spherical Harmonic Analysis & Synthesis**: Projects local 3D point patches onto equiangular spherical grids (`convert_pc_to_grid` / `convert_grid_to_pc`) and transforms them into spherical harmonic coefficients via `torch-harmonics`.
- **SO(3)-Equivariant Spectral Alignment & Stratified Mixing**: Learns optimal Euler rotation angles (`LearnableAngles`) and aligns spherical harmonic coefficients using Wigner-$D$ matrices (`wigner_D_matrix`), followed by stratified spectral-domain mixup (`stratified_sh_mixup_for_patches`).

## Installation

### 1. Environment Setup

```bash
conda create -n psmix python=3.8 -y
conda activate psmix

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision

# Install Python dependencies
pip install -r requirements.txt
```

### 2. Compile Custom CUDA Extensions

```bash
# PointNet++ CUDA ops (required for FPS / grouping)
cd PCT_Pytorch/pointnet2_ops_lib && python setup.py install && cd ../..
cd pointnet2_pyt && pip install -e . && cd ..

# Earth Mover's Distance (optional, for EMD alignment baselines)
cd emd && python setup.py install && cd ..
```

## Data Preparation & Pretrained Checkpoints

Place datasets under `./data/` (or customize paths in `configs.py`):
- **ModelNet40 / ModelNet40-C**: Download from [ModelNet40-C](https://github.com/jiachens/ModelNet40-C).
- **ScanObjectNN-C**: Download from [MATE](https://github.com/mirza-m-j/MATE) or [CloudFixer](https://github.com/hwany-j/CloudFixer).

```text
PSMix/
├── data/
│   ├── modelnet40_ply_hdf5_2048/   # Clean ModelNet40 training/test split
│   ├── modelnet40_c/               # ModelNet40-C corruptions (.npy + label.npy)
│   ├── scanobjectnn/               # Clean ScanObjectNN h5_files
│   └── scanobjectnn_c/             # ScanObjectNN-C corruptions (.npy + label.npy)
└── cor_exp/
    └── modelnet40/
        ├── pointnext_psmix/model_best_test.pth
        └── dgcnn_psmix/model_best_test.pth
```

Pretrained PSMix checkpoints on `ModelNet40` (`PointNeXt` & `DGCNN`) can be downloaded directly from [GitHub Releases (`v1.0.0`)](https://github.com/weixmath/PSMix/releases/tag/v1.0.0):

```bash
wget https://github.com/weixmath/PSMix/releases/download/v1.0.0/psmix_checkpoints.tar.gz
tar -xzf psmix_checkpoints.tar.gz
```

## Training & Evaluation

### Train with PSMix

```bash
# ModelNet40 (e.g., PointNeXt or DGCNN)
bash scripts/train_psmix.sh modelnetc pointnext.yaml 0
bash scripts/train_psmix.sh modelnetc dgcnn.yaml 0

# ScanObjectNN (e.g., PointNeXt or DGCNN)
bash scripts/train_psmix.sh scanobjectnnc pointnext.yaml 0
```

Or run directly:

```bash
CUDA_VISIBLE_DEVICES=0 python main_psmix.py --exp-config configs/modelnetc/psmix/pointnext.yaml
```

### Evaluate Robustness on 15 Corruptions

```bash
# Evaluate pretrained PSMix PointNeXt checkpoint on ModelNet40-C (severity 5)
bash scripts/eval_psmix.sh modelnet pointnext cor_exp/modelnet40/pointnext_psmix/model_best_test.pth 5 0

# Evaluate pretrained PSMix DGCNN checkpoint on ModelNet40-C (severity 5)
bash scripts/eval_psmix.sh modelnet dgcnn cor_exp/modelnet40/dgcnn_psmix/model_best_test.pth 5 0
```

## Repository Structure

- `main_psmix.py`: Main training entry point with learnable spectral alignment (`LearnableAngles`) and PSMix augmentation.
- `AWD_PSMix.py`: Core spectral-domain mixing implementation (`patch_analysis`, `patch_synthesis`, `rotate_complex_sh_coefficients`, `stratified_sh_mixup_for_patches`, `psmix_patch_emd`, `update_angles`).
- `aug_utils.py`: Augmentation wrappers (`psmix_patch`, `psmix`, `harmonics`, and baseline augmentations `cutmix_r`, `cutmix_k`, `mixup`, `rsmix`, `pgd`).
- `main.py`: Standard evaluation entry point across 15 common corruptions.
- `configs/`: YAML configurations under `configs/{modelnetc,scanobjectnnc}/psmix/` and `configs/{modelnetc,scanobjectnnc,shapenetc}/corruption/`.
- `models/`, `dgcnn/`, `CurveNet/`, `PCT_Pytorch/`, `pointnet_pyt/`, `pointnet2_pyt/`, `rs_cnn/`: 3D backbone implementations.
- `scripts/train_psmix.sh` & `scripts/eval_psmix.sh`: Training and corruption evaluation scripts.

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{wei2026psmix,
  title={PSMix: Robust Point Cloud Recognition through Spectral Domain Mixing},
  author={Wei, Xin and Yang, Qin and Zhao, Hongji and Gao, Fei and Zhu, Mingrui and Wang, Nannan and Gao, Xinbo},
  booktitle={Proceedings of the International Conference on Machine Learning (ICML)},
  year={2026}
}
```

## Acknowledgements

This codebase is built upon [ModelNet40-C](https://github.com/jiachens/ModelNet40-C) and [SimpleView](https://github.com/princeton-vl/SimpleView). We thank the authors for their open-source contributions.
