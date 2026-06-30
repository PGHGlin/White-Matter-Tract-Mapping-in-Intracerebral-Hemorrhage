# White Matter Tract Mapping in Intracerebral Hemorrhage

## Overview

This project provides a two-stage deep learning pipeline for mapping white matter tracts in ICH patients from non-contrast CT images:

1. **Tract Segmentation Module** — Segments white matter tracts from CT using SwinUNETR
2. **TOM Prediction Module** — Generates Tract Orientation Maps (TOM) from CT and tract masks using a conditional GAN (AttentionUNet + PatchDiscriminator)

## Project Structure

```
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── configs/
│   ├── segmentation.yaml        # Segmentation module configuration
│   └── prediction.yaml           # TOM prediction module configuration
├── data/
│   ├── __init__.py
│   └── data_loader.py            # Shared data loading and transforms
├── segmentation/
│   ├── __init__.py
│   ├── train.py                  # SwinUNETR training script
│   ├── inference.py              # Tract mask inference script
│   └── utilities.py              # AverageMeter, ModelEMA
├── prediction/
│   ├── __init__.py
│   ├── train.py                  # GAN training script
│   ├── inference.py              # TOM reconstruction inference
│   └── utilities.py              # Visualization helpers
└── scripts/
    ├── train_segmentation.sh
    ├── train_prediction.sh
    ├── inference_segmentation.sh
    └── inference_prediction.sh
```

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

Core libraries:
- PyTorch >= 2.0
- TorchIO >= 0.19
- MONAI >= 1.3
- NiBabel
- NumPy, Matplotlib, tqdm

Additionally install MONAI Generative:
```bash
pip install monai-generative
```

## Dataset Preparation

Expected data directory structure:

```
data/
├── train/
│   ├── CT/                  # CT images: {patient_id}.nii.gz
│   ├── CT_mask/             # Brain masks: {patient_id}.nii.gz
│   ├── TOM/
│   │   └── CST/             # TOM images for CST tract: {patient_id}.nii.gz
│   └── TOM_mask/
│       └── CST/             # Tract segmentation masks: {patient_id}.nii.gz
└── val/
    ├── CT/
    ├── CT_mask/
    ├── TOM/
    │   └── CST/
    └── TOM_mask/
        └── CST/
```

All images should be in NIfTI format (`.nii.gz`), registered to the same space.

## Training

### Stage 1: Tract Segmentation

Train the SwinUNETR to segment white matter tracts from CT:

```bash
python segmentation/train.py \
    --save_path ./outputs/segmentation \
    --train_dir ./data/train \
    --val_dir ./data/val \
    --gpu 0 \
    --epochs 200 \
    --batch_size 1 \
    --lr 1e-4 \
    --patch_size 128 \
    --test_id <patient_id>
```

Or use the shell script:
```bash
bash scripts/train_segmentation.sh
```

### Stage 2: TOM Prediction

Train the conditional GAN to generate TOM images from CT and tract masks:

```bash
python prediction/train.py \
    --base_dir . \
    --output_dir ./outputs/prediction \
    --train_data_path ./data/train \
    --val_data_path ./data/val \
    --gpu 0 \
    --epochs 200 \
    --batch_size 3 \
    --lr_g 1e-4 \
    --lr_d 5e-4 \
    --patch_size 80 \
    --samples_per_vol 10 \
    --adv_weight 0.01 \
    --perceptual_weight 0.0001 \
    --test_id <patient_id>
```

Or:
```bash
bash scripts/train_prediction.sh
```

## Inference

### Generate Tract Masks

```bash
python segmentation/inference.py \
    --checkpoint ./outputs/segmentation/Model/best_model.pth \
    --data_root ./data/val \
    --output_dir ./outputs/segmentation/masks \
    --test_ids patient_001 patient_002 patient_003 \
    --gpu 0
```

### Generate TOM Images

```bash
python prediction/inference.py \
    --checkpoint ./outputs/prediction/Model/best_generator.pth \
    --data_root ./data/val \
    --mask_root ./outputs/segmentation/masks \
    --output_dir ./outputs/prediction/results \
    --test_ids patient_001 patient_002 patient_003 \
    --gpu 0
```

## Configuration

YAML configuration files are provided in `configs/` as reference. The training scripts use argparse with sensible defaults matching the paper. To use YAML-based configuration, modify the scripts to load from YAML as needed.

## Output

- **Segmentation module**: Best model saved to `{save_path}/Model/best_model.pth`, logs to `{save_path}/Logs/`, visualizations to `{save_path}/Picture/`
- **Prediction module**: Best generator/discriminator saved to `{output_dir}/Model/`, visualizations to `{output_dir}/Picture/`
- **Inference**: Predicted masks/TOMs saved as NIfTI files in the specified output directory



