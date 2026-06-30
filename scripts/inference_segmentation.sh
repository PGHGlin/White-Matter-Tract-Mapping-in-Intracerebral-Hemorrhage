#!/bin/bash
# Generate tract masks using trained SwinUNETR

python segmentation/inference.py \
    --checkpoint ./outputs/segmentation/Model/best_model.pth \
    --data_root ./data/val \
    --output_dir ./outputs/segmentation/masks \
    --test_ids "" \
    --gpu 0 \
    --patch_size 128 \
    --overlap 64
