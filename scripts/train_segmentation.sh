#!/bin/bash
# Train SwinUNETR for tract segmentation

python segmentation/train.py \
    --save_path ./outputs/segmentation \
    --train_dir ./data/train \
    --val_dir ./data/val \
    --gpu 0 \
    --epochs 200 \
    --batch_size 1 \
    --lr 1e-4 \
    --patch_size 128 \
    --test_id "" \
    --val_interval 1
