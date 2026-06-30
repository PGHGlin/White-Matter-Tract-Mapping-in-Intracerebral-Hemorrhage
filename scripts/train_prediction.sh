#!/bin/bash
# Train conditional GAN for TOM prediction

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
    --test_id "" \
    --val_interval 1
