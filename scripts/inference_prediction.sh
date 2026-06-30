#!/bin/bash
# Generate TOM images using trained GAN

python prediction/inference.py \
    --checkpoint ./outputs/prediction/Model/best_generator.pth \
    --data_root ./data/val \
    --mask_root ./outputs/segmentation/masks \
    --output_dir ./outputs/prediction/results \
    --test_ids "" \
    --gpu 0 \
    --patch_size 80 \
    --overlap 20
