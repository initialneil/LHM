#!/bin/bash

# 1. Collect reference images
echo "Collecting reference images..."
python collect_fashion_ref.py

# Dataset paths
MOTION_ROOT="/home/szj/err_empty_syn/fashion/test_30fps_lhm"
IMAGE_ROOT="/home/szj/err_empty_syn/fashion/ref_images"

# Run with black background (bg_color=0.0)
CUDA_VISIBLE_DEVICES=1 python infer_ehmx.py \
    --motion_root $MOTION_ROOT \
    --image_root $IMAGE_ROOT \
    --output_root /home/szj/EHM-X/outputs/fashion-black \
    --bg_color 0.0

# Run with white background (bg_color=1.0)
CUDA_VISIBLE_DEVICES=1 python infer_ehmx.py \
    --motion_root $MOTION_ROOT \
    --image_root $IMAGE_ROOT \
    --output_root /home/szj/EHM-X/outputs/fashion-white \
    --bg_color 1.0
