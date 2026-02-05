#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Simple direct comparison of two image directories.
"""

import os
import sys
import argparse
import numpy as np
import torch
import cv2
import warnings
import shutil
import tempfile

# Suppress warnings
warnings.filterwarnings("ignore")

# Add current directory to path
sys.path.append(os.getcwd())

# Import metric tools
try:
    from tools.metrics.compute_psnr import psnr_compute
    from tools.metrics.compute_metric_ssim_lipis import EvalDataset, ssim, lpips
    from tools.metrics.compute_facesimilarity import crop_face_image, gray_resize_for_identity, id_face_net
    import torch.nn.functional as F
    from torchvision import transforms
except ImportError as e:
    print(f"Error importing metric tools: {e}")
    print("Please ensure you are in the root directory and 'tools' module is available.")
    sys.exit(1)


def calc_face_consistency(render_dir, ref_img_path):
    """Calculate face consistency between rendered images and reference."""
    if not os.path.exists(ref_img_path):
        return None
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Process reference image
    try:
        ref_head = crop_face_image(ref_img_path)
        to_tensor = transforms.ToTensor()
        ref_head_tensor = to_tensor(ref_head).unsqueeze(0).to(device)
        ref_tensor = gray_resize_for_identity(ref_head_tensor)
        ref_feature = id_face_net(ref_tensor).detach()
    except Exception as e:
        print(f"Failed to process reference image: {e}")
        return None
    
    # Get all images in render directory
    render_images = sorted([
        os.path.join(render_dir, f)
        for f in os.listdir(render_dir)
        if f.lower().endswith(('.png', '.jpg'))
    ])
    
    if not render_images:
        return None
    
    # Compute face consistency for each image
    fc_scores = []
    for img_path in render_images:
        try:
            img_head = crop_face_image(img_path)
            img_tensor = to_tensor(img_head).unsqueeze(0).to(device)
            img_tensor = gray_resize_for_identity(img_tensor)
            img_feature = id_face_net(img_tensor).detach()
            
            loss = F.l1_loss(img_feature, ref_feature)
            fc_scores.append(loss.item())
        except:
            continue
    
    if not fc_scores:
        return None
    
    # Return average face consistency score
    return np.mean(fc_scores)


def create_matched_temp_dirs(gt_dir, render_dir):
    """Create temporary directories with only matching images."""
    gt_images = set([f for f in os.listdir(gt_dir) if f.lower().endswith(('.png', '.jpg'))])
    render_images = set([f for f in os.listdir(render_dir) if f.lower().endswith(('.png', '.jpg'))])
    
    matching_images = sorted(gt_images & render_images)
    
    if not matching_images:
        return None, None, []
    
    # Create temp directories
    temp_gt = tempfile.mkdtemp(prefix="gt_")
    temp_render = tempfile.mkdtemp(prefix="render_")
    
    # Create symlinks for matching images
    for img in matching_images:
        os.symlink(
            os.path.join(gt_dir, img),
            os.path.join(temp_gt, img)
        )
        os.symlink(
            os.path.join(render_dir, img),
            os.path.join(temp_render, img)
        )
    
    return temp_gt, temp_render, matching_images


def main():
    parser = argparse.ArgumentParser(
        description="Calculate PSNR, LPIPS, and FC for images in two directories"
    )
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground truth images directory")
    parser.add_argument("--render_dir", type=str, required=True, help="Rendered images directory")
    parser.add_argument("--ref_image", type=str, default=None, help="Reference image for face consistency (optional)")
    
    args = parser.parse_args()
    
    # Validate directories
    if not os.path.exists(args.gt_dir):
        print(f"ERROR: GT directory not found: {args.gt_dir}")
        return
    
    if not os.path.exists(args.render_dir):
        print(f"ERROR: Render directory not found: {args.render_dir}")
        return
    
    # Check if directories have images
    gt_images = [f for f in os.listdir(args.gt_dir) if f.lower().endswith(('.png', '.jpg'))]
    render_images = [f for f in os.listdir(args.render_dir) if f.lower().endswith(('.png', '.jpg'))]
    
    if not gt_images:
        print(f"ERROR: No images found in GT directory: {args.gt_dir}")
        return
    
    if not render_images:
        print(f"ERROR: No images found in render directory: {args.render_dir}")
        return
    
    print("=" * 60)
    print("Directory Comparison Metrics")
    print("=" * 60)
    print(f"GT Directory:     {args.gt_dir}")
    print(f"Render Directory: {args.render_dir}")
    print(f"GT Images:        {len(gt_images)}")
    print(f"Render Images:    {len(render_images)}")
    
    # Check for matching images
    gt_set = set(gt_images)
    render_set = set(render_images)
    matching_images = sorted(gt_set & render_set)
    
    if len(gt_images) != len(render_images):
        print(f"WARNING: Image count mismatch! Using {len(matching_images)} matching images.")
        missing_in_render = sorted(gt_set - render_set)
        missing_in_gt = sorted(render_set - gt_set)
        if missing_in_render:
            print(f"  Missing in render: {', '.join(missing_in_render[:5])}" + (" ..." if len(missing_in_render) > 5 else ""))
        if missing_in_gt:
            print(f"  Missing in GT: {', '.join(missing_in_gt[:5])}" + (" ..." if len(missing_in_gt) > 5 else ""))
    
    print("=" * 60)
    
    # Create temporary directories with only matching images for PSNR
    temp_gt = None
    temp_render = None
    
    try:
        # 1. PSNR
        print("\nComputing PSNR...")
        if len(matching_images) == 0:
            print("ERROR: No matching images found")
            psnr_value = None
        else:
            try:
                # Create temp dirs with matching images only
                temp_gt, temp_render, _ = create_matched_temp_dirs(args.gt_dir, args.render_dir)
                
                psnr_value = psnr_compute(temp_gt, temp_render, mask_data=None, pad=False)
                if psnr_value == -1:
                    print(f"PSNR: N/A (computation failed)")
                    psnr_value = None
                else:
                    print(f"PSNR: {psnr_value:.4f} (computed on {len(matching_images)} matching images)")
            except Exception as e:
                print(f"ERROR computing PSNR: {e}")
                psnr_value = None
        
        # 2. LPIPS
        print("\nComputing LPIPS...")
        try:
            # Get image height from first render image
            sample_img = cv2.imread(os.path.join(args.render_dir, render_images[0]))
            if sample_img is None:
                raise ValueError("Could not read sample image")
            h, w, _ = sample_img.shape
            
            dataset = EvalDataset(args.gt_dir, args.render_dir, height=h)
            if len(dataset) == 0:
                print("ERROR: No matching images found for LPIPS")
                lpips_value = None
            else:
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=0)
                lpips_value = lpips(dataloader).item()
                print(f"LPIPS: {lpips_value:.4f}")
        except Exception as e:
            print(f"ERROR computing LPIPS: {e}")
            lpips_value = None
        
        # 3. Face Consistency (if reference image provided)
        fc_value = None
        if args.ref_image:
            print("\nComputing Face Consistency...")
            try:
                fc_value = calc_face_consistency(args.render_dir, args.ref_image)
                if fc_value is not None:
                    print(f"Face Consistency: {fc_value:.4f}")
                else:
                    print("Face Consistency: Failed to compute")
            except Exception as e:
                print(f"ERROR computing Face Consistency: {e}")
        
        # Summary
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        if psnr_value is not None:
            print(f"PSNR:  {psnr_value:.4f}")
        else:
            print("PSNR:  N/A")
        
        if lpips_value is not None:
            print(f"LPIPS: {lpips_value:.4f}")
        else:
            print("LPIPS: N/A")
        
        if fc_value is not None:
            print(f"FC:    {fc_value:.4f}")
        elif args.ref_image:
            print("FC:    N/A")
        else:
            print("FC:    (no reference image provided)")
        print("=" * 60)
        
    finally:
        # Clean up temp directories
        if temp_gt and os.path.exists(temp_gt):
            shutil.rmtree(temp_gt)
        if temp_render and os.path.exists(temp_render):
            shutil.rmtree(temp_render)

if __name__ == "__main__":
    main()
