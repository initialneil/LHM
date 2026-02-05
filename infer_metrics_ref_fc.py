#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compute face consistency scores between a reference image and directory of images.
"""

import argparse
import os
import sys
sys.path.append("./")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from LHM.models.arcface_utils import ResNetArcFace
from LHM.utils.face_detector import FaceDetector

device = "cuda"
model_path = "./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd"
face_detector = FaceDetector(model_path=model_path, device=device)

id_face_net = ResNetArcFace()
id_face_net.cuda()
id_face_net.eval()


def crop_face_image(image_path):
    """Crop face region from image."""
    rgb = np.array(Image.open(image_path))
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    rgb = torch.from_numpy(rgb).permute(2, 0, 1)
    bbox = face_detector(rgb)
    head_rgb = rgb[:, int(bbox[1]) : int(bbox[3]), int(bbox[0]) : int(bbox[2])]
    head_rgb = head_rgb.permute(1, 2, 0)
    head_rgb = head_rgb.cpu().numpy()
    return head_rgb


def gray_resize_for_identity(out, size=128):
    """Convert to grayscale and resize for face recognition."""
    out_gray = (
        0.2989 * out[:, 0, :, :] + 0.5870 * out[:, 1, :, :] + 0.1140 * out[:, 2, :, :]
    )
    out_gray = out_gray.unsqueeze(1)
    out_gray = F.interpolate(
        out_gray, (size, size), mode="bilinear", align_corners=False
    )
    return out_gray


@torch.no_grad()
def compute_face_consistency(ref_image_path, image_dir, output_path):
    """
    Compute face consistency score for each image in directory against reference.
    
    Args:
        ref_image_path: Path to reference image
        image_dir: Directory containing PNG images to evaluate
        output_path: Path to save results (fc.txt)
    """
    print(f"Reference image: {ref_image_path}")
    print(f"Image directory: {image_dir}")
    print(f"Output file: {output_path}")
    
    if not os.path.exists(ref_image_path):
        print(f"ERROR: Reference image not found: {ref_image_path}")
        return
    
    if not os.path.exists(image_dir):
        print(f"ERROR: Image directory not found: {image_dir}")
        return
    
    # Get reference face feature
    print("\nProcessing reference image...")
    try:
        ref_head = crop_face_image(ref_image_path)
        to_tensor = transforms.ToTensor()
        ref_head_tensor = to_tensor(ref_head).unsqueeze(0).to(device)
        ref_head_tensor = gray_resize_for_identity(ref_head_tensor)
        ref_feature = id_face_net(ref_head_tensor).detach()
        print("Reference image processed successfully")
    except Exception as e:
        print(f"ERROR: Failed to process reference image: {e}")
        return
    
    # Get all PNG images
    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.endswith('.png')
    ])
    
    if len(image_files) == 0:
        print(f"ERROR: No PNG images found in {image_dir}")
        return
    
    print(f"\nFound {len(image_files)} PNG images to evaluate")
    
    # Compute face consistency for each image
    results = []
    for img_file in tqdm(image_files, desc="Computing FC scores"):
        img_path = os.path.join(image_dir, img_file)
        
        try:
            img_head = crop_face_image(img_path)
            img_head_tensor = to_tensor(img_head).unsqueeze(0).to(device)
            img_head_tensor = gray_resize_for_identity(img_head_tensor)
            img_feature = id_face_net(img_head_tensor).detach()
            
            # L1 loss between features (lower is better)
            fc_score = F.l1_loss(img_feature, ref_feature).item()
            results.append((img_file, fc_score))
        except Exception as e:
            print(f"\nWARNING: Failed to process {img_file}: {e}")
            results.append((img_file, -1.0))
    
    # Calculate statistics
    valid_scores = [score for _, score in results if score >= 0]
    if len(valid_scores) > 0:
        avg_score = np.mean(valid_scores)
        min_score = np.min(valid_scores)
        max_score = np.max(valid_scores)
    else:
        avg_score = min_score = max_score = -1.0
    
    # Write results to file
    print(f"\nWriting results to {output_path}")
    with open(output_path, 'w') as f:
        f.write(f"Reference Image: {ref_image_path}\n")
        f.write(f"Image Directory: {image_dir}\n")
        f.write(f"Total Images: {len(results)}\n")
        f.write(f"Valid Images: {len(valid_scores)}\n")
        f.write(f"\n")
        f.write(f"Average FC Score: {avg_score:.6f}\n")
        f.write(f"Min FC Score: {min_score:.6f}\n")
        f.write(f"Max FC Score: {max_score:.6f}\n")
        f.write(f"\n")
        f.write(f"{'='*60}\n")
        f.write(f"Individual Scores (Lower is better):\n")
        f.write(f"{'='*60}\n")
        
        for img_file, score in results:
            if score >= 0:
                f.write(f"{img_file}: {score:.6f}\n")
            else:
                f.write(f"{img_file}: FAILED\n")
    
    print(f"\nResults saved!")
    print(f"Average FC Score: {avg_score:.6f}")
    print(f"Min FC Score: {min_score:.6f}")
    print(f"Max FC Score: {max_score:.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Compute face consistency scores between reference and images"
    )
    parser.add_argument(
        "--ref_image",
        type=str,
        required=True,
        help="Path to reference image"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Directory containing PNG images"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: {image_dir}/fc.txt)"
    )
    
    args = parser.parse_args()
    
    # Set default output path
    if args.output is None:
        args.output = os.path.join(args.image_dir, "fc.txt")
    
    # Compute face consistency
    compute_face_consistency(args.ref_image, args.image_dir, args.output)


if __name__ == "__main__":
    main()
