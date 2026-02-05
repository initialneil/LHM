#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compute face consistency scores for cross-identity inference results.
"""

import os
import sys
sys.path.append("./")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from collections import defaultdict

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
def compute_face_similarity(ref_image_path, render_dir):
    """
    Compute face similarity between reference image and all rendered images.
    
    Args:
        ref_image_path: Path to reference image
        render_dir: Directory containing rendered images
        
    Returns:
        Average face similarity score, or -1 if failed
    """
    if not os.path.exists(ref_image_path):
        print(f"Reference image not found: {ref_image_path}")
        return -1
    
    if not os.path.exists(render_dir):
        print(f"Render directory not found: {render_dir}")
        return -1
    
    # Get reference face feature
    try:
        ref_head = crop_face_image(ref_image_path)
        to_tensor = transforms.ToTensor()
        ref_head_tensor = to_tensor(ref_head).unsqueeze(0).to(device)
        ref_head_tensor = gray_resize_for_identity(ref_head_tensor)
        ref_feature = id_face_net(ref_head_tensor).detach()
    except Exception as e:
        print(f"Failed to process reference image {ref_image_path}: {e}")
        return -1
    
    # Get all render images
    render_images = sorted([
        os.path.join(render_dir, f)
        for f in os.listdir(render_dir)
        if f.endswith('.png') or f.endswith('.jpg')
    ])
    
    if len(render_images) == 0:
        print(f"No images found in {render_dir}")
        return -1
    
    # Compute similarity for each rendered image
    similarity_scores = []
    for render_img_path in render_images:
        try:
            render_head = crop_face_image(render_img_path)
            render_head_tensor = to_tensor(render_head).unsqueeze(0).to(device)
            render_head_tensor = gray_resize_for_identity(render_head_tensor)
            render_feature = id_face_net(render_head_tensor).detach()
            
            # L1 loss between features (lower is better)
            face_id_loss = F.l1_loss(render_feature, ref_feature)
            similarity_scores.append(face_id_loss.item())
        except Exception as e:
            # Skip failed images
            continue
    
    if len(similarity_scores) == 0:
        return -1
    
    # Return average similarity score
    return np.mean(similarity_scores)


def main():
    # Configuration
    ref_dir = "/home/szj/EHM-X/ref_images/extract/"
    
    methods = {
        "lhm": "/home/szj/EHM-X/outputs/lhm-cross",
        "v4.4a_cnn_1024": "/home/szj/Playground/downloads/GUAVA/outputs/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_white/render_cross_act/3-UcGCnJ14c/",
        "guava": "/home/szj/Playground/downloads/GUAVA/outputs/guava/lhmtrack_black/render_cross_act/3-UcGCnJ14c/",
    }
    
    output_md = "/home/szj/EHM-X//outputs/cross_id_fc.md"
    
    # Get all video names from reference directory
    ref_files = [f for f in os.listdir(ref_dir) if f.endswith('_ref.png')]
    video_names = sorted([f.replace('_ref.png', '') for f in ref_files])
    
    print(f"Found {len(video_names)} videos to evaluate")
    
    # Results dictionary: method -> video -> score
    results = defaultdict(dict)
    
    # Process each method
    for method_name, method_dir in methods.items():
        print(f"\n{'='*60}")
        print(f"Processing method: {method_name}")
        print(f"{'='*60}")
        
        if not os.path.exists(method_dir):
            print(f"Method directory not found: {method_dir}")
            continue
        
        for video_name in tqdm(video_names, desc=f"{method_name}"):
            # Get reference image
            ref_image_path = os.path.join(ref_dir, f"{video_name}_ref.png")
            
            # Get render directory based on method
            if "lhm" in method_name:
                # LHM has _ref suffix in video directory name
                video_dir = os.path.join(method_dir, f"{video_name}_ref")
            else:
                # Other methods use video name without suffix
                video_dir = os.path.join(method_dir, video_name)
            
            render_dir = os.path.join(video_dir, "render")
            
            # Compute face similarity
            fc_score = compute_face_similarity(ref_image_path, render_dir)
            
            if fc_score != -1:
                results[method_name][video_name] = fc_score
            else:
                results[method_name][video_name] = None
    
    # Compute averages
    for method_name in methods.keys():
        valid_scores = [s for s in results[method_name].values() if s is not None]
        if len(valid_scores) > 0:
            results[method_name]["AVERAGE"] = np.mean(valid_scores)
        else:
            results[method_name]["AVERAGE"] = None
    
    # Write results to markdown table
    print(f"\n{'='*60}")
    print("Writing results to markdown file...")
    print(f"{'='*60}")
    
    with open(output_md, 'w') as f:
        # Write header
        f.write("# Cross-Identity Face Consistency Scores\n\n")
        f.write("Face consistency scores (L1 distance) for cross-identity inference.\n")
        f.write("Lower values indicate better face consistency.\n\n")
        
        # Write table header
        f.write("| Video | " + " | ".join(methods.keys()) + " |\n")
        f.write("| --- | " + " | ".join(["---"] * len(methods)) + " |\n")
        
        # Write each video row
        for video_name in video_names:
            row = f"| {video_name} |"
            for method_name in methods.keys():
                score = results[method_name].get(video_name)
                if score is not None:
                    row += f" {score:.4f} |"
                else:
                    row += " N/A |"
            f.write(row + "\n")
        
        # Write average row
        f.write("| **AVERAGE** |")
        for method_name in methods.keys():
            avg = results[method_name].get("AVERAGE")
            if avg is not None:
                f.write(f" **{avg:.4f}** |")
            else:
                f.write(" **N/A** |")
        f.write("\n")
    
    print(f"\nResults saved to: {output_md}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'='*60}")
    for method_name in methods.keys():
        avg = results[method_name].get("AVERAGE")
        if avg is not None:
            print(f"{method_name}: {avg:.4f}")
        else:
            print(f"{method_name}: N/A")


if __name__ == "__main__":
    main()
