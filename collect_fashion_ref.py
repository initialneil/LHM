import os
import shutil
import glob
import cv2
import numpy as np
from tqdm import tqdm

RMBG_ROOT = "/home/szj/err_empty_syn/fashion/test_30fps_images"
OUTPUT_REF_DIR = "/home/szj/err_empty_syn/fashion/ref_images"

def main():
    if not os.path.exists(RMBG_ROOT):
        print(f"RMBG root not found: {RMBG_ROOT}")
        return
        
    os.makedirs(OUTPUT_REF_DIR, exist_ok=True)
    
    video_dirs = sorted([d for d in os.listdir(RMBG_ROOT) if os.path.isdir(os.path.join(RMBG_ROOT, d))])
    
    print(f"Scanning {len(video_dirs)} videos in {RMBG_ROOT}...")
    
    count = 0
    for video in tqdm(video_dirs):
        video_path = os.path.join(RMBG_ROOT, video)
        shot_dirs = sorted([d for d in os.listdir(video_path) if os.path.isdir(os.path.join(video_path, d))])
        
        for shot in shot_dirs:
            # Check for 000000.jpg (changed from .png)
            frame0 = os.path.join(video_path, shot, "000000.jpg")
            if os.path.exists(frame0):
                # Destination: video_shot_ref.png
                dst_name = f"{video}_{shot}_ref.png"
                dst_path = os.path.join(OUTPUT_REF_DIR, dst_name)
                
                # Read image
                img = cv2.imread(frame0, cv2.IMREAD_UNCHANGED)
                
                # Convert grayscale to RGB
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                # Handle RGBA: blend with white background
                elif img.shape[2] == 4:
                    alpha = img[:, :, 3:4] / 255.0
                    rgb = img[:, :, :3]
                    white_bg = np.ones_like(rgb) * 255
                    img = (rgb * alpha + white_bg * (1 - alpha)).astype(np.uint8)
                
                # Save as RGB PNG
                cv2.imwrite(dst_path, img)
                count += 1
            else:
                print(f"Warning: First frame missing for {video}/{shot}")
                
    print(f"Collected {count} reference frames to {OUTPUT_REF_DIR}")

if __name__ == "__main__":
    main()
