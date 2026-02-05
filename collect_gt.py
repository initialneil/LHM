
import os
import glob
import shutil
from tqdm import tqdm

GUAVA_ROOT = "/home/szj/Playground/downloads/GUAVA/outputs/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act"
SUBSET_ROOT = "/home/szj/err_empty_syn/ytb/EHM-X/ref_images/"
SAMPLE_GAP = 10

def main():
    if not os.path.exists(GUAVA_ROOT):
        print(f"Path not found: {GUAVA_ROOT}")
        return
        
    os.makedirs(SUBSET_ROOT, exist_ok=True)

    # Get valid video directories (exclude files)
    video_dirs = sorted([d for d in os.listdir(GUAVA_ROOT) if os.path.isdir(os.path.join(GUAVA_ROOT, d))])
    
    total_frames = 0
    shot_count = 0
    
    print(f"Scanning {len(video_dirs)} videos in {GUAVA_ROOT}...\n")
    
    for video in video_dirs:
        video_path = os.path.join(GUAVA_ROOT, video)
        # Get shot directories
        shot_dirs = sorted([d for d in os.listdir(video_path) if os.path.isdir(os.path.join(video_path, d))])
        
        for shot in shot_dirs:
            shot_path = os.path.join(video_path, shot)
            gt_path = os.path.join(shot_path, "gt")
            
            if os.path.exists(gt_path):
                frames = sorted(glob.glob(os.path.join(gt_path, "*.png")))
                n_frames = len(frames)
                print(f"{video}/{shot}: {n_frames} frames")
                
                # Subsample and copy
                for frame_path in frames[::SAMPLE_GAP]:
                    frame_name = os.path.basename(frame_path)
                    dst_dir = os.path.join(SUBSET_ROOT, video, shot)
                    os.makedirs(dst_dir, exist_ok=True)
                    shutil.copy(frame_path, os.path.join(dst_dir, frame_name))
                
                total_frames += n_frames
                shot_count += 1
            else:
                # Fallback check if gt is directly in shot_path or elsewhere?
                # Based on previous investigation, it IS in gt/
                print(f"{video}/{shot}: GT folder not found")

    print(f"\nTotal Shots: {shot_count}")
    print(f"Total Frames: {total_frames}")

if __name__ == "__main__":
    main()


