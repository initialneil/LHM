import os
import sys
import glob
import argparse
from tqdm import tqdm
import torch
import cv2
import numpy as np

# Add current directory to path so LHM imports work
sys.path.append(os.getcwd())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion_root", type=str, default="/home/szj/EHM-X/test_full_fps_lhm")
    parser.add_argument("--image_root", type=str, default="/home/szj/EHM-X/ref_images")
    parser.add_argument("--output_root", type=str, default="/home/szj/EHM-X/outputs/lhm")
    parser.add_argument("--bg_color", type=float, default=1.0)
    parser.add_argument("--model_name", type=str, default="LHM-1B")
    parser.add_argument("--gpu_id", type=int, default=0)
    
    args = parser.parse_args()
    
    # Set GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    # Patch sys.argv for HumanLRMInferrer
    # We save original argv
    original_argv = sys.argv
    # HumanLRMInferrer expects specific args or defaults. Passing model_name is good.
    sys.argv = [sys.argv[0], f"model_name={args.model_name}", "render_fps=30"] 

    from LHM.runners.infer.human_lrm import HumanLRMInferrer
    
    print(f"Initializing Inferrer with model: {args.model_name}...")
    inferrer = HumanLRMInferrer()
    
    # Restore argv
    sys.argv = original_argv

    motion_root = args.motion_root
    image_root = args.image_root
    output_root = args.output_root
    bg_color = args.bg_color

    # Find all shots
    # Structure: motion_root/video_name/shot_id
    if not os.path.exists(motion_root):
        print(f"Motion root not found: {motion_root}")
        return

    video_dirs = [d for d in os.listdir(motion_root) if os.path.isdir(os.path.join(motion_root, d))]
    video_dirs.sort()
    
    tasks = []
    
    print("Scanning for tasks...")
    for video_name in video_dirs:
        video_path = os.path.join(motion_root, video_name)
        shot_dirs = [d for d in os.listdir(video_path) if os.path.isdir(os.path.join(video_path, d))]
        
        for shot_id in shot_dirs:
            smplx_dir = os.path.join(video_path, shot_id, "smplx_params")
            if not os.path.exists(smplx_dir):
                continue

            # Determine image path
            # Try per-shot first: {video}_{shot}_ref.png
            shot_ref_name = f"{video_name}_{shot_id}_ref.png"
            shot_ref_path = os.path.join(image_root, shot_ref_name)
            
            # Try global video ref: {video}_ref.png
            video_ref_name = f"{video_name}_ref.png"
            video_ref_path = os.path.join(image_root, video_ref_name)
            
            final_image_path = None
            if os.path.exists(shot_ref_path):
                final_image_path = shot_ref_path
            elif os.path.exists(video_ref_path):
                final_image_path = video_ref_path
            else:
                 # print(f"Skipping {video_name}/{shot_id}: ref image not found")
                 continue
                
            tasks.append({
                "video_name": video_name,
                "shot_id": shot_id,
                "image_path": final_image_path,
                "motion_seqs_dir": smplx_dir
            })
    
    print(f"Found {len(tasks)} tasks.")
    
    for task in tqdm(tasks):
        video_name = task["video_name"]
        shot_id = task["shot_id"]
        image_path = task["image_path"]
        motion_seqs_dir = task["motion_seqs_dir"]
        
        # Output paths
        # {video_name}_{shot_id}_act.mp4 in output root
        dump_video_path = os.path.join(output_root, f"{video_name}_{shot_id}_act.mp4")

        if os.path.exists(dump_video_path):
            print(f"Skipping {video_name} - {shot_id}: Video already exists at {dump_video_path}")
            continue
        
        # {video_name}/{shot_id}/render/%05d.png for render images
        dump_render_dir = os.path.join(output_root, video_name, shot_id, "render")
        
        # Other dumps required by infer_single
        dump_tmp_dir = os.path.join(output_root, video_name, shot_id, "tmp")
        dump_image_dir = os.path.join(output_root, video_name, shot_id, "images")
        
        # Ensure directories exist
        os.makedirs(dump_tmp_dir, exist_ok=True)
        os.makedirs(dump_image_dir, exist_ok=True)
        
        print(f"Processing {video_name} - {shot_id} ...")
        
        try:
            # Clear motion dict to avoid memory growth / state issues
            inferrer.motion_dict = {}
            
            # Get shape params
            shape_pose = inferrer.pose_estimator(image_path)
            if shape_pose.ratio <= 0.4:
                print(f"Skipping {video_name} {shot_id}: Body ratio too small ({shape_pose.ratio})")
                continue
            
            inferrer.infer_single(
                image_path=image_path,
                motion_seqs_dir=motion_seqs_dir,
                motion_img_dir=None,
                motion_video_read_fps=30,
                export_video=True,
                export_mesh=False,
                dump_tmp_dir=dump_tmp_dir,
                dump_image_dir=dump_image_dir,
                dump_video_path=dump_video_path,
                shape_param=shape_pose.beta,
                bg_color=bg_color,
                dump_render_dir=dump_render_dir
            )
        except Exception as e:
            print(f"Error processing {video_name} {shot_id}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
