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
    parser.add_argument("--motion_dir", type=str, required=True, help="Directory containing smplx_params")
    parser.add_argument("--image_root", type=str, default="/home/szj/EHM-X/ref_images")
    parser.add_argument("--output_root", type=str, default="/home/szj/EHM-X/outputs/cross")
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

    motion_dir = args.motion_dir
    image_root = args.image_root
    output_root = args.output_root
    bg_color = args.bg_color

    # Verify motion_dir exists and has smplx_params
    smplx_dir = os.path.join(motion_dir, "smplx_params")
    if not os.path.exists(smplx_dir):
        print(f"Motion dir smplx_params not found: {smplx_dir}")
        return

    # Find all reference images
    if not os.path.exists(image_root):
        print(f"Image root not found: {image_root}")
        return

    ref_images = sorted(glob.glob(os.path.join(image_root, "*.png")))
    
    if not ref_images:
        print(f"No .png images found in {image_root}")
        return
    
    tasks = []
    
    print(f"Scanning for tasks with motion {motion_dir}...")
    for image_path in ref_images:
        image_name = os.path.basename(image_path)
        # Remove extension for task naming
        image_id = os.path.splitext(image_name)[0]
        
        tasks.append({
            "image_id": image_id,
            "image_path": image_path,
            "motion_seqs_dir": smplx_dir
        })
    
    print(f"Found {len(tasks)} tasks.")
    
    for task in tqdm(tasks):
        image_id = task["image_id"]
        image_path = task["image_path"]
        motion_seqs_dir = task["motion_seqs_dir"]
        
        # Output paths
        # {image_id}_act.mp4 in output root
        dump_video_path = os.path.join(output_root, f"{image_id}_act.mp4")

        if os.path.exists(dump_video_path):
            print(f"Skipping {image_id}: Video already exists at {dump_video_path}")
            continue
        
        # {image_id}/render/%05d.png for render images
        dump_render_dir = os.path.join(output_root, image_id, "render")
        
        # Other dumps required by infer_single
        dump_tmp_dir = os.path.join(output_root, image_id, "tmp")
        dump_image_dir = os.path.join(output_root, image_id, "images")
        
        # Ensure directories exist
        os.makedirs(dump_tmp_dir, exist_ok=True)
        os.makedirs(dump_image_dir, exist_ok=True)
        
        print(f"Processing {image_id} ...")
        
        try:
            # Clear motion dict to avoid memory growth / state issues
            inferrer.motion_dict = {}
            
            # Get shape params
            shape_pose = inferrer.pose_estimator(image_path)
            if shape_pose.ratio <= 0.4:
                print(f"Skipping {image_id}: Body ratio too small ({shape_pose.ratio})")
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
            print(f"Error processing {image_id}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
