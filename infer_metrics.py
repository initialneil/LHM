import os
import sys
import json
import argparse
import numpy as np
import torch
import cv2
import warnings
from tqdm import tqdm
from prettytable import PrettyTable
import shutil

# Suppress warnings
warnings.filterwarnings("ignore")

# Add current directory to path
sys.path.append(os.getcwd())

# Import metric tools
try:
    from tools.metrics.compute_psnr import psnr_compute
    from tools.metrics.compute_metric_ssim_lipis import EvalDataset, ssim, lpips
    from tools.metrics.compute_facesimilarity import crop_face_image, gray_resize_for_identity, id_face_net, get_image_paths_current_dir
    import torch.nn.functional as F
    from torchvision import transforms
except ImportError as e:
    print(f"Error importing metric tools: {e}")
    print("Please ensure you are in the root directory and 'tools' module is available.")
    sys.exit(1)

def calc_face_sim(pred_dir, ref_img_path):
    if not os.path.exists(ref_img_path):
        return None
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Process Ref Image
    try:
        ref_head = crop_face_image(ref_img_path)
        to_tensor = transforms.ToTensor()
        ref_head_t = to_tensor(ref_head).unsqueeze(0).to(device)
        ref_tensor = gray_resize_for_identity(ref_head_t)
        ref_feat = id_face_net(ref_tensor).detach()
    except Exception as e:
        # print(f"Face crop failed for reference: {e}")
        return None
    
    # Process Pred Images
    pred_imgs = get_image_paths_current_dir(pred_dir)
    losses = []
    
    for p_path in pred_imgs:
        try:
            p_img = crop_face_image(p_path)
            p_t = to_tensor(p_img).unsqueeze(0).to(device)
            p_tensor = gray_resize_for_identity(p_t)
            p_feat = id_face_net(p_tensor).detach()
            
            loss = F.l1_loss(p_feat, ref_feat)
            losses.append(loss.item())
        except:
            continue
            
    if not losses:
        return None
    
    return min(losses)

def calculate_metrics_for_shot(gt_dir, pred_dir, ref_img_path, metrics_to_compute=None):
    metrics = {}
    
    if not os.path.exists(pred_dir):
        return None
        
    imgs = [f for f in os.listdir(pred_dir) if f.lower().endswith(('.png', '.jpg'))]
    if not imgs:
        return None

    # Default to all if not specified
    if metrics_to_compute is None:
        metrics_to_compute = ['psnr', 'ssim', 'lpips', 'face_similarity']

    # 1. PSNR
    if 'psnr' in metrics_to_compute:
        try:
            p = psnr_compute(gt_dir, pred_dir, mask_data=None, pad=False)
            metrics['psnr'] = float(p)
        except Exception as e:
            print(f"Error computing PSNR: {e}")
            metrics['psnr'] = 0.0

    # 2. SSIM / LPIPS
    if 'ssim' in metrics_to_compute or 'lpips' in metrics_to_compute:
        try:
            # Determine height from first pred image
            sample_img_path = os.path.join(pred_dir, imgs[0])
            sample_img = cv2.imread(sample_img_path)
            if sample_img is None:
                raise ValueError(f"Could not read image {sample_img_path}")
            h, w, _ = sample_img.shape
            
            dataset = EvalDataset(gt_dir, pred_dir, height=h)
            if len(dataset) == 0:
                if 'ssim' in metrics_to_compute: metrics['ssim'] = 0.0
                if 'lpips' in metrics_to_compute: metrics['lpips'] = 0.0
            else:
                dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, num_workers=0)
                
                if 'ssim' in metrics_to_compute:
                    s = ssim(dataloader).item()
                    metrics['ssim'] = float(s)
                
                if 'lpips' in metrics_to_compute:
                    l = lpips(dataloader).item()
                    metrics['lpips'] = float(l)
        except Exception as e:
            print(f"Error computing SSIM/LPIPS: {e}")
            if 'ssim' in metrics_to_compute: metrics['ssim'] = 0.0
            if 'lpips' in metrics_to_compute: metrics['lpips'] = 0.0

    # 3. Face Similarity
    if 'face_similarity' in metrics_to_compute:
        try:
            fs = calc_face_sim(pred_dir, ref_img_path)
            if fs is not None:
                metrics['face_similarity'] = float(fs)
            else:
                metrics['face_similarity'] = None
        except Exception as e:
            print(f"Error computing FaceSim: {e}")
            metrics['face_similarity'] = None
        
    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=str, default="/home/szj/Playground/downloads/GUAVA/outputs/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act")
    parser.add_argument("--render_dir", type=str, required=True, help="Root path for the rendering method")
    parser.add_argument("--method_name", type=str, required=True, help="Name of the method")
    parser.add_argument("--ref_root", type=str, default="/home/szj/EHM-X/ref_images")
    parser.add_argument("--save_root", type=str, default="/home/szj/EHM-X/outputs")
    parser.add_argument("--overwrite", nargs='+', default=[], help="Metrics to overwrite (can be 'all')")
    
    args = parser.parse_args()
    
    # Handle overwrite all
    all_metrics = ['psnr', 'ssim', 'lpips', 'face_similarity']
    if 'all' in args.overwrite:
        args.overwrite = all_metrics
    else:
        # Validate
        for m in args.overwrite:
            if m not in all_metrics:
                print(f"Warning: Unknown metric '{m}' in overwrite list. Checking others.")
    
    # Method definitions
    methods = [
        {
            "name": args.method_name,
            "root": args.render_dir,
            "path_template": os.path.join(args.render_dir, "{video}", "{shot}", "render")
        }
    ]
    
    if not os.path.exists(args.gt_dir):
        print(f"GT dir not found: {args.gt_dir}")
        return

    # Find videos and shots
    tasks = []
    
    video_dirs = sorted([d for d in os.listdir(args.gt_dir) if os.path.isdir(os.path.join(args.gt_dir, d))])
    
    print("Scanning dataset...")
    for video in video_dirs:
        video_path = os.path.join(args.gt_dir, video)
        shot_dirs = sorted([d for d in os.listdir(video_path) if os.path.isdir(os.path.join(video_path, d))])
        
        for shot in shot_dirs:
            # Check gt, and potentially with _raw suffix or without, to be robust
            possible_gt_dirs = [os.path.join(video_path, shot, "gt")]
            # Also check if the script is running in a context where "gt" is not found, maybe "gt" is in a different structure
            # But based on user request "check for not add _raw if not found", implies checking alternative without _raw if defaults to with _raw
            # Since we default to "gt" (no _raw), maybe the user has "gt_raw"? 
            # Or maybe the user implies the *tools* implicitly added _raw (they don't).
            # We'll just check existence.
            
            gt_dir = None
            candidate_gts = ["gt", "gt_raw"]
            for cand in candidate_gts:
                d = os.path.join(video_path, shot, cand)
                if os.path.exists(d) and any(f.lower().endswith(('.png', '.jpg')) for f in os.listdir(d)):
                    gt_dir = d
                    break
            
            if gt_dir:
                tasks.append({
                    "video": video,
                    "shot": shot,
                    "gt_dir": gt_dir
                })
                
    print(f"Found {len(tasks)} valid shots.")
    
    # Results aggregation
    agg_results = {m["name"]: {"psnr": [], "ssim": [], "lpips": [], "face_similarity": []} for m in methods}
    detailed_results = {m["name"]: [] for m in methods}
    
    for task in tqdm(tasks):
        video = task["video"]
        shot = task["shot"]
        gt_dir = task["gt_dir"]
        ref_img_path = os.path.join(args.ref_root, f"{video}_ref.png")
        
        for method in methods:
            pred_dir = method["path_template"].format(video=video, shot=shot)
            
            # Check render dir exists
            if not os.path.exists(pred_dir):
                # print(f"Missing render for {method['name']}: {pred_dir}")
                continue
                
            json_save_path = os.path.join(os.path.dirname(pred_dir), "metrics", f"{shot}.json")
            
            existing_metrics = {}
            if os.path.exists(json_save_path):
                try:
                    with open(json_save_path, 'r') as f:
                        existing_metrics = json.load(f)
                except:
                    existing_metrics = {}
            
            # Determine what to run
            to_compute = []
            all_possible = ['psnr', 'ssim', 'lpips', 'face_similarity']
            
            for m in all_possible:
                if m in args.overwrite:
                    to_compute.append(m)
                elif m not in existing_metrics:
                    to_compute.append(m)
                    
            if not to_compute:
                metrics = existing_metrics
            else:
                new_metrics = calculate_metrics_for_shot(gt_dir, pred_dir, ref_img_path, metrics_to_compute=to_compute)
                if new_metrics:
                    metrics = {**existing_metrics, **new_metrics}
                else:
                    metrics = existing_metrics
            
            if metrics:
                # Save per-shot
                os.makedirs(os.path.dirname(json_save_path), exist_ok=True)
                with open(json_save_path, 'w') as f:
                    json.dump(metrics, f, indent=2)
                
                # Aggregate
                for k, v in metrics.items():
                    if v is not None and k in agg_results[method["name"]]:
                        agg_results[method["name"]][k].append(v)
                
                # Store detail
                m_det = metrics.copy()
                m_det["video"] = video
                m_det["shot"] = shot
                detailed_results[method["name"]].append(m_det)
    
    # Generate Report
    os.makedirs(args.save_root, exist_ok=True)
    
    for method_name, results in agg_results.items():
        summary = {}
        msg_rows = []
        for metric, values in results.items():
            if values:
                mean_val = np.mean(values)
                summary[metric] = mean_val
                msg_rows.append(f"{metric}: {mean_val:.4f}")
            else:
                summary[metric] = "N/A"
                msg_rows.append(f"{metric}: N/A")
        
        print(f"--- {method_name} ---")
        print(" | ".join(msg_rows))
        
        # Save summary markdown
        md_path = os.path.join(args.save_root, f"{method_name}.md")
        with open(md_path, 'w') as f:
            f.write(f"# Metrics Summary for {method_name}\n\n")
            f.write(f"**Videos Processed:** {len(tasks)}\n\n")
            
            t = PrettyTable()
            t.field_names = ["Metric", "Mean"]
            for k, v in summary.items():
                val = f"{v:.4f}" if isinstance(v, float) else str(v)
                t.add_row([k, val])
            
            f.write(t.get_string())
            f.write("\n")
            
            # Detailed Table
            f.write("\n## Per-Shot Detailed Metrics\n")
            dt = PrettyTable()
            dt.field_names = ["Video", "Shot", "PSNR", "SSIM", "LPIPS", "FaceSim"]
            
            # Sort
            current_details = detailed_results[method_name]
            current_details.sort(key=lambda x: (x.get('video',''), x.get('shot','')))
            
            for d in current_details:
                row = [d.get('video',''), d.get('shot','')]
                for k in ["psnr", "ssim", "lpips", "face_similarity"]:
                    val = d.get(k)
                    if val is None:
                        row.append("-")
                    else:
                        row.append(f"{val:.4f}" if isinstance(val, float) else str(val))
                dt.add_row(row)
                
            f.write(dt.get_string())
            f.write("\n")

if __name__ == "__main__":
    main()
