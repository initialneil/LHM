#!/bin/bash

GUAVA_ROOT="/home/szj/Playground/downloads/GUAVA/outputs"

# # Render 1: v4.4a_cnn_1024
# python infer_metrics.py \
#     --gt_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act \
#     --render_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act \
#     --method_name v4.4a_cnn_1024 \
#     # --overwrite all

# # Render 2: lhm
# python infer_metrics.py \
#     --gt_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/lhmtrack_black/render_self_act \
#     --render_dir /home/szj/EHM-X/outputs/lhm-black \
#     --method_name lhm \
#     # --overwrite face_similarity

# # GUAVA:
# python infer_metrics.py \
#     --render_dir $GUAVA_ROOT/guava/lhmtrack_black/render_self_act \
#     --method_name guava \

# # Ablation: midattn 64, 32
# python infer_metrics.py \
#     --render_dir $GUAVA_ROOT/train_v1.0.0-midattnv3.1_cnn/lhmtrack_black/render_self_act \
#     --method_name midattnv3.1_cnn \
#     --overwrite all

# # Ablation: posattn_cnn only bottleneck 4
# python infer_metrics.py \
#     --render_dir $GUAVA_ROOT/train_v1.0.0-posattn_cnn/lhmtrack_black/render_self_act \
#     --method_name posattn_cnn \
#     --overwrite all

# # Ablation: perchead_decoder_cnn_loss transformer only
# python infer_metrics.py \
#     --render_dir $GUAVA_ROOT/train_v1.0.0-perchead_decoder_cnn_loss/lhmtrack_black/render_self_act \
#     --method_name perchead_decoder_cnn_loss \
#     --overwrite all

# # # Ablation: v4.4a_cnn_1024 skip pshuman
# # python infer_metrics.py \
# #     --render_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024_skip_pshuman/lhmtrack_black/render_self_act \
# #     --method_name midattnv4.4a_cnn_1024_skip_pshuman \

# # Ablation: v4.1_cnn no alpha
# python infer_metrics.py \
#     --render_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.1_cnn/lhmtrack_black/render_self_act \
#     --method_name midattnv4.1_cnn \
#     --overwrite all

# # Ablation: v4.1_stl post-processing styleunet
# python infer_metrics.py \
#     --render_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.1_stl/lhmtrack_black/render_self_act \
#     --method_name midattnv4.1_stl \
#     # --overwrite all
    


# fashion
python infer_metrics.py \
    --gt_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/fashion_black/render_self_act \
    --render_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/fashion_black/render_self_act \
    --method_name fashion_v4.4a_cnn_1024 \
    # --overwrite all
    

# fashion
python infer_metrics.py \
    --gt_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/fashion_black/render_self_act \
    --render_dir $GUAVA_ROOT/guava/fashion_black/render_self_act \
    --method_name fashion_guava \
    # --overwrite all
    


# fashion
python infer_metrics.py \
    --gt_dir $GUAVA_ROOT/train_v1.0.0-midattnv4.4a_cnn_1024/fashion_black/render_self_act \
    --render_dir /home/szj/EHM-X/outputs/fashion-black/ \
    --method_name fashion_lhm \
    # --overwrite all
    


