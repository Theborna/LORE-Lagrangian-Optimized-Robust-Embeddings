#!/bin/bash

export CUDA_VISIBLE_DEVICES=4

echo 'Starting lambda network analysis'

# Define experiment name and paths
EXPERIMENT_NAME="analysis_vit-b-32_apgd-k10-d1e-1-mlp-eps4_std"
CHECKPOINT_PATH="/YOUR_ROOT_PATH/checkpoints/ViT-B-32-IMAGENET/ViT-B-32_openai_imagenet_l2_imagenet_ViT-B-apgd-k10-d1e-1-mlp-eps4_9arlN/checkpoints"

# # Run the analysis script
# python3 train/calc_lam_vals.py \
#     --checkpoint ${CHECKPOINT_PATH} \
#     --output "results_lambda/${EXPERIMENT_NAME}.json" \
#     --pretrained openai \
#     --clip_model_name ViT-B-32 \
#     --dataset imagenet \
#     --imagenet_root /mnt/raid10/ak-research-01/ak-research-01/RPO/cache0/cli/robust/ILSVRC/Data/CLS-LOC \
#     --output_normalize False \
#     --norm linf \
#     --eps 4 \
#     --template std \
#     --lambda_net linear_mlp

python3 analysis/analyze_lambda_results.py --input "results_lambda/${EXPERIMENT_NAME}.json" --output_dir results_lambda

echo 'Analysis complete' 