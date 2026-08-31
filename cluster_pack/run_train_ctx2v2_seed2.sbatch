#!/bin/bash
#SBATCH --job-name=ctx2v2_s2
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_ctx2v2_s2_%j.log

# ═══════════════════════════════════════════════════════════════
# 第 2 GPU 可选任务(8-30): 同配方的独立重训。
#   不设 seed -> 随机初始化 + shuffle 天然不同 -> 与 ctx2v2_long 构成两个独立训练,
#   早上可做跨谱系 SWA(SWA[long_ep55+60 + s2_ep55+60])或当独立候选。
#   集群空闲, 2 块卡并行零成本; 若只有 1 卡, 只投 long 即可。
# 产物: output_ctx2v2_s2/unet_ep{1..60}.pt。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2_s2 \
    --epochs 60 --batch_size 32 --base 32 --context 2 \
    --lr 1e-3 --workers 0 --save_every 1 --cache_size 297
