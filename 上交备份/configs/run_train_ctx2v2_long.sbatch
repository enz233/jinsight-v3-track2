#!/bin/bash
#SBATCH --job-name=ctx2v2_long
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_ctx2v2_long_%j.log

# ═══════════════════════════════════════════════════════════════
# 冠军(0.9344)的正确长训版 —— 训练侧最后一张未打的牌(8-30):
#   冠军 ctx2v2 = 30轮 cosine(T_max=30), 24min/轮, LR 衰减过快, 疑未完全收敛。
#   本脚本: 同配方(base32/context2/50ms/普通损失) + batch 32(STC 已证明集群可跑)
#            + cache_size 297(单目录 99 序列全命中) + 60轮 cosine(T_max=60, 标准长训)。
#   60ep × ~12min ≈ 12h, 塞 14h 窗口。save_every 1 → 早上任意选 SWA 成员。
# 前置: EV-UAV-frames 在集群(冠军同款)。产物: output_ctx2v2_long/unet_ep{1..60}.pt。
# 早间判读: eval_endgame 单前向 TTA8模式+fill+iso0.25, 对比 SWA[ep50+55+60]/ep60/冠军。
#   只当明显更优(据 Pd val→test ~3.5-4x 放大律)才花 1 槽; 否则 3 槽照旧压底。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2_long \
    --epochs 60 --batch_size 32 --base 32 --context 2 \
    --lr 1e-3 --workers 0 --save_every 1 --cache_size 297
