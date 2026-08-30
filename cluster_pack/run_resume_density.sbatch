#!/bin/bash
#SBATCH --job-name=density_resume
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_density_resume_%j.log

# ═══════════════════════════════════════════════════════════════
# 密度增强续训(仅当 224750 判读显示方向有效但 ep3 未饱和才启用):
#   从 ckpt_ep3.pt 无缝续训(带 optimizer/scheduler/epoch 的完整 checkpoint)。
# 速度修正(8-30 sacct 证据): 224676 ReqMem 3.81G/MaxRSS 3.88G —— 没有内存瓶颈,
#   慢(2h/轮)的根因是 cache_size=99 装不下 3×99=297 序列 -> 每轮大量重新读盘(IO)。
#   修正: cache_size=297 全命中(297 序列 × 86MB ≈ 25.6GB, 节点内存 500G+ 余量充足),
#   每轮应从 ~2h 回落到 ~15min -> 6h 时限能跑完 5ep+。
# 注意: 3 目录混训下 epochs 语义 = 每目录轮数(见 train_frame.py 注释 30ep->10ep)。
# 前置: 224750 判读达标方向 + ckpt_ep3.pt 存在(完整 checkpoint, 非纯权重)。
# 产物: output_density/unet_ep4.pt unet_ep5.pt + ckpt_ep4/5.pt
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --drop_dirs /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr15 \
                 /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr30 \
    --resume /public/home/gaojie007/tep_26summer_/output_density/ckpt_ep3.pt \
    --save_dir /public/home/gaojie007/tep_26summer_/output_density \
    --epochs 5 --batch_size 16 --base 32 --context 2 \
    --lr 3e-4 --workers 0 --save_every 1 --cache_size 297
