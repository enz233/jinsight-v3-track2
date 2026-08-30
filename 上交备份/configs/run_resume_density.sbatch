#!/bin/bash
#SBATCH --job-name=density_resume
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_density_resume_%j.log

# ═══════════════════════════════════════════════════════════════
# 密度增强续训(仅当 224750 判读显示方向有效但 ep3 未饱和才启用):
#   从 ckpt_ep3.pt 无缝续训(带 optimizer/scheduler/epoch 的完整 checkpoint),
#   续 4 轮(到 ep7), 3 目录混训下 4 轮 ≈ 全密度 12 轮的体量。
# 依据: 224676 被 6h 时限截断在 ep3(设计 5ep+), loss 0.0277→0.0270 仍在微降。
# 注意: 3 目录 ConcatDataset 每轮遍历 3×99 序列, ~2h/轮(224676 实测) ->
#       续 4 轮需 ~8h > 6h 时限, 会再被截。所以这里续 2 轮(ep5, ~4-5h),
#       判读若显示 ep5 仍涨, 再挂第二轮续(ep7)。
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
    --lr 3e-4 --workers 0 --save_every 1 --cache_size 99
