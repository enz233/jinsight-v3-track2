#!/bin/bash
#SBATCH --job-name=eval_crossswa
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:30:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_cross_swa_%j.log

# ═══════════════════════════════════════════════════════════════
# 跨谱系 SWA 判读(8-31 上午, 最后一发候选):
#   背景: 长训 ep60 线上 0.9367(rank14)。Pd 0.9314 是短板, 但阈值扫表显示
#   val Pd 饱和(0.99), 阈值非杠杆 -> 线上 Pd 掉是单模型过拟合泛化, 不是阈值。
#   对策: 长训(224785)与 seed2(224786)是两个独立 60 轮训练, 独立误差,
#   SWA[long_ep60 + s2_ep60] 应更稳健(对治过拟合)。
#   同场对比: long_ep60 / s2_ep60 / 跨谱系SWA, thresh 0.10 + TTA8模式 + fill,
#   iso off 与 0.25 两档(线上短板是 Pd, 若 SWA 已更稳则不开 iso)。
# 判据: 跨谱系 SWA 在 drop0.00/0.15 的 Est 明显 > 单 long_ep60 且 Pd 不降 -> 花第 2 槽。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

set -euo pipefail

# 跨谱系 SWA 需要两个目录的权重 -> 合并到 output_merge
mkdir -p output_merge
cp output_ctx2v2_long/unet_ep60.pt output_merge/long_ep60.pt
cp output_ctx2v2_s2/unet_ep60.pt  output_merge/s2_ep60.pt

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_merge --base 32 --context 2 --pd_scale 0.966 \
    --models long_ep60.pt s2_ep60.pt long_ep60.pt,s2_ep60.pt \
    --threshs 0.10 0.12 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill --iso_confs 0.00 0.25 \
    --drop_rates 0.00 0.15 0.20
