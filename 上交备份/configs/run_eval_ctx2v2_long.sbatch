#!/bin/bash
#SBATCH --job-name=eval_ctx2v2long
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_ctx2v2_long_%j.log

# ═══════════════════════════════════════════════════════════════
# 长训谱系判读(224785 完成, 60 轮, ~4min/轮) —— 对比冠军基线(同口径):
#   冠军(224659) @iso0.25: drop0.00=0.9552 / drop0.20=0.9240 / drop0.40=0.8785; drop0.15 内插≈0.932
# 判据: 长训候选 Est 须"明显"超冠军(据 Pd val→test ~3.5-4x 放大律, 本地 Est 每 +0.001 ≈ 线上 +0.003~0.004)。
#   达标 -> 8-31 上午花 1 槽投长训 SWA; 不达标 -> 3 槽压底, 长训转论文资产。
# 候选(3 组): ep60 单 / SWA[ep50+55+60] / SWA[ep55..60](6成员晚期SWA)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_ctx2v2_long --base 32 --context 2 --pd_scale 0.966 \
    --models unet_ep60.pt unet_ep50.pt,unet_ep55.pt,unet_ep60.pt \
             unet_ep55.pt,unet_ep56.pt,unet_ep57.pt,unet_ep58.pt,unet_ep59.pt,unet_ep60.pt \
    --threshs 0.10 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill --iso_confs 0.00 0.15 0.25 0.35 \
    --drop_rates 0.00 0.15 0.20
