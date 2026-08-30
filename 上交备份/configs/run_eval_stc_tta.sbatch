#!/bin/bash
#SBATCH --job-name=stc_tta
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_stc_tta_%j.log

# ═══════════════════════════════════════════════════════════════
# STC 彩票: 17 配置唯一正值信号(stc25=0.967, +0.001)从未叠加过赢家机制(SWA+TTA)。
#   stc25 单模型 + TTA; SWA[stc ep20+ep25+ep30] + TTA —— 与 ctx2v2 SWA 同族类比。
# 判定: 只看 Est 列。任一变体 Est >= 0.9546(SWA[b32]+TTA 已兑现值) -> 值得掷 1 发;
#       stc25+TTA 应落在 ~0.9535(ep20+TTA 实测), 若 SWA[stc]+TTA 更高 -> 优先 SWA 变体。
# 零训练, 只用 output_stc/ 现成 ckpt。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_stc --base 32 --context 2 --pd_scale 0.966 \
    --models unet_ep25.pt unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
    --threshs 0.05 0.10 0.15 \
    --modes orig h v hv pol ph pv phv
