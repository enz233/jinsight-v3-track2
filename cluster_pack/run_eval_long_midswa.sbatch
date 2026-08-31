#!/bin/bash
#SBATCH --job-name=eval_longmid
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:30:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_long_midswa_%j.log

# ═══════════════════════════════════════════════════════════════
# 长训谱系"冠军配方"SWA[ep20+ep25+ep30](8-31 上午, 与跨谱系并行备选):
#   机制: 冠军线上 Pd 0.9388 高的原因 = SWA[ep20+25+30] 取训练中段(LR 活跃)权重,
#   误差不完全相关 -> 平均软化 + 抵消, test 泛化好。同向 SWA 不是不行,
#   是 224826 测的收敛末期(ep50-60, LR≈0)已塌进同一极小点 -> 0.9557 输给单 ep60。
#   长训是 60 轮, 它的 ep20/25/30 同样是中段(LR 活跃) -> 冠军配方的直系移植,
#   且出身更长的训练线。
#   同场对比: long_ep60(基准) / long_SWA[ep20+ep25+ep30] / long_SWA[ep25+ep30+ep35]。
# 判据: mid-SWA 的 drop0.00/0.15 Est > 单 long_ep60 且 Pd 不降 -> 与跨谱线 SWA 比胜者花第2槽。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

set -euo pipefail

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_ctx2v2_long --base 32 --context 2 --pd_scale 0.966 \
    --models unet_ep60.pt \
             unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
             unet_ep25.pt,unet_ep30.pt,unet_ep35.pt \
    --threshs 0.10 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill --iso_confs 0.00 0.25 \
    --drop_rates 0.00 0.15 0.20
