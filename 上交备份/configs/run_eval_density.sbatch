#!/bin/bash
#SBATCH --job-name=density_judge
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_density_%j.log

# ═══════════════════════════════════════════════════════════════
# 密度增强模型的稀疏域判读(与冠军同口径对比, 224659):
#   - drop=0.00 行: 全密度 sanity(冠军 0.9552, 别崩 <0.003 损)
#   - drop=0.15/0.20 行: 有效 test 稀疏(冠军 ~0.951@15 / 0.9240@20), 主判据 —— 密度模型须明显优于
#   - drop=0.40 行: 鲁棒性边(冠军 0.8785), 应显著抬升
# 判定达标才配花 8-30 第 2 槽 / 8-31 第 1 槽; 不达标 -> 保 3 槽压底, 训练侧彻底封盘。
# ⚠️ 224676 被 6h 时限截断在 ep3(07:19), 只存了 ep1/2/3 —— 判读这两个候选:
#   unet_ep3(单, 最后一轮) 和 SWA[ep1+ep2+ep3](微调轮次组合)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_density --base 32 --context 2 --pd_scale 0.966 \
    --models unet_ep3.pt unet_ep1.pt,unet_ep2.pt,unet_ep3.pt \
    --threshs 0.10 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill \
    --iso_confs 0.00 0.15 0.25 0.35 \
    --drop_rates 0.00 0.15 0.20 0.40
