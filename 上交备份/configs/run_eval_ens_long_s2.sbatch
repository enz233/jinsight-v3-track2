#!/bin/bash
#SBATCH --job-name=eval_ens
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:30:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_ens_long_s2_%j.log

# ═══════════════════════════════════════════════════════════════
# 输出空间集成判读 ENS[long_ep60 + s2_ep60](8-31 上午, 最后一发候选):
#   224865 已证: 权重级跨 seed 平均死(不同盆地 -> 死模型全 0)。
#   正确合并独立模型 = 概率图平均(与 TTA 同级): (2成员 x 8TTA模式) 全平均。
#   对治: 单模型过拟合 -> test 欠检测(Pd 线上掉到 0.9314); 集成降方差。
# 对比基准: s2_ep60 单 0.9576/0.9364(本判读另开单成员即可, 见 224865)。
# 判据: ENS 在 drop0.00/0.15 的 Est > s2 单(0.9576/0.9364) 且 Pd 不降 -> 集成赢, 投最后一发。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

set -euo pipefail

python frame_unet/eval_ens.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_merge --base 32 --context 2 \
    --models long_ep60.pt s2_ep60.pt \
    --threshs 0.10 0.12 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill --iso_confs 0.00 0.25 \
    --drop_rates 0.00 0.15 0.20
