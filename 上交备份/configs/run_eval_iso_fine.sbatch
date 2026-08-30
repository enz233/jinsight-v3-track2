#!/bin/bash
#SBATCH --job-name=iso_fine
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_iso_fine_%j.log

# ═══════════════════════════════════════════════════════════════
# iso 细扫(224620 粗扫 0.2/0.3/0.5 三档 Est 全打平 0.9550, 分辨率不够):
#   iso_conf 0.00→0.55 步长 0.05 共 12 档, 看 Est 是否在中间有峰、边际 Fa↔Pd 曲线的形状。
# 实现: eval_endgame.py 已改 --iso_confs(单次前向, 多强度各出一套) -> 12 档成本≈1 档。
# 判定: 任一点 Est > 0.9550 -> 取该档为第 3 发配置; 全平 -> 维持 iso_conf 0.2(效率最高
#       档, 唯一提升 IoU 0.9410, 幻影 Pd 集中在最低置信段)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

COMMON="--root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
  --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
  --models unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
  --threshs 0.05 0.10 0.15 \
  --modes orig h v hv pol ph pv phv"

python frame_unet/eval_endgame.py $COMMON \
    --iso_confs 0.00 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55
