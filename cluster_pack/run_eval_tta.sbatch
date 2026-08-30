#!/bin/bash
#SBATCH --job-name=tta_judge
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_tta_%j.log

# ═══════════════════════════════════════════════════════════════
# TTA 补测(Pass 2 之前因 flip 维度 bug 崩了, 已修: prob 3维 [B,H,W],
#   h->dims[2], v->dims[1]; 输入 4维 的翻转不变)
# 判定: 只看 Est(线上预估)列, 比较 ep20+TTA 8模式 vs ep20 无 TTA(0.9529)。
# 附带测 SWA[20+25+30]+TTA(它 val 打平 ep20 且 IoU 略高 0.9379, 或能托 IoU)。
# 若两者 Est 均未 +0.001 -> 变体全灭, 阶段二回到 ep20 平推保预算。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

COMMON="--root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
  --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
  --models unet_ep20.pt unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
  --threshs 0.01 0.05 0.10 0.15"

# 全 TTA(8 模式概率平均)
echo "===== TTA 8-mode: ep20 / SWA[20+25+30] ====="
python frame_unet/eval_endgame.py $COMMON --modes orig h v hv pol ph pv phv
