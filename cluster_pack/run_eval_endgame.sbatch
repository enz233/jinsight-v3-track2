#!/bin/bash
#SBATCH --job-name=endgame
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=16:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_endgame_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# ═══════════════════════════════════════════════════════════════
# 收官矩阵: SWA x TTA x 低阈值扫描(比赛侧最后杠杆, 全部 eval 侧无训练)
# 脚本: frame_unet/eval_endgame.py(新上传, 与 eval_multi 同建帧逻辑)
# 候选模型: ep20(基线) / SWA[15+20+25] / SWA[20+25+30] / ep25(参照)
# 阈值: 0.1 以下从未扫过(线上 Pd 0.9502 是最弱项), 加 0.15 参照
# 判读: 只看 Est(线上预估)列; 提升 >= 0.001 的 (模型,阈值,TTA) 进候选,
#       8-28 12:00 前用阶段一提交(不计数)实测平台分。
# 注意: 若 TTA 胜出, frame_submit.py 需同步加 TTA(明天上午我来改)。
# ═══════════════════════════════════════════════════════════════

COMMON="--root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
  --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
  --models unet_ep20.pt unet_ep15.pt,unet_ep20.pt,unet_ep25.pt unet_ep20.pt,unet_ep25.pt,unet_ep30.pt unet_ep25.pt \
  --threshs 0.01 0.03 0.05 0.07 0.09 0.10 0.15"

# Pass 1: 无 TTA 基线(单模型 + SWA 候选, 低阈值扫描)
echo "===== Pass 1: no-TTA baseline + SWA x low-threshold sweep ====="
python frame_unet/eval_endgame.py $COMMON --modes orig

# Pass 2: 全 TTA(8 模式概率平均)
echo "===== Pass 2: full TTA (8 modes averaged) ====="
python frame_unet/eval_endgame.py $COMMON --modes orig h v hv pol ph pv phv
