#!/bin/bash
#SBATCH --job-name=iso_judge
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_iso_%j.log

# ═══════════════════════════════════════════════════════════════
# 时序孤立抑制判定(砍 Fa 轴, 排行榜差距第一大来源)。
# 背景: 榜首 Fa 3.89e-06 < 我们 test Fa 6.96e-06 < 我们 val Fa 4.29e-06。
#       test 重尾密集序列(test_022/023/008/028=72%事件)是 FP 发生器。
#       孤立单帧低置信检测大概率是噪声; 运动目标跨 bin 持续, 不受影响。
# 配置: 冠军 SWA[b32 20+25+30]+TTA 8模式 + 孤立抑制, iso_thresh=0.10(孤立判定目标线)。
# 判定: 只看 Est。iso_conf 某档 Est > 无抑制冠军(0.9546) -> 明天掷 1 发;
#       否则抑制无效, 回到纯 0.15 阈值选项(val 0.9548 已在手, 不需判定)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

COMMON="--root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
  --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
  --models unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
  --threshs 0.05 0.10 0.15 \
  --modes orig h v hv pol ph pv phv"

for C in 0.2 0.3 0.5; do
  echo "===== iso_conf=${C} ====="
  python frame_unet/eval_endgame.py $COMMON --iso_conf ${C} --iso_thresh 0.10
done
