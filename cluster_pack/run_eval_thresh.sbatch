#!/bin/bash
#SBATCH --job-name=eval_thr
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_thr_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# A+1 阈值敏感性诊断: 区分"空间塌方"(低阈也低) vs "欠置信输出"(低阈回升)
# 只评 a2_ep25(近细远粗峰值), 3 个阈值。IoU 在 0.02 显著回升 => 校准问题, 0.10 的对比有偏;
# IoU 仍 ~0.65 左右 => 表示层空间塌方为真, 决策树 CUT 坐实。
for TH in 0.10 0.05 0.02; do
  echo "===== THRESH $TH ====="
  python frame_unet/compare_ckpts.py \
      --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
      --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
      --base 32 --thresh $TH --context 2 --pd_scale 0.966 \
      --bin_ms 5 --hier a2 \
      --ckpts "out_a2/unet_ep25.pt" \
      --names "a2_ep25"
done
