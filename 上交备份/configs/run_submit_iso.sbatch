#!/bin/bash
#SBATCH --job-name=submit_iso
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_iso_%j.log

# ═══════════════════════════════════════════════════════════════
# 阶段二第 3 发候选: SWA[ep20+ep25+ep30] + TTA 8模式 + thresh 0.10 + 时序孤立抑制
#   (--iso_conf 0.25 --iso_thresh 0.10, 在时序填充之后作用于 p_avg, 与 eval_endgame 同序)
# 依据(val 判定 224625 细扫): iso=0.25 @0.10 Est 0.9552 为 12 档峰值(粗扫 0.2/0.3/0.5
#   全平 0.9550, 0.05 步长才捞到 0.25 峰); IoU 0.9413 全表最高 + Fa 3.78e-06 砍 12%
#   (低于榜首), 正对 #1 两大差距轴(Fa +0.0087 / IoU +0.0049); Pd 只多花 0.0015。
# 前置: frame_submit.py 需同步集群版(--iso_conf/--iso_thresh + isolate_suppress)。
# 产物: test-pred-swa-tta-iso.zip
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

set -euo pipefail   # 任一步失败立即退出, 不再静默产出坏 zip

if [ ! -d EV-UAV-dataset/test ]; then
    echo "== extracting test.zip -> EV-UAV-dataset/test/ =="
    mkdir -p EV-UAV-dataset/test
    unzip -o test.zip -d EV-UAV-dataset/test/
fi

echo "== running frame_submit.py (test / SWA[ep20+ep25+ep30] / TTA 8-mode / thresh 0.10 / fill / iso_conf=0.25) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_ctx2v2/unet_ep20.pt,output_ctx2v2/unet_ep25.pt,output_ctx2v2/unet_ep30.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill --tta \
    --iso_conf 0.25 --iso_thresh 0.10 \
    --out_dir test-pred-swa-tta-iso

echo "== zipping txts (flat, 勿在 Windows 重打包) =="
rm -f test-pred-swa-tta-iso.zip
zip -j test-pred-swa-tta-iso.zip test-pred-swa-tta-iso/*.txt
n=$(unzip -l test-pred-swa-tta-iso.zip | grep -c '\.txt')
echo "== done. submit file: test-pred-swa-tta-iso.zip ($n txt files) =="
[ "$n" -eq 31 ] || { echo "ERROR: expected 31 txt, got $n"; exit 1; }
unzip -l test-pred-swa-tta-iso.zip | tail -3
