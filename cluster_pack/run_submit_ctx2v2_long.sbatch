#!/bin/bash
#SBATCH --job-name=submit_long
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_ctx2v2_long_%j.log

# ═══════════════════════════════════════════════════════════════
# 长训谱系提交(224826 判读已达标, 花 1 槽):
#   配置: unet_ep60.pt 单权重(224826: SWA 无增益, ep60 单 0.9561 赢)
#         + TTA 8模式 + thresh 0.10(待 224831 细扫确认) + 时序填充
#   ⚠️ 不开 iso! 冠军 submit_3 已证: iso0.25 val +0.0006 -> 线上 -0.0003
#      (Pd 代价 test 放大 4.3x, Fa 收益不转移)。224826 里 iso 档的更高 val 是幻影增益。
#   真正转移的赢面是模型本身: Pd 0.9905(+0.0026 vs 冠军, ~4x 放大) + IoU 0.9433(+0.0027)。
# 阈值: 若 224831 细扫显示 ep60@iso-off 下最优 thresh != 0.10, 改下面 --thresh。
# 前置: frame_submit.py 集群版已含 TTA/fill。产物: test-pred-long.zip(31 扁平 txt, 自检)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

set -euo pipefail

if [ ! -d EV-UAV-dataset/test ]; then
    echo "== extracting test.zip -> EV-UAV-dataset/test/ =="
    mkdir -p EV-UAV-dataset/test
    unzip -o test.zip -d EV-UAV-dataset/test/
fi

echo "== running frame_submit.py (test / unet_ep60 / TTA 8-mode / 0.10 / fill / no iso) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_ctx2v2_long/unet_ep60.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill --tta \
    --out_dir test-pred-long

echo "== zipping txts (flat, 勿在 Windows 重打包) =="
rm -f test-pred-long.zip
zip -j test-pred-long.zip test-pred-long/*.txt
n=$(unzip -l test-pred-long.zip | grep -c '\.txt')
echo "== done. submit file: test-pred-long.zip ($n txt files) =="
[ "$n" -eq 31 ] || { echo "ERROR: expected 31 txt, got $n"; exit 1; }
unzip -l test-pred-long.zip | tail -3
