#!/bin/bash
#SBATCH --job-name=submit_density
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_density_%j.log

# ═══════════════════════════════════════════════════════════════
# 密度增强模型提交候选(仅当判读在稀疏域明显胜出才启用):
#   SWA[output_density ep1+ep2+ep3] + TTA 8模式 + thresh 0.10 + 填充 + iso 0.25
#   (224676 被 6h 时限截断在 ep3, 只存了 ep1/2/3, 故 SWA 用这三轮;
#    判读 run_eval_density.sbatch 会同时给 unet_ep3 单权重 —— 谁赢用谁)
# 判读标准: Est@drop0.20 明显 > 冠军 0.9240 且全密度 Est 别崩(<0.003 损) -> 才配花槽。
# 注意: iso_conf 先用 0.25(与冠军一致); 若判读显示密度模型 Fa 特征不同,
#   可先用 eval_endgame --iso_confs 0.00 0.15 0.25 0.35 细扫(单前向)再定。
# 前置: 判读达标 + 服务器额度已刷新 + 剩余槽 ≥1。
# 产物: test-pred-density.zip(31 个扁平 txt, 自检)。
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

echo "== running frame_submit.py (test / SWA[output_density ep1+ep2+ep3] / TTA / 0.10 / fill / iso) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_density/unet_ep1.pt,output_density/unet_ep2.pt,output_density/unet_ep3.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill --tta \
    --iso_conf 0.25 --iso_thresh 0.10 \
    --out_dir test-pred-density

echo "== zipping txts (flat, 勿在 Windows 重打包) =="
rm -f test-pred-density.zip
zip -j test-pred-density.zip test-pred-density/*.txt
n=$(unzip -l test-pred-density.zip | grep -c '\.txt')
echo "== done. submit file: test-pred-density.zip ($n txt files) =="
[ "$n" -eq 31 ] || { echo "ERROR: expected 31 txt, got $n"; exit 1; }
unzip -l test-pred-density.zip | tail -3
