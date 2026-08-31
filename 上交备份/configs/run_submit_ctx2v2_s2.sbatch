#!/bin/bash
#SBATCH --job-name=submit_s2
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_ctx2v2_s2_%j.log

# ═══════════════════════════════════════════════════════════════
# 长训谱系第 2 发(8-31 上午, 224865 判读): s2_ep60 单权重
#   224865 跨谱系判读: SWA 技术性失败(全 0), 但单模型对比已分胜负:
#   s2_ep60 @off: drop0.00 Est 0.9576 (长训 0.9561, +0.0015)
#                 drop0.15 Est 0.9364 (长训 0.9355, +0.0009, test 代理行也赢)
#   IoU 0.9461 (+0.0028 vs 长训 0.9433), Pd 0.9902 (微降 0.0003), Fa 4.10e-6 (更低)
#   -> s2 是独立 seed 的真实结构增益, 非 tuning 幻影。平台取 best, 零下沿。
# 配置: 与 submit_4 完全一致(iso OFF!): thresh 0.10 + TTA 8模式 + 时序填充。
# 产物: test-pred-s2.zip (31 扁平 txt, 自检 31 个)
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

echo "== running frame_submit.py (test / s2_unet_ep60 / TTA 8-mode / 0.10 / fill / no iso) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_ctx2v2_s2/unet_ep60.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill --tta \
    --out_dir test-pred-s2

echo "== zipping txts (flat, 勿在 Windows 重打包) =="
rm -f test-pred-s2.zip
zip -j test-pred-s2.zip test-pred-s2/*.txt
n=$(unzip -l test-pred-s2.zip | grep -c '\.txt')
echo "== done. submit file: test-pred-s2.zip ($n txt files) =="
[ "$n" -eq 31 ] || { echo "ERROR: expected 31 txt, got $n"; exit 1; }
unzip -l test-pred-s2.zip | tail -3
