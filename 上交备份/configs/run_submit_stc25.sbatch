#!/bin/bash
#SBATCH --job-name=submit_stc25
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_stc25_%j.log

# ═══════════════════════════════════════════════════════════════
# 阶段二第 2 发候选: stc25(STC loss 单输出版, output_stc/unet_ep25.pt)
# 与 submit_1 完全同管线(thresh 0.10 + 时序填充 + ctx2v2 表示), 只换权重 -> 对比干净。
# 依据: 17 配置统一评测 stc25 local 0.967(打平 ctx2v2 0.966, +0.001 噪声级, 单run无seed);
#       作战计划 L4 预留至多 1 次平台实测。期望 ~0.928 打平, 低概率反超。
# 产物: test-pred-stc25-tf.zip
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

if [ ! -d EV-UAV-dataset/test ]; then
    echo "== extracting test.zip -> EV-UAV-dataset/test/ =="
    mkdir -p EV-UAV-dataset/test
    unzip -o test.zip -d EV-UAV-dataset/test/
fi

echo "== running frame_submit.py (test / stc25 / thresh 0.10 / temporal_fill) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_stc/unet_ep25.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill \
    --out_dir test-pred-stc25-tf

echo "== zipping txts (flat) =="
rm -f test-pred-stc25-tf.zip
zip -j test-pred-stc25-tf.zip test-pred-stc25-tf/*.txt
echo "== done. submit file: test-pred-stc25-tf.zip =="
unzip -l test-pred-stc25-tf.zip | tail -3
