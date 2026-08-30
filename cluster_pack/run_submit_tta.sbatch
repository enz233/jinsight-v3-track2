#!/bin/bash
#SBATCH --job-name=submit_tta
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_tta_%j.log

# ═══════════════════════════════════════════════════════════════
# 阶段二第 2 发候选: SWA[ep20+ep25+ep30] + TTA(8 模式 h/v/pol 概率平均) + thresh 0.10
#   + 时序填充 (--model_path 逗号分隔 -> frame_submit.py 内在线 SWA 平均)
# 前提(协议): TTA 判定(224590) Est 0.9546 >= +0.001 已过; 发前跑 run_eval_tta_fill
#   确认填充与该组合非负交互(负则删掉本作业里 --temporal_fill 再发)。
# 依据: val SWA+TTA IoU 0.9369->0.9406(+0.0037), 正对阶段二 test 短板 IoU(0.9002)。
# 产物: test-pred-swa-tta-tf.zip
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

if [ ! -d EV-UAV-dataset/test ]; then
    echo "== extracting test.zip -> EV-UAV-dataset/test/ =="
    mkdir -p EV-UAV-dataset/test
    unzip -o test.zip -d EV-UAV-dataset/test/
fi

echo "== running frame_submit.py (test / SWA[ep20+ep25+ep30] / TTA 8-mode / thresh 0.10 / temporal_fill) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_ctx2v2/unet_ep20.pt,output_ctx2v2/unet_ep25.pt,output_ctx2v2/unet_ep30.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill --tta \
    --out_dir test-pred-swa-tta-tf

echo "== zipping txts (flat) =="
rm -f test-pred-swa-tta-tf.zip
zip -j test-pred-swa-tta-tf.zip test-pred-swa-tta-tf/*.txt
echo "== done. submit file: test-pred-swa-tta-tf.zip =="
unzip -l test-pred-swa-tta-tf.zip | tail -3
