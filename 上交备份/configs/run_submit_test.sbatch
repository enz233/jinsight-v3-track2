#!/bin/bash
#SBATCH --job-name=submit_test
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_submit_test_%j.log

# ═══════════════════════════════════════════════════════════════
# 阶段二保底提交推理: test npz -> 逐事件 txt(x y t p label) -> 平铺 zip
# 前置: ① test.zip 上传到本目录(平台 DOWNLOADS 下载的那个)
#       ② frame_unet/frame_submit.py 已同步(带 --split test / --temporal_fill)
# 配置: ctx2v2 ep20 + thresh 0.10 + 时序填充 = 保底链路(线上实测 0.9529)
# 产物: test-pred-ctx2v2-ep20-tf.zip(直接提交 Codabench 即可)
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 1) 解压 test(幂等: 已存在则跳过)
if [ ! -d EV-UAV-dataset/test ]; then
    echo "== extracting test.zip -> EV-UAV-dataset/test/ =="
    mkdir -p EV-UAV-dataset/test
    unzip -o test.zip -d EV-UAV-dataset/test/
    ls EV-UAV-dataset/test | head
else
    echo "== EV-UAV-dataset/test 已存在, 跳过解压 =="
fi

# 2) 保底推理: ctx2v2 ep20 @ thresh 0.10 + 时序填充
echo "== running frame_submit.py (test / ep20 / thresh 0.10 / temporal_fill) =="
python frame_unet/frame_submit.py \
    --root EV-UAV-dataset --split test \
    --model_path output_ctx2v2/unet_ep20.pt \
    --base 32 --context 2 \
    --thresh 0.10 --temporal_fill \
    --out_dir test-pred-ctx2v2-ep20-tf

# 3) 平铺压 zip(txt 在 zip 根目录, 不套文件夹; 交这个 zip 给 Codabench)
echo "== zipping txts (flat) =="
rm -f test-pred-ctx2v2-ep20-tf.zip
zip -j test-pred-ctx2v2-ep20-tf.zip test-pred-ctx2v2-ep20-tf/*.txt
echo "== done. submit file: test-pred-ctx2v2-ep20-tf.zip =="
unzip -l test-pred-ctx2v2-ep20-tf.zip | tail -5
