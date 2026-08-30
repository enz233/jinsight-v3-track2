#!/bin/bash
#SBATCH --job-name=a2_hier
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=18:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_a2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# A2: 近细远粗 4×5ms + 1×30ms —— 与 a1(均匀 5×10ms)唯一变量对照
#   slots: 槽0=6×5ms 粗箱([bj-9..bj-4], 30ms) + 槽1-4=单 5ms 细箱(bj-3..bj)
#   representation-only: 无 attention/fusion/STC/topo/noise(全部默认关)
#   speed 修复继承: frame_dataset.py(bool labs) + train_frame.py(shuffle=(not hier)) 已随 a1(223473)上传
#   对照: ctx2v2 0.9661 / a1(223473, 均匀 5×10ms) / a3(a2+÷6 密度归一)
#   判读(决策树): a1/a2 均<0.964→砍; a1<base 且 a2>base→非均匀组织有效; a1≈base 且 a2>base→hierarchy 提供信息
#   time 18h: 30 轮 × ~10-15 分钟/轮(修复后)
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames-5ms \
    --save_dir /public/home/gaojie007/tep_26summer_/output_a2 \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 \
    --bin_ms 5 --hier a2 \
    --workers 2 --save_every 5 --cache_size 6
