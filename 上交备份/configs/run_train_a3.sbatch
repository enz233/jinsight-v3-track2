#!/bin/bash
#SBATCH --job-name=a3_hier
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=18:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_a3_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# A3: 同 A2(近细远粗 4×5ms + 1×30ms)+ 粗箱密度归一(÷6)
#   slots: 同 a2; 仅槽0 粗箱(6×5ms)先 /6 再 log1p, 消除 30ms vs 5ms 事件量级差异
#   representation-only: 无 attention/fusion/STC/topo/noise
#   speed 修复继承: frame_dataset.py(bool labs) + train_frame.py(shuffle=(not hier)) 已随 a1(223473)上传
#   对照: ctx2v2 0.9661 / a1(223473) / a2(无密度归一)
#   判读: a2/a3 均>base → A3 消歧(A2>A3>base=归一化也重要; A2≈A3=贡献来自组织)
#   time 18h: 30 轮 × ~10-15 分钟/轮(修复后)
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames-5ms \
    --save_dir /public/home/gaojie007/tep_26summer_/output_a3 \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 \
    --bin_ms 5 --hier a3 \
    --workers 2 --save_every 5 --cache_size 6
