#!/bin/bash
#SBATCH --job-name=noise_only
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=18:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_noise_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# N1: ctx2v2 + noise-only —— 拆 223102 最后一块变量
#   只开 noise_ratio 0.1, stc/topo 全关(默认 0); 其余与 ctx2v2(222104)完全一致
#   目的: 回答"受控负例注入本身有没有价值?"
#   判读: ≥0.9661 noise 有潜力 / ≈0.9661 无贡献→A1封存 / <0.9661 封死作负结果
#   对照: ctx2v2 0.9661 / 223102(stc+topo+noise) 0.850
#   time 18h: noise 注入有 ~1-2h 额外开销, 留出 30 轮余量
#   cache_size 6 防 OOM
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_noise \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --save_every 5 --noise_ratio 0.1 --cache_size 6
