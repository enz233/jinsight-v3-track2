#!/bin/bash
#SBATCH --job-name=msup_b32
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_msup_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 多箱监督: 10通道输入 + 每箱独立 head + 相邻箱时空一致性(STC)
# 先 50ms 帧验证架构本身; 25ms 帧生成好后把 --frame_dir 换成 EV-UAV-frames25 即变 25ms 版
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_msup \
    --epochs 30 --batch_size 16 --base 32 --context 2 \
    --multi_sup --stc_weight 0.1 \
    --workers 0 --save_every 5
