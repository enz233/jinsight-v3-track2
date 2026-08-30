#!/bin/bash
#SBATCH --job-name=comb1_b32
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_comb1_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# attention 定论: 与 ctx2v2(222104)唯一变量对照 -- 同配置(bs32/workers2/50ms/10通道)只差 --attention
# comb1 >= ctx2v2 -> attention 有效; 否则实锤无效
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_comb1 \
    --epochs 30 --batch_size 32 --base 32 --context 2 --attention \
    --workers 2 --save_every 5

