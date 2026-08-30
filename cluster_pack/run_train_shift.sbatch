#!/bin/bash
#SBATCH --job-name=shift
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_shift_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 时间偏移增强单独对照(阶段二候选增强):
#   与 ctx2v2 唯一变量对照: base32+10通道+50ms+bs32+save_every5, 只多 --max_t_shift 1
#   窗口中心随机平移 ±50ms -> 模型不依赖目标恰好居中 -> 期望提升 IoU 鲁棒性
# 对照基准: ctx2v2 ep20 本地 0.9661 / 线上预估 0.9527
# cache_size 6 防 OOM(222661 教训)
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_shift \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --save_every 5 --max_t_shift 1 --cache_size 6
