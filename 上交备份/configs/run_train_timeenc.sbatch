#!/bin/bash
#SBATCH --job-name=timeenc
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_timeenc_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 路B time_enc 单独对照(阶段二候选增强):
#   与 ctx2v2 唯一变量对照: base32+10通道+50ms+bs32+save_every5, 只多 --time_enc
#   点云融合信息增益的廉价替代: 中心箱拼"平均桶内相对时刻"2 通道(10->12通道),
#   补足计数帧丢失的桶内时间信息 -> 期望提升 val_023 这类噪声背景的 IoU/Acc
# 对照基准: ctx2v2 ep20 本地 0.9661 / 线上预估 0.9527
# 注意: 需先跑 preprocess_frames.py --time_enc 生成 _t.npy(否则训练每轮实时算时间通道, 巨慢)
# cache_size 6 防 OOM(222661 教训)
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_timeenc \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --save_every 5 --time_enc --cache_size 6
