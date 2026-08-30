#!/bin/bash
#SBATCH --job-name=prep_timeenc
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/prep_timeenc_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# CPU 任务:给现有 50ms 帧补时间通道(_t.npy, 供 --time_enc 训练)
# 输出到 EV-UAV-frames/{train,val}/ (覆盖重生成 _f.npy/_l.npy + 新增 _t.npy)
# 注意: train 的 _t.npy 是训练必需; val 的 _t.npy 其实用不到(eval 侧实时算), 生成也无妨
python frame_unet/preprocess_frames.py --time_enc \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --out /public/home/gaojie007/tep_26summer_/EV-UAV-frames
