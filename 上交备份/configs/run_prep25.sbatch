#!/bin/bash
#SBATCH --job-name=prep25
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/prep25_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# CPU 任务:生成 25ms 细桶帧(320箱/序列, 兼相位增强铺路)
# 输出到 EV-UAV-frames25/{train,val}/
python frame_unet/preprocess_frames.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --out /public/home/gaojie007/tep_26summer_/EV-UAV-frames25 \
    --bin_ms 25
