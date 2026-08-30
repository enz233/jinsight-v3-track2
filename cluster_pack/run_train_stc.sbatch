#!/bin/bash
#SBATCH --job-name=stc
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_stc_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# STC 单输出版重做(EVSOD ICCV25 论文原版):
#   单输出 head 上做"邻域支持加权 BCE"(密度感知重加权), 不是 msup25 的 head 间一致性
#   目标: 强化目标轨迹连续性(补碎片), 抑制孤立噪声 -> 针对 val_023 低 IoU/Acc
# 与 ctx2v2 唯一变量对照: base32 + 10通道 + 50ms + bs32, 只多 --stc_weight 1.0
# save_every 5 同 ctx2v2, 便于同配置对比曲线
# 修复 222661 OOM: cache_size 99(全量缓存 ~5.7GB/进程, workers 2 fork 后 >12GB 内存) -> 6
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_stc \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --save_every 5 --stc_weight 1.0 --cache_size 6
