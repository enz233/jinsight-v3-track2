#!/bin/bash
#SBATCH --job-name=prep_density
#SBATCH --gres=gpu:0
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/prep_density_%j.log

# ═══════════════════════════════════════════════════════════════
# 密度增强预处理: 从原始事件逐事件均匀丢弃(帧+标签一致), 生成稀疏帧目录。
# 依据(stage2 实测): test 比 val 稀疏 ~15% 有效均匀丢弃(224659 稀疏度诊断:
#   冠军 Est 0.9552@drop0 -> ~0.934@drop15 与平台 0.9344 重合) -> 生成 dr15/dr30 两档
#   围住有效稀疏区间, 训练时与全密度目录混用。
# 前置: frame_dataset.py/preprocess_frames.py 需同步集群版(--drop_rate)。
# 产物: EV-UAV-frames-dr15/{train}/ 和 EV-UAV-frames-dr30/{train}/ (各 ~5.7GB)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

echo "== dr15 =="
python frame_unet/preprocess_frames.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --out /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr15 \
    --mode train --drop_rate 0.15

echo "== dr30 =="
python frame_unet/preprocess_frames.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --out /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr30 \
    --mode train --drop_rate 0.30

echo "== done =="
ls /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr15/train | head -3
ls /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr30/train | head -3
