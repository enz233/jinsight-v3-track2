#!/bin/bash
#SBATCH --job-name=topo
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_topo_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 帧化 EvTopoLoss 单独对照(阶段二候选增强):
#   与 ctx2v2 唯一变量对照: base32+10通道+50ms+bs32+save_every5, 只多 --topo_weight 1.0
#   soft erosion 惩罚目标区域碎片(宽度<3 的薄结构) -> 专治 val_023 碎片化
#   验收: per-seq 看 val_023 IoU(当前 0.723 全序列最低), 目标 0.8+; 全局对照 ctx2v2 0.9661
#   STC 已判读打平(0.9665), topo 单独变量验证是否比 STC 更能提 IoU(不叠加 STC, 保持对照干净)
# cache_size 6 防 OOM(222661 教训)
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_topo \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --save_every 5 --topo_weight 1.0 --cache_size 6
