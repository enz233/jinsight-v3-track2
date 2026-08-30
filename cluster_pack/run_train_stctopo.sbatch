#!/bin/bash
#SBATCH --job-name=stctopo
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_stctopo_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# STC + topo + noise_ratio 组合训练(三线合一, 一次跑完看叠加):
#   base32+10通道+50ms+bs32+save_every5 (ctx2v2 配置), 同时开:
#   --stc_weight 1.0  STC = 密度感知重加权 BCE(时空连续性, 损失层清背景孤立噪声)
#   --topo_weight 1.0 topo = 帧化 EvTopoLoss soft erosion 碎片惩罚(目标内部实心度, 补 val_023 碎片 IoU 0.723)
#   --noise_ratio 0.1 受控噪声注入(数据增强层): 训练时 50% 概率往背景像素注入负噪声,
#                      模拟 val_023 高噪声背景, 练难例分布。依据 Learning from Noise (CVPR25W)
#   stctopo(损失层) 与 noise(数据分布) 正交, 期望叠加。
#   对照: ctx2v2 ep20 本地 0.9661 / 线上预估 0.9527; STC 单独 ep25 0.9665
#   验收: per-seq val_023 IoU 0.723 -> 0.8+; 全局 >= 0.9661 不掉
# cache_size 6 防 OOM(222661 教训)
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_stctopo \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --save_every 5 --stc_weight 1.0 --topo_weight 1.0 \
    --noise_ratio 0.1 --cache_size 6
