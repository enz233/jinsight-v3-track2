#!/bin/bash
#SBATCH --job-name=stage2
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=23:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_stage2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# ═══════════════════════════════════════════════════════════════
# ⚠️ 2026-08-27 深夜用户裁决: 比赛侧【取消】S2 重训。
#   理由: val 合并被禁(8-21 裁决)后, 重训数据与阶段一 ctx2v2 完全相同,
#         无 seed 重采样无增量; 比赛默认提交 = 阶段一 ctx2v2 ep20
#         (本地 0.966 / 线上 0.9529, thresh 0.10 + 时序填充)。
#   本文件保留作【论文侧 seed 消融模板】: 前提 = train_frame.py 先加
#   --seed 参数(torch/numpy/random/DataLoader 四处), 再按本模板各 seed 一份。
# ═══════════════════════════════════════════════════════════════
# (以下为原 S2 说明, 留档) 阶段二最终训练 S2 = train-only(99 序列, 与阶段一同一训练集/同一配置)
#
# 【铁律(2026-08-21 用户裁决, 覆盖本文件 8-21 旧版说明)】
#   - train+val 合并 = 比赛底线, 绝对禁止。旧版"挪 val 进 train"作废, 勿执行。
#   - val 24 序列保持原位不动, 只用作本地评测集(选轮次/扫阈值)。
#   - loss = 纯 ctx2v2: 223102 已判负, topo/noise 不回填; STC 打平不带。
#   - 不带 --max_t_shift(时间偏移实验从未判读, 属未验证改动, 协议禁止)。
#
# 【数据准备】无: EV-UAV-dataset/train(99) 与 EV-UAV-frames 原样可用。
#
# 【与阶段一 ctx2v2(222104) 的差异, 仅两处】
#   1. save_every 3(222104 为 5): 只影响存 ckpt 密度, 便于选峰值, 无训练副作用
#   2. epochs 30 不变 / lr 调度不变(CosineAnnealingLR T_max=30, 与阶段一一致)
#   无 seed(与阶段一相同), 本次 run 相当于一次 seed 重采样, val 选峰即可。
#
# 【训完选轮(看线上预估列, 不只看本地 Score)】
#   python frame_unet/eval_multi.py --ckpt_dir output_stage2 --base 32 \
#       --thresh 0.10 --context 2 --patterns unet_ep*.pt --pd_scale 0.966
#
# 【保底】若本 run 出意外, 阶段一 ctx2v2 ep20 ckpt(线上实测 0.9529)为默认提交。
# ═══════════════════════════════════════════════════════════════
# 已验证配置: base32+10通道+50ms+bs32(workers2) = 与 base128 打平且快 4 倍
# base32 峰值在 ep20 附近且会回落 -> save_every 3 密存
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_stage2 \
    --epochs 30 --lr 1e-3 --batch_size 32 --base 32 --context 2 \
    --workers 2 --cache_size 6 --save_every 3
