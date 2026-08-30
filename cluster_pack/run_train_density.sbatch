#!/bin/bash
#SBATCH --job-name=density_ft
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_density_%j.log

# ═══════════════════════════════════════════════════════════════
# 密度增强微调(训练侧最后一张有实测依据的牌):
#   冠军 SWA[ep20+ep25+ep30] 热启动 + 混合密度 [全, dr15, dr30] 微调。
# 依据: 224659 稀疏度诊断 = 模型对稀疏输入脆弱(IoU 0.9413@drop0 -> 0.8432@drop20),
#   而 test 比 val 稀疏 ~15% 有效均匀丢弃(平台 0.9344 与 drop15 插值重合)。
#   训练时让模型见多密度 -> 在稀疏域更强, 平台 test 恰好是稀疏域。
# 机制: 与已封死的 N1(加噪声降 SNR)不同 —— 逐事件均匀丢弃保 SNR 降密度 = test 真实分布。
# 策略: ConcatDataset(全:dr15:dr30 = 1:1:1) + 5ep(≈15 全密度等价轮, ~1-1.5h)
#   + lr 3e-4(微调) + save_every 1(每轮权重都留, 供 SWA 组合 + 逐轮判读)。
# 前置: ① run_prep_density.sbatch 先跑(生成 dr15/dr30 目录) ② train_frame.py 需同步集群版
#   (--drop_dirs/--resume_swa)。产物: output_density/unet_ep*.pt。
# 判定(训练后): eval_endgame --drop_rates 0.0 0.15 0.20 0.40 @ iso 0.25 —— 稀疏域
#   Est(drop 0.15-0.40)须明显优于冠军(0.924@0.20 / 0.8785@0.40), 且全密度 Est 别崩(<0.003 损)。
#   达标才配花 8-30 第 2 槽 / 8-31 第 1 槽。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --drop_dirs /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr15 \
                 /public/home/gaojie007/tep_26summer_/EV-UAV-frames-dr30 \
    --resume_swa /public/home/gaojie007/tep_26summer_/output_ctx2v2/unet_ep20.pt,\
/public/home/gaojie007/tep_26summer_/output_ctx2v2/unet_ep25.pt,\
/public/home/gaojie007/tep_26summer_/output_ctx2v2/unet_ep30.pt \
    --save_dir /public/home/gaojie007/tep_26summer_/output_density \
    --epochs 5 --batch_size 16 --base 32 --context 2 \
    --lr 3e-4 --workers 0 --save_every 1 --cache_size 99
