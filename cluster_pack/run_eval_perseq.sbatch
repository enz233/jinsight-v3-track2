#!/bin/bash
#SBATCH --job-name=perseq
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/perseq_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# per-seq 评测: 定位短板序列(如 val_023), 验收模型侧改进
# 默认 ctx2v2 ep20(当前最强); b128 训完换 --ckpt 即可
python frame_unet/eval_per_seq.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt /public/home/gaojie007/tep_26summer_/output_ctx2v2/unet_ep20.pt \
    --base 32 --thresh 0.10 --context 2 --pd_scale 0.966
