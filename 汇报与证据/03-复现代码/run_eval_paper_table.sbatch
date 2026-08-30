#!/bin/bash
#SBATCH --job-name=paper_table
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/paper_table_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 论文证据链统一评测(2026-08-25): 一次补全 §一(Acc/Fa/Score) + §二(每实验 per-seq)。
# spec: path|name|bin_ms|hier|context|time_enc|multi_sup|attention|base
# 路径/轮次已按 8-25 发现命令确认。topo 单独 ckpt 不存在 -> stctopo 即 223102(stc+topo+noise 三合一)。
python frame_unet/eval_paper_table.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --thresh 0.10 --pd_scale 0.966 \
    --specs "\
output_ctx2v2/unet_ep20.pt|ctx2v2|50|0|2|0|0|0|32, \
output_stc/unet_ep20.pt|stc20|50|0|2|0|0|0|32, \
output_stc/unet_ep25.pt|stc25|50|0|2|0|0|0|32, \
output_stctopo/unet_ep15.pt|223_15|50|0|2|0|0|0|32, \
output_stctopo/unet_ep25.pt|223_25|50|0|2|0|0|0|32, \
output_noise/unet_ep15.pt|noise15|50|0|2|0|0|0|32, \
output_noise/unet_ep20.pt|noise20|50|0|2|0|0|0|32, \
output_timeenc/unet_ep20.pt|te20|50|0|2|1|0|0|32, \
output_timeenc/unet_ep25.pt|te25|50|0|2|1|0|0|32, \
output_ctx2v2b128/unet_ep24.pt|b128_24|50|0|2|0|0|0|128, \
output_ctx2v2b128/unet_ep30.pt|b128_30|50|0|2|0|0|0|128, \
output_ctx2v2b128x/unet_ep16.pt|bx16|50|0|2|0|0|0|128, \
output_ctx2v2b128x/unet_ep20.pt|bx20|50|0|2|0|0|0|128, \
output_attn/unet_ep12.pt|attn12|50|0|0|0|0|1|128, \
output_attn30/unet_ep15.pt|attn30|50|0|0|0|0|1|128, \
output_msup25/unet_ep25.pt|m25_25|25|0|2|0|1|0|32, \
output_msup25/unet_ep30.pt|m25_30|25|0|2|0|1|0|32"
