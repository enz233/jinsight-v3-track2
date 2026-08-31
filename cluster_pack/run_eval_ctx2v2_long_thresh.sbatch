#!/bin/bash
#SBATCH --job-name=eval_long_thr
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_ctx2v2_long_thresh_%j.log

# ═══════════════════════════════════════════════════════════════
# 长训 阈值 x iso 细扫(接在 224826 之后自动跑, 依赖链启动, 无人值守):
#   线上差距分解(8-30 榜 14-16): 我们短板 = Fa(6.96e-6, 同段最高) + IoU(0.9046), Pd 不弱。
#   阈值是 Pd<->(Fa+IoU) 交换杆: 抬高 thresh -> Fa↓ IoU↑ Pd↓; 压低 -> 反向。
#   注意: iso 砍 Fa 的纯后处理已证线上净负(submit_3 -0.0003), 这里主要找长训模型
#   自己的最优操作点(长训 Fa/IoU 特性与冠军不同, 最优 thresh/iso 可能迁移)。
#   覆盖 3 候选(与 224826 同组): ep60 / SWA[50+55+60] / SWA[55..60]。
#   提交: sbatch --dependency=afterok:224826 cluster_pack/run_eval_ctx2v2_long_thresh.sbatch
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_ctx2v2_long --base 32 --context 2 --pd_scale 0.966 \
    --models unet_ep60.pt unet_ep50.pt,unet_ep55.pt,unet_ep60.pt \
             unet_ep55.pt,unet_ep56.pt,unet_ep57.pt,unet_ep58.pt,unet_ep59.pt,unet_ep60.pt \
    --threshs 0.05 0.08 0.10 0.12 0.15 0.20 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill --iso_confs 0.00 0.15 0.25 0.35 0.45 \
    --drop_rates 0.00 0.15 0.20
