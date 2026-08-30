#!/bin/bash
#SBATCH --job-name=b128_tta
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_b128_tta_%j.log

# ═══════════════════════════════════════════════════════════════
# b128 彩票: base128 ep30(现成权重, 零训练) + TTA 8模式 val 判定。
# 背景: 17 配置结论 R2=容量非瓶颈(base32≈base128), b128 单模型=0.9661 与 base32 打平,
#       从未进 endgame/TTA 矩阵。测试时 TTA 是方差削减, 与容量解耦 —— 大容量网络对
#       翻转/极性的响应可能更稳, 是小概率吃下 test 稀疏尾部的彩票。
# 判定: 只看 Est(线上预估)列。Est >= 0.9546(SWA[b32]+TTA 的已兑现值) -> 值得掷 1 发;
#       Est < 0.9546 -> 彩票不中, 收手保 0.9344。
# 注意: b128x(ep30+20ep 续训)=0.963 已证续训变差, 本作业只测现成 ckpt, 不新训。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 两个变体同跑: 单模型 ep30 + TTA(彩票基线) 与 SWA[ep24+ep27+ep30] + TTA(方差削减更足)。
# 判定: 任一变体 Est >= 0.9546 -> 掷 1 发(优先 SWA 变体); 否则收手保 0.9344。
python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_ctx2v2b128 --base 128 --context 2 --pd_scale 0.966 \
    --models unet_ep30.pt unet_ep24.pt,unet_ep27.pt,unet_ep30.pt \
    --threshs 0.05 0.10 0.15 \
    --modes orig h v hv pol ph pv phv
