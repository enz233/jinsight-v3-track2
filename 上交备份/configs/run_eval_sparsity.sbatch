#!/bin/bash
#SBATCH --job-name=sparsity
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_sparsity_%j.log

# ═══════════════════════════════════════════════════════════════
# 训练侧闸门诊断: 冠军模型(SWA[ep20+ep25+ep30]+TTA 8模式+iso 0.25)对
#   test 稀疏输入的鲁棒性曲线。
# 动机: test 2718 vs val 4548 事件/s(-40%); TTA/SWA 的 test 增益放大 3 倍
#   正是靠"test 更稀疏"。若训练侧要出手, 唯一有实测依据的靶子就是稀疏度。
# 方法: eval_endgame.py 新增 --drop_rates, 对 val 原始计数帧做二项子抽样
#   (K -> Binomial(K, 1-dr), 精确等价逐事件独立丢弃), 再走完整冠军管线。
# 判定:
#   - drop=0.00 行应复现 224625 的 Est 0.9552(sanity)。
#   - 若 Est 随 drop 骤降(如 0.40 处 <0.94): 模型不抗稀疏 -> 密度增强训练
#     (训练时随机丢事件, 模拟 test 分布)有明确依据, 值得烧 1 次训练。
#   - 若 Est 平(如 0.40 处 >0.952): 模型本就不 care 稀疏 -> 训练侧封盘,
#     省下 GPU, 保 3 槽。
# 注意: 旧 run_eval_iso_fine.sbatch(224625) 已完成; 本脚本不可替代它。
# 前置: eval_endgame.py 需同步集群版(--drop_rates)。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/eval_endgame.py \
    --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
    --models unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
    --threshs 0.10 \
    --modes orig h v hv pol ph pv phv \
    --temporal_fill \
    --iso_confs 0.25 \
    --drop_rates 0.00 0.20 0.40 0.60
