#!/bin/bash
#SBATCH --job-name=tta_fill
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=12:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/run_eval_tta_fill_%j.log

# ═══════════════════════════════════════════════════════════════
# SWA+TTA+时序填充 组合补测。
# 背景: TTA 判定(224590)胜出 —— SWA[20+25+30]+TTA 8模式 @thresh0.10 Est 0.9546
#       vs ep20 无TTA 0.9527(+0.0019, 过了 +0.001 门槛)。但那份 Est 是"无填充"测的,
#       而提交管线带时序填充, 两者交互未知(TTA 平滑概率后填充的"前后帧置信"触发量会变)
#       -> 补测 SWA+TTA+填充 的确切 Est 再发, 不猜。
# 判定: 与 224590 无填充行对比。
#   填充 Est >= 无填充(0.9546@0.10) -> 带填充发(run_submit_tta 现版即是)。
#   填充 Est < 无填充(负交互)      -> 去掉填充发(把 run_submit_tta 里 --temporal_fill 删掉)。
# sanity: 前向确定性, 无填充结果若与 224590 不符 = 同步的代码有问题, 停下来排查。
# ═══════════════════════════════════════════════════════════════

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

COMMON="--root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
  --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
  --models unet_ep20.pt,unet_ep25.pt,unet_ep30.pt \
  --threshs 0.05 0.10 0.15"

echo "===== SWA[20+25+30] + TTA 8-mode + temporal_fill ====="
python frame_unet/eval_endgame.py $COMMON --modes orig h v hv pol ph pv phv --temporal_fill
