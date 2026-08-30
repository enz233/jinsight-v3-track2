# A+1 层次化多时间尺度 — 全代码审计 + 判定留档 (2026-08-25)

## 结论一句话
A+1(A1/A2/A3,5ms 底帧 × 层次化窗口)在 1.0 一致性口径下 GLOBAL 峰值 0.82(a2_ep25),
远低于 ctx2v2 基线 score_est 0.953。阈值敏感性测试证明退化是**表示层空间塌方**(机制性),
非校准问题、非管线 bug。按决策树 **A+1 假设 CUT**,写 systematic-empirical 负结果,不再做 A4/A5/A6。

## 一、实验配置
- 底帧: 5ms 原始计数(n_bins = 8000//5 = 1600),不做 log1p
- A+1 窗口: HIER_SLOTS
  - a1: [(2,-9),(2,-7),(2,-5),(2,-3),(2,-1)] — 均匀 5×10ms,全部过去
  - a2: [(6,-9),(1,-3),(1,-2),(1,-1),(1,0)] — 近细远粗 + 当前箱
  - a3: 同 a2,但 HIER_COARSE_SCALE = 6.0(粗槽 0 密度归一 ÷6)
- 5 槽 × 2 极性 = 10ch,单输出 out_ch=1,label = 当前箱 bj
- 训练: 30 epoch, lr 1e-3, bs 32, base 32, shuffle=False(速度修复后 ~4min/epoch)
- 评测: compare_ckpts.py 从 RAW events 重建帧,EV-UAV 官方 evalute,thresh 0.10, pd_scale 0.966

## 二、结果(score_est = 0.4·Pd·0.966 + 0.3e^-10000Fa + 0.2IoU + 0.1Acc)
| 配置 | 峰值轮 | GLOBAL IoU | GLOBAL Pd | score_est |
|---|---|---|---|---|
| ctx2v2_ep20 (base) | 20 | 0.937 | 0.984 | **0.953** |
| a1_ep25 | 25 | 0.651 | 0.816 | 0.804 |
| a2_ep25 | 25 | 0.685 | 0.848 | 0.822 |
| a3_ep25 | 25 | 0.681 | 0.862 | 0.817 |

### 阈值敏感性(判据性实验)
a2_ep25 在 thresh 0.10/0.05/0.02:
| thresh | IoU | Pd | score_est |
|---|---|---|---|
| 0.10 | 0.685 | 0.848 | 0.822 |
| 0.05 | 0.688 | 0.854 | 0.825 |
| 0.02 | 0.691 | 0.859 | 0.827 |

阈值砍 5 倍 IoU 仅 +0.006 → 非欠置信校准问题;低阈下 val_023 仍 0.163 IoU → 空间塌方坐实。
(若为校准问题,0.02 下 IoU 应显著回升至 0.85+。)

### Per-seq 损伤梯度(证据机制性,非噪声)
ctx2v2_ep20 → a2_ep25 的 score_est delta:
- val_007 **+0.012**(稀疏/慢目标,唯一改善)
- val_000 -0.016 / val_004 -0.014 / val_012 -0.034(易序列,小损)
- val_019 -0.264 / val_017 -0.250 / val_016 -0.209
- val_021 -0.317 / val_014 -0.346 / val_023 **-0.364**(密集/快/噪声,塌方)

损伤平滑、随序列难度单调、且有一例改善 → 真实表示效应,非 pipeline 随机性。

### 唯一正向碎片: val_023 密度归一
- ctx2v2_ep25: val_023 Pd 0.879 / IoU 0.723
- a2_ep25(粗槽 30ms 原始计数): val_023 Pd 0.423 / IoU 0.151(塌方)
- a3_ep25(粗槽 ÷6 归一): val_023 Pd 0.763 / IoU 0.466(部分恢复)

粗时间槽在密集目标上存在**计数饱和**(30ms 内事件过多,计数帧失去分辨率),密度归一
部分缓解。这条只能当"层次化粒度本身不致命、剂量/形式错了"的证据,不足以撑起假设。

## 三、全代码审计(用户要求,未发现 bug)
对拍交叉验证全部通过:
1. **帧一致性**: 预构建 5ms 帧 == RAW 事件逐桶重建(bin_total_diff/pos_total_diff/neg_total_diff = 0.0, train_000)
2. **标签一致性**: 预构建 labels 与 RAW event label 的 target presence 完全一致(tgt_presence_diff = 0)
3. **窗口构造**: 训练 frame_dataset.build_hier_window == 评测 compare_ckpts 同一函数、同一 HIER_SLOTS
4. **通道/loss/保存格式**: train_frame.py hier 分支 K/in_ch/out_ch = 5/10/1,BCE+dice+focal,存纯 state_dict;评测侧加载一致
5. **minor confound(不改变结论)**: UNet 用 BatchNorm2d + hier 训练 shuffle=False → 每 batch BN 统计是序列局部的;但退化是平滑单调的表示效应,非此所致

## 四、决策树判定(用户既定规则)
A1/A2 均 < 0.964(base) → **CUT A+1 假设**;论文走 systematic-empirical,列 4 个机制级负结果:
- 约束层: noise 增强 / topo 正则 / STC loss(均已单独封死)
- 表示层: 5ms 细粒度时间离散化(本归档)
诚实 confound: A+1 用 5ms 底帧(50ms 窗口过去向 250ms 对称窗、shuffle False vs True),
"8-20 近 50ms + 粗远箱"的正确形式从未被测试;论文里如实写。

## 四-b、导师 8-25 措辞边界(论文必须遵守)
- **central hypothesis(替换已死假设)**: 极小事件目标表示存在 temporal-spatial trade-off —— 更细的 temporal 离散保留时间信息但把极少量事件拆散到极小空间证据, 高速/密集/噪声下破坏 downstream spatial aggregation; 时间分辨率 ≠ 信息量。
- ✅ 工程结论: "10ch UNet 是当前联合极限"
- ✅ 论文结论: "**Under the investigated representation family, the 10-channel 50-ms count-frame representation reaches a strong empirical ceiling.**"
- ⚠️ **不声称**层次化表示全部失败(只测 5ms 底帧; 审稿人问 "Why not 50ms recent + coarse long-range?" → 答 "未测试, 不做此 claim")。
- 停止找新模型 → 比赛只做 S2 train-only; 论文整理 R1-R7 systematic study。
- M1 机制补证: ΔIoU = IoU_A2 − IoU_ctx2v2 × (density/motion) 相关性, 目标得到 representation failure surface。

## 五、对后续的启发(如果继续深挖)
- val_007 改善 + val_023 崩: 层次化粒度不是全无信息,是**剂量/组织形式错误**;可能的正确形式是
  近箱 = 50ms 量级(非 5ms)+ 粗远箱密度归一 —— 但这已接近 ctx2v2+多尺度,不是新贡献
- 密度×运动相关分析(seq_density.csv)可量化 val_023 崩塌是否与密度/速度线性相关,作为机制佐证

## 六、归档内容
- frame_unet/: frame_dataset.py, train_frame.py, compare_ckpts.py, unet.py, eval_per_seq.py,
  eval_frame.py, frame_submit.py, preprocess_frames.py, analyze_seq_density.py, eval_thresh_sweep.py
- cluster_pack/: run_train_a2.sbatch, run_train_a3.sbatch, run_eval_hier.sbatch, run_eval_thresh.sbatch,
  run_eval_compare.sbatch, run_train_ctx2v2.sbatch, run_eval_ctx2v2.sbatch, run_submit_ctx2v2.sbatch,
  run_eval_ctx2v2b128.sbatch
- build_cluster_pack.sh

复现命令示例(集群):
```
python frame_unet/train_frame.py --root .../EV-UAV-dataset --save_dir out_a2 --epochs 30 \
  --lr 1e-3 --batch_size 32 --base 32 --bin_ms 5 --hier a2 --workers 2 \
  --save_every 5 --cache_size 6 --frame_dir .../EV-UAV-frames-5ms
python frame_unet/compare_ckpts.py --root .../EV-UAV-dataset --evuav .../EV-UAV \
  --base 32 --thresh 0.10 --context 2 --pd_scale 0.966 --bin_ms 5 --hier a2 \
  --ckpts out_a2/unet_ep25.pt --names a2_ep25
```
