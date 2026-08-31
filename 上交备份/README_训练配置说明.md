# JinSight V3 赛道二 训练配置说明(上交备份, 8-31 收官版)

> 事件相机运动小目标检测(EV-UAV)。模型 = U-Net 逐事件概率图预测。
> 本目录为**上交权威包**:`code/` = 实际在集群上运行的脚本,**configs/ = 全部 sbatch 训练/评测/提交配置**。
> 版本一致性是硬要求:所有改动都是**本地改完 scp 上集群**,本地 = 集群实际运行版。

---

## 1. 最终提交配置(线上 0.9367, rank 14)

### 模型(最终赢家 = 长训)
- 架构:`code/unet.py`,base=32,context=2(10 通道:50ms 双帧,上下文 2 帧)
- **权重:集群 `output_ctx2v2_long/unet_ep60.pt`(60 轮长训,单权重)** ← 击败 30 轮冠军配方
- 训练配置 `configs/run_train_ctx2v2_long.sbatch`:
  ```
  --epochs 60 --batch_size 32 --base 32 --context 2 --lr 1e-3 --workers 0 --save_every 1
  --cache_size 297 (全命中, 每轮 ~4min)  frame_dir = EV-UAV-frames (50ms 10通道预处理)
  ```
- 损失:`train_frame.py` 默认 = BCE + 0.5·dice_loss + 0.5·focal_loss
- **第 2 个独立 seed**:`run_train_ctx2v2_seed2.sbatch`(→ `output_ctx2v2_s2`,自然 RNG 多样性,用于集成)

### 提交管线(submit_4 = 线上 0.9367)
`configs/run_submit_ctx2v2_long.sbatch` → **ep60 单权重 + TTA 8 模式 + thresh 0.10 + 时序填充,不开 iso** → `test-pred-long.zip`
- 四项: Pd 0.9314(短!)/ **IoU 0.9197(↑, 已跟 top-10 持平)** / Fa 6e-06 / Acc 0.977
- **阶段二短板从 IoU 反转为 Pd**(长训过拟合 val → test 欠检测)

### 完整提交史
| 发 | 配置 | 线上 Score | rank |
|---|---|---|---|
| 1 | ep20@0.10+填充 | 0.928 | 15 |
| 2 | SWA[ep20+25+30]+TTA+填充 | 0.9344 | 10 |
| 3 | 2+iso0.25(机制半成功, Pd 代价 test 放大 4.3×) | 0.9341 | — |
| 4 | 长训 ep60@0.10+TTA+填充(iso off) | **0.9367** | **14** |
| 5 | s2 单权重(224879, 判读 0.9576/0.9364) | 待平台 | — |
| — | ENS[long+s2] 输出空间集成(判读 224882) | 待定 | — |

---

## 2. 关键机制结论(8-31, 供论文/报告证据)

- **阈值不是杠杆**:长训 ep60@off 全档(0.05-0.20)Est 0.9556-0.9564,val Pd 0.05 就饱和(0.9909)。线上 Pd 掉是泛化问题,低阈值救不了。
- **跨 seed 权重级 SWA 必死**:SWA[long_ep60+s2_ep60] 全 0 预测。诊断:键集合一致/无 NaN,但不同 seed 落在权重空间**不同盆地**,权重平均=平均出死模型。weight-space averaging 只对**同轨迹相邻 checkpoint** 有效(冠军 ep20/25/30、线内 ep50/55/60 都行)。
- **正确合并独立模型 = 输出空间(概率级)集成**:`code/eval_ens.py` + `frame_submit.py --ensemble_path`。ENS[long+s2] = 2 成员 × 8 TTA 模式概率全平均(降方差 → 对治过拟合欠检测)。
- **iso 幻影**:iso 的 val 增益(+0.0006)线上是负(−0.0003),Pd 代价 test 放大 ~4.3×。长训模型一律 iso OFF。
- **中段 SWA 不能跨训练长度移植**:冠军 ep20-30 = 30 轮的 66-100%(成熟);长训 ep20-30 = 60 轮的 33-50%(太嫩,Pd 掉到 0.98)。
- **Pd 的 val→test 放大 ~3.5-4×** 是唯一可靠传输律(TTA 增益 3.3×,iso 代价 4.3×)。

---

## 3. 代码依赖清单(全部在 `code/`, 已含今日更新)

| 文件 | 用途 | 关键能力 |
|---|---|---|
| `unet.py` | U-Net 架构 base32 | 3D conv + 概率头 |
| `frame_dataset.py` | 数据加载 | drop_rate 逐事件丢弃、ConcatDataset 混密度 |
| `preprocess_frames.py` | 帧预处理 | --drop_rate(crc32 逐序列种子) |
| `train_frame.py` | 训练主脚本 | --drop_dirs 混训 / --resume_swa SWA 热启动、focal+dice loss |
| `eval_endgame.py` | 评测/判读 | --drop_rates 稀疏扫描 / --iso_confs / --temporal_fill、pd_scale 0.966 |
| **`eval_ens.py`** | **输出空间集成判读** | **多成员×TTA 概率平均, 跨 seed 正确合并方式** |
| `frame_submit.py` | test 推理出包 | --tta / SWA 逗号分隔 / **--ensemble_path 输出空间集成** / --iso_conf / --temporal_fill |
| `frame_postprocess.py` | 后处理 | 时序填充(提交时 no-op,保底用) |

---

## 4. 复现环境

- 集群:`gaojie007@192.168.126.81`,conda env `evuav`,目录 `/public/home/gaojie007/tep_26summer_/`
- 数据:`EV-UAV-dataset`(train/val/test),预处理帧 `EV-UAV-frames`
- 训练硬件:单卡 GPU,base32 batch32 约 4 min/epoch(cache_size=297 全命中,25.6GB)

---

## 5. 需从集群下载的权重(本地未存,上交前必取)

```
output_ctx2v2_long/unet_ep1..60.pt   (长训赢家, 60 个权重, 重点 ep60)
output_ctx2v2_s2/unet_ep1..60.pt     (seed2, 集成成员)
output_ctx2v2/unet_ep05..30.pt       (冠军 30 轮, 阶段一/二历史)
output_density/unet_ep1..3.pt        (密度微调, 已封盘)
```
下载到本地 `上交备份/weights/` 后,上交包即完整自洽(代码 + 配置 + 权重)。

---

## 6. 时间线(供报告/证据)

- 8-29 第 1 发 0.928(rank 15)→ 第 2 发 SWA+TTA **0.9344(rank 10)**
- 8-30 第 3 发 iso 0.9341(机制半成功,最佳口径下 0.9344 保底);密度增强判读失败封盘(稀疏域打平,全密度崩 0.003)
- 8-31 长训 60 轮胜出(0.9561 > 冠军 0.9546)→ **submit_4 线上 0.9367(rank 14)**;s2 独立 seed 反超长训(0.9576);最后一发 = 输出空间集成 ENS[long+s2](判读中)
