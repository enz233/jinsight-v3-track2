# JinSight V3 赛道二 训练配置说明(上交备份)

> 事件相机运动小目标检测(EV-UAV)。模型 = U-Net 逐事件概率图预测。
> 本目录为**上交权威包**:`code/` = 实际在集群上运行的脚本,**configs/ = 全部 sbatch 训练/评测/提交配置**。
> ⚠️ 勿用 `cluster_pack/frame_unet/` 旧副本(8-16 版本,缺密度增强/iso 全部改动)。

---

## 1. 最终提交配置(榜上 0.9344, rank 10)

### 模型(冠军)
- 架构:`code/unet.py`,base=32,context=2(10 通道:50ms 双帧,上下文 2 帧)
- 权重:集群 `output_ctx2v2/unet_ep20.pt + unet_ep25.pt + unet_ep30.pt`(SWA 在线平均)
- 训练配置见 `configs/run_train_ctx2v2.sbatch`:
  ```
  --epochs 30 --batch_size 16 --base 32 --context 2 --workers 0 --save_every 5
  frame_dir = EV-UAV-frames (50ms 10通道预处理)
  ```
- 损失:`train_frame.py` 默认 = BCE + 0.5·dice_loss + 0.5·focal_loss

### 提交管线(第 2 发 = 线上 0.9344)
`configs/run_submit_tta.sbatch` → SWA[ep20+ep25+ep30] + **TTA 8 模式** + thresh 0.10 + 时序填充 → `test-pred-swa-tta-tf.zip`

### 第 3 发(iso,线上 0.9341,机制部分成功——已验证不回退保底)
`configs/run_submit_iso.sbatch` → 上面再加 **--iso_conf 0.25 --iso_thresh 0.10**(时序孤立抑制,填充之后作用)

### 第 1 发(0.928, rank 15)
`configs/run_submit_test.sbatch` / `run_submit_ctx2v2.sbatch`:ep20 单权重 + thresh 0.10 + 时序填充

---

## 2. 训练侧最后一手:密度增强微调(判读中)

稀疏度诊断(224659):test 有效稀疏 ≈15%,冠军对稀疏输入脆弱。
`configs/run_prep_density.sbatch`(逐事件均匀丢弃 15%/30% 生成稀疏帧目录)
→ `configs/run_train_density.sbatch`(冠军 SWA 热启动 + 全/dr15/dr30 混训)
```python
--drop_dirs EV-UAV-frames-dr15 EV-UAV-frames-dr30 --resume_swa ep20,ep25,ep30 \
--epochs 5 --batch_size 16 --base 32 --context 2 --lr 3e-4 --save_every 1 --cache_size 99
```
- 产物:集群 `output_density/unet_ep1..3.pt`(224676 被 6h 时限截断在 ep3,ep4/5 未存)
- 判读: `configs/run_eval_density.sbatch`(drop 0/0.15/0.20/0.40 × iso0.25)

---

## 3. 代码依赖清单(全部在 `code/`)

| 文件 | 用途 | 关键能力 |
|---|---|---|
| `unet.py` | U-Net 架构 base32 | 3D conv + 概率头 |
| `frame_dataset.py` | 数据加载 | **drop_rate 逐事件丢弃**、ConcatDataset 混密度 |
| `preprocess_frames.py` | 帧预处理 | **--drop_rate(crc32 逐序列种子)** |
| `train_frame.py` | 训练主脚本 | **--drop_dirs 混训 / --resume_swa SWA 热启动**、focal+dice loss |
| `eval_endgame.py` | 评测/判读 | **--drop_rates 稀疏扫描 / --iso_confs / --temporal_fill**、pd_scale 校准 |
| `frame_submit.py` | test 推理出包 | **--tta / --model_path SWA 逗号分隔 / --iso_conf / --temporal_fill** |
| `frame_postprocess.py` | 后处理 | 时序填充(提交时 no-op,保底用) |

> 版本一致性是硬要求:这三对 `--resume_swa/--drop_dirs`(train)、`--drop_rates`(eval)、`--iso_conf`(submit)
> 都是**本地改完 scp 上集群**,本地 = 集群实际运行版。

---

## 4. 复现环境

- 集群:`gaojie007@192.168.126.81`,conda env `evuav`,目录 `/public/home/gaojie007/tep_26summer_/`
- 数据:`EV-UAV-dataset`(train/val/test),预处理帧 `EV-UAV-frames`
- 训练硬件:单卡 GPU(gpu02 等),约 12-24 min/epoch(base32, cache_size=99 全命中)

---

## 5. 需从集群下载的权重(本地未存,上交前必取)

```
output_ctx2v2/unet_ep05.pt unet_ep10.pt unet_ep15.pt unet_ep20.pt unet_ep25.pt unet_ep30.pt  (冠军,~31MB 每个,共 ~190MB)
output_density/unet_ep1.pt unet_ep2.pt unet_ep3.pt  (密度微调,~93MB)
```
下载到本地 `上交备份/weights/` 后,上交包即完整自洽(代码 + 配置 + 权重)。

---

## 6. 时间线(供报告/证据)

- 8-29 第 1 发 0.928(rank 15)→ 第 2 发 SWA+TTA **0.9344(rank 10)**
- 8-30 第 3 发 iso 0.9341(机制半成功:Pd 代价 test 放大 4.3×,Fa/IoU 兑现;最佳口径下 0.9344 保底仍在)
- 8-30 密度增强判读中(稀疏域 Est vs 冠军 0.9240@drop20)
