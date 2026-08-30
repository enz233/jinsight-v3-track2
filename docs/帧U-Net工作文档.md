# 帧+U-Net 事件分割 · 工作文档

> 更新:2026-08-03。赛道二(事件相机小目标检测)主力方案。代码在 `frame_unet/`,集群包在 `cluster_pack/`。

---

## 一、核心突破(已验证)

**事件成帧 + U-Net 语义分割**,val 成绩远超 EV-SpSegNet:

| | IoU | Pd | Fa | Acc | Score |
|---|---|---|---|---|---|
| EV-SpSegNet 微调(旧方案) | 0.52 | 0.79 | 5e-6 | 0.78 | 0.7829 |
| **帧+U-Net epoch2(线上实测)** | **0.868** | **0.838** | **4.58e-6** | **0.906** | **0.886** |

- 才 epoch 2 就 0.886,比 EV-SpSegNet 高 0.1。方向完全正确。
- 突破原因:论文帧方法(SSD/YOLO)弱是因为检测网络+简单累积;U-Net 语义分割+正/负极性计数帧是论文没试过的路子。
- 随机权重 IoU=0(无泄漏);eval label 和提交 label 逐事件一致(物理隔离 train/val)。

---

## 二、代码结构(`frame_unet/`,7 个 py)

| 文件 | 作用 |
|---|---|
| `frame_dataset.py` | 事件成帧 dataset。事件按 50ms 分桶,累积成正/负极性计数帧 `[2,260,346]`。支持读预处理 `.npy`(快)或实时 bincount 累积。`frame_dir` 参数走快速路径 |
| `unet.py` | U-Net(base 默认 32)+ BCE + Dice + Focal loss |
| `preprocess_frames.py` | **第一步**:把 train/val 累积成帧存 `.npy`(float16 省内存),输出 `EV-UAV-frames/{train,val}/` |
| `train_frame.py` | 训练。参数:`--root --frame_dir --save_dir --epochs --batch_size --base --workers --cache_size`。workers 默认 0 + cache 全量(内存够)最快 |
| `eval_frame.py` | 评测 IoU/Pd/Fa/Score(用 `ev["t"]` 划窗,和 Codabench 一致),扫阈值 |
| `frame_submit.py` | 生成提交 txt(用 `ev["t"]`,格式和 EV-SpSegNet 一致) |
| `random_check.py` | 随机权重评测,验证无标签泄漏 |

---

## 三、本地流程(WSL,RTX 5060)

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate evuav
cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet

# 1. 预处理(一次,~2分钟,输出 ~/EV-UAV-frames/)
python preprocess_frames.py --root ~/EV-UAV-dataset --out ~/EV-UAV-frames

# 2. 训练(base=32 本地,~4分钟/epoch 慢;大模型务必上集群)
python train_frame.py --root ~/EV-UAV-dataset --frame_dir ~/EV-UAV-frames \
  --save_dir ~/EV-UAV/log/model --epochs 30 --batch_size 8 --base 32

# 3. 评测(看 IoU/Pd/Fa/Score,以线上为准)
python eval_frame.py --model_path ~/EV-UAV/log/model/unet_latest.pt --threshs 0.3 0.5 0.7 0.9

# 4. 生成提交 txt(阈值 0.5,和评测一致)
python frame_submit.py --model_path ~/EV-UAV/log/model/unet_latest.pt \
  --thresh 0.5 --out_dir ~/EV-UAV-dataset/val-pred-unet

# 5. 打包 zip(平铺,无子文件夹),上传 Codabench
```

---

## 四、提交格式(关键,别搞错)

- 每个序列一个 txt,命名 `val_000.txt` 对应序列。
- 每行 5 列:`x y t p label`。
- **`t` 必须用 `ev["t"]`(原始 float 毫秒,如 `9.696`),不是 `ev_loc t`(int)**。用错会 Codabench 报 `x/y/t/p columns are not aligned`。
- fmt:`%d %d %.9f %d %d`(和 EV-SpSegNet 提交一致)。
- 全部 txt 直接压 zip(不要子文件夹)。

---

## 五、评测口径备忘

- **IoU / Fa / Acc:本地评测 = 线上 Codabench**(完全一致)。
- **Pd:本地偏高**(eval.py 的 roc_update 把 TN 也计入预测对;Codabench 不含)。**以线上 Pd 为准**。
- 线上实测(epoch2):IoU 0.868, Pd 0.838, Fa 4.58e-6, Acc 0.9057, Score 0.886。

---

## 六、集群部署(SSH 终端,昨天 SSH+sbatch 打通过)

1. **上传**:`cluster_pack.tar.gz`(161MB,含 frame_unet + EV-UAV-dataset + 说明)scp 到工作空间。
2. **SSH 登录 + 解压**(去掉 cluster_pack/ 层级):
   ```bash
   cd /public/home/gaojie007/tep_26summer_/
   tar -xzf cluster_pack.tar.gz --strip-components=1
   ```
3. **环境**:集群预置 `pytorch1.13-py3.8-cuda11.8`(frame_unet 纯 PyTorch,不需要 spconv/HAIS,避开昨天编译困难)。
4. **预处理**:
   ```bash
   python frame_unet/preprocess_frames.py \
     --root <WS>/EV-UAV-dataset --out <WS>/EV-UAV-frames
   ```
5. **训练大模型**(base=128,A100,~15 分钟;nohup 防断开):
   ```bash
   nohup python frame_unet/train_frame.py \
     --root <WS>/EV-UAV-dataset --frame_dir <WS>/EV-UAV-frames \
     --save_dir <WS>/output --epochs 30 --batch_size 16 --base 128 \
     > train.log 2>&1 &
   tail -f train.log
   ```
6. **评测 + 提交**:`eval_frame.py` + `frame_submit.py`,权重回传本地后打包上传 Codabench。

> 注意:昨天 `Authentication failed` 是 web 表单连 GPU 节点的问题;SSH 登录后直接跑不受影响。若 SSH 也认证失败,检查账号/密钥/跳板机。

---

## 七、风险与待办

- **val 0.886 ≠ test 0.886**:阶段二(8-28~8-31)用全新 test,分布可能不同,泛化未验证。用户当前无 test 数据,需搞清阶段二 test 怎么获取(下载 or 提交模型)。
- 本地 RTX 5060 训练慢(epoch2 后 ~4分钟/epoch),大模型必上集群。
- 集群 py3.8 跑 py3.10 写的代码:frame_unet 用的都是标准 API,预计兼容,若有报错按提示修。

---

## 八、当前状态

| 项 | 状态 |
|---|---|
| 保底(旧方案 EV-SpSegNet) | 0.7829 已提交 |
| 冲高(帧+U-Net epoch2) | 0.886 已提交(格式修复后) |
| 下一步 | 集群 base=128 大模型 + 30 epoch,冲 0.92+ |
