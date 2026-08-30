#!/bin/bash
# 构建集群上传包 cluster_pack/
# 从本地 EV-UAV 复制干净代码(排除 .git/__pycache__/build/.so 等,集群要重新编译 HAIS)
set -e
WINROOT="/c/Users/25623/Desktop/summer-compition"
SRC="$WINROOT/EV-UAV"
DEST="$WINROOT/cluster_pack"

mkdir -p "$DEST"
# 复制代码,排除不需要的
echo "=== 复制代码(排除构建缓存) ==="
rm -rf "$DEST/EV-UAV"
mkdir -p "$DEST/EV-UAV"
cd "$SRC"
# 用 tar 排除(避免中文/特殊路径问题)
tar --exclude='.git' --exclude='__pycache__' --exclude='build' \
    --exclude='*.egg-info' --exclude='*.so' --exclude='*.pyc' \
    --exclude='log' --exclude='evuav_smoke.py' --exclude='evuav_pipeline_test.py' \
    -cf - . | tar -xf - -C "$DEST/EV-UAV"

# 确认关键文件都在
echo "=== 关键文件检查 ==="
for f in train.py cluster_check.py configs/evisseg_cluster.yaml configs/evisseg_evuav.yaml lib/hais_ops/setup.py dataset/ev_uav.py model/evspsegnet.py; do
  [ -f "$DEST/EV-UAV/$f" ] && echo "OK  $f" || echo "MISSING  $f"
done

# 复制 frame_unet(帧+U-Net,纯 PyTorch,不需要 spconv/HAIS)
echo "=== 复制 frame_unet ==="
rm -rf "$DEST/frame_unet"
cp -r "$WINROOT/frame_unet" "$DEST/frame_unet"
find "$DEST/frame_unet" -name __pycache__ -exec rm -rf {} + 2>/dev/null
ls "$DEST/frame_unet/"

# wheels 已在 cluster_pack/wheels
echo "=== wheels ==="
ls "$DEST/wheels/"

# 上传说明
cat > "$DEST/上传说明.txt" <<'EOF'
=== EV-UAV 集群上传包 ===
【已包含】
  EV-UAV/      打补丁的代码(含 cluster_check.py 验证脚本, eviseg_cluster.yaml 集群配置)
  wheels/      spconv_cu118 + cumm_cu118 离线包(cp38)

【还需要上传】(不在本包)
  EV-UAV-dataset/  数据 train/(99) + val/(24), 来自 EV-UAV-dataset 或 训练集、验证集 解压

【工作空间结构】(上传后应为)
  /public/home/gaojie007/tep_26summer_金睛杯/
    ├── EV-UAV/
    ├── EV-UAV-dataset/
    └── wheels/

【Web 表单】
  任务名: evuav_check
  Python代码路径: <工作空间>/EV-UAV/cluster_check.py
  Python参数:     --config <工作空间>/EV-UAV/configs/evisseg_cluster.yaml
  工作空间:       <工作空间>
  框架版本:       pytorch1.13-py3.8-cuda11.8
  Worker: 1

【数据上传】
  EV-UAV-dataset/ 下直接是 train/ 和 val/ 两个文件夹。
  若没有现成 EV-UAV-dataset, 从 训练集、验证集/ 里把 train/ 和 val/ 复制成 EV-UAV-dataset/train 和 EV-UAV-dataset/val。
EOF

echo "=== 完成 ==="
du -sh "$DEST"/* 2>/dev/null
