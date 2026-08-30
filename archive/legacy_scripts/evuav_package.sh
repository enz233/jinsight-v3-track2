#!/usr/bin/env bash
set -e
SRC="$HOME/EV-UAV"
WINROOT="/mnt/c/Users/25623/Desktop/summer-compition"
STAGE="$HOME/handoff/EV-UAV-handoff"
rm -rf "$HOME/handoff"
mkdir -p "$STAGE/EV-UAV" "$STAGE/scripts" "$STAGE/docs" "$STAGE/weights"

# 1. 打补丁的完整代码(排除构建产物/日志/权重,权重单独放 weights/)
tar --exclude='.git' --exclude='__pycache__' --exclude='build' \
    --exclude='*.egg-info' --exclude='*.so' --exclude='log' \
    -cf - -C "$SRC" . | tar -xf - -C "$STAGE/EV-UAV"

# 2. 环境/打包脚本
cp "$HOME/evuav_setup.sh" "$HOME/evuav_build_hais.sh" "$STAGE/scripts/"
cp "$WINROOT/make_submission_zip.py" "$STAGE/scripts/"

# 3. 文档
cp "$WINROOT/训练说明.md" "$WINROOT/优化指南.md" "$STAGE/docs/"

# 4. 权重(当前最优,作为预训练微调起点)
cp "$SRC/log/model/best_iou_seed37.pt" "$STAGE/weights/"

# 4b. 数据集(train + val, 无标签的 test 集官方未公开)
mkdir -p "$STAGE/EV-UAV-dataset"
cp -r "$HOME/EV-UAV-dataset/train" "$STAGE/EV-UAV-dataset/"
cp -r "$HOME/EV-UAV-dataset/val" "$STAGE/EV-UAV-dataset/"

# 5. 先读我
cat > "$STAGE/00_先读我.txt" <<'EOF'
========== EV-UAV 赛道二 交接包 ==========

【内容清单】
  EV-UAV/         打补丁的完整代码(含 val_Challenge2.py、评测/阈值扫描/补洞脚本)
  EV-UAV-dataset/ 数据集 train/(99) + val/(24),已包含
  scripts/        环境搭建脚本(evuav_setup.sh、evuav_build_hais.sh)、打包脚本
  docs/           训练说明.md、优化指南.md
  weights/        当前最优权重 best_iou_seed37.pt(预训练微调起点)

【此包之外还需要】
  1. Codabench 账号(比赛 17556, 赛道二)

【快速开始】
  1. 装 WSL2 Ubuntu + miniconda
  2. bash scripts/evuav_setup.sh             # 建 evuav 环境
  3. bash scripts/evuav_build_hais.sh        # 编译 HAIS 算子
  4. 修改 EV-UAV/configs/evisseg_evuav.yaml 里的路径(改成你的机器):
       DATA.root          = 你的数据集根(含 train/ val/),默认 /home/enz/EV-UAV-dataset
       TRAIN.model_save_root / TEST.model_path = 你的模型目录
  5. 训练:  cd EV-UAV && conda activate evuav
            python train.py --config $HOME/EV-UAV/configs/evisseg_evuav.yaml
  6. 评测/提交: 见 docs/训练说明.md 第4节 和 docs/优化指南.md 第6节

【重要注意】
  · 必须用 --config 指定配置文件(configs.py 在 import 时读它,默认路径是别人机器的)
  · RTX 50系(Blackwell)必须用 cu128 的 torch,本包脚本已适配
  · import HAIS_OP 之前必须先 import torch
  · Windows 拷贝 .sh/.py 后先 sed -i 's/\r$//' 去 CRLF(脚本内部已有此处理)
EOF

# 6. 打包 zip(平铺相对路径)
PY=$HOME/miniconda3/envs/evuav/bin/python
[ -x "$PY" ] || PY=/usr/bin/python3
"$PY" - "$STAGE" "$HOME/handoff/EV-UAV-handoff.zip" <<'PY'
import sys, os, zipfile
stage, zpath = sys.argv[1], sys.argv[2]
base = os.path.dirname(stage)
with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(stage):
        for f in files:
            full = os.path.join(root, f)
            z.write(full, os.path.relpath(full, base))
print("zipped to", zpath, os.path.getsize(zpath), "bytes")
PY

# 7. 拷到 Windows
cp "$HOME/handoff/EV-UAV-handoff.zip" "$WINROOT/"
echo "=== 完成, Windows 端: ==="
ls -la "$WINROOT/EV-UAV-handoff.zip"
echo "=== 包内结构 ==="
"$PY" -c "import zipfile; z=zipfile.ZipFile('$WINROOT/EV-UAV-handoff.zip'); n=z.namelist(); print(len(n),'个文件'); print('\n'.join(n[:30]))"
