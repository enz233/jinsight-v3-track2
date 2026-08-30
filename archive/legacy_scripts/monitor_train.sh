#!/usr/bin/env bash
# EV-UAV 训练持续监控:每 10 秒刷新一次关键状态。Ctrl+C 退出。
while true; do
  clear
  echo "===== EV-UAV 训练监控  $(date '+%H:%M:%S') ====="
  proc=$(pgrep -af "python.*train\.py" | grep -v bash | head -1)
  if [ -n "$proc" ]; then
    echo "[进程] 存活: $proc"
  else
    echo "[进程] !! 不存在(已结束或崩溃)"
  fi
  echo "--- 最近训练进度 ---"
  tail -c 400 "$HOME/train2.log" 2>/dev/null | tr '\r' '\n' | grep -E "Epoch|loss=" | tail -3
  echo "--- 模型权重 ---"
  ls -la "$HOME/EV-UAV/log/model/" 2>/dev/null | grep -E "best_iou|best_loss" || echo "(还没有)"
  echo "--- GPU ---"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
  sleep 10
done
