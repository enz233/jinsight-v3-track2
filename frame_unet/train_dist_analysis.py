"""分析 train 集目标空间分布: 找右下角集中 / 目标多的序列(类似 val_023)。"""
import os
import numpy as np

root = '/home/enz/EV-UAV-dataset/train'
files = sorted([f for f in os.listdir(root) if f.endswith('.npz')])
W, H = 346, 260

print(f"{'序列':<15} {'目标数':>7} {'右下占比':>8} {'右下漏检相关':>10} {'总事件':>8}")
# 右下占比高的序列(类似 val_023)
res = []
for fn in files:
    d = np.load(os.path.join(root, fn))
    ev_loc = d['ev_loc']
    evs = d['evs_norm']
    label = evs[:, 4].astype(np.int64)
    x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
    gt = label == 1
    n_gt = int(gt.sum())
    if n_gt == 0:
        continue
    # 右下象限占比
    right_down = int(((x[gt] >= W//2) & (y[gt] >= H//2)).sum())
    rd_ratio = right_down / n_gt
    res.append((fn, n_gt, rd_ratio, len(label)))

# 按右下占比排序
res.sort(key=lambda r: -r[2])
print("\n=== 右下占比 TOP10(train) ===")
for fn, n_gt, rd, tot in res[:10]:
    print(f"{fn:<15} {n_gt:>7} {100*rd:>7.1f}% {'':>10} {tot:>8}")

# 类似 val_023: 右下占比>50% 且 目标数>2000
print("\n=== 类似 val_023(右下占比>50% 且 目标数>2000) ===")
sim = [r for r in res if r[2] > 0.5 and r[1] > 2000]
if sim:
    for fn, n_gt, rd, tot in sim:
        print(f"  {fn}: 目标={n_gt}, 右下占比={100*rd:.1f}%")
else:
    print("  无")

# 所有序列右下占比的分布
rds = [r[2] for r in res]
print(f"\n=== 右下占比分布(train {len(res)}序列) ===")
for lo, hi in [(0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.65), (0.65, 1.0)]:
    c = sum(1 for r in rds if lo <= r < hi)
    print(f"  {lo:.2f}-{hi:.2f}: {c} 序列")

# 对比: val_023 的位置
print(f"\nval_023 右下占比 66.2%, 目标数 5990 (val)")
