"""分析 val_023 的目标空间/时间分布,确认与右下角漏检的关系。"""
import numpy as np

root = '/home/enz/EV-UAV-dataset/val/val_023.npz'
d = np.load(root)
ev_loc = d['ev_loc']          # (N,3) x,y,t
evs = d['evs_norm']           # (N,6) x_n,y_n,t_n,p,label,name
label = evs[:, 4].astype(np.int64)
x = ev_loc[:, 0].astype(np.int64)
y = ev_loc[:, 1].astype(np.int64)
t = ev_loc[:, 2].astype(np.int64)

gt_mask = label == 1
gt_x, gt_y, gt_t = x[gt_mask], y[gt_mask], t[gt_mask]
print(f"val_023: 总事件 {len(label)}, 目标事件 {int(gt_mask.sum())}")
print(f"目标 x 范围: {gt_x.min()}-{gt_x.max()} (W=346)")
print(f"目标 y 范围: {gt_y.min()}-{gt_y.max()} (H=260)")
print(f"目标 t 范围: {gt_t.min()}-{gt_t.max()} (ms)")

# 四象限分布
W, H = 346, 260
print("\n--- 目标事件四象限分布 ---")
for name, (x0, x1, y0, y1) in [("左上", (0, W//2, 0, H//2)), ("右上", (W//2, W, 0, H//2)),
                                ("左下", (0, W//2, H//2, H)), ("右下", (W//2, W, H//2, H))]:
    m = (gt_x >= x0) & (gt_x < x1) & (gt_y >= y0) & (gt_y < y1)
    print(f"  {name}: {int(m.sum())} 目标事件 ({100*m.sum()/max(len(gt_x),1):.1f}%)")

# 边缘集中?
print("\n--- 右下角细分(右下象限再分4块) ---")
for name, (x0, x1, y0, y1) in [("右中下", (W//2, int(W*0.75), H//2, int(H*0.75))),
                                ("右下角", (int(W*0.75), W, int(H*0.75), H)),
                                ("右中", (int(W*0.75), W, H//2, int(H*0.75))),
                                ("中下", (W//2, int(W*0.75), int(H*0.75), H))]:
    m = (gt_x >= x0) & (gt_x < x1) & (gt_y >= y0) & (gt_y < y1)
    print(f"  {name}: {int(m.sum())} ({100*m.sum()/max(len(gt_x),1):.1f}%)")

# 时间分布
print("\n--- 目标时间分布(4段) ---")
tmin, tmax = gt_t.min(), gt_t.max()
for lo, hi in [(tmin, tmin+(tmax-tmin)*0.25), (tmin+(tmax-tmin)*0.25, tmin+(tmax-tmin)*0.5),
               (tmin+(tmax-tmin)*0.5, tmin+(tmax-tmin)*0.75), (tmin+(tmax-tmin)*0.75, tmax)]:
    m = (gt_t >= lo) & (gt_t < hi)
    print(f"  t[{lo:.0f}-{hi:.0f}]: {int(m.sum())} 目标事件")

# 目标连续性: 有多少个不同时刻(50ms桶), 每个桶目标数
bins = np.arange(tmin, tmax+50, 50)
per_bin = np.histogram(gt_t, bins=bins)[0]
print(f"\n目标占用的50ms桶数: {int((per_bin>0).sum())} (总桶 {len(per_bin)})")
print(f"每桶目标事件均值: {per_bin[per_bin>0].mean():.1f}, 最大: {per_bin.max()}")
