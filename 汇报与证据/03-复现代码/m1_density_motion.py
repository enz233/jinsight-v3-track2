"""M1: ΔIoU(a2−ctx2v2) × 事件密度/运动 相关性 —— A+1 退化机制的最后一环证据。

导师 8-25 定调: 这是唯一值得再补的机制证据。
假设: density↑ / motion↑ → A2 越差(细粒度 bin 在高密度产生 spatial competition/fragmentation;
temporal fragmentation 与运动位移相关)。若 density 与 motion 都相关 → 得到 representation failure surface。

数据源:
  seq_density.csv (本地已生成, 15 特征列: mean_bin/max_bin/tgt_per_bin/motion/tgt_bg_ratio/tgt_spread/...)
  m1_iou.csv      (本脚本所在目录, 三列 seq,a2_iou,ctx2v2_iou; a2 来自 eval_thr 0.10 档, ctx2v2 来自 eval_cmp_223236.log)

输出:
  1) 各特征与 ΔIoU 的 Spearman r + p (排序)
  2) 合并表保存 m1_merged.csv
用法: python m1_density_motion.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------- 1. a2_ep25 per-seq IoU(评估脚本输出, thresh 0.10) ----------
A2_IOU = {
    'val_000': 0.934, 'val_001': 0.584, 'val_002': 0.813, 'val_003': 0.613,
    'val_004': 0.951, 'val_005': 0.601, 'val_006': 0.664, 'val_007': 0.893,
    'val_008': 0.850, 'val_009': 0.869, 'val_010': 0.769, 'val_011': 0.888,
    'val_012': 0.941, 'val_013': 0.910, 'val_014': 0.276, 'val_015': 0.648,
    'val_016': 0.593, 'val_017': 0.462, 'val_018': 0.702, 'val_019': 0.431,
    'val_020': 0.727, 'val_021': 0.284, 'val_022': 0.596, 'val_023': 0.151,
}

# ---------- 2. 合并 ----------
iou_csv = os.path.join(HERE, 'm1_iou.csv')
iou = pd.read_csv(iou_csv) if os.path.exists(iou_csv) else pd.DataFrame({'seq': list(A2_IOU)})
if 'a2_iou' not in iou.columns:
    iou['a2_iou'] = iou['seq'].map(A2_IOU)
assert 'ctx2v2_iou' in iou.columns, "m1_iou.csv 缺少 ctx2v2_iou 列(把 eval_cmp_223236.log 的 ctx2v2_ep20 per-seq IoU 填进来)"

density = pd.read_csv(os.path.join(ROOT, 'seq_density.csv'))
df = iou.merge(density, on='seq', how='inner')
df['dIoU'] = df['a2_iou'] - df['ctx2v2_iou']
df = df.sort_values('dIoU')
df.to_csv(os.path.join(HERE, 'm1_merged.csv'), index=False)

# ---------- 3. 特征相关 ----------
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    r = (ra * rb).sum() / (np.sqrt((ra ** 2).sum() * (rb ** 2).sum()) + 1e-12)
    n = len(a)
    if n > 2:
        t = r * np.sqrt((n - 2) / max(1 - r * r, 1e-12))
        from math import erf
        p = 1 - 0.5 * (1 + erf(np.abs(t) / np.sqrt(2)))
    else:
        p = 1.0
    return r, p

FEATS = ['mean_bin', 'max_bin', 'n_tgt_bins', 'tgt_per_bin', 'motion',
         'tgt_bg_ratio', 'tgt_spread', 'tgt_frac', 'active_frac', 'n_events', 'n_tgt', 'n_bg']
print(f"{'seq':<10}{'a2':>6}{'ctx2':>6}{'dIoU':>7}  density(mb)  motion  tgt_per_bin  tgt_bg  spread")
for _, r in df.iterrows():
    print(f"{r['seq']:<10}{r['a2_iou']:>6.3f}{r['ctx2v2_iou']:>6.3f}{r['dIoU']:>7.3f}"
          f"  {r['mean_bin']:>11.1f}  {r['motion']:>6.1f}  {r['tgt_per_bin']:>11.2f}"
          f"  {r['tgt_bg_ratio']:>7.4f}  {r['tgt_spread']:>6.1f}")

print("\n=== Spearman r(ΔIoU) 排序 ===")
res = []
for f in FEATS:
    if f in df.columns and df[f].nunique() > 1:
        r, p = spearman(df['dIoU'], df[f])
        res.append((f, r, p))
res.sort(key=lambda x: -abs(x[1]))
for f, r, p in res:
    print(f"  {f:<14} r={r:+.3f}  p={p:.3f}")

print(f"\n共 {len(df)} 个 val 序列; 合并表: frame_unet/m1_merged.csv")
print("判读: density(mean_bin) 或 motion 的 |r| 显著(>0.4 且 p<0.05) → 支持 temporal-spatial trade-off;")
print("      若两者都显著 → representation failure surface 成立, 不只是'A+1 不好'。")
