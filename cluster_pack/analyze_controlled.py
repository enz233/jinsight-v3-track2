# -*- coding: utf-8 -*-
"""
Controlled analysis (paper §5.2 补强): target-size 维度 + 多因子回归 + 偏相关
数据: frame_unet/m1_merged.csv (24 val 序列, a2/ctx2v2 per-seq IoU + 15 特征)
输出: 分桶均值表 / Spearman 全表(含 tgt_size) / OLS 多因子回归 / motion 控制下的偏相关
口径: dIoU = a2_iou - ctx2v2_iou (A+1 细时序表示的退化量, 负=退化)
"""
import numpy as np
import pandas as pd
from scipy import stats

CSV = "frame_unet/m1_merged.csv"
df = pd.read_csv(CSV)
df["tgt_size"] = np.sqrt(df["tgt_bbox_w"] * df["tgt_bbox_h"])
df["dIoU"] = df["a2_iou"] - df["ctx2v2_iou"]
n = len(df)
print(f"n = {n} sequences; dIoU mean {df.dIoU.mean():+.3f} (negative = degradation)\n")

# ── 1. Spearman 全表(补 tgt_size 维度)──────────────────────────
feats = ["motion", "tgt_spread", "tgt_per_bin", "max_bin", "mean_bin",
         "tgt_frac", "tgt_bbox_w", "tgt_bbox_h", "tgt_size", "tgt_bg_ratio"]
print("== Spearman: dIoU vs features ==")
rows = []
for f in feats:
    r, p = stats.spearmanr(df[f], df["dIoU"])
    rows.append((f, r, p))
    print(f"  {f:12s} r={r:+.3f}  p={p:.3f}")

# ── 2. 分桶(四分位)均值: motion / tgt_size / tgt_per_bin ──────
def quartiles(col, label):
    try:
        q = pd.qcut(df[col], 4, duplicates="drop")
    except ValueError:
        q = pd.qcut(df[col].rank(method="first"), 4)
    g = df.groupby(q, observed=True)["dIoU"].agg(["mean", "count"])
    print(f"\n== ΔIoU quartile means by {label} ==")
    for (idx, row) in g.iterrows():
        print(f"  {str(idx):20s} mean={row['mean']:+.3f}  n={int(row['count'])}")

quartiles("motion", "motion")
quartiles("tgt_size", "target size (sqrt(w*h))")
quartiles("tgt_per_bin", "target events per 5ms bin")

# ── 3. OLS 多因子回归: dIoU ~ motion + tgt_per_bin + tgt_size ──
def ols(X, y, names):
    X = np.column_stack([np.ones(len(y))] + [X[:, j] for j in range(X.shape[1])])
    beta, res, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    df_res = len(y) - X.shape[1]
    sigma2 = (res if np.ndim(res) else np.array([0.0]))
    sse = float(((y - X @ beta) ** 2).sum())
    mse = sse / df_res
    cov = mse * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), df_res)
    r2 = 1 - sse / float(((y - y.mean()) ** 2).sum())
    print(f"\n== OLS: dIoU ~ {' + '.join(names)}  (R2={r2:.3f}, df={df_res}) ==")
    for nm, b, pv in zip(["intercept"] + names, beta, p):
        print(f"  {nm:14s} beta={b:+.4f}  p={pv:.3f}")

Y = df["dIoU"].values
X3 = df[["motion", "tgt_per_bin", "tgt_size"]].values
ols(X3, Y, ["motion", "tgt_per_bin", "tgt_size"])
X4 = df[["motion", "tgt_spread", "tgt_per_bin", "tgt_size"]].values
ols(X4, Y, ["motion", "tgt_spread", "tgt_per_bin", "tgt_size"])

# ── 4. 偏相关: density(dIoU) | motion 控制(rank 残差法)────────
def partial_spearman(x, y, z):
    """Spearman partial correlation of x,y controlling z (rank-residual method)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    def resid(a, b):
        A = np.column_stack([np.ones(len(a)), b])
        coef, *_ = np.linalg.lstsq(A, a, rcond=None)
        return a - A @ coef
    ex, ey = resid(rx, rz), resid(ry, rz)
    r, p = stats.pearsonr(ex, ey)
    return r, p

print("\n== Partial Spearman (controlling motion) ==")
for f in ["tgt_per_bin", "mean_bin", "tgt_size", "tgt_spread"]:
    r, p = partial_spearman(df[f].values, Y, df["motion"].values)
    print(f"  dIoU ~ {f:12s} | motion : r={r:+.3f}  p={p:.3f}")

# ── 5. baseline 难度: ctx2v2 IoU 与各因子的相关(独立于 A+1)────
print("\n== Spearman: ctx2v2 IoU (baseline difficulty) vs features ==")
for f in ["motion", "tgt_size", "tgt_per_bin", "tgt_frac", "n_events"]:
    r, p = stats.spearmanr(df[f], df["ctx2v2_iou"])
    print(f"  {f:12s} r={r:+.3f}  p={p:.3f}")

# ── 6. 导出 CSV(论文表格用)─────────────────────────────────────
out = pd.DataFrame(rows, columns=["feature", "spearman_r", "p"])
out.to_csv("cluster_pack/controlled_spearman.csv", index=False)
print("\nsaved -> cluster_pack/controlled_spearman.csv")
