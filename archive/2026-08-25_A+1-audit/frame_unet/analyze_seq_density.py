"""逐序列事件密度/目标运动统计分析 —— 为 A+1 判读配套(科研分析, 非比赛分数)。

目的:验证 A+1(temporal aggregation)的收益是否与 event density / target motion 强相关:
  稀疏序列 +0 / 高密度 +0.01 / 高速 +0.02
  → 论文故事 = "temporal aggregation 的收益取决于事件密度/运动状态", 而非"新输入格式"。

对每个序列输出(以 bin_ms 为粒度, 默认 5ms 对齐 A+1 底帧):
  n_events / n_tgt / n_bg / tgt_frac                事件总量与目标占比
  active_frac / mean_bin / max_bin                  事件密度分布(时间活跃度/峰值)
  n_tgt_bins / tgt_per_bin                          目标事件的时间分布
  tgt_bbox_w / tgt_bbox_h / tgt_spread              目标空间范围(bbox + 像素标准差)
  motion                                          目标质心相邻活动箱位移均值(运动速度代理)
  tgt_bg_ratio                                    目标/背景事件比(信噪比代理)

用法(集群登录节点 CPU 即可, 不占 GPU, 也无需 GPU):
  python frame_unet/analyze_seq_density.py --root ~/tep_26summer_/EV-UAV-dataset --bin_ms 5
输出: stdout 表格 + --out CSV(默认 ./seq_density.csv)。

与 A+1 判读对接: A+1 per-seq IoU/Pd 出来后可与此 CSV 按 seq 名 merge,
  画 "A+1 增益 vs mean_bin / motion / tgt_frac" 散点, 判断收益结构。
"""
import os
import argparse
import csv
import sys
import numpy as np


def analyze(fn, bin_ms, H=260, W=346):
    d = np.load(fn)
    ev = d['ev_loc']          # (N,3) x,y,t
    evs = d['evs_norm']       # (N,6) col3=polarity col4=label
    n = ev.shape[0]
    if n == 0:
        return None
    x, y, t = ev[:, 0], ev[:, 1], ev[:, 2]
    tgt = evs[:, 4].astype(np.int64) == 1
    n_bins = int(np.clip(t.max() // bin_ms, 1, 8000 // bin_ms)) + 1
    bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)

    cnt_all = np.bincount(bin_idx, minlength=n_bins)
    cnt_tgt = np.bincount(bin_idx[tgt], minlength=n_bins) if tgt.any() else np.zeros(n_bins, dtype=np.int64)
    active = cnt_all > 0
    tgt_active = cnt_tgt > 0

    tx, ty = x[tgt], y[tgt]
    bbox_w = bbox_h = spread = motion = 0.0
    if tx.size:
        bbox_w = int(tx.max() - tx.min() + 1)
        bbox_h = int(ty.max() - ty.min() + 1)
        spread = float(np.sqrt(tx.var() + ty.var()))
        # 目标质心逐 bin 轨迹 → 相邻活动箱位移均值(运动速度代理)
        tbin = bin_idx[tgt]
        cx = np.zeros(n_bins); cy = np.zeros(n_bins); cnt_c = np.zeros(n_bins)
        np.add.at(cx, tbin, tx); np.add.at(cy, tbin, ty); np.add.at(cnt_c, tbin, 1.0)
        ok = cnt_c > 0
        cx[ok] /= cnt_c[ok]; cy[ok] /= cnt_c[ok]
        seq_bins = np.nonzero(ok)[0]
        if seq_bins.size > 1:
            motion = float(np.hypot(cx[seq_bins[1:]] - cx[seq_bins[:-1]],
                                    cy[seq_bins[1:]] - cy[seq_bins[:-1]]).mean())
    return {
        'seq': os.path.basename(fn).replace('.npz', ''),
        'n_events': int(n),
        'n_tgt': int(tgt.sum()),
        'n_bg': int((~tgt).sum()),
        'tgt_frac': float(tgt.mean()),
        'active_frac': float(active.mean()),
        'mean_bin': float(cnt_all.mean()),
        'max_bin': float(cnt_all.max()),
        'n_tgt_bins': int(tgt_active.sum()),
        'tgt_per_bin': float(cnt_tgt[tgt_active].mean()) if tgt_active.any() else 0.0,
        'tgt_bbox_w': bbox_w,
        'tgt_bbox_h': bbox_h,
        'tgt_spread': spread,
        'motion': motion,
        'tgt_bg_ratio': float(tgt.sum()) / max(1e-6, float((~tgt).sum())),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='',
                   help='数据集根目录(含 train/val 子目录); 本地测试时可不给, --modes 给具体子目录路径')
    p.add_argument('--bin_ms', type=int, default=5)
    p.add_argument('--out', default='seq_density.csv')
    p.add_argument('--modes', default='train,val')
    args = p.parse_args()

    rows = []
    for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
        root = os.path.join(args.root, mode) if args.root else mode
        files = sorted(f for f in os.listdir(root) if f.endswith('.npz'))
        for fn in files:
            r = analyze(os.path.join(root, fn), args.bin_ms)
            if r:
                rows.append(r)
                print(f'{r["seq"]:>10} events={r["n_events"]:>7} tgt={r["n_tgt"]:>6} '
                      f'tgt_frac={r["tgt_frac"]:.3f} active={r["active_frac"]:.2f} '
                      f'mean_bin={r["mean_bin"]:.1f} max_bin={r["max_bin"]:>5.0f} '
                      f'bbox={r["tgt_bbox_w"]}x{r["tgt_bbox_h"]} spread={r["tgt_spread"]:.1f} '
                      f'motion={r["motion"]:.1f} T/B={r["tgt_bg_ratio"]:.4f}', flush=True)

    cols = ['seq', 'n_events', 'n_tgt', 'n_bg', 'tgt_frac', 'active_frac', 'mean_bin', 'max_bin',
            'n_tgt_bins', 'tgt_per_bin', 'tgt_bbox_w', 'tgt_bbox_h', 'tgt_spread', 'motion', 'tgt_bg_ratio']
    with open(args.out, 'w', newline='') as f:
        cw = csv.DictWriter(f, cols)
        cw.writeheader()
        cw.writerows(rows)
    print(f'--- saved {args.out} ({len(rows)} seqs, bin_ms={args.bin_ms})', file=sys.stderr)


if __name__ == '__main__':
    main()
