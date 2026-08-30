"""论文图 4 数据:目标 (像素,桶) 事件稀疏度 + t_rel 判别力(全 24 val 序列)。

在笔记-01 analyze_trel.py 基础上,扩展为:
  1) 全部 24 个 val 序列逐个统计单事件占比/均值时刻样本量
  2) 汇总总体统计(未加权 + 按 n_px_bin 加权)
  3) 导出汇总 CSV + t_rel 直方图数据(fig4 用)

用法: python analyze_paper_fig4.py
输出: cluster_pack/fig4_sparsity.csv, cluster_pack/fig4_trel_hist.csv
"""
import numpy as np
import os
import csv

H, W, BIN_MS, N_BINS = 260, 346, 50, 160
DATA = 'EV-UAV-dataset'
VAL = sorted(f'val/val_{i:03d}.npz' for i in range(24))


def load(fn):
    d = np.load(fn)
    ev_loc, evs = d['ev_loc'], d['evs_norm']
    x = ev_loc[:, 0].astype(np.int64)
    y = ev_loc[:, 1].astype(np.int64)
    t = ev_loc[:, 2].astype(np.int64)
    p = evs[:, 3].astype(np.int64)
    label = evs[:, 4].astype(np.int64)
    return x, y, t, p, label


def analyze(fn, name):
    x, y, t, p, label = load(fn)
    tgt = label == 1
    bin_idx = np.clip(t // BIN_MS, 0, N_BINS - 1)
    t_rel = (t % BIN_MS).astype(np.float32) / BIN_MS

    # t_rel 判别力(10 桶直方图, 密度归一)
    h_t, _ = np.histogram(t_rel[tgt], bins=10, range=(0, 1), density=True)
    h_b, _ = np.histogram(t_rel[~tgt], bins=10, range=(0, 1), density=True)
    jsd = float(np.abs(h_t - h_b).sum() / 2)

    # 目标 (像素,桶) 稀疏度
    flat = bin_idx * (H * W) + y * W + x
    tgt_flat = flat[tgt]
    uniq, cnts = np.unique(tgt_flat, return_counts=True)
    n_px_bin = len(uniq)
    mean_ev = float(cnts.mean())
    frac1 = float((cnts == 1).mean())
    frac_le2 = float((cnts <= 2).mean())

    print(f"[{name}] tgt_events={tgt.sum()} px_bins={n_px_bin} mean_ev={mean_ev:.2f} "
          f"frac1={frac1:.3f} frac_le2={frac_le2:.3f} jsd={jsd:.3f}")
    return dict(seq=name, tgt_events=int(tgt.sum()), n_px_bin=n_px_bin,
                mean_ev=mean_ev, frac1=frac1, frac_le2=frac_le2, jsd=jsd,
                h_t=h_t, h_b=h_b)


def main():
    rows, h_t_all, h_b_all, n_px_all = [], None, None, 0
    for v in VAL:
        fn = os.path.join(DATA, v)
        if not os.path.exists(fn):
            print(f'skip missing: {fn}')
            continue
        r = analyze(fn, os.path.basename(fn))
        rows.append(r)
        n_px_all += r['n_px_bin']
        w = r['n_px_bin']
        h_t_all = (r['h_t'] * w) if h_t_all is None else h_t_all + r['h_t'] * w
        h_b_all = (r['h_b'] * w) if h_b_all is None else h_b_all + r['h_b'] * w

    if not rows:
        return
    # 总体统计
    frac1 = np.array([r['frac1'] for r in rows])
    mean_ev = np.array([r['mean_ev'] for r in rows])
    n_px = np.array([r['n_px_bin'] for r in rows])
    wfrac1 = float((frac1 * n_px).sum() / n_px_all)
    wmean = float((mean_ev * n_px).sum() / n_px_all)
    wle2 = float((np.array([r['frac_le2'] for r in rows]) * n_px).sum() / n_px_all)
    print('\n=== 24 val 汇总 ===')
    print(f'平均(未加权) 单事件占比 frac1 = {frac1.mean():.3f} (median {np.median(frac1):.3f})')
    print(f'按 px_bins 加权 单事件占比   = {wfrac1:.3f}')
    print(f'加权 ≤2事件占比              = {wle2:.3f}')
    print(f'加权 均值时刻样本量 mean_ev  = {wmean:.2f}')

    # 导出 CSV
    with open('fig4_sparsity.csv', 'w', newline='') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(['seq', 'tgt_events', 'n_px_bin', 'mean_ev', 'frac1', 'frac_le2', 'jsd'])
        for r in rows:
            wcsv.writerow([r['seq'], r['tgt_events'], r['n_px_bin'],
                           f"{r['mean_ev']:.3f}", f"{r['frac1']:.3f}",
                           f"{r['frac_le2']:.3f}", f"{r['jsd']:.3f}"])
        wcsv.writerow(['AGGREGATE', '', n_px_all, f"{wmean:.3f}", f"{wfrac1:.3f}",
                       f"{wle2:.3f}", ''])
    with open('fig4_trel_hist.csv', 'w', newline='') as f:
        wcsv = csv.writer(f)
        wcsv.writerow(['bin_center', 'tgt_density', 'bg_density'])
        for i in range(10):
            wcsv.writerow([f"{i/10+0.05:.2f}", f"{h_t_all[i]/n_px_all:.4f}",
                           f"{h_b_all[i]/n_px_all:.4f}"])
    print('导出: fig4_sparsity.csv / fig4_trel_hist.csv')


if __name__ == '__main__':
    main()
