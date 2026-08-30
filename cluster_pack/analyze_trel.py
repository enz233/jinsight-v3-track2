"""检验假设: time_enc 失败是否因为"平均相对时刻"在极小目标上信噪比太低。

不用训练。对序列直接统计:
  1) 目标事件 vs 背景事件的 t_rel 分布差异(t_rel 通道有没有判别力)
  2) 目标像素在 50ms 桶内的事件稀疏度(均值时刻的样本量)
  3) 对照: ctx2v2 用的跨箱空间位移信息是否更丰富(目标在相邻箱像素重合度)

用法: python analyze_trel.py [seq1.npz seq2.npz ...]
"""
import numpy as np
import sys
import os

H, W, BIN_MS, N_BINS = 260, 346, 50, 160
DATA = 'EV-UAV-dataset'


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

    # ── 1. t_rel 判别力: 目标 vs 背景 直方图
    h_t, _ = np.histogram(t_rel[tgt], bins=10, range=(0, 1), density=True)
    h_b, _ = np.histogram(t_rel[~tgt], bins=10, range=(0, 1), density=True)
    uni = np.full(10, 0.1)
    dev_t = float(np.abs(h_t - uni).sum())   # 目标 t_rel 离均匀多远
    dev_b = float(np.abs(h_b - uni).sum())   # 背景 t_rel 离均匀多远
    jsd = float(np.abs(h_t - h_b).sum() / 2)  # 两分布差异(0=无判别力,1=完全可分)

    # ── 2. 目标像素事件稀疏度(均值时刻的样本量)
    flat = bin_idx * (H * W) + y * W + x
    tgt_flat = flat[tgt]
    uniq, cnts = np.unique(tgt_flat, return_counts=True)
    n_px_bin = len(uniq)                      # 有目标事件的 (像素,桶) 数
    mean_ev = float(cnts.mean())
    frac1 = float((cnts == 1).mean())         # 只有 1 个事件的占比
    frac_le2 = float((cnts <= 2).mean())
    # 对照: 背景像素事件数分布(只取有事件的后台)
    bg_flat = flat[~tgt]
    u_b, c_b = np.unique(bg_flat, return_counts=True)
    bg_frac1 = float((c_b == 1).mean())

    # ── 3. ctx2v2 的跨箱信息: 目标在相邻箱的空间重合度
    #     目标像素集 S_b, 看 S_b 与 S_{b-1} 的 Jaccard(目标位移大小)
    tgt_px = np.zeros((N_BINS, H * W), dtype=bool)
    tgt_px[bin_idx[tgt], y[tgt] * W + x[tgt]] = True
    inter, union, nz = 0, 0, 0
    for b in range(1, N_BINS):
        if tgt_px[b].any() and tgt_px[b - 1].any():
            a, c = tgt_px[b], tgt_px[b - 1]
            inter += (a & c).sum()
            union += (a | c).sum()
            nz += 1
    avg_jac = (inter / union) if union > 0 else 0.0
    n_ov_bins = nz

    print(f"[{name}]")
    print(f"  目标/背景事件数: {tgt.sum()}/{len(tgt)}")
    print(f"  1. t_rel 判别力: 目标偏离均匀={dev_t:.3f} 背景偏离均匀={dev_b:.3f} "
          f"| 两分布差(0~1)={jsd:.3f} {'<== 无判别力' if jsd < 0.15 else ''}")
    print(f"  2. 目标(像素,桶)数={n_px_bin} 平均事件数={mean_ev:.2f} "
          f"单事件占比={frac1:.2%} ≤2事件占比={frac_le2:.2%} (背景单事件占比={bg_frac1:.2%})")
    print(f"  3. 目标相邻箱 Jaccard(跨箱位移信息)={avg_jac:.3f} 有目标相邻箱对={n_ov_bins}")
    print()


if __name__ == '__main__':
    files = sys.argv[1:] or ['val/val_023.npz', 'val/val_000.npz', 'train/train_000.npz']
    for f in files:
        fn = os.path.join(DATA, f) if not os.path.exists(f) else f
        if os.path.exists(fn):
            analyze(fn, os.path.basename(fn))
        else:
            print(f'skip missing: {fn}')
