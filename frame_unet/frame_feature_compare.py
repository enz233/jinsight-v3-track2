"""对比 train_088(漏检) vs train_044(学得好) 的帧特征,找差异。"""
import numpy as np

def analyze(fn):
    d = np.load(fn)
    ev_loc = d['ev_loc']; evs = d['evs_norm']
    x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
    t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
    label = evs[:, 4].astype(np.int64)
    n_bins = 160
    bin_idx = np.clip(t // 50, 0, n_bins - 1)
    H, W = 260, 346
    frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
    pos_m = (p == 1); neg_m = (p == 0)
    np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
    np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
    lab = np.zeros((n_bins, H, W), dtype=np.float32)
    np.add.at(lab, (bin_idx[label == 1], y[label == 1], x[label == 1]), 1)
    # 统计
    tot_pos = frames[:, 0].sum(); tot_neg = frames[:, 1].sum()
    target_pix = (lab > 0).sum()  # 目标占据的像素数(全帧)
    print(f"{fn.split('/')[-1]}: 正事件={tot_pos:.0f} 负事件={tot_neg:.0f} 目标像素={target_pix:.0f} ({100*target_pix/(n_bins*H*W):.3f}% of frame)")
    # 每桶目标像素数
    per_bin_target = (lab > 0).sum(axis=(1, 2))
    print(f"  每桶目标像素: 均值={per_bin_target[per_bin_target>0].mean():.1f} 最大={per_bin_target.max()}")
    # 每桶总事件数
    per_bin_ev = frames.sum(axis=(1, 2))
    print(f"  每桶总事件: 均值={per_bin_ev[per_bin_ev>0].mean():.1f} 最大={per_bin_ev.max():.0f}")
    # 目标像素里,正/负极性占比
    target_pos = frames[:, 0][lab > 0].sum()
    return target_pix

print("=== 学得好的 train_044 ===")
analyze('/home/enz/EV-UAV-dataset/train/train_044.npz')
print("\n=== 漏检的 train_088 ===")
analyze('/home/enz/EV-UAV-dataset/train/train_088.npz')
print("\n=== 漏检的 val_023 ===")
analyze('/home/enz/EV-UAV-dataset/val/val_023.npz')
