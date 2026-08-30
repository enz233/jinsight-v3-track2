"""frame_unet 漏检分析:目标覆盖率 / 空间分布 / 难样本率。
输入: frame_unet 权重, 输出: GT目标事件中被漏检(pred<0.3)的分布。
"""
import os, sys, argparse
import numpy as np
import torch

sys.path.insert(0, '/home/enz/EV-UAV')
from unet import UNet

H, W = 260, 346


def load_event_preds(args):
    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms
    n_bins = 8000 // bin_ms
    data = []
    for sample, fn in enumerate(files):
        d = np.load(os.path.join(val_root, fn))
        ev_loc = d['ev_loc']; evs = d['evs_norm']
        x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
        t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
        label = evs[:, 4].astype(np.int64)
        bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)
        frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
        pos_m = (p == 1); neg_m = (p == 0)
        np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
        np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
        frames = np.log1p(frames)
        probs = np.zeros((n_bins, H, W), dtype=np.float32)
        bs = 16
        with torch.no_grad():
            for i in range(0, n_bins, bs):
                chunk = torch.from_numpy(frames[i:i+bs]).to(device)
                prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
                probs[i:i+bs] = prob
        preds = probs[bin_idx, y, x]
        data.append(dict(pred=preds, label=label, x=x, y=y, t=t, fn=fn))
    return data


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--model_path', required=True)
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    args = p.parse_args()

    data = load_event_preds(args)

    # 汇总目标事件概率分布
    all_pred = np.concatenate([d['pred'] for d in data])
    all_label = np.concatenate([d['label'] for d in data])
    pos = all_pred[all_label == 1]
    print(f"目标事件总数: {len(pos)}")
    print("\n--- 目标事件概率分布 ---")
    for lo, hi in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]:
        c = int(((pos >= lo) & (pos < hi)).sum())
        print(f"  {lo:.1f}-{hi:.1f}: {c:6d} ({100*c/len(pos):.1f}%)")
    hard = int((pos < 0.3).sum())
    cov = int((pos > 0.9).sum())
    print(f"\nhard positive rate (pred<0.3): {100*hard/len(pos):.2f}%")
    print(f"coverage (pred>0.9): {100*cov/len(pos):.2f}%")

    # 空间分布(漏检的 GT 目标位置)
    print("\n--- 分块漏检率(GT目标中 pred<0.3) ---")
    lx = np.concatenate([d['x'][d['label'] == 1] for d in data])
    ly = np.concatenate([d['y'][d['label'] == 1] for d in data])
    ll = np.concatenate([(d['pred'][d['label'] == 1] < 0.3) for d in data])
    for name, (x0, x1, y0, y1) in [("左上", (0, W//2, 0, H//2)), ("右上", (W//2, W, 0, H//2)),
                                    ("左下", (0, W//2, H//2, H)), ("右下", (W//2, W, H//2, H))]:
        m = (lx >= x0) & (lx < x1) & (ly >= y0) & (ly < y1)
        n = int(m.sum())
        if n > 0:
            print(f"  {name}: GT={n} 漏检率={100*ll[m].mean():.1f}%")

    # 序列级漏检
    print("\n--- 序列级漏检(前5个最差) ---")
    seq = []
    for d in data:
        gt = d['label'] == 1
        n_gt = int(gt.sum())
        if n_gt == 0:
            continue
        n_leak = int((d['pred'][gt] < 0.3).sum())
        seq.append((d['fn'], n_gt, n_leak, n_leak/n_gt))
    seq.sort(key=lambda x: -x[3])
    for fn, n_gt, n_leak, r in seq[:5]:
        print(f"  {fn}: GT={n_gt} 漏检={n_leak} ({100*r:.1f}%)")
