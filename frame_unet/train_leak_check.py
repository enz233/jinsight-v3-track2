"""检查模型对 train 集"右下密集"序列的漏检表现(判断是否学会该模式)。"""
import os, sys, argparse
import numpy as np
import torch

sys.path.insert(0, '/home/enz/EV-UAV')
from unet import UNet

H, W = 260, 346


def check_seq(model, root, fn, bin_ms=50):
    d = np.load(os.path.join(root, fn))
    ev_loc = d['ev_loc']; evs = d['evs_norm']
    x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
    t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
    label = evs[:, 4].astype(np.int64)
    n_bins = 8000 // bin_ms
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
    gt = label == 1
    n_gt = int(gt.sum())
    n_leak = int((preds[gt] < 0.3).sum())
    # 右下角部分
    rd = (x[gt] >= W//2) & (y[gt] >= H//2)
    rd_gt = int(rd.sum())
    rd_leak = int((preds[gt][rd] < 0.3).sum())
    return n_gt, n_leak, n_leak/n_gt, rd_gt, rd_leak, (rd_leak/max(rd_gt,1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--base', type=int, default=32)
    args = p.parse_args()

    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    train_root = '/home/enz/EV-UAV-dataset/train'
    # 检查右下密集的 train 序列 + val_023
    targets = ['train_044.npz', 'train_088.npz', 'train_041.npz', 'train_048.npz', 'train_042.npz']
    print(f"{'序列':<15} {'GT':>6} {'漏检':>6} {'漏检率':>8} {'右下GT':>7} {'右下漏检':>7} {'右下漏检率':>10}")
    for fn in targets:
        n_gt, n_leak, rate, rd_gt, rd_leak, rd_rate = check_seq(model, train_root, fn)
        print(f"{fn:<15} {n_gt:>6} {n_leak:>6} {100*rate:>7.1f}% {rd_gt:>7} {rd_leak:>7} {100*rd_rate:>9.1f}%")

    # val_023 对比
    n_gt, n_leak, rate, rd_gt, rd_leak, rd_rate = check_seq(model, '/home/enz/EV-UAV-dataset/val', 'val_023.npz')
    print(f"{'val_023':<15} {n_gt:>6} {n_leak:>6} {100*rate:>7.1f}% {rd_gt:>7} {rd_leak:>7} {100*rd_rate:>9.1f}%")
