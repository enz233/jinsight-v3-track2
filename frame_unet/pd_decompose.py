"""逐序列 Pd 分解:看每个序列的检测率(Pd),找拖后腿的序列。
用法:
  python pd_decompose.py --root <数据根> --base 32 --model_path <权重> --thresh 0.4
"""
import os, sys, argparse
import numpy as np
import torch

sys.path.insert(0, '/home/enz/EV-UAV')
from unet import UNet

H, W = 260, 346


def seq_pd(model, root, fn, bin_ms=50, thresh=0.4):
    """单序列 Pd: 目标窗口被检测的比例(按 eval.py roc_update 逻辑)"""
    d = np.load(os.path.join(root, fn))
    ev_loc = d['ev_loc']; evs = d['evs_norm']
    x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
    t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
    label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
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
    # 按 50ms 窗口计算: 目标窗口(有目标事件)中, 预测对的目标占比>=0.01% 算检测到
    correct = 0
    obj = 0
    tmax = t.max() if len(t) else 0
    for i in range(int(tmax // 50) + 1):
        m = (t > i * 50) & (t < (i + 1) * 50)
        if not m.any():
            continue
        label_frame = label[m]
        if (label_frame == 1).sum() == 0:
            continue
        obj += 1
        preds_frame = (preds[m] >= thresh).astype(int)
        # 目标事件中被正确预测的比例
        gt_pos = (label_frame == 1)
        if gt_pos.sum() == 0:
            continue
        num_correct = (preds_frame[gt_pos] == 1).sum()
        if num_correct / gt_pos.sum() >= 0.0001:
            correct += 1
    return correct, obj, (correct / max(obj, 1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--thresh', type=float, default=0.4)
    p.add_argument('--model_path', required=True)
    args = p.parse_args()

    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    print(f"{'序列':<15} {'目标窗口':>8} {'检测':>6} {'Pd':>8}", flush=True)
    seqs = []
    for fn in files:
        c, o, pd = seq_pd(model, val_root, fn, args.bin_ms, args.thresh)
        seqs.append((fn, o, c, pd))
    seqs.sort(key=lambda x: x[3])
    for fn, o, c, pd in seqs:
        flag = " <<<低" if pd < 0.85 else ""
        print(f"{fn:<15} {o:>8} {c:>6} {pd:>8.3f}{flag}", flush=True)
    # 汇总: 最差序列贡献了多少漏检窗口
    total_obj = sum(s[1] for s in seqs)
    total_miss = sum(s[1] - s[2] for s in seqs)
    worst = seqs[0]
    print(f"\n总目标窗口: {total_obj}, 漏检窗口: {total_miss}")
    print(f"最差序列 {worst[0]}: 漏检窗口 {worst[1]-worst[2]} ({100*(worst[1]-worst[2])/max(total_miss,1):.0f}% of 总漏检)")
