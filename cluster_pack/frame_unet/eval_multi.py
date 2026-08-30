"""批量评测多个 frame_unet checkpoint,输出 IoU/Pd/Fa/Score,看训练趋势。
用法:
  python eval_multi.py --root <数据根> --base 32 --thresh 0.5 --ckpt_dir <权重目录> \
    --patterns unet_ep5.pt unet_ep10.pt unet_ep15.pt unet_ep20.pt unet_ep25.pt unet_latest.pt
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, '/home/enz/EV-UAV')
from utils.eval import evalute
from unet import UNet

H, W = 260, 346


def evaluate_ckpt(model, root, thresh, bin_ms=50):
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    val_root = os.path.join(root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    n_bins = 8000 // bin_ms
    evalu = evalute(cfg)
    for sample, fn in enumerate(files):
        d = np.load(os.path.join(val_root, fn))
        ev_loc = d['ev_loc']; evs = d['evs_norm']
        x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
        t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
        label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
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
        preds_t = torch.from_numpy(preds.astype(np.float32))
        label_t = torch.from_numpy(label.astype(np.float32))
        ev_t = d['ev']['t'].astype(np.float32)
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])
        ev_locs = torch.from_numpy(ev_locs_np)
        ts = ev_locs[:, 3]
        evalu.matches[str(sample)] = {'seg_pred': preds_t, 'seg_gt': label_t}
        evalu.roc_update(ts, preds_t, torch.from_numpy(idx), label_t, ev_locs, thresh=thresh)
    iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
    acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = evalu.cal_roc()
    score = 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc
    return iou, acc, pd, fa, score


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--thresh', type=float, default=0.5)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--ckpt_dir', required=True)
    p.add_argument('--patterns', nargs='+', required=True)
    p.add_argument('--attention', action='store_true', help='attention 模型权重')
    args = p.parse_args()

    device = 'cuda:0'
    print(f"{'checkpoint':<20} {'IoU':>8} {'Acc':>8} {'Pd':>8} {'Fa':>10} {'Score':>8}", flush=True)
    for pat in args.patterns:
        ckpt_path = os.path.join(args.ckpt_dir, pat)
        if not os.path.exists(ckpt_path):
            print(f"{pat:<20} (不存在, 跳过)", flush=True)
            continue
        model = UNet(in_ch=2, base=args.base, attention=args.attention).to(device).eval()
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        iou, acc, pd, fa, score = evaluate_ckpt(model, args.root, args.thresh, args.bin_ms)
        print(f"{pat:<20} {iou:>8.4f} {acc:>8.4f} {pd:>8.4f} {fa:>10.2e} {score:>8.4f}", flush=True)
