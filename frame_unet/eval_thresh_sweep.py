"""frame_unet 阈值扫描:对单个模型扫多个阈值,找最优 Score。
用法:
  python eval_thresh_sweep.py --root <数据根> --base 32 --model_path <权重> --threshs 0.3 0.4 0.5 0.6 0.7 0.8
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, '/home/enz/EV-UAV')
from utils.eval import evalute
from unet import UNet

H, W = 260, 346


def evaluate_ckpt(model, root, bin_ms=50):
    """前向一次,返回每个事件概率。后续只改阈值,秒级"""
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    val_root = os.path.join(root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    n_bins = 8000 // bin_ms
    data = []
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
        ev_t = d['ev']['t'].astype(np.float32)
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])
        data.append(dict(pred=torch.from_numpy(preds.astype(np.float32)),
                         label=torch.from_numpy(label.astype(np.float32)),
                         ts=torch.from_numpy(ev_t), idx=torch.from_numpy(idx),
                         loc=torch.from_numpy(ev_locs_np)))
    return data


def eval_at_thresh(data, thresh):
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    evalu = evalute(cfg)
    for i, d in enumerate(data):
        evalu.matches[str(i)] = {'seg_pred': d['pred'], 'seg_gt': d['label']}
        evalu.roc_update(d['ts'], d['pred'], d['idx'], d['label'], d['loc'], thresh=thresh)
    iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
    acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = evalu.cal_roc()
    score = 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc
    return iou, acc, pd, fa, score


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--model_path', required=True)
    p.add_argument('--threshs', type=float, nargs='+', default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    args = p.parse_args()

    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    data = evaluate_ckpt(model, args.root, args.bin_ms)

    print(f"{'thresh':>7} {'IoU':>8} {'Acc':>8} {'Pd':>8} {'Fa':>10} {'Score':>8}", flush=True)
    best = None
    for t in args.threshs:
        iou, acc, pd, fa, score = eval_at_thresh(data, t)
        print(f"{t:>7.2f} {iou:>8.4f} {acc:>8.4f} {pd:>8.4f} {fa:>10.2e} {score:>8.4f}", flush=True)
        if best is None or score > best[1]:
            best = (t, score, iou, pd, fa)
    print(f"\n最优: thresh={best[0]:.2f} Score={best[1]:.4f} IoU={best[2]:.4f} Pd={best[3]:.4f} Fa={best[4]:.2e}", flush=True)
