"""frame_unet 增强验证:TTA(翻转平均)+ 轨迹后处理。
复用 eval_frame 的映射逻辑,在事件级概率上做后处理。
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, '/home/enz/EV-UAV')
from utils.eval import evalute
from unet import UNet

H, W = 260, 346


def traj_post(x, y, t, pred, conf_hi=0.85, conf_lo=0.15, R=6.0, ma=4):
    """轨迹传播:高置信窗口锚点,插值补洞"""
    x = x.float(); y = y.float(); t = t.float()
    out = pred.clone()
    nwin = int((t.max() - t.min()) / 50) + 1
    centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= ma:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    keys = sorted(centers.keys())
    if not keys:
        return out
    def pos_at(i):
        b = [k for k in keys if k <= i]; a = [k for k in keys if k >= i]
        if b and a:
            p, q = b[-1], a[0]
            if p == q: return centers[p]
            f = (i - p) / (q - p)
            return (centers[p][0] * (1 - f) + centers[q][0] * f, centers[p][1] * (1 - f) + centers[q][1] * f)
        return centers[b[-1]] if b else centers[a[0]]
    for i in range(nwin):
        p = pos_at(i)
        m = (t >= i * 50) & (t < (i + 1) * 50)
        sel = m & (pred >= conf_lo)
        if sel.any():
            dist = torch.sqrt((x[sel] - p[0]) ** 2 + (y[sel] - p[1]) ** 2)
            out[sel] = torch.where(dist < R, torch.ones_like(out[sel]), out[sel])
    return out


def evaluate(args, do_tta=False, do_traj=False):
    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms
    n_bins = 8000 // bin_ms

    for thresh in args.threshs:
        evalu = evalute(cfg)
        for sample, fn in enumerate(files):
            d = np.load(os.path.join(val_root, fn))
            ev_loc = d['ev_loc']; evs = d['evs_norm']
            x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
            t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
            label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
            bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)

            def make_frames(flip_h=False, flip_v=False):
                frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
                pos_m = (p == 1); neg_m = (p == 0)
                np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
                np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
                frames = np.log1p(frames)
                if flip_h:
                    frames = frames[:, :, :, ::-1].copy()
                if flip_v:
                    frames = frames[:, :, ::-1, :].copy()
                return frames

            def forward(frames):
                probs = np.zeros((n_bins, H, W), dtype=np.float32)
                bs = 16
                with torch.no_grad():
                    for i in range(0, n_bins, bs):
                        chunk = torch.from_numpy(frames[i:i+bs]).to(device)
                        prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
                        probs[i:i+bs] = prob
                return probs

            # TTA: 原 + 水平翻转 + 垂直翻转 + 双翻转
            # probs 是 3 维 [n_bins, H, W]
            if do_tta:
                probs = forward(make_frames())
                probs += forward(make_frames(flip_h=True))[:, :, ::-1]
                probs += forward(make_frames(flip_v=True))[:, ::-1, :]
                probs += forward(make_frames(flip_h=True, flip_v=True))[:, ::-1, :][:, :, ::-1]
                probs /= 4.0
            else:
                probs = forward(make_frames())

            preds = probs[bin_idx, y, x].astype(np.float32)
            preds_t = torch.from_numpy(preds)
            label_t = torch.from_numpy(label.astype(np.float32))
            ev_t = d['ev']['t'].astype(np.float32)
            ev_xy = ev_loc[:, :2].astype(np.float32)
            ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])
            ev_locs = torch.from_numpy(ev_locs_np)
            ts = ev_locs[:, 3]

            if do_traj:
                preds_t = traj_post(ev_locs[:, 1], ev_locs[:, 2], ts, preds_t)

            evalu.matches[str(sample)] = {'seg_pred': preds_t, 'seg_gt': label_t}
            evalu.roc_update(ts, preds_t, torch.from_numpy(idx), label_t, ev_locs, thresh=thresh)

        iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
        acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
        pd, fa = evalu.cal_roc()
        score = 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc
        print(f'thresh={thresh:.2f} IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--model_path', default='/home/enz/EV-UAV/log/model/unet_latest.pt')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--threshs', type=float, nargs='+', default=[0.3, 0.5, 0.7])
    args = p.parse_args()

    print("=== 基线(无增强) ===")
    evaluate(args, do_tta=False, do_traj=False)

    print("=== TTA(翻转平均) ===")
    evaluate(args, do_tta=True, do_traj=False)

    print("=== TTA + 轨迹后处理 ===")
    evaluate(args, do_tta=True, do_traj=True)
