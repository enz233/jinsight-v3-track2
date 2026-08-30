"""对 frame_unet 预测做轨迹后处理 + 参数扫描。
复用 eval_tta_traj 的映射逻辑,只测轨迹后处理(不叠加 TTA)。
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, '/home/enz/EV-UAV')
from utils.eval import evalute
from unet import UNet

H, W = 260, 346


def traj_post(x, y, t, pred, conf_hi, conf_lo, R, ma=4):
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


def load_preds(args):
    """返回每个序列的事件级预测概率 + 元数据"""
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
        preds = probs[bin_idx, y, x].astype(np.float32)
        ev_t = d['ev']['t'].astype(np.float32)
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])
        data.append(dict(pred=torch.from_numpy(preds), label=torch.from_numpy(label.astype(np.float32)),
                         ts=torch.from_numpy(ev_t), idx=torch.from_numpy(idx),
                         loc=torch.from_numpy(ev_locs_np)))
    return data


def evaluate(data, thresh):
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    evalu = evalute(cfg)
    for i, d in enumerate(data):
        evalu.matches[str(i)] = {'seg_pred': d['pred'], 'seg_gt': d['label']}
        evalu.roc_update(d['ts'], d['pred'], d['idx'], d['label'], d['loc'], thresh=thresh)
    iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
    acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = evalu.cal_roc()
    return iou, acc, pd, fa, 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--model_path', default='/home/enz/EV-UAV/log/model/unet_latest.pt')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    args = p.parse_args()

    data = load_preds(args)
    print(f"== 基线(无后处理,阈值0.3/0.5/0.7) ==")
    for t in [0.3, 0.5, 0.7]:
        iou, acc, pd, fa, sc = evaluate(data, t)
        print(f"  thresh={t}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")

    print(f"== 轨迹后处理扫描 ==")
    # 保留原始 pred
    raw_preds = [d['pred'].clone() for d in data]
    best = None
    for ch in [0.5, 0.7, 0.85]:
        for cl in [0.15, 0.3]:
            for R in [4, 6, 8]:
                for di, d in enumerate(data):
                    d['pred'] = traj_post(d['loc'][:, 1], d['loc'][:, 2], d['ts'], raw_preds[di], ch, cl, R)
                iou, acc, pd, fa, sc = evaluate(data, ch)
                if best is None or sc > best[0]:
                    best = (sc, ch, cl, R, iou, pd, fa)
                print(f"  ch={ch} cl={cl} R={R}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
    # 还原
    for di, d in enumerate(data):
        d['pred'] = raw_preds[di]
    print(f"\n最优: Score={best[0]:.4f} ch={best[1]} cl={best[2]} R={best[3]}")
