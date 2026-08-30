import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load(cfg.model_path, map_location='cuda:0'))
ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, collate_fn=ds.custom_collate)
data = []
for ev in tqdm(dl, desc='fwd', leave=False):
    with torch.no_grad():
        x = ev['voxel_ev']; label = ev['seg_label'].float().cuda()
        p2v = ev['p2v_map'].long().cuda(); loc = ev['locs'].float()
        idx = ev['idx_label']; ts = loc[:, 3]
        preds, _ = net(x); preds = preds[p2v].squeeze().cpu()
        data.append(dict(preds=preds, label=label, ts=ts, idx=idx, loc=loc, x=loc[:, 1], y=loc[:, 2]))

def traj(x, y, t, pred, conf_hi=0.9, conf_lo=0.2, R=8.0, ma=4):
    out = pred.clone(); nwin = int((t.max() - t.min()) / 50) + 1; centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50); hi = m & (pred >= conf_hi)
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
        p = pos_at(i); m = (t >= i * 50) & (t < (i + 1) * 50); sel = m & (pred >= conf_lo)
        if sel.any():
            d = torch.sqrt((x[sel] - p[0]) ** 2 + (y[sel] - p[1]) ** 2)
            out[sel] = torch.where(d < R, torch.ones_like(out[sel]), out[sel])
    return out

def ev(preds_list, thresh):
    e = evalute(cfg)
    for i, d in enumerate(data):
        e.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        e.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(e.evaluate_semantic_segmantation_miou(thresh))
    acc = float(e.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = e.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

best = None
print(f"{'conf_hi':>7} {'conf_lo':>7} {'R':>3} | {'IoU':>6} {'Acc':>6} {'Pd':>6} {'Fa':>9} {'Score':>7}")
for conf_hi in [0.85, 0.9, 0.95]:
    for conf_lo in [0.15, 0.2, 0.3]:
        for R in [6, 8, 10]:
            post = [traj(d['x'], d['y'], d['ts'], d['preds'], conf_hi=conf_hi, conf_lo=conf_lo, R=R) for d in data]
            iou, acc, pd, fa, score = ev(post, conf_hi)
            print(f"{conf_hi:>7.2f} {conf_lo:>7.2f} {R:>3} | {iou:>6.4f} {acc:>6.4f} {pd:>6.4f} {fa:>9.2e} {score:>7.4f}")
            if best is None or score > best[0]:
                best = (score, conf_hi, conf_lo, R)
print(f"\n最优: Score={best[0]:.4f} conf_hi={best[1]} conf_lo={best[2]} R={best[3]}")
