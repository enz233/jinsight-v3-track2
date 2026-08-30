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
for ev in tqdm(dl, desc='forward', leave=False):
    with torch.no_grad():
        x = ev['voxel_ev']; label = ev['seg_label'].float().cuda()
        p2v_map = ev['p2v_map'].long().cuda(); ev_locs = ev['locs'].float()
        idx = ev['idx_label']; ts = ev_locs[:, 3]
        preds, voxel = net(x)
        preds = preds[p2v_map].squeeze().cpu()
        data.append(dict(preds=preds, label=label, ts=ts, idx=idx, ev_locs=ev_locs,
                         x=ev_locs[:, 1], y=ev_locs[:, 2]))

def trajectory_post(x, y, t, pred, conf_hi=0.9, conf_lo=0.3, R=15.0, min_anchor=4):
    """双阈值+轨迹传播: 高置信窗口定锚点, 低置信事件若靠近(插值)轨迹则标为目标"""
    out = pred.clone()
    nwin = int((t.max() - t.min()) / 50) + 1
    centers = {}
    for i in range(nwin):
        m = (t >= i*50) & (t < (i+1)*50)
        hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= min_anchor:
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
            return (centers[p][0]*(1-f)+centers[q][0]*f, centers[p][1]*(1-f)+centers[q][1]*f)
        return centers[b[-1]] if b else centers[a[0]]
    for i in range(nwin):
        p = pos_at(i)
        m = (t >= i*50) & (t < (i+1)*50)
        sel = m & (pred >= conf_lo)
        if sel.any():
            d = torch.sqrt((x[sel]-p[0])**2 + (y[sel]-p[1])**2)
            out[sel] = torch.where(d < R, torch.ones_like(out[sel]), out[sel])
    return out

def evaluate(preds_list, thresh=0.9):
    ev = evalute(cfg)
    for i, d in enumerate(data):
        ev.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        ev.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['ev_locs'], thresh=thresh)
    iou = float(ev.evaluate_semantic_segmantation_miou(thresh))
    acc = float(ev.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = ev.cal_roc()
    score = 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc
    return iou, acc, pd, fa, score

print("baseline (原始, thresh=0.9):")
iou, acc, pd, fa, score = evaluate([d['preds'] for d in data])
print(f"  IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}")

print("轨迹传播 conf_lo=0.3, min_anchor=4, 不同 R:")
for R in [8, 12, 16, 20, 25]:
    post = [trajectory_post(d['x'], d['y'], d['ts'], d['preds'], conf_hi=0.9, conf_lo=0.3, R=R, min_anchor=4) for d in data]
    iou, acc, pd, fa, score = evaluate(post)
    print(f"  R={R:>2}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}")

print("轨迹传播 min_anchor 扫描 (R=15):")
for ma in [2, 3, 4, 6]:
    post = [trajectory_post(d['x'], d['y'], d['ts'], d['preds'], conf_hi=0.9, conf_lo=0.3, R=15, min_anchor=ma) for d in data]
    iou, acc, pd, fa, score = evaluate(post)
    print(f"  min_anchor={ma}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}")
