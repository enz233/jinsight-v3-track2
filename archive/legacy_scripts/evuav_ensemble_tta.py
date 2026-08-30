import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

NEW_W = "/home/enz/EV-UAV/log/model/best_iou_seed37.pt"
OLD_W = "/home/enz/EV-UAV/log/model/best_iou_seed37_epoch41_backup.pt"

def make_net(wpath):
    net = evspsegnet(cfg).eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cuda:0'))
    return net

net_new = make_net(NEW_W)
net_old = make_net(OLD_W)

ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)

def collate_raw(raw):
    return ds.custom_collate([raw])

def flip_x_raw(raw):
    """x 镜像: ev_loc 的 x 和 evs_norm 的 x_norm 同时翻转"""
    r = {}
    for k, v in raw.items():
        r[k] = v.copy() if isinstance(v, np.ndarray) else v
    loc = r['ev_loc'].copy()
    loc[:, 0] = (cfg.res[0] - 1) - loc[:, 0]
    norm = r['evs_norm'].copy()
    norm[:, 0] = 1.0 - norm[:, 0]
    r['ev_loc'] = loc
    r['evs_norm'] = norm
    return r

def forward_one(net, ev):
    with torch.no_grad():
        p2v = ev['p2v_map'].long().cuda()
        preds, _ = net(ev['voxel_ev'])
        return preds[p2v].squeeze().cpu()

data = []
for i in tqdm(range(len(ds)), desc='fwd', leave=False):
    raw = ds[i]
    ev = collate_raw(raw)
    ev_flip = collate_raw(flip_x_raw(raw))
    d = dict(
        label=ev['seg_label'].float(),
        ts=ev['locs'][:, 3], idx=ev['idx_label'], loc=ev['locs'],
        x=ev['locs'][:, 1], y=ev['locs'][:, 2],
        p_new=forward_one(net_new, ev),
        p_old=forward_one(net_old, ev),
        p_new_tta=forward_one(net_new, ev_flip),
    )
    data.append(d)

def traj(x, y, t, pred, conf_hi=0.85, conf_lo=0.15, R=6.0, ma=4):
    x = x.float(); y = y.float(); t = t.float()
    out = pred.clone(); nwin = int((t.max() - t.min()) / 50) + 1; centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50); hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= ma:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    keys = sorted(centers.keys())
    if not keys: return out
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
            dist = torch.sqrt((x[sel] - p[0]) ** 2 + (y[sel] - p[1]) ** 2)
            out[sel] = torch.where(dist < R, torch.ones_like(out[sel]), out[sel])
    return out

def evaluate(preds_list, thresh=0.85):
    ev = evalute(cfg)
    for i, d in enumerate(data):
        ev.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        ev.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(ev.evaluate_semantic_segmantation_miou(thresh))
    acc = float(ev.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = ev.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

def report(name, preds_list):
    iou, acc, pd, fa, score = evaluate(preds_list)
    print(f"{name:>24}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}")

# 各方案
raw_new = [d['p_new'] for d in data]
raw_ens = [(d['p_new'] + d['p_old']) / 2 for d in data]
raw_tta = [(d['p_new'] + d['p_new_tta']) / 2 for d in data]
ens_tta = [(d['p_new'] + d['p_old'] + d['p_new_tta']) / 3 for d in data]

print("== 原始(阈值0.85)==")
report("new alone", raw_new)
report("new+old ensemble", raw_ens)
report("new x-TTA", raw_tta)
report("ensemble+TTA", ens_tta)

print("== +轨迹传播(conf_hi=0.85,conf_lo=0.15,R=6)==")
report("new+traj", [traj(d['x'], d['y'], d['ts'], d['p_new']) for d in data])
report("ens+traj", [traj(d['x'], d['y'], d['ts'], d['p_new'] + d['p_old'] / 1) for d in data])
report("ens+tta+traj", [traj(d['x'], d['y'], d['ts'], (d['p_new'] + d['p_old'] + d['p_new_tta']) / 3) for d in data])
