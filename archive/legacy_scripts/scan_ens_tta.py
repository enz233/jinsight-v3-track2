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
    r = {}
    for k, v in raw.items():
        r[k] = v.copy() if isinstance(v, np.ndarray) else v
    loc = r['ev_loc'].copy(); loc[:, 0] = (cfg.res[0] - 1) - loc[:, 0]
    norm = r['evs_norm'].copy(); norm[:, 0] = 1.0 - norm[:, 0]
    r['ev_loc'] = loc; r['evs_norm'] = norm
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
    p_ens_tta = (forward_one(net_new, ev) + forward_one(net_old, ev) + forward_one(net_new, ev_flip)) / 3
    data.append(dict(
        pred=p_ens_tta, label=ev['seg_label'].float(), ts=ev['locs'][:, 3].float(),
        idx=ev['idx_label'], loc=ev['locs'], x=ev['locs'][:, 1].float(), y=ev['locs'][:, 2].float(),
    ))

def traj(d, conf_hi, conf_lo, R, ma=4):
    x, y, t, pred = d['x'], d['y'], d['ts'], d['pred']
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

def evaluate(preds_list, thresh):
    ev = evalute(cfg)
    for i, d in enumerate(data):
        ev.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        ev.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(ev.evaluate_semantic_segmantation_miou(thresh))
    acc = float(ev.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = ev.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

# 先看 ens+tta 原始(无后处理)在几个阈值下的表现
print("== ens+tta 原始,阈值扫描 ==")
for t in [0.7, 0.75, 0.8, 0.85, 0.9]:
    iou, acc, pd, fa, sc = evaluate([d['pred'] for d in data], t)
    print(f"  thresh={t}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")

print("== ens+tta + 轨迹传播,联合扫描 ==")
best = None
for ch in [0.75, 0.8, 0.85, 0.9]:
    for cl in [0.1, 0.15, 0.2]:
        for R in [4, 6, 8]:
            post = [traj(d, ch, cl, R) for d in data]
            iou, acc, pd, fa, sc = evaluate(post, ch)
            if best is None or sc > best[0]:
                best = (sc, ch, cl, R, iou, acc, pd, fa)
            print(f"  ch={ch} cl={cl} R={R}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
print(f"\n最优: Score={best[0]:.4f} conf_hi={best[1]} conf_lo={best[2]} R={best[3]} IoU={best[4]:.4f} Acc={best[5]:.4f} Pd={best[6]:.4f} Fa={best[7]:.2e}")
