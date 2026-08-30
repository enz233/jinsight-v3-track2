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
    p = (forward_one(net_new, ev) + forward_one(net_old, ev) + forward_one(net_new, ev_flip)) / 3
    loc = ev['locs']
    data.append(dict(pred=p, label=ev['seg_label'].float(), ts=loc[:, 3].float(),
                     x=loc[:, 1].float(), y=loc[:, 2].float(), loc=loc, idx=ev['idx_label']))

# ===== 后处理函数 =====

def centers_from(d, conf_hi, ma):
    x, y, t = d['x'], d['y'], d['ts']
    nwin = int((t.max() - t.min()) / 50) + 1
    centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (d['pred'] >= conf_hi)
        if int(hi.sum()) >= ma:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    return centers, nwin

def pos_at(centers, i):
    keys = sorted(centers.keys())
    if not keys:
        return None
    b = [k for k in keys if k <= i]; a = [k for k in keys if k >= i]
    if b and a:
        p, q = b[-1], a[0]
        if p == q:
            return centers[p]
        f = (i - p) / (q - p)
        return (centers[p][0] * (1 - f) + centers[q][0] * f, centers[p][1] * (1 - f) + centers[q][1] * f)
    return centers[b[-1]] if b else centers[a[0]]

def extend(d, conf_hi=0.85, conf_lo=0.15, R=6.0, ma=4, win=1):
    """轨迹扩展: 每个窗口用 [i-win, i+win] 内的轨迹锚点插值/外推, 补 R 半径内低置信事件"""
    x, y, t, pred = d['x'], d['y'], d['ts'], d['pred']
    centers, nwin = centers_from(d, conf_hi, ma)
    if not centers:
        return pred.clone()
    out = pred.clone()
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        sel = m & (pred >= conf_lo)
        if not sel.any():
            continue
        # 用 [i-win, i+win] 内的锚点做插值
        keys = sorted(k for k in centers if abs(k - i) <= win)
        if not keys:
            continue
        if i in centers:
            px, py = centers[i]
        else:
            b = [k for k in keys if k <= i]; a = [k for k in keys if k >= i]
            if b and a:
                p, q = b[-1], a[0]
                if p == q:
                    px, py = centers[p]
                else:
                    f = (i - p) / (q - p)
                    px = centers[p][0] * (1 - f) + centers[q][0] * f
                    py = centers[p][1] * (1 - f) + centers[q][1] * f
            elif b:
                px, py = centers[b[-1]]
            else:
                px, py = centers[a[0]]
        dist = torch.sqrt((x[sel] - px) ** 2 + (y[sel] - py) ** 2)
        out[sel] = torch.where(dist < R, torch.ones_like(out[sel]), out[sel])
    return out

def eval_(preds_list, thresh):
    e = evalute(cfg)
    for i, d in enumerate(data):
        e.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        e.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(e.evaluate_semantic_segmantation_miou(thresh))
    acc = float(e.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = e.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

def report(name, preds, thresh=0.85):
    iou, acc, pd, fa, sc = eval_(preds, thresh)
    print(f"{name:>28}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
    return sc

print("=== v0 原始(ens+tta, 阈值0.85) ===")
report("v0 raw", [d['pred'] for d in data])

print("\n=== v1 轨迹扩展 win=1(当前提交) ===")
report("v1 win1", [extend(d, win=1) for d in data])

print("\n=== v2 长轨迹扩展 win=2/3/5 ===")
for w in [2, 3, 5]:
    report(f"v2 win{w}", [extend(d, win=w) for d in data])
