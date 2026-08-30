import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

NEW_W = "/home/enz/EV-UAV/log/model/best_iou_seed37.pt"  # 增强微调
OLD_W = "/home/enz/EV-UAV/log/model/best_iou_seed37_epoch41_backup.pt"

def make_net(wpath):
    net = evspsegnet(cfg).eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location="cuda:0"))
    return net

net_new = make_net(NEW_W); net_old = make_net(OLD_W)
ds = EvUAV(cfg, mode="val"); ds.file_list = sorted(ds.file_list)

def collate_raw(raw):
    return ds.custom_collate([raw])

def flip_x_raw(raw):
    r = {}
    for k, v in raw.items():
        r[k] = v.copy() if isinstance(v, np.ndarray) else v
    loc = r["ev_loc"].copy(); loc[:, 0] = (cfg.res[0] - 1) - loc[:, 0]
    norm = r["evs_norm"].copy(); norm[:, 0] = 1.0 - norm[:, 0]
    r["ev_loc"] = loc; r["evs_norm"] = norm
    return r

def fwd(net, ev):
    with torch.no_grad():
        p2v = ev["p2v_map"].long().cuda()
        p, _ = net(ev["voxel_ev"])
        return p[p2v].squeeze().cpu()

data = []
for i in tqdm(range(len(ds)), desc="fwd", leave=False):
    raw = ds[i]; ev = collate_raw(raw); evf = collate_raw(flip_x_raw(raw))
    p = (fwd(net_new, ev) + fwd(net_old, ev) + fwd(net_new, evf)) / 3
    loc = ev["locs"]
    data.append(dict(pred=p, label=ev["seg_label"].float(), ts=loc[:, 3].float(),
                     x=loc[:, 1].float(), y=loc[:, 2].float(), loc=loc, idx=ev["idx_label"]))

def traj(d, ch, cl, R, ma=4):
    x, y, t, pred = d["x"], d["y"], d["ts"], d["pred"]
    out = pred.clone(); nwin = int((t.max() - t.min()) / 50) + 1; centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50); hi = m & (pred >= ch)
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
        p = pos_at(i); m = (t >= i * 50) & (t < (i + 1) * 50); sel = m & (pred >= cl)
        if sel.any():
            dist = torch.sqrt((x[sel] - p[0]) ** 2 + (y[sel] - p[1]) ** 2)
            out[sel] = torch.where(dist < R, torch.ones_like(out[sel]), out[sel])
    return out

def ev(preds_list, thresh):
    e = evalute(cfg)
    for i, d in enumerate(data):
        e.matches[str(i)] = {"seg_pred": preds_list[i], "seg_gt": d["label"]}
        e.roc_update(d["ts"], preds_list[i], d["idx"], d["label"].cpu(), d["loc"], thresh=thresh)
    iou = float(e.evaluate_semantic_segmantation_miou(thresh))
    acc = float(e.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = e.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

print("== ens(增强+旧)+tta, 轨迹扫描 ==")
best = None
for ch in [0.8, 0.85, 0.9]:
    for cl in [0.1, 0.15, 0.2]:
        for R in [4, 6, 8]:
            post = [traj(d, ch, cl, R) for d in data]
            iou, acc, pd, fa, sc = ev(post, ch)
            if best is None or sc > best[0]:
                best = (sc, ch, cl, R, iou, pd, fa)
            print(f"  ch={ch} cl={cl} R={R}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
print(f"\n最优: Score={best[0]:.4f} ch={best[1]} cl={best[2]} R={best[3]} IoU={best[4]:.4f} Pd={best[5]:.4f} Fa={best[6]:.2e}")
