import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load(cfg.model_path, map_location='cuda:0'))

ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=ds.custom_collate, shuffle=False)

data = []
for ev in tqdm(dl, desc='fwd', leave=False):
    with torch.no_grad():
        p2v = ev['p2v_map'].long().cuda()
        preds, _ = net(ev['voxel_ev'])
        preds = preds[p2v].squeeze().cpu()
        loc = ev['locs']
        data.append(dict(pred=preds, label=ev['seg_label'].float(), ts=loc[:, 3].float(),
                         x=loc[:, 1].float(), y=loc[:, 2].float(), loc=loc, idx=ev['idx_label']))


def make_centers(x, y, t, pred, conf_hi, ma):
    """每50ms窗口内高置信事件质心"""
    nwin = int((t.max() - t.min()) / 50) + 1
    centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= ma:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    return centers, nwin


def centerline_pos(centers, i):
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


def expansion(d, conf_hi=0.7, R=8.0, ma=4, expand_all=False, conf_lo=0.2):
    """中心线 + 半径内标目标。expand_all=True: 所有事件(不管置信度)在半径内都标;False: 只标低置信阈值以上的"""
    x, y, t, pred = d['x'], d['y'], d['ts'], d['pred']
    centers, nwin = make_centers(x, y, t, pred, conf_hi, ma)
    if not centers:
        return pred.clone()
    out = pred.clone()
    for i in range(nwin):
        pos = centerline_pos(centers, i)
        if pos is None:
            continue
        m = (t >= i * 50) & (t < (i + 1) * 50)
        if expand_all:
            sel = m
        else:
            sel = m & (pred >= conf_lo)
        if sel.any():
            dist = torch.sqrt((x[sel] - pos[0]) ** 2 + (y[sel] - pos[1]) ** 2)
            out[sel] = torch.where(dist < R, torch.ones_like(out[sel]), out[sel])
    return out


def noise_remove(d, conf_hi=0.5, min_neighbors=3, R=5.0):
    """移除孤立目标点: 高置信目标点若时空邻域内目标点太少则降为背景(滤噪声→精确率↑)"""
    x, y, t, pred = d['x'], d['y'], d['ts'], d['pred']
    out = pred.clone()
    target_mask = (pred >= conf_hi)
    idx_t = target_mask.nonzero().view(-1)
    if len(idx_t) == 0:
        return out
    xt, yt, tt = x[idx_t], y[idx_t], t[idx_t]
    keep = torch.ones(len(idx_t), dtype=torch.bool)
    for j in range(len(idx_t)):
        # 邻域: 时空距离
        near = (torch.abs(xt - xt[j]) < R) & (torch.abs(yt - yt[j]) < R) & (torch.abs(tt - tt[j]) < 200)
        if int(near.sum()) < min_neighbors:
            keep[j] = False
    out[idx_t[~keep]] = 0.0
    return out


def evaluate(preds_list, thresh=0.9):
    ev = evalute(cfg)
    for i, d in enumerate(data):
        ev.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        ev.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(ev.evaluate_semantic_segmantation_miou(thresh))
    acc = float(ev.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = ev.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc


def report(name, preds):
    iou, acc, pd, fa, sc = evaluate(preds)
    print(f"{name:>32}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")


print("== 实验 ==")
base = [d['pred'] for d in data]
report("raw (thresh=0.9)", base)

# 扩展:只标低置信以上的(即我们现有的轨迹传播思路)
for R in [5, 8, 12]:
    post = [expansion(d, conf_hi=0.85, R=R, ma=4, expand_all=False, conf_lo=0.15) for d in data]
    report(f"expansion lo-conf R={R}", post)

# 扩展:所有事件(恢复完整曲线)
for R in [5, 8, 12]:
    post = [expansion(d, conf_hi=0.85, R=R, ma=4, expand_all=True) for d in data]
    report(f"expansion ALL R={R}", post)

# 噪声去除(单独)
post = [noise_remove(d, conf_hi=0.5, min_neighbors=3, R=5) for d in data]
report("noise_remove", post)

# 噪声去除 + 扩展组合
for R in [5, 8]:
    post = [expansion(noise_remove(d, conf_hi=0.5, min_neighbors=3, R=5), conf_hi=0.85, R=R, ma=4, expand_all=False, conf_lo=0.15) for d in data]
    report(f"noise_rm+expand R={R}", post)
