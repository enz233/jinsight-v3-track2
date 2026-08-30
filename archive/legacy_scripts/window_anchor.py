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

# ========== 覆盖率分析: GT目标事件里, pred>0.9 的占比 ==========
print("========== 覆盖率: GT目标事件 vs pred>0.9 ==========")
gt_total = 0
gt_covered = 0
for d in data:
    gt_mask = (d['label'] == 1)
    gt_total += int(gt_mask.sum())
    gt_covered += int((d['pred'][gt_mask] > 0.9).sum())
print(f"GT目标事件总数: {gt_total}, pred>0.9 的: {gt_covered} ({100*gt_covered/max(gt_total,1):.1f}%)")
print(f"→ 目标事件覆盖率只有 {100*gt_covered/max(gt_total,1):.1f}%, 这就是 IoU 低的根源")

# ========== 窗口 anchor 三档 ==========
def window_anchors(d, conf_hi=0.9):
    t = d['ts']
    nwin = int((t.max() - t.min()) / 50) + 1
    anchors = []
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (d['pred'] >= conf_hi)
        if int(hi.sum()) >= 1:
            anchors.append(i)
    return anchors, nwin

def scheme_A(d, conf_hi=0.9):
    """窗口有anchor → 全窗口 pred=1"""
    out = d['pred'].clone()
    anchors, nwin = window_anchors(d, conf_hi)
    t = d['ts']
    for i in anchors:
        m = (t >= i * 50) & (t < (i + 1) * 50)
        out[m] = 1.0
    return out

def scheme_B(d, conf_hi=0.9, R=4.0):
    """anchor窗口: anchor质心 R 半径内事件=1"""
    out = d['pred'].clone()
    anchors, nwin = window_anchors(d, conf_hi)
    t, x, y, pred = d['ts'], d['x'], d['y'], d['pred']
    for i in anchors:
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (pred >= conf_hi)
        cx, cy = float(x[hi].mean()), float(y[hi].mean())
        dist = torch.sqrt((x[m] - cx) ** 2 + (y[m] - cy) ** 2)
        out[m] = torch.where(dist < R, torch.ones_like(out[m]), out[m])
    return out

def scheme_C(d, conf_hi=0.9, R=4.0, ma=4):
    """anchor窗口 + 相邻无anchor窗口用轨迹插值补"""
    out = d['pred'].clone()
    anchors, nwin = window_anchors(d, conf_hi)
    t, x, y, pred = d['ts'], d['x'], d['y'], d['pred']
    # 质心表
    centers = {}
    for i in anchors:
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= ma:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    # 有anchor的窗口直接按R扩
    for i in anchors:
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= ma:
            cx, cy = centers[i]
            dist = torch.sqrt((x[m] - cx) ** 2 + (y[m] - cy) ** 2)
            out[m] = torch.where(dist < R, torch.ones_like(out[m]), out[m])
    # 无anchor但前后有质心的窗口, 插值补
    keys = sorted(centers.keys())
    if keys:
        for i in range(nwin):
            if i in centers or i in anchors:
                continue
            b = [k for k in keys if k <= i]; a = [k for k in keys if k >= i]
            if b and a:
                p, q = b[-1], a[0]
                if p == q:
                    continue
                f = (i - p) / (q - p)
                cx = centers[p][0] * (1 - f) + centers[q][0] * f
                cy = centers[p][1] * (1 - f) + centers[q][1] * f
                m = (t >= i * 50) & (t < (i + 1) * 50)
                dist = torch.sqrt((x[m] - cx) ** 2 + (y[m] - cy) ** 2)
                out[m] = torch.where(dist < R, torch.ones_like(out[m]), out[m])
    return out

def eval_(preds_list, thresh=0.9):
    e = evalute(cfg)
    for i, d in enumerate(data):
        e.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        e.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(e.evaluate_semantic_segmantation_miou(thresh))
    acc = float(e.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = e.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

def report(name, preds, thresh=0.9):
    iou, acc, pd, fa, sc = eval_(preds, thresh)
    print(f"{name:>26}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")

print("\n========== 窗口 anchor 三档(阈值0.9) ==========")
report("baseline(纯pred>0.9)", [d['pred'] for d in data])
report("A 窗口全标", [scheme_A(d) for d in data])
for R in [3, 4, 6]:
    report(f"B 半径{R}扩", [scheme_B(d, R=R) for d in data])
for R in [3, 4, 6]:
    report(f"C 轨迹{R}扩", [scheme_C(d, R=R) for d in data])
