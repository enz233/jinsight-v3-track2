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
    p_mean = (forward_one(net_new, ev) + forward_one(net_old, ev) + forward_one(net_new, ev_flip)) / 3
    p_max = torch.stack([forward_one(net_new, ev), forward_one(net_old, ev), forward_one(net_new, ev_flip)]).max(0).values
    loc = ev['locs']
    data.append(dict(pmean=p_mean, pmax=p_max, label=ev['seg_label'].float(),
                     ts=loc[:, 3].float(), x=loc[:, 1].float(), y=loc[:, 2].float(),
                     loc=loc, idx=ev['idx_label']))

# ========== 分析1: GT正窗口内 max(pred) 分布 ==========
print("========== GT正窗口(有目标事件的50ms窗口)内事件 max概率 分布 ==========")
bins = [(0.9, 1.0), (0.7, 0.9), (0.5, 0.7), (0.3, 0.5), (0.15, 0.3), (0.0, 0.15)]
hist = {b: 0 for b in bins}
total_win = 0
win_any_gt = 0
win_max_above = {b: 0 for b in bins}  # 窗口内 max(mean pred) 落在这档
for d in data:
    t = d['ts']; label = d['label']; pmean = d['pmean']
    nwin = int((t.max() - t.min()) / 50) + 1
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        if not m.any():
            continue
        total_win += 1
        has_gt = (label[m] == 1).any()
        if not has_gt:
            continue
        win_any_gt += 1
        mp = float(pmean[m].max())
        for b in bins:
            if b[0] <= mp < b[1]:
                win_max_above[b] += 1
                break
        # 目标事件自身概率(用于情况A/B判断)
        tg = pmean[m][label[m] == 1]
        if len(tg) > 0:
            mt = float(tg.max())
            for b in bins:
                if b[0] <= mt < b[1]:
                    hist[b] += 1
                    break

print(f"总窗口 {total_win}, GT正窗口 {win_any_gt}")
print("\n--- 按'窗口内所有事件 max(mean pred)'分桶(判断模型有没有响应) ---")
for b in bins:
    print(f"  {b[0]:.2f}-{b[1]:.2f}: {win_max_above[b]:5d} ({100*win_max_above[b]/max(win_any_gt,1):.1f}%)")
print("\n--- 按'窗口内目标事件 max(mean pred)'分桶(判断目标概率质量) ---")
for b in bins:
    print(f"  {b[0]:.2f}-{b[1]:.2f}: {hist[b]:5d} ({100*hist[b]/max(win_any_gt,1):.1f}%)")

# ========== 分析2: mean vs max ensemble ==========
def eval_(pmode, thresh=0.85):
    e = evalute(cfg)
    for i, d in enumerate(data):
        p = d['pmean'] if pmode == 'mean' else d['pmax']
        e.matches[str(i)] = {'seg_pred': p, 'seg_gt': d['label']}
        e.roc_update(d['ts'], p, d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
    iou = float(e.evaluate_semantic_segmantation_miou(thresh))
    acc = float(e.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = e.cal_roc()
    return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc

print("\n========== ensemble mean vs max (阈值0.85) ==========")
for pm in ['mean', 'max']:
    iou, acc, pd, fa, sc = eval_(pm)
    print(f"  {pm:>5}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
