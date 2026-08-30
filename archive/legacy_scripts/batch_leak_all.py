import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

WEIGHTS = {
    "local_170k": "/home/enz/EV-UAV/log/model/best_iou_seed37.pt",
    "cluster_700k": "/home/enz/EV-UAV/log/model/best_iou_cluster_700k.pt",
    "cluster_300k_w5n2": "/home/enz/EV-UAV/log/model/best_iou_cluster_300k.pt",
    "epoch41": "/home/enz/EV-UAV/log/model/best_iou_seed37_epoch41_backup.pt",
}

ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=ds.custom_collate)

def load_preds(wpath):
    net = evspsegnet(cfg).eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cuda:0'))
    data = []
    for ev in tqdm(dl, desc='fwd', leave=False):
        with torch.no_grad():
            p2v = ev["p2v_map"].long().cuda()
            preds, _ = net(ev["voxel_ev"]); preds = preds[p2v].squeeze().cpu()
            loc = ev["locs"]
            data.append(dict(pred=preds, label=ev["seg_label"].float(),
                             ts=loc[:, 3].float(), x=loc[:, 1].float(), y=loc[:, 2].float(),
                             loc=loc, idx=ev["idx_label"]))
    return data

def oracle(data, thresh=0.9):
    def eval_(preds_list):
        e = evalute(cfg)
        for i, d in enumerate(data):
            e.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
            e.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['loc'], thresh=thresh)
        iou = float(e.evaluate_semantic_segmantation_miou(thresh))
        acc = float(e.evaluate_semantic_segmantation_accuracy(thresh))
        pd, fa = e.cal_roc()
        return iou, acc, pd, fa, 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    # baseline
    iou, acc, pd, fa, sc = eval_([d["pred"] for d in data])
    # oracleA: 漏检(<0.3 GT目标)设1
    oa = []
    for d in data:
        p = d["pred"].clone(); p[(d["label"] == 1) & (p < 0.3)] = 1.0; oa.append(p)
    iou2, acc2, pd2, fa2, sc2 = eval_(oa)
    return (sc, pd, iou, fa), (sc2, pd2, iou2, fa2)

def leak_by_seq(data):
    # 返回漏检率>30%的序列数和其漏检占比
    seq_leaks = []
    for d in data:
        gt = d["label"] == 1
        n_gt = int(gt.sum())
        if n_gt == 0:
            continue
        n_leak = int((d["pred"][gt] < 0.3).sum())
        seq_leaks.append((n_gt, n_leak, n_leak / n_gt))
    hi = [s for s in seq_leaks if s[2] > 0.3]
    tot_leak = sum(s[1] for s in seq_leaks)
    hi_leak = sum(s[1] for s in hi)
    return len(hi), len(seq_leaks), 100 * hi_leak / max(tot_leak, 1)

def leak_by_region(data):
    # 右下/边缘漏检率
    all_gt_x, all_gt_y, all_leak = [], [], []
    for d in data:
        gt = d["label"] == 1
        all_gt_x.append(d["x"][gt]); all_gt_y.append(d["y"][gt])
        all_leak.append((d["pred"][gt] < 0.3))
    gx = torch.cat(all_gt_x); gy = torch.cat(all_gt_y); gl = torch.cat(all_leak)
    W, H = 346, 260
    res = {}
    for name, (x0, x1, y0, y1) in [("右下", (W//2, W, H//2, H)), ("其他", (0, W//2, 0, H//2))]:
        m = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
        n = int(m.sum())
        res[name] = 100 * gl[m].float().mean() if n > 0 else 0
    return res

print(f"{'权重':<20} {'base Score':>10} {'base Pd':>7} {'base IoU':>8} | {'oracle Score':>12} {'oracle Pd':>9} {'oracle IoU':>10} | {'难序列':>8} {'难序列漏检占比':>12} {'右下漏检':>8}")
for name, wpath in WEIGHTS.items():
    try:
        data = load_preds(wpath)
        (sc, pd, iou, fa), (sc2, pd2, iou2, fa2) = oracle(data)
        n_hi, n_seq, hi_share = leak_by_seq(data)
        reg = leak_by_region(data)
        print(f"{name:<20} {sc:>10.4f} {pd:>7.4f} {iou:>8.4f} | {sc2:>12.4f} {pd2:>9.4f} {iou2:>10.4f} | {n_hi:>4}/{n_seq:<3} {hi_share:>11.0f}% {reg.get('右下',0):>7.0f}%")
    except Exception as e:
        print(f"{name:<20} ERROR: {e}")
