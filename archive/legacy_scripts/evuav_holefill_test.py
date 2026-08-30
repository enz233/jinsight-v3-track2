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

def hole_fill(x, y, t, pred, R=15.0, conf=0.9):
    """轨迹补洞: 若 50ms 窗口 w 无高置信目标,但 w-1 与 w+1 都有,则把 w 内靠近插值质心的点标为目标。"""
    out = pred.clone()
    nwin = int((t.max() - t.min()) / 50) + 1
    centroids = [None] * nwin
    for i in range(nwin):
        m = (t > i * 50) & (t < (i + 1) * 50)
        if m.any():
            sel = m & (pred >= conf)
            if sel.any():
                centroids[i] = (float(x[sel].mean()), float(y[sel].mean()))
    for i in range(nwin):
        if centroids[i] is None and i > 0 and i + 1 < nwin and centroids[i-1] is not None and centroids[i+1] is not None:
            cx = (centroids[i-1][0] + centroids[i+1][0]) / 2
            cy = (centroids[i-1][1] + centroids[i+1][1]) / 2
            m = (t > i * 50) & (t < (i + 1) * 50)
            if m.any():
                d = ((x[m].float() - cx) ** 2 + (y[m].float() - cy) ** 2) ** 0.5
                out[m] = torch.where(d < R, torch.ones_like(out[m]), out[m])
    return out

def evaluate(preds_list, thresh=0.9):
    ev = evalute(cfg)
    for i, d in enumerate(data):
        ev.matches[str(i)] = {'seg_pred': preds_list[i], 'seg_gt': d['label']}
        ev.roc_update(d['ts'], preds_list[i], d['idx'], d['label'].cpu(), d['ev_locs'], thresh=thresh)
    iou = float(ev.evaluate_semantic_segmantation_miou(thresh))
    acc = float(ev.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = ev.cal_roc()
    score = 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    return iou, acc, pd, fa, score

# baseline
print("baseline (无补洞, thresh=0.9):")
iou, acc, pd, fa, score = evaluate([d['preds'] for d in data])
print(f"  IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}")

for R in [8, 12, 15, 20, 30]:
    filled = [hole_fill(d['x'], d['y'], d['ts'], d['preds'], R=R) for d in data]
    iou, acc, pd, fa, score = evaluate(filled)
    print(f"补洞 R={R:>2}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}")
