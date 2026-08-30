import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load("/home/enz/EV-UAV/log/model/best_iou_seed37.pt", map_location="cuda:0"))
ds = EvUAV(cfg, mode="val"); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=ds.custom_collate)

data = []
for bi, ev in enumerate(tqdm(dl, desc="fwd", leave=False)):
    with torch.no_grad():
        p2v = ev["p2v_map"].long().cuda()
        preds, _ = net(ev["voxel_ev"]); preds = preds[p2v].squeeze().cpu()
        loc = ev["locs"]
        data.append(dict(pred=preds, label=ev["seg_label"].float(),
                         ts=loc[:, 3].float(), x=loc[:, 1].float(), y=loc[:, 2].float(),
                         loc=loc, idx=ev["idx_label"], fname=ds.file_list[bi]))

# ========== 1. 按序列统计漏检比例 ==========
print("========== 按序列: GT目标事件中 pred<0.3 的比例 ==========")
seq_leaks = []
for d in data:
    gt = d["label"] == 1
    n_gt = int(gt.sum())
    if n_gt == 0:
        continue
    n_leak = int((d["pred"][gt] < 0.3).sum())
    seq_leaks.append((d["fname"], n_gt, n_leak, n_leak / n_gt))
seq_leaks.sort(key=lambda x: -x[3])
print(f"{'序列':<15} {'GT事件':>7} {'漏检':>7} {'漏检率':>8}")
for fname, n_gt, n_leak, ratio in seq_leaks:
    flag = " <<<" if ratio > 0.3 else ""
    print(f"{fname:<15} {n_gt:>7} {n_leak:>7} {ratio:>7.1%}{flag}")
# 汇总: 高漏检序列贡献了多少漏检
hi = [s for s in seq_leaks if s[3] > 0.3]
tot_leak = sum(s[2] for s in seq_leaks)
tot_hi_leak = sum(s[2] for s in hi)
print(f"\n漏检>30%的序列数: {len(hi)}/{len(seq_leaks)}, 它们贡献了漏检的 {100*tot_hi_leak/max(tot_leak,1):.0f}%")

# ========== 2. 按时间窗口统计 ==========
print("\n========== 按时间(相对)漏检分布 ==========")
for d in data:
    gt = d["label"] == 1
    if not gt.any():
        continue
    tmin, tmax = float(d["ts"].min()), float(d["ts"].max())
    rel = (d["ts"] - tmin) / max(tmax - tmin, 1)
    for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
        m = gt & (rel >= lo) & (rel < hi)
        n = int(m.sum())
        leak = int((d["pred"][m] < 0.3).sum())
        if n > 0:
            print(f"  t[{lo:.2f}-{hi:.2f}]: GT={n} 漏检={leak} ({100*leak/n:.1f}%)")

# ========== 3. 空间分布 ==========
print("\n========== 空间分布(目标事件漏检率 vs x/y区域) ==========")
all_gt_x, all_gt_y, all_leak = [], [], []
for d in data:
    gt = d["label"] == 1
    all_gt_x.append(d["x"][gt]); all_gt_y.append(d["y"][gt])
    all_leak.append((d["pred"][gt] < 0.3))
gx = torch.cat(all_gt_x); gy = torch.cat(all_gt_y); gl = torch.cat(all_leak)
W, H = 346, 260
for region, (x0, x1, y0, y1) in [("左上", (0, W//2, 0, H//2)), ("右上", (W//2, W, 0, H//2)),
                                  ("左下", (0, W//2, H//2, H)), ("右下", (W//2, W, H//2, H)),
                                  ("边缘x<20", (0, 20, 0, H)), ("边缘y<20", (0, W, 0, 20))]:
    m = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
    n = int(m.sum())
    if n > 0:
        print(f"  {region}: GT={n} 漏检={int(gl[m].sum())} ({100*gl[m].float().mean():.1f}%)")

# ========== 4. Oracle: 漏检目标事件全部设为1, 看上限 ==========
print("\n========== Oracle 上限: 把 pred<0.3 的 GT目标事件设为1 ==========")
def eval_(preds_list, thresh=0.9):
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
print(f"  baseline: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
# oracle A: 漏检(pred<0.3 的 GT目标)设为1
oracleA = []
for d in data:
    p = d["pred"].clone()
    leak = (d["label"] == 1) & (p < 0.3)
    p[leak] = 1.0
    oracleA.append(p)
iou, acc, pd, fa, sc = eval_(oracleA)
print(f"  oracleA(补漏检<0.3): IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
# oracle B: 所有 GT目标事件设为1
oracleB = []
for d in data:
    p = d["pred"].clone()
    p[d["label"] == 1] = 1.0
    oracleB.append(p)
iou, acc, pd, fa, sc = eval_(oracleB)
print(f"  oracleB(所有GT目标=1): IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f}")
