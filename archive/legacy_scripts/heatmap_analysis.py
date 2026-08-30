import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load("/home/enz/EV-UAV/log/model/best_iou_seed37.pt", map_location="cuda:0"))
ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=ds.custom_collate)

all_leak_x, all_leak_y, all_gt_x, all_gt_y = [], [], [], []
seq_leaks = []
for bi, ev in enumerate(tqdm(dl, desc='fwd', leave=False)):
    with torch.no_grad():
        p2v = ev["p2v_map"].long().cuda()
        preds, _ = net(ev["voxel_ev"]); preds = preds[p2v].squeeze().cpu()
        loc = ev["locs"]
        label = ev["seg_label"]
        gt = label == 1
        n_gt = int(gt.sum())
        leak = (preds < 0.3) & gt
        n_leak = int(leak.sum())
        seq_leaks.append((ds.file_list[bi], n_gt, n_leak, n_leak / max(n_gt, 1)))
        all_leak_x.append(loc[:, 1][leak]); all_leak_y.append(loc[:, 2][leak])
        all_gt_x.append(loc[:, 1][gt]); all_gt_y.append(loc[:, 2][gt])

print("========== 序列级漏检(local_170k) ==========")
seq_leaks.sort(key=lambda x: -x[3])
print(f"{'序列':<18} {'GT':>6} {'漏检':>6} {'漏检率':>8}")
for fname, n_gt, n_leak, ratio in seq_leaks:
    flag = " <<<难" if ratio > 0.3 else ""
    print(f"{fname:<18} {n_gt:>6} {n_leak:>6} {ratio:>7.1%}{flag}")

# 热力图: 16x12 格 (346x260)
lx = torch.cat(all_leak_x).float(); ly = torch.cat(all_leak_y).float()
gx = torch.cat(all_gt_x).float(); gy = torch.cat(all_gt_y).float()
W, H = 346, 260
GX, GY = 16, 12
leak_map = torch.zeros((GY, GX))
gt_map = torch.zeros((GY, GX))
for xi in range(GX):
    for yi in range(GY):
        x0, x1 = xi * W // GX, (xi + 1) * W // GX
        y0, y1 = yi * H // GY, (yi + 1) * H // GY
        ml = (lx >= x0) & (lx < x1) & (ly >= y0) & (ly < y1)
        mg = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
        leak_map[yi, xi] = int(ml.sum())
        gt_map[yi, xi] = int(mg.sum())

print("\n========== 漏检热力图(16x12格, 每格漏检数) ==========")
print("x→, y↓ (每格宽≈21px, 高≈22px)")
for yi in range(GY):
    row = "".join(f"{int(leak_map[yi, xi]):>4}" for xi in range(GX))
    print(row)

print("\n========== 漏检率热力图(%)(漏检/GT) ==========")
for yi in range(GY):
    row = " ".join(f"{100*leak_map[yi,xi]/max(gt_map[yi,xi],1):>4.0f}" for xi in range(GX))
    print(row)

# 汇总: 右下象限 vs 其他
print("\n========== 分块漏检率 ==========")
for name, (x0, x1, y0, y1) in [("左上", (0, W//2, 0, H//2)), ("右上", (W//2, W, 0, H//2)),
                                ("左下", (0, W//2, H//2, H)), ("右下", (W//2, W, H//2, H))]:
    ml = (lx >= x0) & (lx < x1) & (ly >= y0) & (ly < y1)
    mg = (gx >= x0) & (gx < x1) & (gy >= y0) & (gy < y1)
    n_l, n_g = int(ml.sum()), int(mg.sum())
    print(f"  {name}: 漏检={n_l:5d} GT={n_g:5d} 漏检率={100*n_l/max(n_g,1):.1f}%")
