import torch
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load("/home/enz/EV-UAV/log/model/best_iou_seed37.pt", map_location="cuda:0"))
ds = EvUAV(cfg, mode="val"); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=1, collate_fn=ds.custom_collate)
pos_p = []; neg_p = []
for ev in tqdm(dl, desc="fwd", leave=False):
    with torch.no_grad():
        p2v = ev["p2v_map"].long().cuda()
        preds, _ = net(ev["voxel_ev"]); preds = preds[p2v].squeeze().cpu()
        label = ev["seg_label"]
        pos_p.append(preds[label == 1])
        neg_p.append(preds[label == 0])
pos = torch.cat(pos_p); neg = torch.cat(neg_p)
print(f"目标事件 {len(pos)} 个, 背景事件 {len(neg)} 个")
print("\n--- 目标事件概率分布 ---")
for lo, hi in [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.9), (0.9, 0.95), (0.95, 1.0)]:
    c = int(((pos >= lo) & (pos < hi)).sum())
    print(f"  {lo:.2f}-{hi:.2f}: {c:6d} ({100*c/len(pos):.1f}%)")
print(f"  均值: {pos.mean():.4f}  中位数: {pos.median():.4f}")
print("\n--- 背景事件概率分布 ---")
for lo, hi in [(0.0, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.9), (0.9, 1.0)]:
    c = int(((neg >= lo) & (neg < hi)).sum())
    print(f"  {lo:.2f}-{hi:.2f}: {c:8d} ({100*c/len(neg):.2f}%)")
print(f"  均值: {neg.mean():.6f}")
