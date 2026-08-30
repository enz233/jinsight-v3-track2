"""验证:评测随机未训练的 U-Net,确认 eval_frame 没有标签泄漏。
如果随机权重 IoU≈0 -> 0.868 是真学到的;如果随机 IoU 也高 -> 评测有 bug。
"""
import torch, numpy as np, sys, os
sys.path.insert(0, '/home/enz/EV-UAV')
sys.path.insert(0, '.')
from unet import UNet
from utils.eval import evalute
from types import SimpleNamespace

device = 'cuda:0'
m = UNet(2, 32).to(device).eval()  # 随机初始化,未训练
cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
val_root = '/home/enz/EV-UAV-dataset/val'
files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
bin_ms = 50; n_bins = 160; H, W = 260, 346
evalu = evalute(cfg)
for sample, fn in enumerate(files):
    d = np.load(os.path.join(val_root, fn))
    ev_loc = d['ev_loc']; evs = d['evs_norm']
    x = ev_loc[:,0].astype(np.int64); y = ev_loc[:,1].astype(np.int64); t = ev_loc[:,2].astype(np.int64)
    p = evs[:,3].astype(np.int64); label = evs[:,4].astype(np.int64); idx = evs[:,5].astype(np.int64)
    bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)
    frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
    pos_m = (p == 1); neg_m = (p == 0)
    np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
    np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
    frames = np.log1p(frames)
    probs = np.zeros((n_bins, H, W), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_bins, 16):
            chunk = torch.from_numpy(frames[i:i+16]).to(device)
            probs[i:i+16] = torch.sigmoid(m(chunk)[:, 0]).cpu().numpy()
    preds = probs[bin_idx, y, x].astype(np.float32)
    ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_loc.astype(np.float32)])
    evalu.matches[str(sample)] = {'seg_pred': torch.from_numpy(preds), 'seg_gt': torch.from_numpy(label.astype(np.float32))}
    evalu.roc_update(torch.from_numpy(ev_locs_np[:, 3]), torch.from_numpy(preds), torch.from_numpy(idx),
                     torch.from_numpy(label.astype(np.float32)), torch.from_numpy(ev_locs_np), thresh=0.5)
iou = float(evalu.evaluate_semantic_segmantation_miou(0.5))
pd, fa = evalu.cal_roc()
print(f'RANDOM U-Net(未训练): IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e}')
print('(IoU 应接近 0,否则 eval 有标签泄漏 bug)')
