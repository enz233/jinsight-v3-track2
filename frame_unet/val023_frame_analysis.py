"""深入分析 val_023 的帧特征:目标像素强度/对比/密度/时间分布,找它难的原因。"""
import numpy as np

fn = '/home/enz/EV-UAV-dataset/val/val_023.npz'
d = np.load(fn)
ev_loc = d['ev_loc']; evs = d['evs_norm']
x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
label = evs[:, 4].astype(np.int64)
n_bins = 160
bin_idx = np.clip(t // 50, 0, n_bins - 1)
H, W = 260, 346

# 累积帧
frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
pos_m = (p == 1); neg_m = (p == 0)
np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
frames = np.log1p(frames)
lab = np.zeros((n_bins, H, W), dtype=np.float32)
np.add.at(lab, (bin_idx[label == 1], y[label == 1], x[label == 1]), 1)

gt_mask = lab > 0
print("=== val_023 帧特征 ===")
print(f"总帧: {n_bins}, 目标像素数(累计): {int(gt_mask.sum())}")

# 1. 目标像素强度(正/负帧上的值)
target_pos_val = frames[:, 0][gt_mask]
target_neg_val = frames[:, 1][gt_mask]
print(f"\n目标像素在正帧上的值: 均值={target_pos_val.mean():.3f} 中位={np.median(target_pos_val):.3f} 最大={target_pos_val.max():.3f}")
print(f"目标像素在负帧上的值: 均值={target_neg_val.mean():.3f} 中位={np.median(target_neg_val):.3f} 最大={target_neg_val.max():.3f}")

# 2. 背景对比(非目标像素)
bg = ~gt_mask
bg_pos_val = frames[:, 0][bg]
bg_neg_val = frames[:, 1][bg]
print(f"\n背景像素在正帧上: 均值={bg_pos_val.mean():.4f} (目标均值 {target_pos_val.mean():.4f}, 对比度 {target_pos_val.mean()-bg_pos_val.mean():.4f})")
print(f"背景像素在负帧上: 均值={bg_neg_val.mean():.4f} (目标均值 {target_neg_val.mean():.4f}, 对比度 {target_neg_val.mean()-bg_neg_val.mean():.4f})")

# 3. 信噪比(目标 vs 背景)
snr_pos = target_pos_val.mean() / max(bg_pos_val.mean(), 1e-6)
snr_neg = target_neg_val.mean() / max(bg_neg_val.mean(), 1e-6)
print(f"\n信噪比(目标/背景): 正帧={snr_pos:.2f} 负帧={snr_neg:.2f}")

# 4. 目标密度(每帧目标像素数)
per_frame_gt = (lab > 0).sum(axis=(1, 2))
print(f"\n每帧目标像素: 均值={per_frame_gt[per_frame_gt>0].mean():.1f} 最大={per_frame_gt.max()} (对比 train_044: 均值15.5)")

# 5. 对比其他好序列的目标信号强度
print("\n=== 对比: 学得好的 train_044 ===")
fn2 = '/home/enz/EV-UAV-dataset/train/train_044.npz'
d2 = np.load(fn2)
evs2 = d2['evs_norm']; ev_loc2 = d2['ev_loc']
t2 = ev_loc2[:, 2].astype(np.int64); y2 = ev_loc2[:, 1].astype(np.int64); x2 = ev_loc2[:, 0].astype(np.int64)
p2 = evs2[:, 3].astype(np.int64); lab2 = evs2[:, 4].astype(np.int64)
bin2 = np.clip(t2 // 50, 0, n_bins - 1)
fr2 = np.zeros((n_bins, 2, H, W), dtype=np.float32)
np.add.at(fr2[:, 0], (bin2[p2==1], y2[p2==1], x2[p2==1]), 1)
np.add.at(fr2[:, 1], (bin2[p2==0], y2[p2==0], x2[p2==0]), 1)
fr2 = np.log1p(fr2)
lab2m = np.zeros((n_bins, H, W), dtype=np.float32)
np.add.at(lab2m, (bin2[lab2==1], y2[lab2==1], x2[lab2==1]), 1)
g2 = lab2m > 0
b2 = ~g2
print(f"目标像素正帧值: 均值={fr2[:,0][g2].mean():.4f}")
print(f"背景正帧值: 均值={fr2[:,0][b2].mean():.4f}")
print(f"目标负帧值: 均值={fr2[:,1][g2].mean():.4f}")
print(f"背景负帧值: 均值={fr2[:,1][b2].mean():.4f}")

# 6. 目标在帧里是否可能过密重叠(每帧目标像素占比)
target_density = per_frame_gt.mean() / (H * W) * 100
print(f"\nval_023 每帧目标像素占全帧比例: {target_density:.3f}%")
