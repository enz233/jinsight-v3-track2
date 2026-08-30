import numpy as np
import os

def polarity(fn):
    d = np.load(fn)
    evs = d["evs_norm"]
    p = evs[:, 3].astype(np.int64)
    label = evs[:, 4].astype(np.int64)
    gt = label == 1
    name = os.path.basename(fn)
    pos = int((p[gt] == 1).sum()); neg = int((p[gt] == 0).sum())
    print(f"{name}: 目标={int(gt.sum())}, 正极性={pos} ({100*pos/max(int(gt.sum()),1):.1f}%), 负极性={neg} ({100*neg/max(int(gt.sum()),1):.1f}%)")
    bg = ~gt
    print(f"  背景={int(bg.sum())}, 背景正极性占比={100*(p[bg]==1).mean():.1f}%")

print("=== 学得好的 ===")
for fn in ["train_044", "train_041", "train_042"]:
    polarity(f"/home/enz/EV-UAV-dataset/train/{fn}.npz")

print("\n=== 漏检的 ===")
polarity("/home/enz/EV-UAV-dataset/train/train_088.npz")
polarity("/home/enz/EV-UAV-dataset/val/val_023.npz")

print("\n=== 全局train目标极性 ===")
root = "/home/enz/EV-UAV-dataset/train"
all_pos = all_neg = 0
for fn in sorted(os.listdir(root)):
    d = np.load(os.path.join(root, fn))
    evs = d["evs_norm"]
    gt = evs[:, 4].astype(int) == 1
    all_pos += int(((evs[:, 3] == 1) & gt).sum())
    all_neg += int(((evs[:, 3] == 0) & gt).sum())
print(f"目标: 正={all_pos}, 负={all_neg}, 负占比={100*all_neg/(all_pos+all_neg):.1f}%")
