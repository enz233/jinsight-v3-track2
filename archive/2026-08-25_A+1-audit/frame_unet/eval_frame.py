"""线B 评测脚本:U-Net 逐桶前向,把帧预测映射回每个事件,复用 EV-UAV 的 eval.py 算 IoU/Pd/Fa/Score。

用法(WSL):
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate evuav
  python eval_frame.py --model_path /home/enz/EV-UAV/log/model/unet_latest.pt
"""
import os
import sys
import argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, '/home/enz/EV-UAV')  # 复用 utils/eval.py
from utils.eval import evalute
from unet import UNet

H, W = 260, 346


def evaluate(args):
    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base, attention=args.attention).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print('loaded', args.model_path, flush=True)

    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms
    n_bins = 8000 // bin_ms

    for thresh in args.threshs:
        evalu = evalute(cfg)
        for sample, fn in enumerate(files):
            d = np.load(os.path.join(val_root, fn))
            ev_loc = d['ev_loc']            # (N,3) x,y,t
            evs = d['evs_norm']             # (N,6)
            x = ev_loc[:, 0].astype(np.int64)
            y = ev_loc[:, 1].astype(np.int64)
            t = ev_loc[:, 2].astype(np.int64)
            p = evs[:, 3].astype(np.int64)
            label = evs[:, 4].astype(np.int64)
            idx = evs[:, 5].astype(np.int64)
            bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)

            # 累积帧 [n_bins,2,H,W]
            frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
            pos_m = (p == 1); neg_m = (p == 0)
            np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
            np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
            frames = np.log1p(frames)

            # 分批前向,避免显存爆
            probs = np.zeros((n_bins, H, W), dtype=np.float32)
            bs = 16
            with torch.no_grad():
                for i in range(0, n_bins, bs):
                    chunk = torch.from_numpy(frames[i:i+bs]).to(device)
                    prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
                    probs[i:i+bs] = prob

            # 每个事件查其(桶,y,x)概率
            preds = probs[bin_idx, y, x].astype(np.float32)
            preds_t = torch.from_numpy(preds)
            label_t = torch.from_numpy(label.astype(np.float32))
            ev_t = d['ev']['t'].astype(np.float32)  # 原始时间戳(和 Codabench 一致)
            ev_xy = ev_loc[:, :2].astype(np.float32)
            ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])  # (N,4) [batch,x,y,t]
            ev_locs = torch.from_numpy(ev_locs_np)
            ts = ev_locs[:, 3]
            evalu.matches[str(sample)] = {'seg_pred': preds_t, 'seg_gt': label_t}
            evalu.roc_update(ts, preds_t, torch.from_numpy(idx), label_t, ev_locs, thresh=thresh)

        iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
        acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
        pd, fa = evalu.cal_roc()
        score = 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc
        print(f'thresh={thresh:.2f} IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={score:.4f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--model_path', default='/home/enz/EV-UAV/log/model/unet_latest.pt')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--attention', action='store_true', help='attention 模型权重')
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--threshs', type=float, nargs='+', default=[0.3, 0.5, 0.7, 0.9])
    evaluate(p.parse_args())
