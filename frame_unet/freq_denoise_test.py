"""频域去噪验证:对输入帧做 2D FFT 低通滤波,看能否救 val_023。

假设:val_023 背景负极性有孤立散点噪声(0.0085 vs 正常 0.0001),干扰模型。
频域低通抑制周期 < cutoff_px 的高频散点(单像素级),保留无人机(约 7px 团块)。
去噪作用在输入侧(模型看到更干净的帧),不影响评分映射。

用法(WSL):
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate evuav
  python freq_denoise_test.py --model_path /mnt/c/Users/25623/Desktop/summer-compition/weights_backup/unet_base32_ep40.pt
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
TARGET_SEQ = 'val_023'


def lowpass(fr, cutoff_px=3.0):
    """FFT 低通:保留周期 >= cutoff_px 的结构,抑制高频散点噪声。

    输入 [n_bins,2,H,W] 或 [2,H,W](fft2 在最后两维运算)。
    带余弦过渡带防振铃。返回非负数组。
    """
    ky = np.fft.fftfreq(H)[:, None]          # cycles/pixel
    kx = np.fft.fftfreq(W)[None, :]
    k = np.sqrt(ky ** 2 + kx ** 2)            # (H,W) 径向频率
    k0 = 1.0 / cutoff_px
    k1 = k0 * 1.6                             # 过渡带
    mask = np.ones_like(k)
    mask[k > k1] = 0.0
    band = (k > k0) & (k <= k1)
    mask[band] = 0.5 * (1 + np.cos(np.pi * (k[band] - k0) / (k1 - k0)))
    F = np.fft.fft2(fr)                       # 沿最后两维 FFT
    g = np.real(np.fft.ifft2(F * mask))       # FFT 返回 float64
    return np.maximum(g, 0.0).astype(np.float32)  # 事件帧非负,转回 float32


def load_probs(args, denoise_fn=None):
    """前向所有 val 序列。denoise_fn: 帧 [n_bins,2,H,W] -> 去噪后帧。"""
    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base, attention=args.attention).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print('loaded', args.model_path, flush=True)

    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms
    n_bins = 8000 // bin_ms
    if denoise_fn is not None:
        print(f'[denoise] {denoise_fn.__name__}...', flush=True)

    seqs = []
    for sample, fn in enumerate(files):
        d = np.load(os.path.join(val_root, fn))
        ev_loc = d['ev_loc']; evs = d['evs_norm']
        x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
        t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
        label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
        bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)

        frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
        pos_m = (p == 1); neg_m = (p == 0)
        np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
        np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
        frames = np.log1p(frames)
        if denoise_fn is not None:
            frames = denoise_fn(frames)

        probs = np.zeros((n_bins, H, W), dtype=np.float32)
        bs = 16
        with torch.no_grad():
            for i in range(0, n_bins, bs):
                chunk = torch.from_numpy(frames[i:i + bs]).to(device)
                probs[i:i + bs] = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()

        ev_t = d['ev']['t'].astype(np.float32)
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])
        seqs.append(dict(
            name=fn.replace('.npz', ''),
            probs=probs,                       # 帧级概率
            bin_idx=bin_idx, y=y, x=x,
            label=torch.from_numpy(label.astype(np.float32)),
            idx=torch.from_numpy(idx),
            loc=torch.from_numpy(ev_locs_np),
            ts=torch.from_numpy(ev_t),
        ))
        if (sample + 1) % 6 == 0:
            print(f'  forward [{sample + 1}/{len(files)}] {fn}', flush=True)
    return seqs


def evaluate(seqs, thresh, per_seq=False):
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    evalu = evalute(cfg)
    per_seq_pd = {}
    for si, s in enumerate(seqs):
        preds = s['probs'][s['bin_idx'], s['y'], s['x']].astype(np.float32)
        preds_t = torch.from_numpy(preds)
        evalu.matches[s['name']] = {'seg_pred': preds_t, 'seg_gt': s['label']}
        evalu.roc_update(s['ts'], preds_t, s['idx'], s['label'], s['loc'], thresh=thresh)
        if per_seq:
            ev2 = evalute(cfg)
            ev2.matches[s['name']] = {'seg_pred': preds_t, 'seg_gt': s['label']}
            ev2.roc_update(s['ts'], preds_t, s['idx'], s['label'], s['loc'], thresh=thresh)
            pd2, _ = ev2.cal_roc()
            per_seq_pd[s['name']] = pd2
        if (si + 1) % 4 == 0 or si == len(seqs) - 1:
            print(f'    [{si + 1}/{len(seqs)}] {s["name"]}', flush=True)

    iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
    acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = evalu.cal_roc()
    score = 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    return iou, acc, pd, fa, score, per_seq_pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--model_path',
                   default='/mnt/c/Users/25623/Desktop/summer-compition/weights_backup/unet_base32_ep40.pt')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--attention', action='store_true', help='attention 模型权重')
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--thresh', type=float, default=0.5)
    p.add_argument('--cutoffs', type=float, nargs='+', default=[2.0, 3.0, 5.0], help='低通截止周期(px)')
    args = p.parse_args()

    th = args.thresh

    # 基线(不去噪)
    print('\n===== 基线(不去噪)=====')
    seqs = load_probs(args)
    res_base = evaluate(seqs, th, per_seq=True)
    iou, acc, pd, fa, sc, per = res_base
    print(f'  thresh={th}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f} | {TARGET_SEQ}_Pd={per[TARGET_SEQ]:.3f}')

    # 各 cutoff 低通
    for cp in args.cutoffs:
        print(f'\n===== 低通 cutoff={cp}px =====')
        seqs_d = load_probs(args, denoise_fn=lambda fr, c=cp: lowpass(fr, c))
        iou, acc, pd, fa, sc, per = evaluate(seqs_d, th, per_seq=True)
        print(f'  thresh={th}: IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e} Score={sc:.4f} | {TARGET_SEQ}_Pd={per[TARGET_SEQ]:.3f}')

    print('\n=== 汇总(重点看 val_023) ===')
    print(f'基线:   Score={res_base[4]:.4f} {TARGET_SEQ}_Pd={res_base[5][TARGET_SEQ]:.3f}')


if __name__ == '__main__':
    main()
