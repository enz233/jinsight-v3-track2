"""per-seq 评测单个 checkpoint: 打印每个 val 序列的 IoU/Acc/Pd/Fa/Score, 末尾给全局合计。
用途: 定位短板序列(如 val_023), 验收模型侧改进。
用法:
  python eval_per_seq.py --root <数据根> --evuav <EV-UAV> --ckpt <权重> --base 32 --thresh 0.10 --context 2
  25ms 多箱模型: --bin_ms 25 --multi_sup
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

from unet import UNet
from frame_dataset import build_time_frames, build_hier_window, HIER_SLOTS, HIER_COARSE_SCALE

H, W = 260, 346


def main(args):
    sys.path.insert(0, args.evuav)
    from utils.eval import evalute
    device = 'cuda:0'
    context = args.context
    if args.hier:
        in_ch, out_ch = 10, 1
    else:
        in_ch = 2 * (2 * context + 1) + (2 if args.time_enc else 0)
        out_ch = (2 * context + 1) if args.multi_sup else 1
    model = UNet(in_ch=in_ch, base=args.base, attention=args.attention, out_ch=out_ch).to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    print('loaded', args.ckpt, flush=True)

    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms; n_bins = 8000 // bin_ms

    # 全局累积(对齐 eval_multi 的总分)
    g_eval = evalute(cfg)
    g_miou = []
    tag = '线上预估' if args.pd_scale != 1.0 else 'Score'
    print(f"{'sequence':<20} {'IoU':>8} {'Acc':>8} {'Pd':>8} {'Fa':>10} {'Score':>8} {tag:>9}", flush=True)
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
        if args.hier:
            pass   # 层次化: 底帧保持原始计数(不 log1p), 窗口在推理 chunk 内现场聚合
        else:
            frames = np.log1p(frames)
            if context > 0:
                fp = np.pad(frames, ((context, context), (0, 0), (0, 0), (0, 0)), mode='edge')
                frames = np.stack([fp[i:i + 2 * context + 1].reshape(-1, H, W)
                                   for i in range(n_bins)], axis=0)
            if args.time_enc:
                # 中心箱时间通道: 与训练侧 FrameDataset 一致(build_time_frames + 只拼中心箱)
                times = build_time_frames(ev_loc, evs, bin_ms, n_bins).astype(np.float32)
                frames = np.concatenate([frames, times], axis=1)  # [n_bins, (2c+1)*2+2, H, W]
        probs = np.zeros((n_bins, H, W), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, n_bins, 16):
                hi = min(i + 16, n_bins)
                if args.hier:
                    win = np.stack([build_hier_window(frames, j, HIER_SLOTS[args.hier], n_bins,
                                                      HIER_COARSE_SCALE[args.hier]) for j in range(i, hi)])
                    chunk = torch.from_numpy(win).to(device)
                    prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
                else:
                    chunk = torch.from_numpy(frames[i:hi]).to(device)
                    if args.multi_sup:
                        prob = torch.sigmoid(model(chunk)[:, context]).cpu().numpy()
                    else:
                        prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
                probs[i:hi] = prob
        preds = probs[bin_idx, y, x]
        preds_t = torch.from_numpy(preds.astype(np.float32))
        label_t = torch.from_numpy(label.astype(np.float32))
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_t = d['ev']['t'].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])
        ev_locs = torch.from_numpy(ev_locs_np)
        ts = ev_locs[:, 3]

        # per-seq: 每个序列单独 evaluator
        evalu = evalute(cfg)
        evalu.matches['0'] = {'seg_pred': preds_t, 'seg_gt': label_t}
        evalu.roc_update(ts, preds_t, torch.from_numpy(idx), label_t, ev_locs, thresh=args.thresh)
        iou = float(evalu.evaluate_semantic_segmantation_miou(args.thresh))
        acc = float(evalu.evaluate_semantic_segmantation_accuracy(args.thresh))
        pd, fa = evalu.cal_roc()
        score = 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
        # 线上预估 Score: 本地 Pd 偏高口径差, 按 pd_scale 折算
        score_est = 0.4 * pd * args.pd_scale + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
        flag = '  <-- val_023' if '023' in fn else ''
        print(f"{fn:<20} {iou:>8.4f} {acc:>8.4f} {pd:>8.4f} {fa:>10.2e} {score:>8.4f} {score_est:>9.4f}{flag}", flush=True)

        # 全局累积
        g_eval.matches[str(sample)] = {'seg_pred': preds_t, 'seg_gt': label_t}
        g_eval.roc_update(ts, preds_t, torch.from_numpy(idx), label_t, ev_locs, thresh=args.thresh)

    giou = float(g_eval.evaluate_semantic_segmantation_miou(args.thresh))
    gacc = float(g_eval.evaluate_semantic_segmantation_accuracy(args.thresh))
    gpd, gfa = g_eval.cal_roc()
    gscore = 0.4 * gpd + 0.3 * np.exp(-10000 * gfa) + 0.2 * giou + 0.1 * gacc
    gscore_est = 0.4 * gpd * args.pd_scale + 0.3 * np.exp(-10000 * gfa) + 0.2 * giou + 0.1 * gacc
    print(f"{'== GLOBAL ==':<20} {giou:>8.4f} {gacc:>8.4f} {gpd:>8.4f} {gfa:>10.2e} {gscore:>8.4f} {gscore_est:>9.4f}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--evuav', default='/home/enz/EV-UAV')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--thresh', type=float, default=0.10)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--context', type=int, default=0)
    p.add_argument('--multi_sup', action='store_true')
    p.add_argument('--attention', action='store_true')
    p.add_argument('--pd_scale', type=float, default=1.0,
                   help='线上 Pd 折算系数(本地 Pd 偏高口径差,约 0.966)。1.0 = 只看本地 Score')
    p.add_argument('--time_enc', action='store_true',
                   help='中心箱拼接"平均相对时刻"2 通道(需匹配 time_enc 训练模型)')
    p.add_argument('--hier', default='',
                   help='A+1 层次化: a1/a2/a3(需 --bin_ms 5, 与训练侧同一 build_hier_window)')
    main(p.parse_args())
