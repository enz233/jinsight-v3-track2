"""per-seq 多 checkpoint 并排对比: 定位哪些序列被某配置拖崩 / 哪些保持(拆变量/挑提交轮次用)。

在同一批 val 序列上评估多个 checkpoint, 每序列一行、每 ckpt 一列 "IoU/Pd/线上预估", 末尾 GLOBAL。
帧只构建一次、各 ckpt 复用(比逐个跑 eval_per_seq 快 K 倍)。与 eval_per_seq.py 同口径(EV-UAV 官方 evalute)。

用法(集群):
  python frame_unet/compare_ckpts.py \
      --root <数据根> --evuav <EV-UAV> \
      --ckpts "out_ctx2v2/unet_ep20.pt,out_stctopo/unet_ep15.pt,..." \
      --names "ctx2v2_ep20,223_ep15,..." \
      --base 32 --thresh 0.10 --context 2 --pd_scale 0.966

输出解读:
  某列全面低 => 该配置全局性退化(如 topo 全目标抑制)
  某列只在特定序列低 => 该配置对该类序列有害(如 noise 对高噪声序列)
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

from unet import UNet
from frame_dataset import build_time_frames, build_hier_window, HIER_SLOTS, HIER_COARSE_SCALE

H, W = 260, 346


def build_seq_data(d, bin_ms, n_bins, context, time_enc, hier=None):
    """构建某序列的输入帧 + 评测需要的张量(只依赖数据, 不依赖 ckpt)。"""
    ev_loc = d['ev_loc']; evs = d['evs_norm']
    x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
    t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
    label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
    bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)

    frames = np.zeros((n_bins, 2, H, W), dtype=np.float32)
    pos_m = (p == 1); neg_m = (p == 0)
    np.add.at(frames[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
    np.add.at(frames[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)
    if hier:
        pass   # 层次化: 底帧保持原始计数(不 log1p), 窗口在 infer_probs 内现场聚合
    else:
        frames = np.log1p(frames)
        if context > 0:
            fp = np.pad(frames, ((context, context), (0, 0), (0, 0), (0, 0)), mode='edge')
            frames = np.stack([fp[i:i + 2 * context + 1].reshape(-1, H, W)
                               for i in range(n_bins)], axis=0)
        if time_enc:
            times = build_time_frames(ev_loc, evs, bin_ms, n_bins).astype(np.float32)
            frames = np.concatenate([frames, times], axis=1)

    ev_t = d['ev']['t'].astype(np.float32)
    ev_locs_np = np.column_stack([np.zeros(len(ev_loc), np.float32), ev_loc[:, :2].astype(np.float32), ev_t])
    return dict(frames=frames, x=x, y=y, label=label, idx=idx, bin_idx=bin_idx,
                ev_locs=torch.from_numpy(ev_locs_np), ts=torch.from_numpy(ev_t))


def infer_probs(device, model, sd, n_bins, multi_sup, context, hier=None):
    """单个 ckpt 在单个序列上出概率图 [n_bins, H, W]。"""
    frames = sd['frames']
    probs = np.zeros((n_bins, H, W), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_bins, 16):
            hi = min(i + 16, n_bins)
            if hier:
                win = np.stack([build_hier_window(frames, j, HIER_SLOTS[hier], n_bins,
                                                  HIER_COARSE_SCALE[hier]) for j in range(i, hi)])
                chunk = torch.from_numpy(win).to(device)
                prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
            else:
                chunk = torch.from_numpy(frames[i:hi]).to(device)
                if multi_sup:
                    prob = torch.sigmoid(model(chunk)[:, context]).cpu().numpy()
                else:
                    prob = torch.sigmoid(model(chunk)[:, 0]).cpu().numpy()
            probs[i:hi] = prob
    return probs


def metrics_from_probs(sd, probs, thresh, pd_scale):
    """给定概率图, 算该序列的 IoU/Acc/Pd/Fa/Score/线上预估。"""
    from utils.eval import evalute
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    x, y = sd['x'], sd['y']
    preds = probs[sd['bin_idx'], y, x]
    preds_t = torch.from_numpy(preds.astype(np.float32))
    label_t = torch.from_numpy(sd['label'].astype(np.float32))
    evalu = evalute(cfg)
    evalu.matches['0'] = {'seg_pred': preds_t, 'seg_gt': label_t}
    evalu.roc_update(sd['ts'], preds_t, torch.from_numpy(sd['idx']), label_t,
                     sd['ev_locs'], thresh=thresh)
    iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
    acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = evalu.cal_roc()
    score = 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    score_est = 0.4 * pd * pd_scale + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    return iou, acc, pd, fa, score, score_est, preds_t, label_t


def main(args):
    sys.path.insert(0, args.evuav)
    device = 'cuda:0'
    context = args.context
    if args.hier:
        in_ch, out_ch = 10, 1
    else:
        in_ch = 2 * (2 * context + 1) + (2 if args.time_enc else 0)
        out_ch = (2 * context + 1) if args.multi_sup else 1

    ckpts = [c.strip() for c in args.ckpts.split(',')]
    names = args.names.split(',') if args.names else [os.path.basename(c) for c in ckpts]
    assert len(names) == len(ckpts), '--names 数量须与 --ckpts 一致'

    models = []
    for c in ckpts:
        m = UNet(in_ch=in_ch, base=args.base, attention=args.attention, out_ch=out_ch).to(device).eval()
        m.load_state_dict(torch.load(c, map_location=device))
        models.append(m)
        print('loaded', c, flush=True)

    from utils.eval import evalute
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms; n_bins = 8000 // bin_ms

    # 表头
    hdr = f"{'sequence':<14}"
    for nm in names:
        hdr += f"{nm:>22}"
    print(hdr, flush=True)

    # 全局累积(每 ckpt 独立 evaluator)
    g_evals = [evalute(cfg) for _ in ckpts]
    for fn in files:
        d = np.load(os.path.join(val_root, fn))
        sd = build_seq_data(d, bin_ms, n_bins, context, args.time_enc, args.hier)
        row = f"{fn:<14}"
        for j, model in enumerate(models):
            probs = infer_probs(device, model, sd, n_bins, args.multi_sup, context, args.hier)
            iou, acc, pd, fa, score, se, preds_t, label_t = \
                metrics_from_probs(sd, probs, args.thresh, args.pd_scale)
            row += f"{iou:.3f}/{pd:.3f}/{se:.3f}{'':>7}"
            g_evals[j].matches[fn] = {'seg_pred': preds_t, 'seg_gt': label_t}
            g_evals[j].roc_update(sd['ts'], preds_t, torch.from_numpy(sd['idx']), label_t,
                                  sd['ev_locs'], thresh=args.thresh)
        flag = '  <-- val_023' if '023' in fn else ''
        print(row + flag, flush=True)

    # GLOBAL 行(IoU/Pd/线上预估)
    grow = f"{'== GLOBAL ==':<14}"
    for j in range(len(ckpts)):
        giou = float(g_evals[j].evaluate_semantic_segmantation_miou(args.thresh))
        gacc = float(g_evals[j].evaluate_semantic_segmantation_accuracy(args.thresh))
        gpd, gfa = g_evals[j].cal_roc()
        gse = 0.4 * gpd * args.pd_scale + 0.3 * np.exp(-10000 * gfa) + 0.2 * giou + 0.1 * gacc
        grow += f"{giou:.3f}/{gpd:.3f}/{gse:.3f}{'':>7}"
    print(grow, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--evuav', default='/home/enz/EV-UAV')
    p.add_argument('--ckpts', required=True, help='逗号分隔的权重路径列表')
    p.add_argument('--names', default='', help='逗号分隔的列名(可选)')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--thresh', type=float, default=0.10)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--context', type=int, default=0)
    p.add_argument('--multi_sup', action='store_true')
    p.add_argument('--attention', action='store_true')
    p.add_argument('--pd_scale', type=float, default=1.0)
    p.add_argument('--time_enc', action='store_true')
    p.add_argument('--hier', default='',
                   help='A+1 层次化: a1/a2/a3(需 --bin_ms 5, 与训练侧同一 build_hier_window)')
    main(p.parse_args())
