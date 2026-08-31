"""输出空间集成判读: 多模型(每个可逗号SWA) x TTA8模式 概率平均, 跨模型再平均。

背景(224865): 权重级跨 seed 平均必死(不同盆地 -> 平均出死模型, 全 0 预测)。
正确合并独立模型 = 各自独立前向, 概率图平均(与 TTA 同级), 方差降低 -> 对治
单模型过拟合导致 test 欠检测(Pd 掉)。本脚本与 frame_submit.py --ensemble_path 同口径。

判据: ENS[成员...] 在 drop0.00/0.15 的 Est > 最优单成员且 Pd 不降 -> 集成赢, 可投最后一发。
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet import UNet
from eval_endgame import temporal_fill, isolate_suppress, MODES

H, W = 260, 346
PD_SCALE = 0.966


def load_model(spec, in_ch, base, device):
    """spec = 单文件或逗号SWA。返回 (model, label)。"""
    files = [f.strip() for f in spec.split(',')]
    model = UNet(in_ch=in_ch, base=base).to(device).eval()
    sd_sum = None
    for f in files:
        sd = torch.load(os.path.join(CKPT_DIR, f), map_location=device)
        if sd_sum is None:
            sd_sum = {k: v.clone().float() for k, v in sd.items()}
        else:
            for k in sd_sum:
                sd_sum[k] += sd[k].float()
    sd_avg = {k: v / len(files) for k, v in sd_sum.items()}
    model.load_state_dict(sd_avg)
    label = files[0] if len(files) == 1 else 'SWA[' + '+'.join(f.replace('unet_', '') for f in files) + ']'
    return model, label


def eval_at_thresh(data, thresh):
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    evalu = evalute(cfg)
    for i, d in enumerate(data):
        evalu.matches[str(i)] = {'seg_pred': d['pred'], 'seg_gt': d['label']}
        evalu.roc_update(d['ts'], d['pred'], d['idx'], d['label'], d['loc'], thresh=thresh)
    iou = float(evalu.evaluate_semantic_segmantation_miou(thresh))
    acc = float(evalu.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = evalu.cal_roc()
    score = 0.4 * pd + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    score_est = 0.4 * pd * PD_SCALE + 0.3 * np.exp(-10000 * fa) + 0.2 * iou + 0.1 * acc
    return iou, acc, pd, fa, score, score_est


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--evuav', default='/home/enz/EV-UAV')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--context', type=int, default=2)
    p.add_argument('--ckpt_dir', required=True)
    p.add_argument('--models', nargs='+', required=True,
                   help='集成成员, 每个=单文件或逗号SWA; 全部独立前向后概率平均')
    p.add_argument('--threshs', type=float, nargs='+', default=[0.10])
    p.add_argument('--modes', nargs='+', default=['orig'], choices=sorted(MODES))
    p.add_argument('--temporal_fill', action='store_true')
    p.add_argument('--tf_conf', type=float, default=0.5)
    p.add_argument('--iso_confs', type=float, nargs='+', default=[0.0])
    p.add_argument('--iso_thresh', type=float, default=0.10)
    p.add_argument('--drop_rates', type=float, nargs='+', default=[0.0])
    args = p.parse_args()

    sys.path.insert(0, args.evuav)
    from utils.eval import evalute  # noqa

    CKPT_DIR = args.ckpt_dir
    device = 'cuda:0'
    in_ch = 2 * (2 * args.context + 1)
    n_bins = 8000 // args.bin_ms
    mode_sets = [MODES[m] for m in args.modes]
    n_modes = len(mode_sets)

    members, labels = [], []
    for spec in args.models:
        mm, lab = load_model(spec, in_ch, args.base, device)
        members.append(mm)
        labels.append(lab)
        del mm
    ens_label = 'ENS[' + '+'.join(f.replace('unet_', '') for f in args.models) + ']'

    results = {(ic, dr): [] for ic in args.iso_confs for dr in args.drop_rates}
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    for sample, fn in enumerate(files):
        d = np.load(os.path.join(val_root, fn))
        ev_loc = d['ev_loc']; evs = d['evs_norm']
        x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
        t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
        label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
        bin_idx = np.clip(t // args.bin_ms, 0, n_bins - 1)

        counts = np.zeros((n_bins, 2, H, W), dtype=np.float32)
        pos_m = (p == 1); neg_m = (p == 0)
        np.add.at(counts[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
        np.add.at(counts[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)

        ev_t = d['ev']['t'].astype(np.float32)
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])

        bs = 16
        for dr in args.drop_rates:
            if dr > 0:
                rng = np.random.default_rng(20260829 + sample * 101 + int(round(dr * 100)))
                frames = rng.binomial(counts.astype(np.int64), 1.0 - dr).astype(np.float32)
            else:
                frames = counts.copy()
            frames = np.log1p(frames)
            if args.context > 0:
                fp = np.pad(frames, ((args.context, args.context), (0, 0), (0, 0), (0, 0)), mode='edge')
                frames = np.stack([fp[i:i + 2 * args.context + 1].reshape(-1, H, W)
                                   for i in range(n_bins)], axis=0)

            with torch.no_grad():
                p_sum = np.zeros((n_bins, H, W), dtype=np.float32)
                for i in range(0, n_bins, bs):
                    hi = min(i + bs, n_bins)
                    chunk = torch.from_numpy(frames[i:hi]).to(device)
                    for mm in members:                       # 输出空间集成: 跨成员累积
                        for mset in mode_sets:
                            xx = chunk
                            if 'pol' in mset:
                                B, C, Hh, Ww = xx.shape
                                xx = xx.view(B, C // 2, 2, Hh, Ww).flip(dims=[2]).reshape(B, C, Hh, Ww)
                            if 'h' in mset:
                                xx = torch.flip(xx, dims=[3])
                            if 'v' in mset:
                                xx = torch.flip(xx, dims=[2])
                            prob = torch.sigmoid(mm(xx)[:, 0])
                            if 'h' in mset:
                                prob = torch.flip(prob, dims=[2])
                            if 'v' in mset:
                                prob = torch.flip(prob, dims=[1])
                            p_sum[i:hi] += prob.cpu().numpy()
                p_avg = p_sum / (len(members) * n_modes)
                if args.temporal_fill:
                    p_avg = temporal_fill(p_avg, args.tf_conf)
                for ic in args.iso_confs:
                    p_use = isolate_suppress(p_avg, args.iso_thresh, ic) if ic > 0 else p_avg
                    preds = p_use[bin_idx, y, x]
                    results[(ic, dr)].append(dict(
                        pred=torch.from_numpy(preds.astype(np.float32)),
                        label=torch.from_numpy(label.astype(np.float32)),
                        ts=torch.from_numpy(ev_t),
                        idx=torch.from_numpy(idx),
                        loc=torch.from_numpy(ev_locs_np)))
        print(f"[data] {sample + 1}/{len(files)} {fn} done", flush=True)
        torch.cuda.empty_cache()

    mtag = '+'.join(args.modes) if n_modes > 1 else args.modes[0]
    print(f"\n{ens_label}  成员={[l.replace('unet_', '') for l in labels]}  "
          f"modes={mtag}  threshs={args.threshs}  drop_rates={args.drop_rates}", flush=True)
    print(f"{'model':<30} {'iso':>5} {'drop':>5} {'thresh':>7} {'IoU':>8} {'Acc':>8} {'Pd':>8} {'Fa':>10} {'Est':>8}", flush=True)
    for ic in args.iso_confs:
        for dr in args.drop_rates:
            for th in args.threshs:
                iou, acc, pd, fa, _, est = eval_at_thresh(results[(ic, dr)], th)
                ictag = 'off' if ic == 0 else f'{ic:.2f}'
                print(f"{ens_label:<30} {ictag:>5} {dr:>5.2f} {th:>7.2f} {iou:>8.4f} {acc:>8.4f} "
                      f"{pd:>8.4f} {fa:>10.2e} {est:>8.4f}", flush=True)
