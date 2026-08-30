"""P0 高置信度恢复后处理验证(对标 Jinzhongzi p0c_retain_min_score)。

背景(官方 utils/eval.py 机制):
  - Pd: 每 50ms 窗口内目标事件被检出比例 >=0.0001 即算检测到 → 目标任一事件被检出即可
  - Fa: 误检事件映射成图后按 8-连通域计数 → 孤立误检单点每个计 1 个 Fa(很贵),连成片只计 1 个

所以后处理目标很清晰:低阈值检出(提 Pd),同时删掉孤立误检单点(压 Fa)。
之前的 cc_filter(无脑删 min_area<3 的区域)失败,因为目标在稀疏帧上可能只有 1-2 个
事件像素,被一起删了。P0 的关键改进:区域里只要有 >=retain_min(默认0.975)的高置信
像素就无条件保留 —— 目标事件置信通常极高,而背景误检多为低-中置信。

实现(帧级概率图上做,先处理后映射到事件,阈值扫描不受影响):
  high_conf_recover(probs, thresh, retain_min, min_area):
    1. pred = probs >= thresh          # 与 evaluate 同阈值的检出
    2. anchor = probs >= retain_min    # 高置信锚点
    3. 逐帧 8-连通域标记,保留: 面积>=min_area 的区域 或 含高置信锚点的区域
       删除: 面积<min_area 且无锚点的孤立点(误检)

对照档位:
  基线(无后处理) / HCR(带高置信恢复) / 纯 cc_filter(retain_min=1.01 使锚点永不成立)
  / 时序传播(TF) / TF+HCR 组合

用法(集群,经 sbatch 提交;evuav/root/model 全部参数化,无需 sed 改路径):
  python frame_p0_recover.py --root <WS>/EV-UAV-dataset \
      --evuav <WS>/EV-UAV \
      --model_path <WS>/output_attn/unet_latest.pt \
      --base 128 --attention --threshs 0.3 0.4 0.5 0.7
"""
import os
import sys
import argparse
import numpy as np
import torch
from types import SimpleNamespace

from unet import UNet


H, W = 260, 346


# ---------- 后处理 ----------
def high_conf_recover(probs, thresh, retain_min=0.975, min_area=2):
    """帧级 P0:删面积<min_area 且不含高置信锚点(>=retain_min)的孤立连通域。

    retain_min=1.01 时锚点永不成立 → 退化为纯 cc_filter(删所有小区域)。
    """
    try:
        from scipy import ndimage
    except ImportError:
        print('[warn] 无 scipy,跳过 high_conf_recover')
        return probs
    pred = probs >= thresh
    anchor = probs >= retain_min
    if not pred.any():
        return probs
    out = probs.copy()
    conn = ndimage.generate_binary_structure(2, 2)  # 8-连通,与官方 eval 一致
    for t in range(pred.shape[0]):
        f = pred[t]
        if not f.any():
            continue
        lab, n = ndimage.label(f, structure=conn)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        region_anchor = np.zeros(n + 1, dtype=bool)
        if anchor[t].any():
            region_anchor[lab[anchor[t]]] = True
        keep = (sizes >= min_area) | region_anchor
        remove = ~keep[lab]
        if remove.any():
            out[t][remove] = 0.0
    return out


def temporal_fill(probs, thresh, conf=None):
    """帧级时序传播(照搬 frame_postprocess):像素在 t-1 和 t+1 都>=conf 而 t 不是
    则判漏检,用邻居概率补上。conf 默认取 thresh。"""
    if conf is None:
        conf = thresh
    out = probs.copy()
    pred = probs >= conf
    left = np.zeros_like(pred); left[1:] = pred[:-1]
    right = np.zeros_like(pred); right[:-1] = pred[1:]
    both = left & right & ~pred
    if both.any():
        nb_max = np.maximum(np.concatenate([pred[:1], pred[:-1]]),
                            np.concatenate([pred[1:], pred[-1:]]))
        out[both] = np.maximum(out[both], nb_max[both])
    return out


# ---------- 前向 + 事件映射 ----------
def load_probs(args):
    """每序列帧级概率缓存,后处理参数扫描复用,避免重复前向。"""
    device = 'cuda:0'
    model = UNet(in_ch=2, base=args.base, attention=args.attention).to(device).eval()
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    print('loaded', args.model_path, flush=True)

    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    bin_ms = args.bin_ms
    n_bins = 8000 // bin_ms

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
            probs=probs,                        # 帧级概率(后处理对象)
            bin_idx=bin_idx, y=y, x=x,           # 映射回事件
            label=torch.from_numpy(label.astype(np.float32)),
            idx=torch.from_numpy(idx),
            loc=torch.from_numpy(ev_locs_np),
            ts=torch.from_numpy(ev_t),
        ))
    return seqs


def evaluate(seqs, thresh, proc, per_seq=False):
    """官方指标一次评估。proc: (帧概率, thresh) -> 处理后的帧概率。"""
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    evalu = evalute(cfg)
    per_seq_pd = {}
    for si, s in enumerate(seqs):
        probs = proc(s['probs'], thresh)
        preds = probs[s['bin_idx'], s['y'], s['x']].astype(np.float32)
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
    p.add_argument('--evuav', default='/home/enz/EV-UAV', help='EV-UAV 代码目录(utils/eval.py 所在)')
    p.add_argument('--model_path', required=True)
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--attention', action='store_true')
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--threshs', type=float, nargs='+', default=[0.3, 0.4, 0.5, 0.7])
    p.add_argument('--retain_min', type=float, default=0.975, help='高置信锚点阈值')
    p.add_argument('--min_area', type=int, default=2, help='孤立区域面积下限')
    args = p.parse_args()

    sys.path.insert(0, args.evuav)
    global evalute
    from utils.eval import evalute

    seqs = load_probs(args)

    def show(title, proc, threshs):
        print(f'\n===== {title} =====')
        best = None
        for t in threshs:
            iou, acc, pd, fa, sc, _ = evaluate(seqs, t, proc)
            print(f'  thresh={t:.2f}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} '
                  f'Fa={fa:.2e} Score={sc:.4f}', flush=True)
            if best is None or sc > best[0]:
                best = (sc, t, iou, acc, pd, fa)
        return best

    ma = args.min_area
    rm = args.retain_min
    m = args.threshs

    results = {}
    results['基线'] = show('基线(无后处理)', lambda p_, t: p_, m)
    results[f'HCR ma={ma} rm={rm}'] = show(
        f'HCR min_area={ma} retain={rm}',
        lambda p_, t, _ma=ma, _rm=rm: high_conf_recover(p_, t, retain_min=_rm, min_area=_ma), m)
    results[f'纯cc ma={ma}'] = show(
        f'纯 cc_filter min_area={ma}(retain_min=1.01=无锚点)',
        lambda p_, t, _ma=ma: high_conf_recover(p_, t, retain_min=1.01, min_area=_ma), m)
    results['时序TF'] = show('时序传播(TF)', lambda p_, t: temporal_fill(p_, t), m)
    results[f'TF+HCR ma={ma} rm={rm}'] = show(
        f'TF + HCR min_area={ma} retain={rm}',
        lambda p_, t, _ma=ma, _rm=rm: high_conf_recover(temporal_fill(p_, t), t,
                                                        retain_min=_rm, min_area=_ma), m)

    # 汇总
    print('\n\n================ 汇总(各档最优) ================')
    print(f"{'档位':<24} {'Score':>8} {'thresh':>7} {'IoU':>8} {'Acc':>8} {'Pd':>8} {'Fa':>10}")
    best_overall = None
    for k, v in results.items():
        sc, t, iou, acc, pd, fa = v
        print(f'{k:<24} {sc:>8.4f} {t:>7.2f} {iou:>8.4f} {acc:>8.4f} {pd:>8.4f} {fa:>10.2e}')
        if best_overall is None or sc > best_overall[1]:
            best_overall = (k, sc, t)
    print(f'\n全局最优: {best_overall[0]} @ thresh={best_overall[2]:.2f} Score={best_overall[1]:.4f}')

    # 对全局最优档 vs 基线做逐序列 Pd 分解(定位改进来源)
    if best_overall[0] == '基线':
        print('\n最优是基线,P0 无收益,跳过逐序列分解')
        return
    k = best_overall[0]
    t = best_overall[2]
    proc_fn = {
        '基线': lambda p_, t: p_,
        f'HCR ma={ma} rm={rm}': lambda p_, t, _ma=ma, _rm=rm: high_conf_recover(p_, t, retain_min=_rm, min_area=_ma),
        f'纯cc ma={ma}': lambda p_, t, _ma=ma: high_conf_recover(p_, t, retain_min=1.01, min_area=_ma),
        '时序TF': lambda p_, t: temporal_fill(p_, t),
        f'TF+HCR ma={ma} rm={rm}': lambda p_, t, _ma=ma, _rm=rm: high_conf_recover(
            temporal_fill(p_, t), t, retain_min=_rm, min_area=_ma),
    }[k]
    print(f'\n===== 逐序列 Pd 对比(thresh={t}): 基线 vs {k} =====')
    _, _, _, _, _, per_base = evaluate(seqs, t, lambda p_, t: p_, per_seq=True)
    _, _, _, _, _, per_opt = evaluate(seqs, t, proc_fn, per_seq=True)
    for name in sorted(per_base):
        diff = per_opt.get(name, 0) - per_base.get(name, 0)
        flag = '' if abs(diff) < 1e-6 else f' ({diff:+.3f})'
        print(f'  {name}: {per_base.get(name):.3f} -> {per_opt.get(name):.3f}{flag}')


if __name__ == '__main__':
    main()
