"""线B 后处理验证:帧级时序传播 + 连通域过滤 + P0 高置信度恢复。

原理(针对 val_023 这类"目标贯穿全程但部分帧漏检"的序列):
1. 时序传播 temporal_fill: 某像素在 t-1 和 t+1 都是目标(≥conf)而 t 不是,
   判定 t 为漏检,用邻居概率补上。目标 160 帧全占,漏的帧大多能被邻居救回。
2. 连通域过滤 cc_filter: 逐帧二值化后删除面积 < min_area 的孤立点(无人机单帧
   对应若干事件,单像素孤点基本是误检),压 Fa,为降阈值留出空间。
3. P0 高置信度恢复 high_conf_recover(对标 Jinzhongzi p0c_retain_min_score):
   删面积 < min_area 的孤立连通域,但区域内含 ≥retain_min(默认0.975)高置信像素
   的区域无条件保留,防止把稀疏帧上的目标自身当孤立点删掉。

【2026-08-17 验证结论】base32_ep40:时序传播 +0.0008(最优)、P0 高置信恢复打平
基线、纯 cc_filter 有害。原因:当前模型 Fa 已极低(3e-06),P0"压 Fa"无杠杆。
【保留价值】P0 方案机制验证有效(救回纯cc的 IoU 崩坏 0.871→0.902)。若未来换模型
(10 通道帧/ConvGRU/全训)导致 Fa 重新升高,优先启用 P0:低阈值检出 + HCR 压孤立误检。

后处理在帧级概率图上做(先处理后映射到事件),阈值扫描不受影响。

注意:官方 eval.py 的 roc_update 是逐窗口 Python 级循环,很慢。本脚本把评估次数
压到最少(默认只扫 1 个阈值),单序列 Pd 分解只在最后对最优配置算一次。

用法(WSL,本地 base32):
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate evuav
  python frame_postprocess.py --model_path /mnt/c/Users/25623/Desktop/summer-compition/weights_backup/unet_base32_ep40.pt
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
TARGET_SEQ = 'val_023'  # 重点观察序列


# ---------- 后处理 ----------
def temporal_fill(probs, conf=0.5):
    """帧级时序传播:像素在 t-1 和 t+1 都≥conf 而 t<conf → 用邻居概率补 t。

    probs: [n_bins, H, W] float。返回新数组(不改原输入)。
    """
    out = probs.copy()
    pred = probs >= conf
    left = np.zeros_like(pred)
    left[1:] = pred[:-1]
    right = np.zeros_like(pred)
    right[:-1] = pred[1:]
    both = left & right & ~pred          # 前后帧都是目标,本帧不是
    if both.any():
        # 邻居概率取 max,保证补上的帧能过阈值
        nb_max = np.maximum(np.concatenate([pred[:1], pred[:-1]]),
                            np.concatenate([pred[1:], pred[-1:]]))
        out[both] = np.maximum(out[both], nb_max[both])
    return out


def cc_filter(probs, thresh, min_area=3):
    """连通域过滤:逐帧按 thresh 二值化,删除面积<min_area 的孤立连通域(概率置0)。

    逐帧 2D 标签:无人机单帧约 6.8×5.4px 对应若干事件,单像素孤点基本是误检。
    """
    if min_area <= 1:
        return probs
    try:
        from scipy import ndimage
    except ImportError:
        print('[warn] 无 scipy,跳过连通域过滤')
        return probs
    pred = probs >= thresh
    if not pred.any():
        return probs
    out = probs
    changed = False
    for t in range(pred.shape[0]):
        f = pred[t]
        if not f.any():
            continue
        lab, n = ndimage.label(f)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0  # 背景不算
        small = sizes < min_area
        remove = small[lab]
        if remove.any():
            if not changed:
                out = probs.copy()
                changed = True
            out[t][remove] = 0.0
    return out


def high_conf_recover(probs, thresh, retain_min=0.975, min_area=2):
    """P0 高置信度恢复(对标 Jinzhongzi p0c_retain_min_score)。

    按 thresh 二值化 -> 逐帧 8-连通域标记(与官方 eval 一致) ->
      保留: 面积 >= min_area 的区域(目标多事件区域)
           或 面积 < min_area 但含 >=retain_min 高置信像素的区域(高置信恢复,防误删目标)
      删除: 面积 < min_area 且无高置信像素的孤立点(误检,压 Fa)

    retain_min=1.01 时锚点永不成立 -> 退化为纯 cc_filter(删所有小区域)。
    2026-08-17 验证:base32_ep40 上 HCR 与基线打平(0.9424),因 Fa 已极低无杠杆;
    但机制有效(救回纯cc的 IoU 0.871->0.902)。未来模型若 Fa 升高,优先启用。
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


# ---------- 前向 + 事件映射 ----------
def load_probs(args):
    """计算每序列帧级概率并缓存,后处理参数扫描复用,避免重复前向。"""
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
            probs=probs,                       # 帧级概率(后处理对象)
            bin_idx=bin_idx, y=y, x=x,          # 映射回事件
            label=torch.from_numpy(label.astype(np.float32)),
            idx=torch.from_numpy(idx),
            loc=torch.from_numpy(ev_locs_np),
            ts=torch.from_numpy(ev_t),
        ))
    return seqs


def evaluate(seqs, thresh, proc, min_area, per_seq=False):
    """官方指标一次评估。proc: 帧概率 [n_bins,H,W] -> 处理后的帧概率。
    per_seq=True 时额外输出逐序列 Pd(翻倍评估成本,只在最后对最优配置用)。"""
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    evalu = evalute(cfg)
    per_seq_pd = {}
    for si, s in enumerate(seqs):
        probs = proc(s['probs'])
        probs = cc_filter(probs, thresh, min_area)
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
    p.add_argument('--model_path',
                   default='/mnt/c/Users/25623/Desktop/summer-compition/weights_backup/unet_base32_ep40.pt')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--attention', action='store_true', help='attention 模型权重')
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--threshs', type=float, nargs='+', default=[0.5])
    p.add_argument('--min_area', type=int, default=3, help='连通域最小面积(<=1 关闭)')
    p.add_argument('--tf_conf', type=float, nargs='+', default=[0.5], help='时序传播置信度')
    p.add_argument('--skip_cc', action='store_true', help='跳过连通域档(证明 min_area 过滤对弱小目标有害)')
    args = p.parse_args()

    seqs = load_probs(args)

    def show(title, proc, threshs, min_area):
        print(f'\n===== {title} =====')
        best = None
        for t in threshs:
            iou, acc, pd, fa, sc, _ = evaluate(seqs, t, proc, min_area)
            print(f'  thresh={t:.2f}: IoU={iou:.4f} Acc={acc:.4f} Pd={pd:.4f} '
                  f'Fa={fa:.2e} Score={sc:.4f}', flush=True)
            if best is None or sc > best[0]:
                best = (sc, t)
        return best

    # 基线(纯概率,无后处理)
    best_base = show('基线(无后处理)', lambda p_: p_, args.threshs, min_area=1)

    # 时序传播(不开连通域)
    best_tf = None
    for conf in args.tf_conf:
        b = show(f'时序传播 conf={conf}', lambda p_, c=conf: temporal_fill(p_, c),
                 args.threshs, min_area=1)
        if best_tf is None or b[0] > best_tf[0]:
            best_tf = b

    # 时序传播 + 连通域(默认跳过:min_area>=3 会把目标自身当孤立点删掉,IoU 崩)
    best_all = None
    best_all_conf = None
    if not args.skip_cc:
        for conf in args.tf_conf:
            b = show(f'时序传播 conf={conf} + 连通域 min_area={args.min_area}',
                     lambda p_, c=conf: temporal_fill(p_, c), args.threshs,
                     min_area=args.min_area)
            if best_all is None or b[0] > best_all[0]:
                best_all = b
                best_all_conf = conf

    # 单序列 Pd 分解:基线 vs 仅时序传播(同一模型、同一阈值,公平对比)。
    # 注意:不用连通域(min_area=1),因为 min_area>=3 会把目标自身当孤立点删掉。
    if best_tf is not None:
        th = best_tf[1]
        print(f'\n===== 单序列 Pd 对比(thresh={th}, min_area=1) =====')
        print('--- 基线 ---')
        _, _, _, _, _, per_base = evaluate(seqs, th, lambda p_: p_, min_area=1, per_seq=True)
        print('--- 仅时序传播 ---')
        _, _, _, _, _, per_tf = evaluate(
            seqs, th, lambda p_, c=args.tf_conf[0]: temporal_fill(p_, c), min_area=1, per_seq=True)

        def pdv(d, k):
            return d.get(k)
        print(f'\n{TARGET_SEQ}: 基线 Pd={pdv(per_base, TARGET_SEQ):.3f} -> 时序 Pd={pdv(per_tf, TARGET_SEQ):.3f}')
        # 列出时序传播影响最大的几个序列
        diffs = {k: per_tf.get(k, 0) - per_base.get(k, 0) for k in per_base}
        changed = sorted(diffs.items(), key=lambda kv: kv[1])
        print('\n时序传播后 Pd 变化最差的 5 个序列(负数=变差):')
        for k, v in changed[:5]:
            print(f'  {k}: {per_base.get(k):.3f} -> {per_tf.get(k):.3f} ({v:+.3f})')

    print(f'\n=== 汇总 ===')
    print(f'基线最优        : Score={best_base[0]:.4f} @ thresh={best_base[1]}')
    print(f'时序传播最优    : Score={best_tf[0]:.4f} @ thresh={best_tf[1]}')
    if best_all is not None:
        print(f'时序+连通域最优 : Score={best_all[0]:.4f} @ thresh={best_all[1]} (min_area 过滤有害,参考)')


if __name__ == '__main__':
    main()
