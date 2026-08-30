"""frame_unet 收官矩阵评测: SWA(多 ckpt 权重平均) x TTA(翻转/极性平均) x 阈值扫描。
数据只加载/建帧一次, 所有 (模型 x TTA模式) 共享前向, 阈值扫描在概率上秒级复用。

用法(集群, cwd=/public/home/gaojie007/tep_26summer_):
  python frame_unet/eval_endgame.py \
      --root EV-UAV-dataset --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
      --ckpt_dir output_ctx2v2 --base 32 --context 2 --pd_scale 0.966 \
      --models unet_ep20.pt unet_ep15.pt,unet_ep20.pt,unet_ep25.pt \
      --threshs 0.01 0.03 0.05 0.07 0.09 0.10 \
      --modes orig

  --models 每项 = 单个 ckpt 文件名, 或逗号连接的多个文件(在线 SWA 平均, 纯权重格式)。
  --modes  TTA 模式集合, 概率平均: orig h v hv pol ph pv phv(基准跑只给 orig)。
           pol = 极性交换(通道 [b0p,b0n,b1p,...] -> [b0n,b0p,...]), 输出无需反变换;
           h/v = 空间翻转, 输出需反变换回原坐标系。

注意: SWA 直接平均 BatchNorm running stats(近似, 未做 BN 重估); 作候选筛选足够,
      若 SWA 胜出且要进提交, 再补 BN 重校准版本复核。
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet import UNet

H, W = 260, 346

MODES = {
    'orig': frozenset(),
    'h':    frozenset({'h'}),
    'v':    frozenset({'v'}),
    'hv':   frozenset({'h', 'v'}),
    'pol':  frozenset({'pol'}),
    'ph':   frozenset({'pol', 'h'}),
    'pv':   frozenset({'pol', 'v'}),
    'phv':  frozenset({'pol', 'h', 'v'}),
}


def temporal_fill(probs, conf=0.5):
    """帧级时序传播(与 frame_submit/frame_postprocess 一致):前后帧都是目标而本帧
    不是 -> 判漏检, 用邻居概率补上。用于 SWA+TTA+填充 组合的线上预估复核。"""
    out = probs.copy()
    pred = probs >= conf
    left = np.zeros_like(pred)
    left[1:] = pred[:-1]
    right = np.zeros_like(pred)
    right[:-1] = pred[1:]
    both = left & right & ~pred
    if both.any():
        nb_max = np.maximum(np.concatenate([pred[:1], pred[:-1]]),
                            np.concatenate([pred[1:], pred[-1:]]))
        out[both] = np.maximum(out[both], nb_max[both])
    return out


def isolate_suppress(probs, thresh, iso_conf):
    """时序孤立抑制(时序填充的镜像): bin t 是目标(>=thresh)但 t-1/t+1 都不是目标,
    且 t 的概率 < iso_conf -> 判为孤立噪声, 抹掉该 bin 的目标事件(置 0)。
    动机: 阶段二 test Fa 6.96e-06 比 val 4.29e-06 差 62%, 榜首 Fa 3.89e-06 甚至优于
    我们 val; 差距第一大轴是精度。运动目标跨多 bin 持续, 孤立单帧低置信检测基本是
    噪声 -> 只砍它们不动真目标。"""
    out = probs.copy()
    pred = probs >= thresh
    left = np.zeros_like(pred)
    left[1:] = pred[:-1]
    right = np.zeros_like(pred)
    right[:-1] = pred[1:]
    isolated = pred & ~left & ~right          # 前后帧都不是目标
    drop = isolated & (probs < iso_conf)
    if drop.any():
        out[drop] = 0.0
    return out


def load_model(spec, in_ch, base, device):
    """spec = 'unet_ep20.pt' 或 'a.pt,b.pt,c.pt'(SWA 平均)。返回 (model, label)。"""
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
    n = len(files)
    sd_avg = {k: v / n for k, v in sd_sum.items()}
    model.load_state_dict(sd_avg)
    label = files[0] if n == 1 else 'SWA[' + '+'.join(f.replace('unet_', '') for f in files) + ']'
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
    p.add_argument('--evuav', default='/home/enz/EV-UAV', help='EV-UAV 代码目录(utils/eval.py 所在)')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--context', type=int, default=2)
    p.add_argument('--ckpt_dir', required=True)
    p.add_argument('--models', nargs='+', required=True,
                   help="每项=单文件名或逗号连接多文件(SWA 平均)")
    p.add_argument('--threshs', type=float, nargs='+',
                   default=[0.01, 0.03, 0.05, 0.07, 0.09, 0.10])
    p.add_argument('--modes', nargs='+', default=['orig'], choices=sorted(MODES))
    p.add_argument('--pd_scale', type=float, default=1.0)
    p.add_argument('--temporal_fill', action='store_true',
                   help='帧级时序填充(与提交管线一致), 测 SWA+TTA+填充 组合的确切 Est')
    p.add_argument('--tf_conf', type=float, default=0.5)
    p.add_argument('--iso_confs', type=float, nargs='+', default=[0.0],
                   help='时序孤立抑制置信门槛扫描(0.0=不抑制): 每个值在单次前向后各出一套全套指标')
    p.add_argument('--iso_thresh', type=float, default=0.10,
                   help='孤立判定的目标阈值(默认 0.10, 与提交阈值一致)')
    p.add_argument('--drop_rates', type=float, nargs='+', default=[0.0],
                   help='输入事件随机丢弃率扫描(0.0=不丢): 对原始计数帧做二项子抽样'
                        '(K -> Binomial(K, 1-dr), 精确等价逐事件独立丢弃), 再 log1p+context。'
                        '用于诊断模型对 test 稀疏输入(2718 vs val 4548 事件/s, -40%)的鲁棒性: '
                        '若 Est 随 dr 骤降 -> 密度增强训练有依据; 若平 -> 训练侧封盘。')
    args = p.parse_args()

    sys.path.insert(0, args.evuav)
    from utils.eval import evalute  # noqa: 顶层 import, eval_at_thresh 内可见

    CKPT_DIR = args.ckpt_dir
    PD_SCALE = args.pd_scale
    device = 'cuda:0'
    in_ch = 2 * (2 * args.context + 1)
    n_bins = 8000 // args.bin_ms
    mode_sets = [MODES[m] for m in args.modes]
    n_modes = len(mode_sets)

    models, labels = [], []
    for spec in args.models:
        m, lab = load_model(spec, in_ch, args.base, device)
        models.append(m)
        labels.append(lab)
        del m

    # 每 (模型, iso_conf, drop_rate): 24 序列的逐事件概率(TTA 平均后, 各抑制档/丢弃率各出一套)
    results = {(lab, ic, dr): [] for lab in labels for ic in args.iso_confs for dr in args.drop_rates}

    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    for sample, fn in enumerate(files):
        d = np.load(os.path.join(val_root, fn))
        ev_loc = d['ev_loc']; evs = d['evs_norm']
        x = ev_loc[:, 0].astype(np.int64); y = ev_loc[:, 1].astype(np.int64)
        t = ev_loc[:, 2].astype(np.int64); p = evs[:, 3].astype(np.int64)
        label = evs[:, 4].astype(np.int64); idx = evs[:, 5].astype(np.int64)
        bin_idx = np.clip(t // args.bin_ms, 0, n_bins - 1)

        # 原始计数帧(log1p 之前保留, 供各 drop_rate 共用)
        counts = np.zeros((n_bins, 2, H, W), dtype=np.float32)
        pos_m = (p == 1); neg_m = (p == 0)
        np.add.at(counts[:, 0], (bin_idx[pos_m], y[pos_m], x[pos_m]), 1)
        np.add.at(counts[:, 1], (bin_idx[neg_m], y[neg_m], x[neg_m]), 1)

        ev_t = d['ev']['t'].astype(np.float32)
        ev_xy = ev_loc[:, :2].astype(np.float32)
        ev_locs_np = np.column_stack([np.zeros(len(ev_loc), dtype=np.float32), ev_xy, ev_t])

        bs = 16
        for dr in args.drop_rates:
            # 二项子抽样: K -> Binomial(K, 1-dr), 等价逐事件独立丢弃(测试侧稀疏模拟)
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
                for mi, (model, lab) in enumerate(zip(models, labels)):
                    p_sum = np.zeros((n_bins, H, W), dtype=np.float32)
                    for i in range(0, n_bins, bs):
                        hi = min(i + bs, n_bins)
                        chunk = torch.from_numpy(frames[i:hi]).to(device)
                        for mset in mode_sets:
                            xx = chunk
                            if 'pol' in mset:
                                B, C, Hh, Ww = xx.shape
                                xx = xx.view(B, C // 2, 2, Hh, Ww).flip(dims=[2]).reshape(B, C, Hh, Ww)
                            if 'h' in mset:
                                xx = torch.flip(xx, dims=[3])
                            if 'v' in mset:
                                xx = torch.flip(xx, dims=[2])
                            prob = torch.sigmoid(model(xx)[:, 0])   # [B,H,W] 3 维
                            if 'h' in mset:
                                prob = torch.flip(prob, dims=[2])   # W 维翻转后反变换
                            if 'v' in mset:
                                prob = torch.flip(prob, dims=[1])   # H 维翻转后反变换
                            p_sum[i:hi] += prob.cpu().numpy()
                    p_avg = p_sum / n_modes
                    if args.temporal_fill:
                        p_avg = temporal_fill(p_avg, args.tf_conf)
                    for ic in args.iso_confs:                       # 单次前向, 多抑制强度各出一套
                        p_use = isolate_suppress(p_avg, args.iso_thresh, ic) if ic > 0 else p_avg
                        preds = p_use[bin_idx, y, x]
                        results[(lab, ic, dr)].append(dict(
                            pred=torch.from_numpy(preds.astype(np.float32)),
                            label=torch.from_numpy(label.astype(np.float32)),
                            ts=torch.from_numpy(ev_t),
                            idx=torch.from_numpy(idx),
                            loc=torch.from_numpy(ev_locs_np)))
        print(f"[data] {sample + 1}/{len(files)} {fn} done", flush=True)
        torch.cuda.empty_cache()

    tag = 'Est' if args.pd_scale != 1.0 else 'Score'
    mtag = '+'.join(args.modes) if n_modes > 1 else args.modes[0]
    print(f"\nmodes={mtag}  threshs={args.threshs}  drop_rates={args.drop_rates}  (iso=0.00 即无抑制)", flush=True)
    print(f"{'model':<30} {'iso':>5} {'drop':>5} {'thresh':>7} {'IoU':>8} {'Acc':>8} {'Pd':>8} {'Fa':>10} {'Score':>8} {tag:>8}", flush=True)
    best = {}
    for lab in labels:
        for ic in args.iso_confs:
            for dr in args.drop_rates:
                for th in args.threshs:
                    iou, acc, pd, fa, score, est = eval_at_thresh(results[(lab, ic, dr)], th)
                    ictag = 'off' if ic == 0 else f'{ic:.2f}'
                    print(f"{lab:<30} {ictag:>5} {dr:>5.2f} {th:>7.2f} {iou:>8.4f} {acc:>8.4f} {pd:>8.4f} "
                          f"{fa:>10.2e} {score:>8.4f} {est:>8.4f}", flush=True)
                    if (lab, ic, dr) not in best or est > best[(lab, ic, dr)][1]:
                        best[(lab, ic, dr)] = (th, est, iou, pd, fa)

    print(f"\n== 各 (模型, iso_conf, drop_rate) 最优(按 {tag}) ==")
    for (lab, ic, dr), (th, est, iou, pd, fa) in sorted(best.items(), key=lambda kv: -kv[1][1]):
        print(f"  {lab:<30} iso={ic:.2f} drop={dr:.2f} thresh={th:.2f} {tag}={est:.4f} "
              f"IoU={iou:.4f} Pd={pd:.4f} Fa={fa:.2e}", flush=True)
