"""论文证据链统一评测: 每个 ckpt 独立配置, 输出 per-seq 全指标 + GLOBAL。

用途: 补全论文总表(§一 Acc/Fa/Score)和 per-seq 表(§二), 一次作业全拿到。
逻辑复用 compare_ckpts.py(已与 EV-UAV 官方 evalute 对拍过), 每 ckpt 用自己的
bin_ms/hier/context/time_enc/multi_sup/attention/base, 避免"一个任务只能测一种配置"。

用法(集群):
  python frame_unet/eval_paper_table.py \
    --root .../EV-UAV-dataset --evuav .../EV-UAV \
    --thresh 0.10 --pd_scale 0.966 \
    --specs "path|name|bin_ms|hier|context|time_enc|multi_sup|attention|base, ..."

spec 字段顺序: ckpt路径 | 列名 | bin_ms | hier(空或a1/a2/a3) | context | time_enc(0/1) | multi_sup(0/1) | attention(0/1) | base

输出: 每序列一行 (IoU/Pd/Acc/Fa/Score/score_est), 末尾 GLOBAL 同格式。CSV 友好。
"""
import os, sys, argparse
import numpy as np
import torch
from types import SimpleNamespace

from unet import UNet
from compare_ckpts import build_seq_data, infer_probs, metrics_from_probs

H, W = 260, 346


def main(args):
    sys.path.insert(0, args.evuav)
    device = 'cuda:0'

    specs = [s.strip() for s in args.specs.split(',') if s.strip()]
    parsed = []
    for s in specs:
        f = [x.strip() for x in s.split('|')]
        assert len(f) == 9, f'spec 须 9 字段: {s}'
        path, name, bin_ms, hier, ctx, te, ms, attn, base = f
        # hier 字段: 空 或 '0' = 非层次化; a1/a2/a3 = 层次化(⚠️ '0' 是假值, 不能写 '0' or None)
        _hier = hier.strip()
        hier_val = None if _hier in ('', '0') else _hier
        parsed.append(dict(
            path=path, name=name, bin_ms=int(bin_ms), hier=hier_val,
            context=int(ctx), time_enc=bool(int(te)), multi_sup=bool(int(ms)),
            attention=bool(int(attn)), base=int(base)))

    # 校验存在性
    for p in parsed:
        assert os.path.exists(p['path']), f'missing ckpt: {p["path"]}'

    # 表头: seq + 每 ckpt 一列 IoU/Pd/Acc/Fa/Score/se
    hdr = f"{'seq':<10}"
    for p in parsed:
        hdr += f"|{p['name']:>7}(IoU/Pd/Acc/Fa/Sc/SE)"
    print(hdr, flush=True)

    files = sorted(f for f in os.listdir(os.path.join(args.root, 'val')) if f.endswith('.npz'))
    n_bins_all = {}
    models = []
    for p in parsed:
        nb = 8000 // p['bin_ms']
        n_bins_all[p['name']] = nb
        if p['hier']:
            in_ch, out_ch = 10, 1
        else:
            in_ch = 2 * (2 * p['context'] + 1) + (2 if p['time_enc'] else 0)
            out_ch = (2 * p['context'] + 1) if p['multi_sup'] else 1
        m = UNet(in_ch=in_ch, base=p['base'], attention=p['attention'], out_ch=out_ch).to(device).eval()
        m.load_state_dict(torch.load(p['path'], map_location=device))
        models.append(m)
        print(f"loaded {p['path']} (in_ch={in_ch}, out_ch={out_ch}, base={p['base']})", flush=True)

    from utils.eval import evalute
    cfg = SimpleNamespace(roc=True, pd_detT=50, correct_thresh=0.0001)
    g_evals = [evalute(cfg) for _ in parsed]

    for fn in files:
        d = np.load(os.path.join(args.root, 'val', fn))
        row = f"{fn:<10}"
        for j, (p, model) in enumerate(zip(parsed, models)):
            sd = build_seq_data(d, p['bin_ms'], n_bins_all[p['name']], p['context'],
                                p['time_enc'], p['hier'])
            probs = infer_probs(device, model, sd, n_bins_all[p['name']],
                                p['multi_sup'], p['context'], p['hier'])
            iou, acc, pd, fa, score, se, preds_t, label_t = \
                metrics_from_probs(sd, probs, args.thresh, args.pd_scale)
            row += f"|{iou:.3f}/{pd:.3f}/{acc:.3f}/{fa:.2e}/{score:.3f}/{se:.3f}"
            g_evals[j].matches[fn] = {'seg_pred': preds_t, 'seg_gt': label_t}
            g_evals[j].roc_update(sd['ts'], preds_t, torch.from_numpy(sd['idx']), label_t,
                                  sd['ev_locs'], thresh=args.thresh)
        print(row, flush=True)

    grow = f"{'GLOBAL':<10}"
    for j, p in enumerate(parsed):
        giou = float(g_evals[j].evaluate_semantic_segmantation_miou(args.thresh))
        gacc = float(g_evals[j].evaluate_semantic_segmantation_accuracy(args.thresh))
        gpd, gfa = g_evals[j].cal_roc()
        gse = 0.4 * gpd * args.pd_scale + 0.3 * np.exp(-10000 * gfa) + 0.2 * giou + 0.1 * gacc
        gsc = 0.4 * gpd + 0.3 * np.exp(-10000 * gfa) + 0.2 * giou + 0.1 * gacc
        grow += f"|{giou:.3f}/{gpd:.3f}/{gacc:.3f}/{gfa:.2e}/{gsc:.3f}/{gse:.3f}"
    print(grow, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--evuav', default='/home/enz/EV-UAV')
    p.add_argument('--specs', required=True,
                   help='逗号分隔 ckpt 规格: path|name|bin_ms|hier|context|time_enc|multi_sup|attention|base')
    p.add_argument('--thresh', type=float, default=0.10)
    p.add_argument('--pd_scale', type=float, default=1.0)
    main(p.parse_args())
