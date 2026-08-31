"""用 U-Net 生成 val/test 提交 txt(每事件 x y t p label),打包提交 Codabench 验证。

支持 10通道多箱输入(--context>0, 同 eval_multi.py 的 edge pad 窗口)。
支持时序填充后处理(--temporal_fill, 同 frame_postprocess.temporal_fill: 前后帧都是
目标而本帧不是 -> 用邻居概率补上, 保底链路 ep20@0.10+时序填充的线上实测 0.9529)。
支持 TTA(--tta: 8 模式 h/v/pol 概率平均, 同 eval_endgame.py 的 MODES; 用于阶段二
第 3 发候选, 前提是 run_eval_tta 的 val Est 判定 >= +0.001)。
用法:
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  python frame_submit.py --model_path .../unet_ep20.pt --thresh 0.10 --context 2 --temporal_fill
  # test: --root <数据根, 其下 test/ 存 test npz> --out_dir <输出 txt 目录>
  # TTA: 追加 --tta
"""
import torch, numpy as np, sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 保证从任意 cwd 能 import 同目录模块
from unet import UNet
from frame_dataset import build_time_frames, build_hier_window, HIER_SLOTS, HIER_COARSE_SCALE

H, W = 260, 346

# TTA 模式(与 eval_endgame.py 一致): pol=极性交换(通道对翻转, 输出无需反变换);
# h/v=空间翻转(输入 4 维翻转 dims[3]/[2], 输出 3 维反变换 dims[2]/[1])。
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
    """帧级时序传播(与 frame_postprocess.temporal_fill 一致):像素在 t-1 和 t+1
    都 >= conf 而 t < conf -> 判为漏检, 用邻居概率补上, 返回新数组。"""
    out = probs.copy()
    pred = probs >= conf
    left = np.zeros_like(pred)
    left[1:] = pred[:-1]
    right = np.zeros_like(pred)
    right[:-1] = pred[1:]
    both = left & right & ~pred          # 前后帧都是目标,本帧不是
    if both.any():
        nb_max = np.maximum(np.concatenate([pred[:1], pred[:-1]]),
                            np.concatenate([pred[1:], pred[-1:]]))
        out[both] = np.maximum(out[both], nb_max[both])
    return out


def isolate_suppress(probs, thresh, iso_conf):
    """时序孤立抑制(与 eval_endgame.py 一致):bin t 是目标(>=thresh)但 t-1/t+1 都不是,
    且 t 的概率 < iso_conf -> 判为孤立噪声, 抹掉该 bin 的目标事件(置 0)。
    阶段二第 3 发: 砍 Fa 轴(榜首差距第一大来源, test Fa 6.96e-06 vs val 4.29e-06)。
    val 判定 224620: iso_conf 0.2/0.3/0.5 均 Est 0.9550 > 无抑制 0.9546; 取最温和 0.2
    (保留最多 Pd 0.9866 / IoU 0.9410, test 更稀疏时 Pd 转移风险最小)。"""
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

def main(args):
    device = 'cuda:0'
    context = args.context
    if args.hier:
        in_ch = 10
    else:
        in_ch = 2 * (2 * context + 1) + (2 if args.time_enc else 0)
    m = UNet(in_ch, args.base, attention=args.attention).to(device).eval()
    # SWA: --model_path 逗号分隔多权重在线平均(与 eval_endgame.load_model 一致);
    # 阶段二赢家 = SWA[ep20+ep25+ep30]+TTA, frame_submit 需同款支持才能出第 2 发。
    files = [f.strip() for f in args.model_path.split(',')]
    sd_sum = None
    for f in files:
        sd = torch.load(f, map_location=device)
        if sd_sum is None:
            sd_sum = {k: v.clone().float() for k, v in sd.items()}
        else:
            for k in sd_sum:
                sd_sum[k] += sd[k].float()
    sd_avg = {k: v / len(files) for k, v in sd_sum.items()}
    m.load_state_dict(sd_avg)
    print('loaded', ' + '.join(files), flush=True)
    # 输出空间集成(--ensemble_path): 跨 seed 权重级平均会死(不同盆地, 224865 实证),
    # 正确合并独立模型 = 各自前向, 概率图平均(与 TTA 同级)。每成员可单独是 SWA 或单权重。
    ens_files = [f.strip() for f in args.ensemble_path.split(',')] if args.ensemble_path else []
    ens_models = []
    for f in ens_files:
        em = UNet(in_ch, args.base, attention=args.attention).to(device).eval()
        em.load_state_dict(torch.load(f, map_location=device))
        ens_models.append(em)
        print('ensemble member loaded', f, flush=True)
    data_root = os.path.join(args.root, args.split)
    files = sorted([f for f in os.listdir(data_root) if f.endswith('.npz')])
    os.makedirs(args.out_dir, exist_ok=True)
    bin_ms = args.bin_ms; n_bins = 8000 // bin_ms
    for fn in files:
        d = np.load(os.path.join(data_root, fn))
        ev_loc = d['ev_loc']; evs = d['evs_norm']
        x = ev_loc[:,0].astype(np.int64); y = ev_loc[:,1].astype(np.int64)
        t = ev_loc[:,2].astype(np.int64)
        p = evs[:,3].astype(np.int64)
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
                # 多箱输入:中心箱前后各 context 箱 -> [(2c+1)*2, H, W],边缘边界重复 pad
                fp = np.pad(frames, ((context, context), (0, 0), (0, 0), (0, 0)), mode='edge')
                frames = np.stack([fp[i:i + 2 * context + 1].reshape(-1, H, W)
                                   for i in range(n_bins)], axis=0)
            if args.time_enc:
                # 中心箱时间通道: 与训练/评测侧 FrameDataset 一致(build_time_frames + 只拼中心箱)
                times = build_time_frames(ev_loc, evs, bin_ms, n_bins).astype(np.float32)
                frames = np.concatenate([frames, times], axis=1)  # [n_bins, (2c+1)*2+2, H, W]
        probs = np.zeros((n_bins, H, W), dtype=np.float32)
        if args.tta and not args.hier:
            mode_sets = list(MODES.values())      # 8 模式概率平均
            n_modes = len(mode_sets)
        else:
            mode_sets = [frozenset()]
            n_modes = 1
        with torch.no_grad():
            for i in range(0, n_bins, 16):
                hi = min(i + 16, n_bins)
                if args.hier:
                    win = np.stack([build_hier_window(frames, j, HIER_SLOTS[args.hier], n_bins,
                                                      HIER_COARSE_SCALE[args.hier]) for j in range(i, hi)])
                    chunk = torch.from_numpy(win).to(device)
                else:
                    chunk = torch.from_numpy(frames[i:hi]).to(device)
                p_acc = torch.zeros(hi - i, H, W, device=device)
                for mm in [m] + ens_models:      # 输出空间集成: (成员 x TTA模式) 全平均
                    for mset in mode_sets:
                        xx = chunk
                        if 'pol' in mset:
                            B, C, Hh, Ww = xx.shape
                            xx = xx.view(B, C // 2, 2, Hh, Ww).flip(dims=[2]).reshape(B, C, Hh, Ww)
                        if 'h' in mset:
                            xx = torch.flip(xx, dims=[3])
                        if 'v' in mset:
                            xx = torch.flip(xx, dims=[2])
                        prob = torch.sigmoid(mm(xx)[:, 0])   # [B,H,W]
                        if 'h' in mset:
                            prob = torch.flip(prob, dims=[2])
                        if 'v' in mset:
                            prob = torch.flip(prob, dims=[1])
                        p_acc += prob
                probs[i:hi] = (p_acc / ((1 + len(ens_models)) * n_modes)).cpu().numpy()
        if args.temporal_fill:
            probs = temporal_fill(probs, args.tf_conf)
        if args.iso_conf > 0:
            probs = isolate_suppress(probs, args.iso_thresh, args.iso_conf)
        preds = probs[bin_idx, y, x]
        pred_label = (preds >= args.thresh).astype(int)
        ev_raw = d['ev']  # 原始事件(结构化数组),提交用它的 x,y,t,p
        out = os.path.join(args.out_dir, fn.replace('.npz', '.txt'))
        with open(out, 'w') as f:
            for i in range(len(ev_loc)):
                f.write(f"{ev_raw['x'][i]} {ev_raw['y'][i]} {float(ev_raw['t'][i]):.9f} {ev_raw['p'][i]} {pred_label[i]}\n")
        print(f'{fn}: {len(ev_loc)} 事件, 预测目标 {pred_label.sum()}', flush=True)
    print('提交 txt 生成完成:', args.out_dir, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--split', default='val', help='数据子目录: val=本地评测 / test=平台测试集')
    p.add_argument('--model_path', default='/home/enz/EV-UAV/log/model/unet_latest.pt')
    p.add_argument('--out_dir', default='/home/enz/EV-UAV-dataset/val-pred-unet')
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--attention', action='store_true', help='attention 模型权重')
    p.add_argument('--context', type=int, default=0,
                   help='多箱输入:中心箱前后各取几箱(0=单箱;2=10通道)')
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--thresh', type=float, default=0.5)
    p.add_argument('--time_enc', action='store_true',
                   help='中心箱拼接"平均相对时刻"2 通道(需匹配 time_enc 训练模型)')
    p.add_argument('--temporal_fill', action='store_true',
                   help='帧级时序填充后处理(保底链路必需: ep20@0.10+填充=线上0.9529)')
    p.add_argument('--tf_conf', type=float, default=0.5,
                   help='时序填充邻居置信度(默认 0.5, 同 frame_postprocess)')
    p.add_argument('--tta', action='store_true',
                   help='TTA: 8 模式(h/v/pol)概率平均, 同 eval_endgame; 需先过 val Est 判定')
    p.add_argument('--ensemble_path', default='',
                   help='输出空间集成: 逗号分隔额外权重, 各自独立前向, 概率与主模型一起'
                        '(成员 x TTA模式)全平均。跨 seed 权重级 SWA 会死(224865), 集成必须在概率空间')
    p.add_argument('--iso_conf', type=float, default=0.0,
                   help='时序孤立抑制置信门槛(0=关闭): 孤立单帧且概率<此值的检测抹掉, 砍 Fa')
    p.add_argument('--iso_thresh', type=float, default=0.10,
                   help='孤立判定的目标阈值(默认 0.10, 与提交阈值一致)')
    p.add_argument('--hier', default='',
                   help='A+1 层次化: a1/a2/a3(需 --bin_ms 5, 与训练侧同一 build_hier_window)')
    main(p.parse_args())
