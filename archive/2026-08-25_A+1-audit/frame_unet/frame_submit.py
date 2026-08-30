"""用 U-Net 生成 val 提交 txt(每事件 x y t p label),打包提交 Codabench 验证。

支持 10通道多箱输入(--context>0, 同 eval_multi.py 的 edge pad 窗口)。
用法:
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  python frame_submit.py --model_path .../unet_ep20.pt --thresh 0.10 --context 2
"""
import torch, numpy as np, sys, os, argparse
sys.path.insert(0, '/home/enz/EV-UAV')
sys.path.insert(0, '.')
from unet import UNet
from frame_dataset import build_time_frames, build_hier_window, HIER_SLOTS, HIER_COARSE_SCALE

H, W = 260, 346

def main(args):
    device = 'cuda:0'
    context = args.context
    if args.hier:
        in_ch = 10
    else:
        in_ch = 2 * (2 * context + 1) + (2 if args.time_enc else 0)
    m = UNet(in_ch, args.base, attention=args.attention).to(device).eval()
    m.load_state_dict(torch.load(args.model_path, map_location=device))
    print('loaded', args.model_path, flush=True)
    val_root = os.path.join(args.root, 'val')
    files = sorted([f for f in os.listdir(val_root) if f.endswith('.npz')])
    os.makedirs(args.out_dir, exist_ok=True)
    bin_ms = args.bin_ms; n_bins = 8000 // bin_ms
    for fn in files:
        d = np.load(os.path.join(val_root, fn))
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
        with torch.no_grad():
            for i in range(0, n_bins, 16):
                hi = min(i + 16, n_bins)
                if args.hier:
                    win = np.stack([build_hier_window(frames, j, HIER_SLOTS[args.hier], n_bins,
                                                      HIER_COARSE_SCALE[args.hier]) for j in range(i, hi)])
                    chunk = torch.from_numpy(win).to(device)
                else:
                    chunk = torch.from_numpy(frames[i:hi]).to(device)
                probs[i:hi] = torch.sigmoid(m(chunk)[:, 0]).cpu().numpy()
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
    p.add_argument('--hier', default='',
                   help='A+1 层次化: a1/a2/a3(需 --bin_ms 5, 与训练侧同一 build_hier_window)')
    main(p.parse_args())
