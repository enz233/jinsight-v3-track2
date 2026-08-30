"""预处理:把 train/val 序列累积成帧,存 .npy(float16 帧 + bool 标签),训练时快速加载。

用法(WSL / 集群):
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate evuav
  python preprocess_frames.py                              # 50ms(默认)
  python preprocess_frames.py --bin_ms 25 --out <out25>    # 25ms 细桶(兼相位增强铺路)
  python preprocess_frames.py --time_enc                   # 同时生成时间通道帧(_t.npy)
  python preprocess_frames.py --bin_ms 5 --out <frames5ms> --log_scale False   # A+1: 5ms 原始计数(不 log1p)

输出到 --out/{train,val}/,每序列文件:
  val_000_f.npy  [n_bins,2,260,346] float16(正/负极性计数,log1p)
  val_000_l.npy  [n_bins,260,346] bool(目标像素)
  val_000_t.npy  [n_bins,2,260,346] float16(正/负极性平均相对时刻, --time_enc 时生成)
"""
import os
import argparse
import zlib
import numpy as np
from frame_dataset import FrameDataset, build_time_frames

p = argparse.ArgumentParser()
p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
p.add_argument('--out', default='/home/enz/EV-UAV-frames')
p.add_argument('--bin_ms', type=int, default=50, help='分桶时间(默认50ms;25=细桶;5=层次化底帧)')
p.add_argument('--log_scale', type=int, default=1, help='1=存 log1p 帧(默认, ctx2v2); 0=存原始计数(A+1 层次化底帧, 供 build_hier_window 现场聚合)')
p.add_argument('--time_enc', action='store_true', help='同时生成时间通道帧(_t.npy), 供 --time_enc 训练')
p.add_argument('--mode', default='train,val',
               help='逗号分隔的处理模式(默认两者;A+1 5ms 只需 train, 加 --mode train 省 val 那 ~14GB 盘)')
p.add_argument('--drop_rate', type=float, default=0.0,
               help='密度增强: 逐事件均匀丢弃比例(0=全密度)。生成"稀疏帧目录"(帧+标签一致)供 '
                    '训练时与全密度目录混用。需 --out 指向新目录(如 EV-UAV-frames-dr15)。'
                    '基于 stage2 实测: test 比 val 稀疏 ~15% 有效均匀丢弃 -> 生成 dr15/dr30 两档混训。')
args = p.parse_args()

for mode in [m.strip() for m in args.mode.split(',') if m.strip()]:
    os.makedirs(os.path.join(args.out, mode), exist_ok=True)
    ds = FrameDataset(args.root, mode=mode, cache_size=1, log_scale=bool(args.log_scale),
                      bin_ms=args.bin_ms, drop_rate=args.drop_rate)
    for si, fn in enumerate(ds.files):
        if args.drop_rate > 0:
            np.random.seed(zlib.crc32(fn.encode()))   # 逐序列固定丢弃模式, 重跑可复现
        frames, labs, _ = ds._load_seq(si)
        base = fn.replace('.npz', '')
        np.save(os.path.join(args.out, mode, base + '_f.npy'), frames.astype(np.float16))
        np.save(os.path.join(args.out, mode, base + '_l.npy'), labs.astype(bool))
        if args.time_enc:
            d = np.load(os.path.join(args.root, mode, fn))
            times = build_time_frames(d['ev_loc'], d['evs_norm'], args.bin_ms, ds.n_bins)
            np.save(os.path.join(args.out, mode, base + '_t.npy'), times.astype(np.float16))
    print(f'{mode}: {len(ds.files)} 序列预处理完成', flush=True)

print('全部预处理完成,输出目录:', args.out, flush=True)
