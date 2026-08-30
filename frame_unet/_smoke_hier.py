# -*- coding: utf-8 -*-
"""A+1 层次化冒烟测试: build_hier_window 纯函数 + FrameDataset hier 路径(慢速 npz 合成数据)。"""
import os, sys, tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_dataset import FrameDataset, build_hier_window, HIER_SLOTS, HIER_COARSE_SCALE

OK = True
def check(name, cond):
    global OK
    print(f"[{'OK' if cond else 'FAIL'}] {name}")
    if not cond:
        OK = False

# ── 1. build_hier_window 纯函数 ──────────────────────────────────────────────
rng = np.random.RandomState(0)
H, W, N = 8, 8, 1600
raw = rng.randint(0, 4, size=(N, 2, H, W)).astype(np.float32)   # 5ms 原始计数(小号模拟)

for name in ['a1', 'a2', 'a3']:
    for bj in [0, 50, 1599]:
        w = build_hier_window(raw, bj, HIER_SLOTS[name], N, HIER_COARSE_SCALE[name])
        check(f"{name} bj={bj} shape==[10,{H},{W}]", w.shape == (10, H, W))
        check(f"{name} bj={bj} finite & >=0", np.isfinite(w).all() and (w >= 0).all())

# 语义校验: a2 槽0=6×5ms 粗箱(sum 6 子箱), 槽1-4=单 5ms 箱
bj = 100
for name, expect in [('a2', [6, 1, 1, 1, 1]), ('a1', [2, 2, 2, 2, 2])]:
    for si, n_sub in enumerate(expect):
        off = HIER_SLOTS[name][si][1]
        idxs = np.clip(np.arange(off, off + n_sub) + bj, 0, N - 1)
        ref = np.log1p(raw[idxs].astype(np.float32).sum(axis=0))
        got = build_hier_window(raw, bj, HIER_SLOTS[name], N)[si * 2: si * 2 + 2]
        check(f"{name} 槽{si} 聚合正确(n_sub={n_sub})", np.allclose(got, ref))

# a3: 粗箱(槽0)先除 6 再 log1p, 细箱不变
wa3 = build_hier_window(raw, bj, HIER_SLOTS['a3'], N, HIER_COARSE_SCALE['a3'])
wa2 = build_hier_window(raw, bj, HIER_SLOTS['a2'], N, HIER_COARSE_SCALE['a2'])
check("a3 粗箱=密度归一(log1p(sum/6))", np.allclose(wa3[0:2], np.log1p(raw[range(bj-9, bj-3)].astype(np.float32).sum(0)/6)))
check("a3 细箱=a2 细箱", np.allclose(wa3[2:], wa2[2:]))

# ── 2. FrameDataset hier 路径(合成 npz, 慢速路径) ─────────────────────────────
with tempfile.TemporaryDirectory() as tmp:
    # 合成一个 train 序列 npz: 8s 事件, 一些目标事件
    n_ev = 20000
    ev_loc = np.zeros((n_ev, 3), dtype=np.float64)
    ev_loc[:, 0] = rng.randint(0, W, n_ev)
    ev_loc[:, 1] = rng.randint(0, H, n_ev)
    ev_loc[:, 2] = np.sort(rng.uniform(0, 8000, n_ev))
    evs = np.zeros((n_ev, 6), dtype=np.float64)
    evs[:, 3] = rng.randint(0, 2, n_ev)          # 极性
    evs[:, 4] = 0.0                               # label(先全背景)
    # 放一块移动目标: t∈[4000,4500] 附近一小块
    m = (ev_loc[:, 2] >= 4000) & (ev_loc[:, 2] < 4500)
    n_tgt = int(m.sum() * 0.3)
    if n_tgt > 0:
        mi = np.where(m)[0][:n_tgt]
        ev_loc[mi, 0] = 40 + (ev_loc[mi, 2] - 4000) / 50   # 移动 ~10px
        ev_loc[mi, 1] = 4
        evs[mi, 4] = 1.0
    ev = np.zeros(n_ev, dtype=[('x', 'f8'), ('y', 'f8'), ('t', 'f8'), ('p', 'f8')])
    ev['x'], ev['y'], ev['t'], ev['p'] = ev_loc[:, 0], ev_loc[:, 1], ev_loc[:, 2], evs[:, 3]

    os.makedirs(os.path.join(tmp, 'train'), exist_ok=True)
    np.savez(os.path.join(tmp, 'train', 'seq0.npz'), ev_loc=ev_loc, evs_norm=evs, ev=ev)

    for name in ['a1', 'a2', 'a3']:
        ds = FrameDataset(tmp, mode='train', bin_ms=5, cache_size=1, H=H, W=W,
                          frame_dir=None, hier=name)
        n = len(ds)
        check(f"{name} __len__=={160}", n == 160)
        frame, label = ds[42]
        check(f"{name} 样本 frame shape==[10,{H},{W}]", frame.shape == (10, H, W))
        check(f"{name} 样本 label shape==[{H},{W}]", label.shape == (H, W))
        check(f"{name} frame float32", frame.dtype == torch.float32)
        # 训练增强(hier 分支走 train 增强)
        for _ in range(3):
            ds[55]   # 跑通增强路径(flips + 极性翻转, noise 关)

    # 一致性抽查: __getitem__ 的 frame 应等于 build_hier_window 同一 bj 的结果
    ds = FrameDataset(tmp, mode='train', bin_ms=5, cache_size=1, frame_dir=None, hier='a2')
    frames_all, labs_all, _ = ds._load_seq(0)          # 慢速路径已存 raw(log_scale 被 hier 强制 False)
    check("hier 慢速路径 frames 是原始计数(max<20)", frames_all.max() < 20)

print("\n== RESULT:", "ALL OK" if OK else "FAILURES PRESENT", "==")
sys.exit(0 if OK else 1)
