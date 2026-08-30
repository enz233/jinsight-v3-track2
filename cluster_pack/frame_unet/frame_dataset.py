"""事件成帧 Dataset:把事件序列按时间分桶,累积成正/负极性计数帧,用于 2D 语义分割。

支持两种加载模式:
- frame_dir 提供(推荐):直接读预处理好的 .npy(float16 帧 + bool 标签),训练快
- 无 frame_dir:实时累积(bincount 向量化),慢但无需预处理

每序列 8000ms,按 bin_ms(默认50ms)分桶 -> n_bins(160)帧。
每帧 [2, H, W]:通道0=正极性(p=1)计数,通道1=负极性(p=0)计数。
标签帧 [H, W]:该桶该像素是否有目标事件(label=1)。

n_bins_context>0 时(多箱输入,对标 Jinzhongzi P23):
取中心箱前后各 n_bins_context 箱,拼成 [(2c+1)*2, H, W] 帧(如 c=2 -> 5箱x2极性=10通道),
让单帧推理看到目标运动。标签仍用中心箱。边缘箱用边界重复 pad。
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset


def build_time_frames(ev_loc, evs, bin_ms, n_bins, H=260, W=346):
    """从事件流构建"平均桶内相对时刻"帧 [n_bins, 2, H, W] float16。
    通道0=正极性每像素事件的平均相对时刻(t_rel ∈ [0,1]), 通道1=负极性。
    物理意义: 目标在 50ms 桶内经过某像素的时刻, 表达桶内运动方向/速度,
    补足"计数帧"丢失的细粒度时间信息(点云融合的廉价替代)。
    无事件像素=0(计数通道也为0, 模型可区分)。
    训练(预处理)与推理(eval_multi/frame_submit)必须用同一函数, 保证一致。
    """
    x = ev_loc[:, 0].astype(np.int64)
    y = ev_loc[:, 1].astype(np.int64)
    t = ev_loc[:, 2].astype(np.int64)
    p = evs[:, 3].astype(np.int64)
    bin_idx = np.clip(t // bin_ms, 0, n_bins - 1)
    t_rel = (t % bin_ms).astype(np.float32) / bin_ms  # [0,1]
    HW = H * W
    cnt_pos = np.zeros((n_bins, H, W), dtype=np.float32)
    cnt_neg = np.zeros((n_bins, H, W), dtype=np.float32)
    tsum_pos = np.zeros((n_bins, H, W), dtype=np.float32)
    tsum_neg = np.zeros((n_bins, H, W), dtype=np.float32)
    pos_m = (p == 1); neg_m = (p == 0)
    if pos_m.any():
        flat = bin_idx[pos_m] * HW + y[pos_m] * W + x[pos_m]
        cnt_pos += np.bincount(flat, minlength=n_bins * HW).reshape(n_bins, H, W)
        tsum_pos += np.bincount(flat, weights=t_rel[pos_m], minlength=n_bins * HW).reshape(n_bins, H, W)
    if neg_m.any():
        flat = bin_idx[neg_m] * HW + y[neg_m] * W + x[neg_m]
        cnt_neg += np.bincount(flat, minlength=n_bins * HW).reshape(n_bins, H, W)
        tsum_neg += np.bincount(flat, weights=t_rel[neg_m], minlength=n_bins * HW).reshape(n_bins, H, W)
    tmean_pos = tsum_pos / np.maximum(cnt_pos, 1.0)
    tmean_neg = tsum_neg / np.maximum(cnt_neg, 1.0)
    return np.stack([tmean_pos, tmean_neg], axis=1).astype(np.float16)


# ── A+1 层次化多时间尺度(A0-A3)─────────────────────────────────────────────
# 研究问题: "远时间信息应该以不同空间组织方式进入模型?" 近处细粒度、远处粗粒度。
# 底帧 = 5ms 原始计数(bin_ms=5, 不 log1p, 存 raw counts);窗口由 build_hier_window 现场聚合。
# 每槽 (n_sub, offset): 覆盖子箱 [bj+offset, bj+offset+n_sub-1](offset<=0, 纯过去)。
# 5 槽 × 2 极性 = 10 通道(与 ctx2v2 通道数一致)。label = bj(最近 5ms 箱)。
#   A1 = 均匀 5×10ms   : 每槽 2 个 5ms 子箱求和 → [bj-9, bj] 全 50ms 均匀
#   A2 = 近细远粗 4×5ms+1×30ms: 槽0=6×5ms 粗箱([bj-9..bj-4], 30ms), 槽1-4=5ms 细箱
#   A3 = 同 A2 + 粗箱密度归一(原始计数 /6 再 log1p, 消除 30ms vs 5ms 事件量级差异)
# 训练/推理(训练侧 __getitem__ / eval 侧)必须用同一 build_hier_window, 保证一致性铁律。
HIER_SLOTS = {
    'a1': [(2, -9), (2, -7), (2, -5), (2, -3), (2, -1)],
    'a2': [(6, -9), (1, -3), (1, -2), (1, -1), (1, 0)],
    'a3': [(6, -9), (1, -3), (1, -2), (1, -1), (1, 0)],
}
HIER_COARSE_SCALE = {'a1': 1.0, 'a2': 1.0, 'a3': 6.0}   # 粗箱密度归一(仅 a3)


def build_hier_window(frames, bj, slots, n_bins, coarse_scale=1.0):
    """从 5ms 原始计数帧构造层次化窗口 [len(slots)*2, H, W] float32(log1p 后)。

    frames: [n_bins, 2, H, W] 原始计数(未 log1p)。
    每槽聚合 n_sub 个连续 5ms 子箱后 log1p(粗箱可先除 coarse_scale 作密度归一)。
    bj<窗口 时子箱索引 clip 到 0(边界重复, 对齐 ctx2v2 的 edge pad)。
    """
    out = []
    for si, (n_sub, off) in enumerate(slots):
        idxs = np.clip(np.arange(off, off + n_sub) + bj, 0, n_bins - 1)
        slot = frames[idxs].astype(np.float32).sum(axis=0)   # [2, H, W] 原始计数
        if coarse_scale != 1.0 and si == 0:
            slot = slot / coarse_scale                        # 粗箱密度归一(事件数/span)
        out.append(np.log1p(slot))
    return np.concatenate(out, axis=0).astype(np.float32)     # [10, H, W]


class FrameDataset(Dataset):
    def __init__(self, root, mode='train', W=346, H=260, bin_ms=50, whole_t=8000,
                 cache_size=6, log_scale=True, frame_dir=None, noise_ratio=0.0,
                 n_bins_context=0, multi_sup=False, max_t_shift=0, time_enc=False,
                 hier=None, drop_rate=0.0):
        self.root = os.path.join(root, mode)
        self.files = sorted([f for f in os.listdir(self.root) if f.endswith('.npz')])
        self.W, self.H = W, H
        self.bin_ms = bin_ms
        self.n_bins = whole_t // bin_ms  # 160
        self.mode = mode
        self.noise_ratio = noise_ratio
        self.log_scale = log_scale
        self.cache = {}
        self.cache_size = cache_size
        self.frame_dir = os.path.join(frame_dir, mode) if frame_dir else None
        self.n_bins_context = n_bins_context  # 前后各取几箱(0=单箱,向后兼容)
        self.multi_sup = multi_sup            # True: 返回窗口每箱 label 栈;False: 只返回中心箱 label
        self.max_t_shift = max_t_shift        # 时间偏移增强(训练时): 窗口中心随机平移 ±N 箱
        self.time_enc = time_enc              # True: 中心箱拼接"平均相对时刻"2 通道(10→12)
        self.hier = hier                      # None/A1/A2/A3: 层次化多时间尺度(A+1, 见 HIER_SLOTS)
        self.drop_rate = drop_rate            # 密度增强: 预处理时逐事件均匀丢弃比例(0=关闭)。
                                              # 只在慢速路径(无 frame_dir)生效 -> 配合 preprocess_frames.py
                                              # 生成"稀疏帧目录"(帧+标签一致), 训练时与全密度目录混用。
        if hier:
            # 层次化必须在原始计数底帧上聚合(log1p 要等槽内 sum 之后再按槽做, 不能整帧先 log1p)
            self.log_scale = False

    def __len__(self):
        if self.hier:
            # 5ms 底帧 10× 箱数, 训练只采 ~160 窗/序列(与 ctx2v2 同 epoch 时长), 每窗中心随机落在 50ms 块内
            return len(self.files) * (self.n_bins // 10)
        return len(self.files) * self.n_bins

    def _load_seq(self, si):
        if si in self.cache:
            return self.cache[si]

        # 快速路径:读预处理好的 .npy
        if self.frame_dir:
            base = self.files[si].replace('.npz', '')
            frames = np.load(os.path.join(self.frame_dir, base + '_f.npy'))  # float16 省内存
            # bool 省 4× 缓存内存(143MB vs 576MB/序列): 5ms 底帧 1.15GB/序列→719MB, cache6×2workers 13.8GB→8.6GB, 脱离 16G swap
            labs = np.load(os.path.join(self.frame_dir, base + '_l.npy')).astype(bool)
            times = None
            if self.time_enc:
                # 时间通道: 若预处理生成了 _t.npy 则读, 否则实时从 npz 算(慢但可用)
                tp = os.path.join(self.frame_dir, base + '_t.npy')
                if os.path.exists(tp):
                    times = np.load(tp)
                else:
                    times = self._load_time_from_seq(si)
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[si] = (frames, labs, times)
            return frames, labs, times

        # 慢速路径:实时累积(bincount 向量化)
        d = np.load(os.path.join(self.root, self.files[si]))
        ev_loc = d['ev_loc']            # (N,3) x,y,t(int)
        evs = d['evs_norm']             # (N,6)
        if self.drop_rate > 0:
            # 密度增强: 逐事件均匀丢弃(每个事件独立存活概率 1-dr)。在累积前丢弃,
            # 帧与标签都从幸存事件集构建 -> 标签一致(目标 bin 只在幸存目标事件时仍=1),
            # 与真实稀疏流同分布(保 SNR 降密度, 区别于 noise 注入的降 SNR)。
            keep = np.random.rand(len(ev_loc)) < (1.0 - self.drop_rate)
            ev_loc = ev_loc[keep]
            evs = evs[keep]
        x = ev_loc[:, 0].astype(np.int64)
        y = ev_loc[:, 1].astype(np.int64)
        t = ev_loc[:, 2].astype(np.int64)
        p = evs[:, 3].astype(np.int64)
        label = evs[:, 4].astype(np.int64)
        bin_idx = np.clip(t // self.bin_ms, 0, self.n_bins - 1)

        HW = self.H * self.W
        frames = np.zeros((self.n_bins, 2, self.H, self.W), dtype=np.float32)
        pos_m = (p == 1)
        neg_m = (p == 0)
        if pos_m.any():
            flat = bin_idx[pos_m] * HW + y[pos_m] * self.W + x[pos_m]
            frames[:, 0] = np.bincount(flat, minlength=self.n_bins * HW).reshape(self.n_bins, self.H, self.W)
        if neg_m.any():
            flat = bin_idx[neg_m] * HW + y[neg_m] * self.W + x[neg_m]
            frames[:, 1] = np.bincount(flat, minlength=self.n_bins * HW).reshape(self.n_bins, self.H, self.W)
        frames = frames.astype(np.float32)
        if self.log_scale:
            frames = np.log1p(frames)

        tgt = (label == 1)
        labs = np.zeros((self.n_bins, self.H, self.W), dtype=np.float32)
        if tgt.any():
            flat = bin_idx[tgt] * HW + y[tgt] * self.W + x[tgt]
            labs = np.bincount(flat, minlength=self.n_bins * HW).reshape(self.n_bins, self.H, self.W)
        labs = (labs > 0).astype(np.float32)

        # 慢速路径直接复用已加载的 ev_loc/evs 算时间通道(丢弃后须用幸存集, 保持一致)
        times = build_time_frames(ev_loc, evs, self.bin_ms, self.n_bins,
                                  H=self.H, W=self.W) if self.time_enc else None

        if len(self.cache) >= self.cache_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[si] = (frames, labs, times)
        return frames, labs, times

    def _load_time_from_seq(self, si):
        """frame_dir 模式下无 _t.npy 时, 实时从原始 npz 算时间通道(慢但兜底)。"""
        d = np.load(os.path.join(self.root, self.files[si]))
        return build_time_frames(d['ev_loc'], d['evs_norm'], self.bin_ms, self.n_bins,
                                 H=self.H, W=self.W)

    def __getitem__(self, idx):
        c = self.n_bins_context
        if self.hier:
            # 5ms 层次化(A+1): 采样 160 窗/序列, 每窗中心随机落在 50ms 块内 -> 覆盖全部 1600 箱
            n_sample = self.n_bins // 10
            si = idx // n_sample
            bi = idx % n_sample
            bj = bi * 10 + np.random.randint(0, 10)
        else:
            si = idx // self.n_bins
            bj = idx % self.n_bins
            if self.mode == 'train' and self.max_t_shift > 0:
                # 时间偏移增强: 窗口中心随机平移 ±max_t_shift 箱(上下限夹紧保证窗口完整)
                # 让模型看到"目标在窗口内不同位置"的变体, 不依赖目标恰好居中 -> 提升 IoU 鲁棒性
                shift = np.random.randint(-self.max_t_shift, self.max_t_shift + 1)
                lo_b = c if c > 0 else 0
                hi_b = self.n_bins - 1 - c if c > 0 else self.n_bins - 1
                bj = int(np.clip(bj + shift, lo_b, hi_b))
        frames, labs, times = self._load_seq(si)

        if self.hier:
            # 层次化窗口: 5 槽 × 2 极性 = 10ch, label = bj(最近 5ms 箱)
            frame = build_hier_window(frames, bj, HIER_SLOTS[self.hier], self.n_bins,
                                      HIER_COARSE_SCALE[self.hier])
            label = labs[bj].copy()
            in_boxes, out_boxes = 5, 1
        else:
            in_boxes = 2 * c + 1                     # 输入窗口箱数(帧通道 = in_boxes*2)
            out_boxes = in_boxes if self.multi_sup else 1   # 监督箱数: 多箱监督=每箱, 否则只中心箱
            if c == 0:
                frame = frames[bj].astype(np.float32).copy()   # 单箱 [2, H, W]
                label = labs[bj].copy()                        # [H, W]
                if self.time_enc:
                    frame = np.concatenate([frame, times[bj].astype(np.float32)], axis=0)  # [4, H, W]
            else:
                # 多箱窗口: 中心箱 bj 前后各 c 箱 -> [(2c+1)*2, H, W],边缘边界重复 pad
                lo, hi = bj - c, bj + c + 1
                if lo < 0:
                    win = np.concatenate([np.repeat(frames[0:1], -lo, axis=0), frames[0:hi]], axis=0)
                    win_l = np.concatenate([np.repeat(labs[0:1], -lo, axis=0), labs[0:hi]], axis=0)
                elif hi > self.n_bins:
                    win = np.concatenate([frames[lo:], np.repeat(frames[-1:], hi - self.n_bins, axis=0)], axis=0)
                    win_l = np.concatenate([labs[lo:], np.repeat(labs[-1:], hi - self.n_bins, axis=0)], axis=0)
                else:
                    win = frames[lo:hi]
                    win_l = labs[lo:hi]
                frame = win.reshape(-1, self.H, self.W).astype(np.float32).copy()  # 多箱计数 [(2c+1)*2, H, W]
                if self.time_enc:
                    # 时间通道只取中心箱(直击桶内运动信息), 追加到多箱计数之后
                    frame = np.concatenate([frame, times[bj].astype(np.float32)], axis=0)  # [(2c+1)*2+2, H, W]
                if self.multi_sup:
                    label = win_l.astype(np.float32)   # [2c+1, H, W] 每箱自己的 label
                else:
                    label = labs[bj].copy()            # [H, W] 仅中心箱(兼容 10通道单输出)

        if self.mode == 'train':
            lb = label.reshape(out_boxes, self.H, self.W)   # 单箱/单输出时 out_boxes=1
            # time_enc 时最后 2 通道是时间通道, 增强要一起处理
            n_count_ch = in_boxes * 2
            if np.random.rand() < 0.5:      # 水平翻转(W 维)
                frame = frame[:, :, ::-1].copy()
                lb = lb[:, :, ::-1].copy()
            if np.random.rand() < 0.5:      # 垂直翻转(H 维)
                frame = frame[:, ::-1, :].copy()
                lb = lb[:, ::-1, :].copy()
            if np.random.rand() < 0.5:      # 极性翻转: 正负事件通道互换(按箱对)
                # 强制模型不依赖"负极性=目标"的捷径, 提升高背景噪声序列的鲁棒性
                # 计数通道按箱对互换; 时间通道(正负)也互换, 保持语义一致
                cnt = frame[:n_count_ch].reshape(in_boxes, 2, self.H, self.W)
                frame = np.concatenate([
                    cnt[:, ::-1, :, :].reshape(-1, self.H, self.W),
                    frame[n_count_ch:][::-1, :, :].copy()
                ], axis=0)
            # 受控噪声注入(论文式, Learning from Noise, CVPRW 2025):
            #   - 时间域: 噪声事件按泊松过程均匀散布到窗口各箱(帧级近似, 而非单箱暴撒)
            #   - 空间域: 位置在背景像素中均匀随机(只在非目标区, 不影响 label)
            #   - 极性:   正负各半(论文 shot noise 双极性), 原实现只加负极性是偏的
            #   强度用 noise_ratio(背景像素的注入比例, 默认 0.0=关闭)
            noise_ratio = getattr(self, 'noise_ratio', 0.0)
            if noise_ratio > 0 and np.random.rand() < 0.5:
                bg = (lb[c] if out_boxes > 1 else lb[0]) < 0.5   # 用中心箱 label 选背景
                n_noise = int(noise_ratio * bg.sum())
                if n_noise > 0:
                    by, bx = np.nonzero(bg)
                    f3 = frame[:n_count_ch].reshape(in_boxes, 2, self.H, self.W)
                    # 按窗口箱数均匀分配噪声事件(时间泊松近似的帧级形态)
                    base, rem = divmod(n_noise, in_boxes)
                    per_box = [base + (1 if i < rem else 0) for i in range(in_boxes)]
                    for b, nb in enumerate(per_box):
                        if nb <= 0:
                            continue
                        idx = np.random.choice(len(by), nb, replace=False)
                        n_pos = nb // 2
                        f3[b, 0, by[idx[:n_pos]], bx[idx[:n_pos]]] += 1.0   # 正极性
                        f3[b, 1, by[idx[n_pos:]], bx[idx[n_pos:]]] += 1.0   # 负极性
                    frame = np.concatenate([f3.reshape(-1, self.H, self.W), frame[n_count_ch:]], axis=0)
            label = lb.reshape(-1, self.H, self.W) if out_boxes > 1 else lb[0]

        label = np.asarray(label, dtype=np.float32)   # labs 现为 bool, 统一在返回处转 float32(已是 f32 则 no-op)
        return torch.from_numpy(frame), torch.from_numpy(label)
