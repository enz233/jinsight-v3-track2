"""论文图 4: 目标 (像素,桶) 事件稀疏度 + 桶内时刻(t_rel)判别力。

数据: cluster_pack/fig4_sparsity.csv, fig4_trel_hist.csv (由 analyze_paper_fig4.py 生成)
输出: 汇报与证据/02-证据数据/figures/fig4_sparsity_trel.png
"""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = '../汇报与证据/02-证据数据/figures/'
import os
os.makedirs(BASE, exist_ok=True)

# ── 读稀疏度(24 序列)
seqs, frac1, mean_ev = [], [], []
with open('fig4_sparsity.csv') as f:
    for r in csv.DictReader(f):
        if r['seq'] == 'AGGREGATE':
            wmean_frac1 = float(r['frac1'])
            wmean_ev = float(r['mean_ev'])
            continue
        seqs.append(r['seq'])
        frac1.append(float(r['frac1']))
        mean_ev.append(float(r['mean_ev']))
frac1 = np.array(frac1); mean_ev = np.array(mean_ev)

# ── 读聚合 t_rel 直方图
bc, td, bd = [], [], []
with open('fig4_trel_hist.csv') as f:
    for r in csv.DictReader(f):
        bc.append(float(r['bin_center']))
        td.append(float(r['tgt_density']))
        bd.append(float(r['bg_density']))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
fig.suptitle('Within-bin temporal statistics of tiny targets (24 val sequences, 50 ms bins)',
             fontsize=12)

# (a) t_rel 直方图: 目标 vs 背景(聚合 46256 目标像素桶)
w = 0.035
ax1.bar(np.array(bc) - w / 2, td, width=w, color='#c44e52', label='target events')
ax1.bar(np.array(bc) + w / 2, bd, width=w, color='#4c72b0', alpha=0.75, label='background events')
ax1.axhline(1.0, color='k', ls='--', lw=0.8, label='uniform (no timing signal)')
ax1.set_xlabel('relative timestamp $t_{rel} \\in [0,1)$ within a 50 ms bin')
ax1.set_ylabel('density')
ax1.set_ylim(0, 1.5)
ax1.set_title('(a) $t_{rel}$ distribution ~ uniform for both', fontsize=10)
ax1.legend(fontsize=7.5)
ax1.grid(alpha=0.3)

# (b) 每序列单事件占比分布
ax2.hist(frac1, bins=9, range=(0.55, 0.95), color='#55a868', edgecolor='white')
ax2.axvline(wmean_frac1, color='#c44e52', lw=1.8,
            label=f'weighted mean = {wmean_frac1:.2f}')
ax2.axvline(0.76, color='#4c72b0', ls=':', lw=1.8, label='val_023 = 0.76 (paper-1 example)')
ax2.set_xlabel('single-event fraction $f_1$ per sequence')
ax2.set_ylabel('# sequences')
ax2.set_title('(b) 71% of target (pixel,bin) hold a single event', fontsize=10)
ax2.legend(fontsize=7.5)
ax2.grid(alpha=0.3)

fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(BASE, 'fig4_sparsity_trel.png')
fig.savefig(out, dpi=300, bbox_inches='tight')
print('saved', out)
print(f'weighted frac1={wmean_frac1:.3f}, weighted mean_ev={wmean_ev:.3f}, '
      f'frac1 range [{frac1.min():.3f},{frac1.max():.3f}]')
