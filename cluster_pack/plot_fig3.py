"""论文图 3: 帧式表示与模型示意(草稿版)。

(a) 事件流 → 10 通道计数帧(5 箱 × 2 极性,50ms/箱,346×260)
(b) 计数帧栈 → U-Net(4 down/up)→ 单通道目标概率图
(c) 插画:同一 6.8×5.4px 目标在 50ms 箱内(连贯簇)vs 5ms 箱内(拆散)

输出: 汇报与证据/02-证据数据/figures/fig3_overview.png
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow, Circle
import os

BASE = '../汇报与证据/02-证据数据/figures/'
os.makedirs(BASE, exist_ok=True)

fig = plt.figure(figsize=(12, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.6, 1.15], wspace=0.32,
                      left=0.03, right=0.985, top=0.80, bottom=0.06)

# ══ (a) 事件流 → 10ch 计数帧 ══
ax = fig.add_subplot(gs[0])
ax.set_title('(a) events → 10-channel count frame', fontsize=9.5)

# 事件流: 时间轴上的点(稀疏)
np.random.seed(0)
ax.set_xlim(0, 10); ax.set_ylim(0, 6)
for _ in range(60):
    x = np.random.uniform(0.2, 9.8); y = np.random.uniform(0.4, 5.4)
    ax.plot(x, y, '.', ms=1.5, color='#9aa5b1', alpha=0.6)
# 目标事件带(一个运动的簇)
for i in range(14):
    cx = 2 + i * 0.42
    ax.plot(cx, 2.9 + 0.25 * np.sin(i), '.', ms=4.5, color='#c44e52')
ax.annotate('target events\n(6.8×5.4 px)', xy=(2.6, 3.2), xytext=(0.2, 5.4),
            fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.7))
ax.set_xlabel('time $\\rightarrow$'); ax.set_xticks([]); ax.set_yticks([])
ax.axis('off')

# 10 通道堆叠(5 箱 × 2 极性)
ch_x, ch_y = 7.1, 0.4
for b in range(5):
    for pol in range(2):
        yy = ch_y + b * 1.05 + pol * 0.5
        val = 0.15 + 0.1 * np.random.rand()
        ax.add_patch(Rectangle((ch_x, yy), 0.5, 0.45, facecolor=f'{val}', edgecolor='k', lw=0.4))
ax.text(ch_x + 0.25, ch_y + 5.3, '10 ch', ha='center', fontsize=7)
ax.annotate('bin', xy=(ch_x, ch_y + 5.1), xytext=(ch_x - 2.2, ch_y + 5.1),
            fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.7))
ax.text(ch_x + 0.25, ch_y - 0.35, '50 ms / bin', ha='center', fontsize=6.5, color='#555')

# ══ (b) U-Net ══
ax2 = fig.add_subplot(gs[1])
ax2.set_title('(b) frame-based U-Net (fixed baseline)', fontsize=9.5)
ax2.set_xlim(0, 10); ax2.set_ylim(0, 6); ax2.axis('off')

# 输入条
ax2.add_patch(Rectangle((0.1, 2.55), 1.1, 0.9, facecolor='#dbe4f0', edgecolor='k'))
ax2.text(0.65, 3.0, '10×346×260', ha='center', va='center', fontsize=7)

# 编码器下采样
enc_x = [2.2, 3.1, 4.0, 4.9, 5.8]
enc_w = [1.2, 1.0, 0.85, 0.7, 0.6]
for i, (x, w) in enumerate(zip(enc_x, enc_w)):
    ax2.add_patch(Rectangle((x, 2.75), w, 0.5, facecolor='#4c72b0', edgecolor='k', lw=0.5))
    ax2.text(x + w / 2, 3.0, '32', ha='center', va='center', fontsize=6, color='white')
# 瓶颈
ax2.add_patch(Rectangle((6.5, 2.75), 0.8, 0.5, facecolor='#333f4f', edgecolor='k', lw=0.5))
ax2.text(6.9, 3.0, '128', ha='center', va='center', fontsize=6, color='white')
# 解码器上采样
dec_x = [7.9, 8.7]
for x in dec_x:
    ax2.add_patch(Rectangle((x, 2.75), 0.9, 0.5, facecolor='#55a868', edgecolor='k', lw=0.5))
# 输出
ax2.add_patch(Rectangle((9.2, 2.55), 0.7, 0.9, facecolor='#f4cfd2', edgecolor='k'))
ax2.text(9.55, 3.0, '1ch', ha='center', va='center', fontsize=6.5)
ax2.text(9.55, 1.55, 'target map', ha='center', fontsize=6.5, color='#a03030')

# skip 连接(弧线)
for x in [2.2, 3.1, 4.0, 4.9, 5.8]:
    ax2.annotate('', xy=(x + 0.4, 3.55), xytext=(x + 0.4, 2.55),
                 arrowprops=dict(arrowstyle='-', color='#999', lw=0.6, linestyle=':'))

ax2.annotate('skip', xy=(2.6, 3.58), xytext=(2.6, 4.3), fontsize=6, color='#777')
ax2.text(0.65, 4.6, 'count frames', fontsize=7, color='#2b4a76')
ax2.text(9.55, 4.6, 'logits', fontsize=7, color='#a03030')
ax2.text(5.0, 4.9, '4 down / 4 up, base 32/128', ha='center', fontsize=7, color='#444')

# 输出小目标高亮
ax2.add_patch(Circle((9.55, 2.75), 0.12, facecolor='#c44e52', edgecolor='none'))

# ══ (c) 50ms 连贯 vs 5ms 拆散 ══
ax3 = fig.add_subplot(gs[2])
ax3.set_title('(c) fine discretization fragments a tiny target', fontsize=9.5)
ax3.set_xlim(0, 10); ax3.set_ylim(0, 6); ax3.axis('off')

def draw_events(ax_, cx, cy, pts, ms=5, color='#c44e52'):
    for (dx, dy) in pts:
        ax_.plot(cx + dx, cy + dy, 'o', ms=ms, color=color)

# 左: 50ms 箱, 目标事件连贯成簇(7 个事件同位置附近)
ax3.text(2.5, 5.2, '50 ms bin', ha='center', fontsize=7.5, color='#444')
for i in range(7):
    ang = i * np.pi * 2 / 7
    draw_events(ax3, 2.5, 3.0, [(0.12 * np.cos(ang), 0.12 * np.sin(ang))], ms=4)
ax3.add_patch(Rectangle((1.0, 1.6), 3.0, 2.8, fill=False, edgecolor='#55a868', lw=1.2))
ax3.text(2.5, 1.35, '~7 events, coherent\n(count frame: signal)', ha='center', fontsize=6.5, color='#2e7d42')

# 右: 5ms 箱 ×10, 目标事件各箱 0-1 个、位置漂移 → 拆散
ax3.text(7.5, 5.2, '5 ms bins × 10', ha='center', fontsize=7.5, color='#444')
for b in range(10):
    yy = 4.6 - b * 0.42
    ax3.add_patch(Rectangle((6.2, yy - 0.16), 2.6, 0.32, fill=False, edgecolor='#bbb', lw=0.5))
    n = np.random.choice([0, 1, 2], p=[0.4, 0.45, 0.15])
    for k in range(n):
        dx = np.random.uniform(-0.75, 0.75); dy = np.random.uniform(-0.1, 0.1)
        ax3.plot(7.5 + dx, yy + dy, 'o', ms=2.5, color='#c44e52', alpha=0.9)
ax3.add_patch(Rectangle((6.1, 0.35), 2.8, 0.6, fill=False, edgecolor='#c44e52', lw=1.0))
ax3.text(7.5, 0.1, '0–2 events per bin, position drifts\n(count frame: noise)', ha='center', fontsize=6.5, color='#a03030')

fig.suptitle('Figure 3 (draft): frame-based representation and the fine-discretization fragmentation mechanism',
             fontsize=11, y=0.97)
out = os.path.join(BASE, 'fig3_overview.png')
fig.savefig(out, dpi=300, bbox_inches='tight')
print('saved', out)
