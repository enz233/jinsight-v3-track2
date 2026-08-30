"""生成会议汇报用图表"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = os.path.dirname(os.path.abspath(__file__))

# ========== 图1: base32 训练趋势(IoU/Score vs epoch) ==========
epochs = [5, 10, 15, 20, 25, 30, 35, 40]
iou = [0.878, 0.878, 0.873, 0.892, 0.896, 0.895, 0.901, 0.903]
score = [0.923, 0.926, 0.919, 0.934, 0.935, 0.935, 0.940, 0.942]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epochs, iou, 'o-', label='IoU', linewidth=2)
ax.plot(epochs, score, 's--', label='Score', linewidth=2)
ax.set_xlabel('训练轮数 (epoch)')
ax.set_ylabel('指标 (本地口径)')
ax.set_title('base32 训练趋势:多训显著提升')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'chart_train_trend.png'), dpi=150)
plt.close()

# ========== 图2: 模型对比(base32 vs base128) ==========
models = ['base32\nep40', 'base32\n极性翻转\nep15', 'base128\nep16', 'base128\nep30\n(过拟合)']
iou_m = [0.903, 0.909, 0.908, 0.898]
colors = ['#4C72B0', '#55A868', '#C44E52', '#CCB974']
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(models, iou_m, color=colors, width=0.6)
for b, v in zip(bars, iou_m):
    ax.text(b.get_x()+b.get_width()/2, v+0.002, f'{v:.3f}', ha='center', fontsize=11)
ax.set_ylabel('IoU (本地口径)')
ax.set_title('模型对比:大模型 16 轮即超小模型 40 轮')
ax.set_ylim(0.85, 0.92)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'chart_model_compare.png'), dpi=150)
plt.close()

# ========== 图3: 逐序列 Pd 分布(val_023 是短板) ==========
seqs = ['val_023', 'val_003', 'val_014', 'val_015', 'val_021', '其他(0.91+)']
pd_vals = [0.69, 0.851, 0.867, 0.871, 0.915, 0.98]
colors3 = ['#C44E52'] + ['#4C72B0']*4 + ['#55A868']
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(seqs, pd_vals, color=colors3, width=0.6)
for b, v in zip(bars, pd_vals):
    ax.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.3f}', ha='center', fontsize=10)
ax.axhline(0.85, color='gray', ls='--', lw=1)
ax.text(5.4, 0.853, '阈值线 0.85', fontsize=9)
ax.set_ylabel('Pd (逐序列检测率)')
ax.set_title('逐序列 Pd 分解:val_023 是唯一短板')
ax.set_ylim(0.6, 1.02)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'chart_pd_decompose.png'), dpi=150)
plt.close()

# ========== 图4: 线上成绩演进 ==========
vers = ['点云\nbaseline', '帧+U-Net\n10轮', '帧+U-Net\n40轮', '帧+U-Net\nbase128']
online = [0.7829, 0.886, 0.909, 0.9137]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(vers, online, color=['#CCB974', '#55A868', '#4C72B0', '#C44E52'], width=0.55)
for b, v in zip(bars, online):
    ax.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.4f}', ha='center', fontsize=11)
ax.set_ylabel('线上 Score')
ax.set_title('线上成绩演进(关键突破)')
ax.set_ylim(0.75, 0.95)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'chart_online_progress.png'), dpi=150)
plt.close()

print("图表已生成:")
for f in ['chart_train_trend', 'chart_model_compare', 'chart_pd_decompose', 'chart_online_progress']:
    p = os.path.join(OUT, f+'.png')
    print(f"  {p} ({os.path.getsize(p)//1024}KB)")
