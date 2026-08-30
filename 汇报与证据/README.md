# 汇报与证据 — EV-UAV 事件相机小目标检测(金睛杯 V3 赛道二)

> **交付快照日期**:2026-08-26(证据链补齐完成)。
> 本文件夹 = 论文证据链报告 + 原始评测数据 + 复现代码 的自包含副本。
> **工作区权威版本仍在 `docs/`(交叉引用完整);此处是冻结快照,供汇报/存档使用,改文件请回 `docs/`。**

---

## 目录结构

```
汇报与证据/
├── README.md                  ← 本文件(索引 + 一页成果速览)
├── 01-报告/                    ← 论文/汇报文档
│   ├── 论文证据链.md           ← 核心报告(导师七优先顺序,§一总表/§二 per-seq 已 8-26 补齐)
│   ├── 方向汇总.md             ← 路线地图 + 统一结果矩阵(§五-b)+ 失配叙事(§五-c)
│   ├── 研究笔记-01-time_enc机制.md
│   ├── 研究笔记-02-topo失配.md
│   ├── 研究笔记-03-noise失配.md
│   ├── 研究笔记-04-A1时序塌方.md  ← 含 M1(motion 主导)结论
│   └── 文献参考.md             ← 参考论文总索引
├── 02-证据数据/                 ← 原始数值证据(评测产物,非手算)
│   ├── paper_table_223989.log ← 同口径统一评测 17 配置 × 24 序列 全指标原始 log
│   ├── a2_ep25_perseq.csv     ← A+1 a2 per-seq
│   ├── seq_density.csv        ← 每序列密度/运动特征(5ms 粒度)
│   ├── m1_iou.csv             ← M1 用: ctx2v2 vs a2 per-seq IoU
│   ├── m1_merged.csv          ← M1 合并表
│   └── figures/               ← 论文图(8-26 生成,复现: frame_unet/make_report_figs.py)
│       ├── fig1_motion_diou.png       ← 图1: 运动 vs ΔIoU(散点+线性拟合+分位箱线)
│       └── fig2_threshold_sweep.png   ← 图2: 阈值扫描(基线平台 9 点 + A2 3 点)
└── 03-复现代码/                 ← 产生上述证据的脚本
    ├── eval_paper_table.py    ← 统一评测(每 ckpt 独立配置, 产出 223989.log)
    ├── run_eval_paper_table.sbatch
    ├── analyze_seq_density.py ← 生成 seq_density.csv
    └── m1_density_motion.py   ← M1: ΔIoU × density/motion 相关性
```

---

## 一页成果速览(2026-08-26)

### 比赛状态
- **线上 0.9529(阶段一排名 14)**,10 通道 ctx2v2 ep20 提交(名称 dongwushunmu)。
- **阶段二**:平台只测 test GT(每天 2 次/累计 8 次),本地无评测集;S2 训练仅用 train,val 只用于选轮次/超参。
- **S2 最终提交默认 ctx2v2;stc25(+0.001,噪声级)仅低优先试 1 次评测;ensemble 已裁决放弃。**

### 同口径统一评测(paper_table 223989,17 配置,同一根 val / thresh 0.10 / pd_scale 0.966)
> Sc = 原始分(公式定义);SE = Pd×0.966 泛化修正(线上预估)。

| 类别 | 方法 | Sc | SE | 结论 |
|---|---|---|---|---|
| Representation | **10ch ctx2v2 ep20** | **0.966** | 0.953 | **主线,铁 baseline** |
| Constraint | STC ep25 | 0.967 | 0.953 | 打平(+0.001 噪声级,单 run 无 seed) |
| Representation | time_enc ep25 | 0.949 | 0.936 | 负(桶内时刻 SNR=0) |
| Constraint | topology(223102 三合一) ep15 | 0.861 | 0.850 | 负(erosion 尺度失配,val_023→0.147) |
| Augmentation | noise ep20 | 0.930 | 0.917 | 负(分布失配,丢弱信号) |
| Representation | A1/A2/A3 | — | 0.804/0.822/0.817 | 负(运动下时间碎片化) |
| Capacity | base128 / b128x | 0.966 / 0.963 | 0.953 / 0.950 | 容量非瓶颈,续训不超原版 |
| Constraint | attention(context=0) ep30 | 0.935 | 0.922 | 负,单箱 2ch+attn |
| Supervision | msup25 ep25 | 0.956 | 0.943 | 负(5-head 竞争/位移容忍/lr) |

**主观察**:唯一稳定有效 = 10ch 50ms 计数帧表示;所有额外干预(时间/拓扑/噪声约束 + 过度时间细分 + 容量/注意力/多箱监督)都无法突破 0.966。

### 四象限负结果(统一叙事:失配,不是失败)
| 方法 | 失配类型 | 一句话 |
|---|---|---|
| time_enc(12ch) | signal-to-noise | 76% 单事件像素,桶内平均时刻 SNR=0 |
| topo(erosion) | spatial-scale | 边缘占 55%,约束尺度 >> 6.8×5.4px 目标 |
| noise 注入 | distribution | 合成噪声≠真实噪声,教模型丢弱信号 |
| A+1(5ms 层次化) | temporal-spatial | **M1 实证:运动 r=−0.85 主导,非密度** |

### M1 机制补证(8-26 完成,唯一值得补的机制证据)
ΔIoU(a2−ctx2v2) × seq_density 特征 Spearman(24 序列):**motion r=−0.848(p<0.001,主导)、tgt_spread r=−0.606、tgt_per_bin r=+0.385(p=0.063)、mean_bin r=+0.107(n.s.)**。
→ **A+1 退化由运动下的时间碎片化驱动,不是原始密度**;val_023 崩(背景淹没 244.6 + 快速运动 43.2)而非目标稀疏。→ 分支 B(系统性实证研究),不发明 adaptive。

### ensemble 裁决
ctx2v2 vs stc25 per-seq 相关 r≈0.97–0.99,最弱 3 序列相同(val_023/015/021)→ **误差不互补 → 放弃**,符合导师"仅互补才 ens"门槛。

### 诚实标注(审稿人必问)
- 约束层实验 bs32/workers2/cache6,ctx2v2 主线 bs16/workers0;A+1 用 bin_ms=5+shuffle=False;**研究变量之外有例外,论文须逐个标注**。
- 无 clean topo 单独 ckpt(223102 为 stc+topo+noise 三合一);单箱 baseline 与 A+1 不在同口径 run 内;所有 run 无 seed。
- 论文措辞只用 "Under the investigated representation family, the 10-channel 50-ms count-frame representation reaches a strong empirical ceiling",不声称层次化全否。

---

## 复现方法(集群)

```bash
# 1. 统一评测(产出 paper_table_223989.log 同款)
sbatch 03-复现代码/run_eval_paper_table.sbatch   # 内部调用 eval_paper_table.py
# 2. M1 相关性(本地即可,依赖 02-证据数据/seq_density.csv + m1_iou.csv)
python 03-复现代码/m1_density_motion.py
```

集群:登录节点无 GPU,必须 sbatch;代码在 `~/tep_26summer_/frame_unet/`;scp 从**本地 Windows Git Bash** 发起。
