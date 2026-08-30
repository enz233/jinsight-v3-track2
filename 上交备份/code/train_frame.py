"""线B 训练脚本:U-Net 逐桶分割事件帧。

用法(WSL,预处理后):
  cd /mnt/c/Users/25623/Desktop/summer-compition/frame_unet
  source ~/miniconda3/etc/profile.d/conda.sh && conda activate evuav
  python preprocess_frames.py        # 先预处理(一次)
  python train_frame.py --epochs 30 --batch_size 8

注意:与线A(EV-SpSegNet)共用 GPU,若显存不足需等线A训完再训,或减小 batch_size。
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from frame_dataset import FrameDataset
from unet import UNet, dice_loss, focal_loss


def stc_loss(logits, target, k=3, gamma=2.0, eps=1e-8):
    """STC(时空相关)loss, 来自 EVSOD/EV-SpSegNet (ICCV25, Chen et al.)。

    论文: 小目标形成连续时空曲线, 孤立噪声是离散点。对每个事件按"邻域支持"重加权 BCE:
      L_stc = -w^gamma * log(p)          (y=1, 目标事件)
            = -(1-w)^gamma * log(1-p)    (y=0, 非目标事件)
      w = sigmoid(sum_{Vkτ} p_j)         邻域 Vkτ (k×k 空间 × τ 时间) 内高置信预测越多 -> w 越大
    效果: 轨迹连续处支持强 -> 强化(补碎片); 孤立噪声无支持 -> 负损失加权(抑制)。

    帧化近似: 论文在稀疏点云上对事件 sum(p_j)(邻域内事件少才有区分度);
    我们是稠密帧(每像素都有 p), sum 会饱和, 改用 k×k 邻域 logit 均值:
      w = sigmoid(mean_{k×k}(logits))
    随机初始化时 logits~0 -> w~0.5 中性起步; 训练后目标轨迹区 w→高(强化正损失),
    背景噪声区 w→低(强化负损失)。支持量 detach 只作权重, 不参与梯度。
    注: τ 时间邻域由 10 通道输入窗口隐式提供, 空间 k×k 支持即可。
    """
    z = logits[:, 0]  # [B,H,W]
    z_d = z.detach()
    kernel = torch.ones(1, 1, k, k, device=logits.device, dtype=logits.dtype) / (k * k)
    mz = F.conv2d(z_d[:, None], kernel, padding=k // 2)[:, 0]   # 邻域 logit 均值
    w = torch.sigmoid(mz)
    p = torch.sigmoid(z)
    t = target
    pos = -(w ** gamma) * torch.log(p + eps) * t
    neg = -((1 - w) ** gamma) * torch.log(1 - p + eps) * (1 - t)
    return (pos + neg).mean()


def topo_loss(logits, target, k=3):
    """帧化 EvTopoLoss(SpTopoNet 的轻量简化, 只取 Betti-0 碎片惩罚)。

    SpTopoNet(CVPR 2026)原版用持久同调(Betti 数)惩罚碎片轨迹/虚假环,
    EV-UAV IoU 55.18→66.62。但完整 PH 在稠密帧上每 step 算太贵(帧化版取其中
    最有价值的碎片惩罚)。

    用 soft erosion(-maxpool(-z)) 近似"会被 3x3 腐蚀吃掉的薄结构":
      实心目标块: 腐蚀后保留 -> z-z_er ≈ 0, 惩罚≈0
      碎片/细尾/孤立点(宽度<k): 被腐蚀掉 -> z-z_er > 0, 惩罚>0
    只在目标区域算(背景噪声由 STC 的负向加权处理)。

    与 STC 互补: STC = 密度感知重加权 BCE(时空连续性), topo = 目标内部实心度(碎片惩罚)。
    专治 val_023 的碎片化(IoU 0.723 全序列最低)。
    """
    z = torch.sigmoid(logits[:, 0])              # [B,H,W]
    t = target
    tgt = t > 0
    if not tgt.any():
        return z.new_zeros(())
    z_er = -F.max_pool2d(-z[:, None], k, 1, k // 2)[:, 0]   # soft erosion
    diff = (z - z_er).abs() * t                   # 只惩罚目标区域内被腐蚀掉的量
    return diff[tgt].mean()


def train(args):
    device = 'cuda:0'
    hier = getattr(args, 'hier', '') or None
    context = args.context
    if hier:
        K, in_ch, out_ch = 5, 10, 1     # A+1 层次化: 5 槽×2极性=10ch, 单输出(与 ctx2v2 通道数一致)
    else:
        K = 2 * context + 1             # 窗口箱数(0->1, 2->5)
        in_ch = 2 * K                   # context>0 时多箱输入(5箱x2极性=10通道)
        if getattr(args, 'time_enc', False):
            in_ch += 2                  # 中心箱时间通道(平均相对时刻)补 2 通道
        out_ch = K if args.multi_sup else 1  # 多箱监督: 窗口内每箱一个分割 head
    ds_kw = dict(bin_ms=args.bin_ms, cache_size=args.cache_size,
                 noise_ratio=getattr(args, 'noise_ratio', 0.0),
                 n_bins_context=args.context, multi_sup=args.multi_sup,
                 max_t_shift=args.max_t_shift,
                 time_enc=getattr(args, 'time_enc', False), hier=hier)
    train_ds = FrameDataset(args.root, mode='train', frame_dir=args.frame_dir, **ds_kw)
    drop_dirs = getattr(args, 'drop_dirs', None) or []
    n_ds = 1 + len(drop_dirs)
    if drop_dirs:
        # 密度增强: 全密度 + 各稀疏目录混训(ConcatDataset, shuffle 后各密度均匀进 batch)。
        # 稀疏目录由 preprocess_frames.py --drop_rate 生成(帧+标签一致)。
        # 注意: 样本数=n_ds 倍 -> epochs 应 = 原 // n_ds 保持总计算量(如 3 目录 30ep -> 10ep)。
        train_ds = torch.utils.data.ConcatDataset(
            [train_ds] + [FrameDataset(args.root, mode='train', frame_dir=dd, **ds_kw)
                          for dd in drop_dirs])
    # A+1 层次化: 5ms 底帧 576MB/序列。shuffle=True 时 cache(FIFO, 6 序列)每样本换序列→每轮重读 ~8.6TB IO(实测 5h/轮)。
    # 按序列顺序遍历(窗口内 bj 仍随机抖动)→ cache 命中当前序列, 每序列每轮只读一次, IO 降 ~150×。
    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                          shuffle=(not hier),
                          num_workers=args.workers, drop_last=True, pin_memory=True)

    model = UNet(in_ch=in_ch, base=args.base, attention=args.attention,
                 out_ch=out_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    bce = nn.BCEWithLogitsLoss()
    os.makedirs(args.save_dir, exist_ok=True)

    # 密度增强热启动: --resume_swa 逗号分隔多权重先在线平均, 再作初始化(opt/sched 从零)。
    # 策略: 冠军 SWA[ep20+ep25+ep30] 热启动 + 混合密度(全/稀疏)微调, 直接在稀疏域上适配。
    resume_swa = getattr(args, 'resume_swa', '') or ''
    if resume_swa:
        files = [f.strip() for f in resume_swa.split(',')]
        sd_sum = None
        for f in files:
            sd = torch.load(f, map_location=device)
            if sd_sum is None:
                sd_sum = {k: v.clone().float() for k, v in sd.items()}
            else:
                for k in sd_sum:
                    sd_sum[k] += sd[k].float()
        model.load_state_dict({k: v / len(files) for k, v in sd_sum.items()})
        print(f'resume SWA init from {files}', flush=True)

    # resume 支持两种格式:
    #   - 完整 checkpoint(本脚本存的 {'model','optimizer','scheduler','epoch'}): 无缝续训, epoch 续起
    #   - 纯权重(旧格式, 如 ctx2v2 的 unet_ep20.pt): 只迁权重, opt/sched 从零, 供 stage2 warm-start
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
            opt.load_state_dict(ckpt['optimizer'])
            sched.load_state_dict(ckpt['scheduler'])
            start_epoch = ckpt.get('epoch', -1) + 1
            print(f'resume FULL ckpt from {args.resume} (from ep{ckpt.get("epoch")}, continue at {start_epoch})', flush=True)
        else:
            model.load_state_dict(ckpt)
            print(f'resume weights-only from {args.resume} (opt/sched fresh)', flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'train samples: {len(train_ds)} ({n_ds} density-dir mix) '
          f'| params: {n_params/1e6:.2f}M | bs={args.batch_size} | frame_dir={args.frame_dir}'
          + (f' + drop_dirs={drop_dirs}' if drop_dirs else ''), flush=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        losses = []
        for frame, label in train_dl:
            frame = frame.to(device, non_blocking=True)   # [B,2K,H,W]
            label = label.to(device, non_blocking=True)   # 单箱 [B,H,W];多箱 [B,K,H,W]
            logits = model(frame)                         # [B,out_ch,H,W]
            if args.multi_sup:
                # 多箱监督: 窗口内每箱一个 head,各自用真实 label 监督(监督密度 K 倍)
                loss = 0.0
                for k in range(K):
                    lk = logits[:, k:k + 1]
                    lb = label[:, k]                       # [B,H,W]
                    loss = loss + (bce(lk, lb.unsqueeze(1))
                                   + 0.5 * dice_loss(lk, lb)
                                   + 0.5 * focal_loss(lk, lb)) / K
                # 相邻箱时空一致性(STC): 目标区域,3x3 maxpool 容忍 1-2px 位移
                if args.stc_weight > 0:
                    prob = torch.sigmoid(logits)
                    cons = 0.0
                    for k in range(K - 1):
                        mk = (label[:, k] + label[:, k + 1]) > 0
                        if mk.any():
                            pk = F.max_pool2d(prob[:, k], 3, stride=1, padding=1)[mk]
                            pk1 = F.max_pool2d(prob[:, k + 1], 3, stride=1, padding=1)[mk]
                            cons = cons + F.l1_loss(pk, pk1)
                    loss = loss + args.stc_weight * cons / (K - 1)
            else:
                loss = (bce(logits, label.unsqueeze(1))
                        + 0.5 * dice_loss(logits, label)
                        + 0.5 * focal_loss(logits, label))
                # 单输出 STC: 用时空相关加权 BCE 替换普通 BCE(替代已废的多箱一致性版)
                if args.stc_weight > 0:
                    loss = (stc_loss(logits, label)
                            + 0.5 * dice_loss(logits, label)
                            + 0.5 * focal_loss(logits, label))
                # 帧化 EvTopoLoss: 目标区域碎片惩罚(与 STC 互补, 专治 val_023 碎片)
                if args.topo_weight > 0:
                    loss = loss + args.topo_weight * topo_loss(logits, label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        print(f'epoch {epoch} loss {np.mean(losses):.4f} lr {sched.get_last_lr()[0]:.2e}', flush=True)
        torch.save(model.state_dict(), os.path.join(args.save_dir, 'unet_latest.pt'))
        # 完整 checkpoint(model+optimizer+scheduler+epoch): 无缝续训用。unet_*.pt 保持纯权重格式(eval/submit 兼容)
        torch.save({'model': model.state_dict(),
                    'optimizer': opt.state_dict(),
                    'scheduler': sched.state_dict(),
                    'epoch': epoch},
                   os.path.join(args.save_dir, 'ckpt_latest.pt'))
        # 每 save_every 轮额外保存带轮次的权重(便于看趋势)
        save_every = getattr(args, 'save_every', 5)
        if (epoch + 1) % save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.save_dir, f'unet_ep{epoch + 1}.pt'))
            torch.save({'model': model.state_dict(),
                        'optimizer': opt.state_dict(),
                        'scheduler': sched.state_dict(),
                        'epoch': epoch},
                       os.path.join(args.save_dir, f'ckpt_ep{epoch + 1}.pt'))
            print(f'  saved unet_ep{epoch + 1}.pt + ckpt_ep{epoch + 1}.pt', flush=True)

    print('training done', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/home/enz/EV-UAV-dataset')
    p.add_argument('--save_dir', default='/home/enz/EV-UAV/log/model')
    p.add_argument('--resume', default='')
    p.add_argument('--resume_swa', default='',
                   help='逗号分隔多权重在线平均后作初始权重(opt/sched 从零)。密度增强微调热启动: '
                        '冠军 SWA[ep20+ep25+ep30]')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--save_every', type=int, default=5)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cache_size', type=int, default=99)
    p.add_argument('--noise_ratio', type=float, default=0.0)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--base', type=int, default=32)
    p.add_argument('--attention', action='store_true', help='U-Net skip connection 加 Attention Gate')
    p.add_argument('--bin_ms', type=int, default=50)
    p.add_argument('--frame_dir', default='/home/enz/EV-UAV-frames')
    p.add_argument('--drop_dirs', nargs='+', default=[],
                   help='密度增强: 额外稀疏帧目录(ConcatDataset 混训, 与全密度均匀进 batch)。'
                        '稀疏目录由 preprocess_frames.py --drop_rate 生成(帧+标签一致, 模拟 '
                        'test 稀疏分布)。epochs 应 = 原 // (1+len(drop_dirs)) 保持总计算量')
    p.add_argument('--context', type=int, default=0,
                   help='多箱输入:中心箱前后各取几箱(0=单箱;2=5箱x2极性=10通道)')
    p.add_argument('--multi_sup', action='store_true',
                   help='多箱监督:对窗口内每箱独立 head 预测(需 --context>0)')
    p.add_argument('--stc_weight', type=float, default=0.0,
                   help='STC loss 权重: 单输出用时空相关加权 BCE(论文 EVSOD), 多箱监督用相邻箱一致性')
    p.add_argument('--topo_weight', type=float, default=0.0,
                   help='帧化 EvTopoLoss 权重: 目标区域碎片惩罚(soft erosion 近似 Betti-0), '
                        '与 STC 互补, 专治 val_023 碎片')
    p.add_argument('--max_t_shift', type=int, default=0,
                   help='时间偏移增强(训练时): 窗口中心随机平移 ±N 箱(1=±50ms)。提升目标不居中时的 IoU 鲁棒性')
    p.add_argument('--time_enc', action='store_true',
                   help='中心箱拼接"平均相对时刻"2 通道(10→12), 补足计数帧丢失的桶内时间信息')
    p.add_argument('--hier', default='',
                   help='A+1 层次化多时间尺度: a1(均匀5×10ms)/a2(4×5ms近+1×30ms远)/a3(a2+粗箱密度归一)。'
                        '需 --bin_ms 5 + --frame_dir 5ms 原始计数目录(--log_scale 0 预处理), 10ch 单输出')
    train(p.parse_args())
