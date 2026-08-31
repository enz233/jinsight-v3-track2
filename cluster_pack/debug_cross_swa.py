"""跨谱系 SWA 失败诊断: 224865 中 SWA[long_ep60+s2_ep60] 输出全 0。
单模型正常 -> 平均后模型坏了。逐项检查: 键集合 / NaN / 数值尺度 / 小前向输出。"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.getcwd(), 'frame_unet'))
from unet import UNet

DEV = 'cuda:0'
D1 = os.path.join('output_ctx2v2_long', 'unet_ep60.pt')
D2 = os.path.join('output_ctx2v2_s2', 'unet_ep60.pt')

sd1 = torch.load(D1, map_location=DEV)
sd2 = torch.load(D2, map_location=DEV)

print('type sd1 =', type(sd1), ' len =', len(sd1))
k1, k2 = set(sd1.keys()), set(sd2.keys())
print('key sets equal:', k1 == k2)
print('only in sd1:', sorted(k1 - k2)[:20])
print('only in sd2:', sorted(k2 - k1)[:20])

def naninf(sd, tag):
    bad = [k for k, v in sd.items() if torch.is_tensor(v) and (torch.isnan(v).any() or torch.isinf(v).any())]
    print(f'{tag}: NaN/Inf keys = {len(bad)}', bad[:5])
naninf(sd1, 'sd1'); naninf(sd2, 'sd2')

# 平均(与 eval_endgame.load_model 完全一致)
sd_sum = {k: v.clone().float() for k, v in sd1.items()}
for k in sd_sum:
    sd_sum[k] = sd_sum[k] + sd2[k].float()
sd_avg = {k: v / 2.0 for k, v in sd_sum.items()}
naninf(sd_avg, 'sd_avg')

def build_and_fwd(sd, tag):
    m = UNet(in_ch=10, base=32).to(DEV).eval()
    m.load_state_dict({k: v.to(DEV) for k, v in sd.items()})
    x = torch.randn(4, 10, 260, 346, device=DEV) * 0.5 + 0.1   # log1p 计数尺度
    with torch.no_grad():
        out = m(x)
    logit = out[:, 0]
    p = torch.sigmoid(logit)
    print(f'{tag}: out.shape={tuple(out.shape)} logit[min={logit.min().item():.4f} max={logit.max().item():.4f} '
          f'mean={logit.mean().item():.4f}]  p[min={p.min().item():.4f} max={p.max().item():.4f} '
          f'mean={p.mean().item():.4f} frac>0.10={float((p>0.10).float().mean()):.4f}]')
    return m

build_and_fwd(sd1, 'long_ep60  ')
build_and_fwd(sd2, 's2_ep60    ')
build_and_fwd(sd_avg, 'SWA平均     ')
print('DONE')
