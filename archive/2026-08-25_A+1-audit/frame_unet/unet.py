"""U-Net 语义分割网络:输入 [B, 2, H, W](正/负极性计数帧),输出 [B, 1, H, W] 逐像素 logits。

标准 U-Net(encoder 4 层下采样 + decoder 4 层上采样 + skip connection)。
base=32 控制通道数,346x260 输入下参数量适中,8GB 显存可训。
attention=True 时在 4 条 skip connection 上加 Attention Gate(Oktay 2018):
decoder 特征作门控信号,给 encoder 特征逐像素加权,聚焦目标区域、抑制背景。

注意:attention 是可选开关(默认 False),老权重(unet*.pt 无 attention)仍可直接加载。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.dc = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.dc(x)


class AttnGate(nn.Module):
    """Attention gate(Attention U-Net, Oktay et al. 2018)。

    gating signal = decoder 特征(上采样到 skip 同尺寸),
    attention map = sigmoid(psi(relu(Wg*g + Ws*s))),逐像素乘回 skip 特征。
    让 decoder 聚焦与目标相关的 encoder 区域,抑制背景噪声响应。
    """
    def __init__(self, enc_c, dec_c, int_c):
        super().__init__()
        self.Wg = nn.Conv2d(dec_c, int_c, kernel_size=1, bias=False)
        self.Ws = nn.Conv2d(enc_c, int_c, kernel_size=1, bias=False)
        self.psi = nn.Conv2d(int_c, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_skip, x_dec):
        g = self.Wg(F.interpolate(x_dec, size=x_skip.shape[2:], mode='bilinear', align_corners=False))
        s = self.Ws(x_skip)
        a = self.sigmoid(self.psi(self.relu(g + s)))
        return x_skip * a


class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.mp = nn.MaxPool2d(2)
        self.dc = DoubleConv(in_c, out_c)

    def forward(self, x):
        return self.dc(self.mp(x))


class Up(nn.Module):
    def __init__(self, in_c, out_c, attn=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, in_c // 2, 2, stride=2)
        # Attention gate: enc_c=skip通道数(=in_c//2), dec_c=上采样后通道数(=in_c//2)
        self.attn = AttnGate(in_c // 2, in_c // 2, in_c // 4) if attn else None
        self.dc = DoubleConv(in_c, out_c)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 对齐尺寸(346/260 下采样后上采样可能差 1 像素)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        if self.attn is not None:
            x2 = self.attn(x2, x1)   # skip 特征被 decoder 门控加权
        x = torch.cat([x2, x1], dim=1)
        return self.dc(x)


class UNet(nn.Module):
    def __init__(self, in_ch=2, base=32, attention=False, out_ch=1):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 16)
        self.u4 = Up(base * 16, base * 8, attention)
        self.u3 = Up(base * 8, base * 4, attention)
        self.u2 = Up(base * 4, base * 2, attention)
        self.u1 = Up(base * 2, base, attention)
        self.outc = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        x = self.u4(x5, x4)
        x = self.u3(x, x3)
        x = self.u2(x, x2)
        x = self.u1(x, x1)
        return self.outc(x)  # logits [B, out_ch, H, W]


def dice_loss(logits, target, eps=1e-6):
    """Dice loss for 小目标。logits:[B,1,H,W], target:[B,H,W]"""
    prob = torch.sigmoid(logits)[:, 0]
    inter = (prob * target).sum()
    union = prob.sum() + target.sum()
    return 1 - (2 * inter + eps) / (union + eps)


def focal_loss(logits, target, alpha=0.25, gamma=2.0, eps=1e-6):
    """Focal loss for 类别不平衡(目标事件稀疏)。"""
    prob = torch.sigmoid(logits)[:, 0]
    pt = torch.where(target > 0.5, prob, 1 - prob)
    alpha_t = torch.where(target > 0.5, alpha, 1 - alpha)
    return -((alpha_t * (1 - pt) ** gamma) * torch.log(pt + eps)).mean()
