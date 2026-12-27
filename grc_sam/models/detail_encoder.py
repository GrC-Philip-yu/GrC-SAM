import torch
from torch import nn

class _ResGroupBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=4),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 1),
        )

    def forward(self, x):
        return x + self.net(x)

class NativeChildDetailEncoder(nn.Module):
    """Lightweight native-resolution (64x64, RGB+M_t+M_0) residual detail encoder for t >= 1 children.
    Zero-initialized final 1x1 projection preserves exact warm-start behavior at step 0."""
    def __init__(self, in_ch=5, out_ch=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )
        self.res = _ResGroupBlock(out_ch)
        self.ctx = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=2, dilation=2),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )
        self.proj = nn.Conv2d(out_ch, out_ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (5, 64, 64):
            raise ValueError(f'Expected [B,5,64,64] native child patch, got {tuple(x.shape)}')
        h = self.ctx(self.res(self.stem(x)))
        out = self.proj(h)
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite NativeChildDetailEncoder output')
        return out
