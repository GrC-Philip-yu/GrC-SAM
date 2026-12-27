"""Trainable local state encoder; NOT numerically equivalent to SAM2 MemoryEncoder."""
from torch import nn


class LocalMemoryDeltaEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(70,64,3,padding=1),nn.GELU(),nn.Conv2d(64,64,1))
