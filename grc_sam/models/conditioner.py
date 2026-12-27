"""Spatial Root representation conditioned by existing shared Coarse context."""
import torch
from torch import nn


class LocalPatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(41,32,1),nn.GroupNorm(8,32),nn.GELU(),
            nn.Conv2d(32,32,3,padding=1,groups=32),nn.Conv2d(32,32,1),nn.GroupNorm(8,32),nn.GELU())
        self.projection=nn.Linear(64,32)
        self.average=nn.AdaptiveAvgPool2d(1);self.maximum=nn.AdaptiveMaxPool2d(1)
        assert sum(p.numel() for p in self.parameters())==4928

    def forward(self,tokens):
        if tokens.shape!=(1024,41,8,8):raise ValueError('Canonical Root packet required')
        x=self.features(tokens)
        pooled=torch.cat((self.average(x).flatten(1),self.maximum(x).flatten(1)),-1)
        return self.projection(pooled)


class GlobalLocalConditioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.local_projection=nn.Conv2d(32,32,1)
        self.global_film=nn.Conv2d(64,64,1)
        for layer in (self.local_projection,self.global_film):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def forward(self,hidden,local,context):
        if hidden.shape!=local.shape or hidden.shape!=(1,32,32,32) or context.shape!=(1,64,32,32):
            raise ValueError('Conditioner shapes')
        hl=hidden+self.local_projection(local)
        gamma,beta=self.global_film(context).chunk(2,1)
        return hl*(1+gamma.tanh())+beta
