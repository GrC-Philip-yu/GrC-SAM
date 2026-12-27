"""Fixed orthonormal Haar and zero-output spatial-frequency GLE residual."""
import torch
from torch import nn
from torch.nn import functional as F
from grc_sam.models.evidence_head import GlobalLocalEvidence


def haar_dwt(x):
    if x.ndim!=4 or x.shape[-2]%2 or x.shape[-1]%2:raise ValueError('Even Haar input required')
    a,b,c,d=x[...,::2,::2],x[...,::2,1::2],x[...,1::2,::2],x[...,1::2,1::2]
    return torch.cat(((a+b+c+d)/2,(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2),1)


def haar_inverse(x):
    if x.ndim!=4 or x.shape[1]%4:raise ValueError('Four Haar subbands required')
    ll,lh,hl,hh=x.chunk(4,1)
    out=x.new_empty(x.shape[0],x.shape[1]//4,x.shape[2]*2,x.shape[3]*2)
    out[...,::2,::2]=(ll+lh+hl+hh)/2
    out[...,::2,1::2]=(ll-lh+hl-hh)/2
    out[...,1::2,::2]=(ll+lh-hl-hh)/2
    out[...,1::2,1::2]=(ll-lh-hl+hh)/2
    return out


class FrequencyFeatureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(148,32,1),nn.GroupNorm(8,32),nn.GELU(),
            nn.Conv2d(32,32,3,padding=1,groups=32),nn.GELU())
        self.output=nn.Conv2d(32,64,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        assert sum(p.numel() for p in self.parameters())==7264

    def forward(self,tokens):
        if tokens.shape[1:]!=(37,32,32):raise ValueError('Frequency input excludes coordinates')
        x=self.features(haar_dwt(tokens))
        return self.output(F.interpolate(x,(32,32),mode='bilinear',align_corners=False))


class SpatialFrequencyEvidence(GlobalLocalEvidence):
    def __init__(self,original):
        nn.Module.__init__(self)
        self.cfg=original.cfg
        self.local=original.local;self.guide=original.guide;self.eta_logit=original.eta_logit
        self.add_head=original.add_head;self.remove_head=original.remove_head
        self.depth_embed=original.depth_embed
        self.child_detail_encoder=original.child_detail_encoder
        self.child_add_res_head=original.child_add_res_head
        self.child_remove_res_head=original.child_remove_res_head
        self.residual_risk_head=original.residual_risk_head
        self.frequency=FrequencyFeatureEncoder()

    def forward(self,tokens,g0,context,*,guide=None,child_detail=None,stage=0,parent_add=None,parent_remove=None):
        raw=self.local(tokens)+self.frequency(tokens[:,:37])
        return self.fuse_features(tokens,g0,context,raw,guide,child_detail=child_detail,stage=stage,
                                  parent_add=parent_add,parent_remove=parent_remove)
