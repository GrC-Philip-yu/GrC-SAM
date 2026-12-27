from grc_sam.models.detail_encoder import NativeChildDetailEncoder
"""Core1: Local/Global-guidance evidence with lightweight native-resolution Child detail encoder,
parent-anchored child residual heads, and residual-risk ratio head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from grc_sam.utils.spatial import sample






class GlobalLocalEvidence(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg['local_channels']
        self.local = nn.Sequential(nn.Conv2d(41, c, 1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.guide = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 2 * c))
        eta = cfg['eta_initial']
        self.eta_logit = nn.Parameter(torch.tensor(math.log(eta / (1 - eta))))
        self.add_head = nn.Conv2d(c, 1, 1)
        self.remove_head = nn.Conv2d(c, 1, 1)
        self.depth_embed = nn.Embedding(4, c)
        nn.init.zeros_(self.depth_embed.weight)
        self.child_detail_encoder = NativeChildDetailEncoder(in_ch=5, out_ch=c)
        # Parent-anchored refinement: zero-initialized parent-anchored residual heads for t >= 1 children
        self.child_add_res_head = nn.Conv2d(c, 1, 1)
        self.child_remove_res_head = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.child_add_res_head.weight)
        nn.init.zeros_(self.child_add_res_head.bias)
        nn.init.zeros_(self.child_remove_res_head.weight)
        nn.init.zeros_(self.child_remove_res_head.bias)
        # Parent-anchored refinement: lightweight residual-risk ratio head rho_g in (0, 1)
        self.residual_risk_head = nn.Sequential(
            nn.Linear(2 * c + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.residual_risk_head[-1].bias)

    @staticmethod
    def global_reference(frame, m0):
        w = F.interpolate(m0.float(), frame.fg.shape[-2:], mode='area')
        if not bool(w.sum() > 0):
            raise ValueError('Empty initial identity')
        return ((frame.fg * w).sum((-2, -1)) / w.sum((-2, -1))).detach().clone()

    def fuse_features(self, tokens, g0, context, raw, guide=None, child_detail=None, stage=0,
                      parent_add=None, parent_remove=None):
        batch = tokens.shape[0]
        if tokens.shape != (batch, 41, 32, 32) or context.shape != (batch, 64, 32, 32) or g0.shape != (batch, 256):
            raise ValueError('Local batch shape mismatch')
        local = raw + context
        if hasattr(self, 'depth_embed'):
            s_idx = max(0, min(3, int(stage)))
            local = local + self.depth_embed.weight[s_idx][None, :, None, None]
        if child_detail is not None:
            if child_detail.shape != local.shape:
                raise ValueError(f'child_detail shape mismatch: {tuple(child_detail.shape)} vs {tuple(local.shape)}')
            local = local + child_detail
        gamma, beta = (self.guide(g0) if guide is None else guide).chunk(2, -1)
        guided = (1 + gamma.tanh()[..., None, None]) * local + beta[..., None, None]
        fused = local + self.eta_logit.sigmoid() * (guided - local)

        use_parent_residual = (int(stage) > 0 and parent_add is not None and parent_remove is not None)
        if use_parent_residual:
            if parent_add.shape != (batch, 1, 32, 32) or parent_remove.shape != (batch, 1, 32, 32):
                raise ValueError(f'parent logit shape mismatch: {tuple(parent_add.shape)}, {tuple(parent_remove.shape)}')
            delta_a = self.child_add_res_head(fused)
            delta_r = self.child_remove_res_head(fused)
            a = parent_add + delta_a
            r = parent_remove + delta_r
        else:
            delta_a = None
            delta_r = None
            a = self.add_head(fused)
            r = self.remove_head(fused)

        pa = a.sigmoid()
        pr = r.sigmoid()
        # Residual risk ratio predictor rho_g in (0, 1)
        rho_feat = torch.cat([
            fused.mean((-2, -1)),
            fused.std((-2, -1), unbiased=False),
            pa.mean((-2, -1)),
            pr.mean((-2, -1)),
        ], dim=1)
        rho = self.residual_risk_head(rho_feat).sigmoid().squeeze(-1)

        if not all(torch.isfinite(t).all() for t in (tokens, context, fused, a, r, rho)):
            raise ValueError('Nonfinite evidence')
        return dict(
            fused=fused,
            raw_local=raw,
            raw_add_logits=a,
            raw_remove_logits=r,
            add_logits=a,
            remove_logits=r,
            p_add=pa,
            p_remove=pr,
            delta_add_logits=delta_a,
            delta_remove_logits=delta_r,
            residual_risk_ratio=rho,
        )

    def forward(self, tokens, g0, context, *, guide=None, child_detail=None, stage=0,
                parent_add=None, parent_remove=None):
        batch = tokens.shape[0]
        if tokens.shape != (batch, 41, 32, 32) or context.shape != (batch, 64, 32, 32):
            raise ValueError('Local batch shape mismatch')
        return self.fuse_features(
            tokens, g0, context, self.local(tokens), guide,
            child_detail=child_detail, stage=stage,
            parent_add=parent_add, parent_remove=parent_remove,
        )
