"""Canonical static CU geometry and the external 130-parameter logit adapter."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from grc_sam.utils.descriptor import RootGeometry
from grc_sam.utils.geometry import OwnerMap, roots
from grc_sam.utils.spatial import centers, sample, support_bounds


@dataclass(frozen=True)
class CUGeometry:
    members: np.ndarray
    bounds: np.ndarray
    owner_bounds: np.ndarray

    @classmethod
    def create(cls, height, width, cfg):
        owner = OwnerMap(height, width)
        grains = roots()
        geom = RootGeometry.create(height, width)
        members = np.array([[64*a+2*b+offset for offset in (0, 1, 32, 33)]
                            for a in range(16) for b in range(16)], dtype=np.int64)
        if not np.array_equal(np.sort(members.ravel()), np.arange(1024)):
            raise ValueError('Canonical CU coverage')
        regions = []
        for ids in members:
            supports = [support_bounds(owner, grains[int(i)], cfg) for i in ids]
            regions.append((min(s[0] for s in supports), max(s[1] for s in supports),
                            min(s[2] for s in supports), max(s[3] for s in supports)))
        return cls(members, np.array(regions, dtype=np.int64), geom.bounds)

    def centers(self, device):
        b = torch.as_tensor(self.bounds, dtype=torch.float64, device=device)
        t = (torch.arange(8, dtype=torch.float64, device=device)+.5)/8
        yy = b[:, 0, None, None]+t[None, :, None]*(b[:, 1]-b[:, 0])[:, None, None]-.5
        xx = b[:, 2, None, None]+t[None, None, :]*(b[:, 3]-b[:, 2])[:, None, None]-.5
        return yy.expand(-1, 8, 8), xx.expand(-1, 8, 8)

    def pool_owners(self, context):
        if context.shape != (256, 64, 8, 8) or context.dtype != torch.float32:
            raise ValueError('CU Context must be FP32 [256,64,8,8]')
        device = context.device
        ids = torch.as_tensor(self.members, dtype=torch.long, device=device)
        o = torch.as_tensor(self.owner_bounds, dtype=torch.float64, device=device)[ids]
        r = torch.as_tensor(self.bounds, dtype=torch.float64, device=device)
        t = (torch.arange(8, dtype=torch.float64, device=device)+.5)/8
        yy = o[..., 0, None, None]+t[None, None, :, None]*(o[..., 1]-o[..., 0])[..., None, None]-.5
        xx = o[..., 2, None, None]+t[None, None, None, :]*(o[..., 3]-o[..., 2])[..., None, None]-.5
        gy = 2*(yy+.5-r[:, None, 0, None, None])/(r[:, None, 1, None, None]-r[:, None, 0, None, None])-1
        gx = 2*(xx+.5-r[:, None, 2, None, None])/(r[:, None, 3, None, None]-r[:, None, 2, None, None])-1
        grid = torch.stack((gx.expand(-1, 4, 8, 8), gy.expand(-1, 4, 8, 8)), -1)
        values = F.grid_sample(context, grid.reshape(256, 32, 8, 2).to(context.dtype),
                               mode='bilinear', padding_mode='border', align_corners=False)
        grouped = values.reshape(256, 64, 4, 8, 8).mean((-2, -1)).permute(0, 2, 1).reshape(1024, 64)
        ordered = grouped.new_zeros(1024, 64).index_copy(0, ids.reshape(-1), grouped)
        return ordered.T.reshape(1, 64, 32, 32)


def build_root_context(prepared, backend, projection, cfg, *, chunk_size=256):
    if type(chunk_size) is not int or not 1 <= chunk_size <= 256:
        raise ValueError('Invalid CU execution chunk size')
    geometry = CUGeometry.create(*prepared.native_shape, cfg)
    yy, xx = geometry.centers(prepared.frame.fg.device)

    def packed(tensor, bounds):
        value = sample(tensor, bounds, yy.reshape(2048, 8), xx.reshape(2048, 8))
        return value.reshape(1, tensor.shape[1], 256, 8, 8).squeeze(0).permute(1, 0, 2, 3)

    frame = prepared.frame
    q = packed(frame.fg, frame.bounds)
    qp = packed(frame.pos, frame.bounds)
    kv = packed(prepared.base_feature, frame.bounds)
    kp = packed(prepared.base_position, frame.bounds)
    contexts = []
    calls = 0
    for start in range(0, 256, chunk_size):
        stop = min(256, start+chunk_size)
        seq = [x[start:stop].flatten(2).permute(2, 0, 1) for x in (q, kv, qp, kp)]
        out = backend.first_layer_context(*seq)
        if out.shape != (64, stop-start, 256) or not torch.isfinite(out).all():
            raise ValueError('Coarse Attention output')
        contexts.append(projection(out.permute(1, 2, 0).reshape(stop-start, 256, 8, 8)))
        calls += 1
    context = torch.cat(contexts)
    pooled = geometry.pool_owners(context)
    if not torch.isfinite(pooled).all():
        raise ValueError('Nonfinite Root Context')
    return pooled, dict(coarse_cu_calls=256, coarse_attention_api_calls=calls,
                        coarse_query_tokens=16384, coarse_record_count=0)


class FusionAdapter(nn.Linear):
    def __init__(self):
        super().__init__(64, 2)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
        if sum(p.numel() for p in self.parameters()) != 130:
            raise ValueError('Fusion Adapter count')

    def forward(self, context, base):
        if context.shape != (1, 64, 32, 32) or context.dtype != torch.float32:
            raise ValueError('Root Context shape/dtype')
        delta = super().forward(context.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        out = {d+'_logits': base[d+'_logits']+delta[:, i:i+1]
               for i, d in enumerate(('add', 'remove'))}
        if not all(torch.isfinite(v).all() for v in out.values()):
            raise ValueError('Nonfinite fused logits')
        return out
