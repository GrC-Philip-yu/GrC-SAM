"""Frozen SAM2 API adapter. No old EvidenceModel, sidecar or checkpoint load."""
from dataclasses import dataclass
import time
import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class VisualFrame:
    fg: torch.Tensor
    fl: torch.Tensor
    pos: torch.Tensor
    bounds: tuple
    origin: str


def sample_native_map(tensor, bounds, y, x):
    """Pixel-center sampling; x/y are Native continuous pixel-index coordinates."""
    y0, y1, x0, x1 = bounds
    gx = 2 * (x + .5 - x0) / (x1 - x0) - 1
    gy = 2 * (y + .5 - y0) / (y1 - y0) - 1
    grid = torch.stack((gx, gy), -1).to(tensor.dtype)
    return F.grid_sample(tensor, grid[None], mode='bilinear', padding_mode='border', align_corners=False)


def view_grid(bounds, height, width, device):
    y0, y1, x0, x1 = bounds
    yy = y0 + (torch.arange(height, device=device, dtype=torch.float64) + .5) * (y1 - y0) / height - .5
    xx = x0 + (torch.arange(width, device=device, dtype=torch.float64) + .5) * (x1 - x0) / width - .5
    return torch.meshgrid(yy, xx, indexing='ij')


class SAM2Adapter:
    def __init__(self, cfg, device='cuda'):
        from grc_sam.utils.backbone_loader import load_frozen_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.base = load_frozen_sam2(cfg, device=device)
        # Reuse the installed model's exact RGB transform, without prompt/decoder forward.
        self.transform = SAM2ImagePredictor(self.base)._transforms
        self.device = torch.device(device)
        self.encoder_calls = 0; self.crop_calls = 0
        self.last_encoder_seconds = 0.; self.last_memory_seconds = 0.
        self.crop_events = []

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def fine_batch_context(self,curr,memory,curr_pos,memory_pos,projection,*,side,stage,cpu_structural_test=False):
        """Project adapter only; runtime B>1 requires an external validated permit."""
        return fine_batch_context(self,curr,memory,curr_pos,memory_pos,projection,side=side,stage=stage,cpu_structural_test=cpu_structural_test)

    def first_layer_context(self, curr, memory, curr_pos, memory_pos):
        """Native outer handling with one existing layer; no new SAM2 parameters."""
        from sam2.modeling.sam.transformer import RoPEAttention
        values = (curr, memory, curr_pos, memory_pos)
        batch = curr.shape[1]
        if (curr.shape != (64, batch, 256) or curr_pos.shape != curr.shape
                or memory.shape != (64, batch, 64) or memory_pos.shape != memory.shape
                or any(v.dtype != torch.float32 or v.device != curr.device for v in values)
                or not all(torch.isfinite(v).all() for v in values)):
            raise ValueError('Coarse Q/K/PE interface')
        attn = self.base.memory_attention
        output = curr + .1*curr_pos if attn.pos_enc_at_input else curr
        if attn.batch_first:
            output, memory, curr_pos, memory_pos = [v.transpose(0, 1) for v in
                                                  (output, memory, curr_pos, memory_pos)]
        layer = attn.layers[0]
        kwargs = {'num_k_exclude_rope': 0} if isinstance(layer.cross_attn_image, RoPEAttention) else {}
        output = layer(tgt=output, memory=memory, pos=memory_pos, query_pos=curr_pos, **kwargs)
        output = attn.norm(output)
        return output.transpose(0, 1) if attn.batch_first else output

    @torch.no_grad()
    def encode(self, rgb, bounds=None, origin='full-image'):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype not in (np.uint8,np.float32):
            raise ValueError('Expected original uint8 or normalized padded float32 RGB')
        if rgb.dtype==np.float32 and (not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1):
            raise ValueError('Padded float RGB must be finite in [0,1]')
        if bounds is None:
            bounds = (0, rgb.shape[0], 0, rgb.shape[1])
        self.synchronize(); start = time.perf_counter()
        image = self.transform(np.array(rgb, copy=True))[None].to(self.device)
        output = self.base.forward_image(image)
        fg = output['vision_features'].detach().clone()
        fl = output['backbone_fpn'][0].detach().clone()
        pos = output['vision_pos_enc'][-1].detach().clone()
        if fg.shape != (1, 256, 64, 64) or fl.shape != (1, 32, 256, 256):
            raise ValueError('Unexpected SAM2 FG/FL interface')
        if not all(torch.isfinite(v).all() for v in (fg, fl, pos)):
            raise ValueError('Nonfinite SAM2 feature')
        self.synchronize(); self.last_encoder_seconds = time.perf_counter() - start
        self.encoder_calls += 1
        if origin != 'full-image':
            self.crop_calls += 1; self.crop_events.append(dict(origin=origin, bounds=list(bounds), rgb_hw=list(rgb.shape[:2])))
        return VisualFrame(fg, fl, pos, tuple(bounds), origin)

    def encode_children(self, rgb, snapshot, parent, cfg):
        result = {}; self.synchronize(); start = time.perf_counter()
        for child in parent.children():
            if not snapshot.owner.count(child):
                continue
            y0, y1, x0, x1 = snapshot.owner.bounds(child)
            halo = max(cfg['minimum_halo_pixels'], round(cfg['halo_fraction'] * max(y1-y0, x1-x0)))
            bounds = (max(0, y0-halo), min(rgb.shape[0], y1+halo), max(0, x0-halo), min(rgb.shape[1], x1+halo))
            a,b,c,d = bounds
            result[child] = self.encode(rgb[a:b,c:d], bounds, 'D-child:'+child.key)
        self.synchronize()
        return result, time.perf_counter()-start

    def next_four_cost(self):
        # Same standardized 1024 encoder and same Memory tensor shapes. This is
        # a measured-primitive cost estimate, not a learned future-value model.
        return 4 * (self.last_encoder_seconds + self.last_memory_seconds)

    def encode_child(self,rgb,window,grain):
        from grc_sam.utils.spatial import crop_rgb
        crop,metadata=crop_rgb(rgb,window,self.transform.mean)
        frame=self.encode(crop,window.crop_bounds,'lazy-D-child:'+grain.key)
        return frame,metadata


def fine_batch_context(backend,curr,memory,curr_pos,memory_pos,projection,*,side,stage,cpu_structural_test=False):
    batch=curr.shape[1]
    if side not in (8,16) or stage not in range(4) or (stage>0 and side!=16):
        raise ValueError('Equal-stage S8/S16 layout required')
    if curr.shape!=(side*side,batch,256) or memory.shape!=(side*side,batch,64):raise ValueError('Batch on B, never token axis')
    if curr_pos.shape!=curr.shape or memory_pos.shape!=memory.shape:raise ValueError('PE batch layout')
    if batch<1:raise ValueError('Nonempty independent batch axis required')
    if any(t.dtype!=torch.float32 or t.device!=curr.device for t in (curr,memory,curr_pos,memory_pos)):
        raise ValueError('FP32 shared device required')
    def attention(q,k,qp,kp):
        # Inputs are already materialized from the frozen round; never replay
        # decisions, Child encoding or Native publication during Backward.
        return backend.base.memory_attention(curr=q,memory=k,curr_pos=qp,memory_pos=kp,num_obj_ptr_tokens=0)
    if getattr(backend,'fine_activation_recompute',False) and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint
        out=checkpoint(attention,curr,memory,curr_pos,memory_pos,use_reentrant=False,preserve_rng_state=True)
    else:
        out=attention(curr,memory,curr_pos,memory_pos)
    if out.shape!=curr.shape or not torch.isfinite(out).all():raise ValueError('Fine Batch output contract')
    return projection(out.permute(1,2,0).reshape(batch,256,side,side))
