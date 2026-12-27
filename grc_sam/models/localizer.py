"""The complete7538-parameter LocatorBundle, not a foreground/action head."""
import torch
from torch import nn


class G0Projection(nn.Linear):
    def __init__(self):
        super().__init__(256, 16)


class GlobalErrorProposalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(57, 32, 1), nn.GroupNorm(8, 32), nn.GELU(),
                                   nn.Conv2d(32, 32, 3, padding=1, groups=32),
                                   nn.Conv2d(32, 32, 1), nn.GroupNorm(8, 32), nn.GELU())
        self.add_head = nn.Conv2d(32, 1, 1)
        self.remove_head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        if x.shape != (1, 57, 32, 32):
            raise ValueError('Locator head expects [1,57,32,32]')
        return self.forward_heads(self.trunk(x))

    def forward_heads(self, hidden):
        if hidden.shape != (1, 32, 32, 32):
            raise ValueError('Locator hidden shape')
        return {'add_logits': self.add_head(hidden), 'remove_logits': self.remove_head(hidden)}


class LocatorBundle(nn.Module):
    def __init__(self):
        super().__init__()
        self.g0_projection = G0Projection()
        self.global_error_proposal_head = GlobalErrorProposalHead()
        counts = [sum(p.numel() for p in m.parameters()) for m in
                  (self.g0_projection, self.global_error_proposal_head)]
        if counts != [4112, 3426] or sum(counts) != 7538:
            raise ValueError('LocatorBundle architecture identity mismatch')

    def _inputs(self, descriptor, g0):
        if descriptor.shape != (1, 41, 32, 32) or g0.shape != (1, 256):
            raise ValueError('LocatorBundle input contract mismatch')
        if descriptor.dtype != torch.float32 or g0.dtype != torch.float32:
            raise ValueError('LocatorBundle requires FP32')
        if not torch.isfinite(descriptor).all() or not torch.isfinite(g0).all():
            raise ValueError('Nonfinite Locator input')
        projected = self.g0_projection(g0.detach()).reshape(1, 16, 1, 1).expand(-1, -1, 32, 32)
        return torch.cat((descriptor, projected), 1)

    def forward_features(self, descriptor, g0):
        return self.global_error_proposal_head.trunk(self._inputs(descriptor,g0))

    def forward_heads(self, hidden):
        out = self.global_error_proposal_head.forward_heads(hidden)
        if not all(torch.isfinite(x).all() for x in out.values()):
            raise ValueError('Nonfinite Locator logits')
        return out

    def forward(self, descriptor, g0):
        out=self.global_error_proposal_head(self._inputs(descriptor,g0))
        if not all(torch.isfinite(x).all() for x in out.values()):raise ValueError('Nonfinite Locator logits')
        return out
