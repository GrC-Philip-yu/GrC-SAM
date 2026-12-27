"""One shared frozen full-image encode, hard routing, inherited local refinement."""
import time
import hashlib
import numpy as np
import torch
from torch import nn
from grc_sam.utils.descriptor import build_root_descriptor
from grc_sam.models.localizer import LocatorBundle
from grc_sam.models.evidence_head import GlobalLocalEvidence
from grc_sam.models.memory import SequentialThreeWayMemory
from grc_sam.models.router import SparseRouter, router_scores

class LocatorModel(nn.Module):

    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self.locator_bundle = LocatorBundle()

class SparseRefinementModel(LocatorModel):

    def __init__(self, backend, cfg, tau_add, tau_remove):
        super().__init__(backend)
        self.cfg = dict(cfg)
        self.router = SparseRouter(tau_add, tau_remove)
        evidence = GlobalLocalEvidence(cfg)
        self.refiner = SequentialThreeWayMemory(evidence, backend, cfg)

class FusionRefinementModel(SparseRefinementModel):

    def __init__(self, backend, cfg, tau_add, tau_remove):
        from grc_sam.models.fusion_localizer import FusionAdapter
        if (tau_add, tau_remove) != (0.00003503378320601769, 0.00003524266503518447):
            raise ValueError('fused fixed thresholds cannot be changed')
        super().__init__(backend, cfg, tau_add, tau_remove)
        self.fusion_adapter = FusionAdapter()
