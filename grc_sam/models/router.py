"""Fixed-threshold direction-independent routing, stable original Root order."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from grc_sam.utils.geometry import roots


def router_scores(logits, owner_area, image_area):
    if image_area <= 0 or logits.numel() != 1024:
        raise ValueError('Router geometry mismatch')
    areas = torch.as_tensor(np.asarray(owner_area).copy(), device=logits.device, dtype=torch.float32)
    if areas.shape != (1024,) or bool((areas <= 0).any()) or int(areas.sum()) != image_area:
        raise ValueError('Router Owner areas mismatch')
    score = logits.detach().float().sigmoid().reshape(-1)*areas/float(image_area)
    if not torch.isfinite(score).all():
        raise ValueError('Nonfinite routing score')
    return score


@dataclass(frozen=True)
class Selection:
    root_ids: tuple
    add_ids: tuple
    remove_ids: tuple
    tau_add: float
    tau_remove: float

    @property
    def active(self):
        canonical = roots()
        return tuple(canonical[i] for i in self.root_ids)

    @property
    def screened_out(self):
        return 1024-len(self.root_ids)


class SparseRouter:
    def __init__(self, tau_add, tau_remove):
        for value in (tau_add, tau_remove):
            if value is None or not math.isfinite(value) or not 0 <= value <= 2:
                raise ValueError('Two finite calibrated thresholds are required')
            if float(np.float32(value)) != float(value):
                raise ValueError('Threshold must preserve its sealed FP32 value')
        self._thresholds = (float(tau_add), float(tau_remove))

    @property
    def thresholds(self):
        return {'ADD': self._thresholds[0], 'REMOVE': self._thresholds[1]}

    def __call__(self, add_scores, remove_scores):
        scores = [np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=np.float32).reshape(-1)
                  for x in (add_scores, remove_scores)]
        if any(x.shape != (1024,) or not np.isfinite(x).all() for x in scores):
            raise ValueError('Invalid routing score shape/finite')
        add = scores[0] >= np.float32(self._thresholds[0])
        remove = scores[1] >= np.float32(self._thresholds[1])
        return Selection(tuple(np.flatnonzero(add | remove).tolist()), tuple(np.flatnonzero(add).tolist()),
                         tuple(np.flatnonzero(remove).tolist()), *self._thresholds)
