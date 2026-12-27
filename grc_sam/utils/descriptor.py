"""Owner-only packed Root descriptors; no local observation or Memory calls."""
from dataclasses import dataclass
import numpy as np
import torch
from grc_sam.utils.geometry import OwnerMap, roots
from grc_sam.utils.spatial import sample


@dataclass(frozen=True)
class RootGeometry:
    height: int
    width: int
    bounds: np.ndarray
    areas: np.ndarray

    @classmethod
    def create(cls, height, width):
        owner = OwnerMap(int(height), int(width))
        # Only cheap authoritative metadata construction is per Root. All visual
        # sampling and descriptor reduction below is one packed tensor path.
        bounds = np.array([owner.bounds(g) for g in roots()], dtype=np.int64)
        areas = (bounds[:, 1]-bounds[:, 0])*(bounds[:, 3]-bounds[:, 2])
        if bounds.shape != (1024, 4) or np.any(areas <= 0) or int(areas.sum()) != height*width:
            raise ValueError('Invalid or empty Native Root Owner')
        return cls(int(height), int(width), bounds, areas)

    def centers(self, device='cpu'):
        b = torch.as_tensor(self.bounds, dtype=torch.float64, device=device)
        t = (torch.arange(8, dtype=torch.float64, device=device)+0.5)/8
        yy = b[:, 0, None, None]+t[None, :, None]*(b[:, 1]-b[:, 0])[:, None, None]-0.5
        xx = b[:, 2, None, None]+t[None, None, :]*(b[:, 3]-b[:, 2])[:, None, None]-0.5
        return yy.expand(-1, 8, 8).reshape(8192, 8), xx.expand(-1, 8, 8).reshape(8192, 8)

    def native_root_ids(self):
        work = OwnerMap(self.height, self.width).grid()
        return ((work//256)//8)*32+(work % 256)//8


@dataclass(frozen=True)
class RootFeaturePacket:
    descriptor: torch.Tensor
    tokens: torch.Tensor
    geometry: RootGeometry
    root_ids: tuple


def build_root_feature_packet(frame, rgb, m0, current=None):
    rgb = np.asarray(rgb)
    m0 = np.asarray(m0)
    current = m0 if current is None else np.asarray(current)
    if rgb.dtype != np.uint8 or rgb.shape != (*m0.shape, 3) or m0.dtype != np.bool_:
        raise ValueError('Root input must be original uint8 RGB and Native bool M0')
    if current.shape != m0.shape or current.dtype != np.bool_ or not np.array_equal(current, m0):
        raise ValueError('The one initial routing pass must use current == M0')
    if tuple(frame.fl.shape) != (1, 32, 256, 256) or frame.fl.dtype != torch.float32:
        raise ValueError('Frozen FL must be FP32 [1,32,256,256]')
    if not torch.isfinite(frame.fl).all():
        raise ValueError('Nonfinite Frozen FL')
    geom = RootGeometry.create(*m0.shape)
    device = frame.fl.device
    yy, xx = geom.centers(device)
    h, w = m0.shape
    image = torch.as_tensor(rgb.copy(), device=device).permute(2, 0, 1)[None].float()/255
    mask = torch.as_tensor(m0.copy(), device=device)[None, None].float()
    b = torch.as_tensor(geom.bounds, dtype=torch.float64, device=device)
    owner_y0 = b[:, 0, None, None].expand(-1, 8, 8).reshape(8192, 8)
    owner_x0 = b[:, 2, None, None].expand(-1, 8, 8).reshape(8192, 8)
    owner_h = (b[:, 1]-b[:, 0])[:, None, None].expand(-1, 8, 8).reshape(8192, 8)
    owner_w = (b[:, 3]-b[:, 2])[:, None, None].expand(-1, 8, 8).reshape(8192, 8)
    coords = torch.stack(((xx+.5)/w, (yy+.5)/h, (xx+.5-owner_x0)/owner_w,
                          (yy+.5-owner_y0)/owner_h))[None].float()
    fl = sample(frame.fl, frame.bounds, yy, xx)
    color = sample(image, (0, h, 0, w), yy, xx)
    initial = sample(mask, (0, h, 0, w), yy, xx)
    tokens = torch.cat((fl, color, initial, initial, coords), 1)
    descriptor = tokens.reshape(1, 41, 1024, 8, 8).mean((-2, -1)).reshape(1, 41, 32, 32)
    if not torch.isfinite(descriptor).all():
        raise ValueError('Nonfinite Root descriptor')
    packet = tokens.reshape(1, 41, 1024, 8, 8)[0].permute(1, 0, 2, 3)
    return RootFeaturePacket(descriptor, packet, geom, tuple(range(1024)))


def build_root_descriptor(frame, rgb, m0, current=None):
    packet = build_root_feature_packet(frame, rgb, m0, current)
    return packet.descriptor, packet.geometry


def root_error_targets(m0, gt):
    m0, gt = np.asarray(m0), np.asarray(gt)
    if m0.dtype != np.bool_ or gt.dtype != np.bool_ or m0.shape != gt.shape:
        raise ValueError('Native M0/GT identity mismatch')
    geom = RootGeometry.create(*m0.shape)
    ids = geom.native_root_ids().ravel()
    add = np.bincount(ids[(gt & ~m0).ravel()], minlength=1024).astype(np.int64)
    remove = np.bincount(ids[(~gt & m0).ravel()], minlength=1024).astype(np.int64)
    if not np.array_equal(np.bincount(ids, minlength=1024), geom.areas):
        raise ValueError('Native Owner pixel partition mismatch')
    return {'errors_add': add, 'errors_remove': remove, 'owner_area': geom.areas.copy(),
            'target_add': (add/geom.areas).astype(np.float32).reshape(1, 1, 32, 32),
            'target_remove': (remove/geom.areas).astype(np.float32).reshape(1, 1, 32, 32)}
