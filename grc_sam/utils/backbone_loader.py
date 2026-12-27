"""Strict frozen SAM 2.1 backbone loader."""
import torch
def load_frozen_sam2(cfg, device='cpu'):
    from sam2.build_sam import build_sam2
    model=build_sam2(cfg['sam2_config'],ckpt_path=None,device='cpu',mode='eval')
    payload=torch.load(cfg['sam2_checkpoint'],map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model'],strict=True)
    return model.to(device).eval().requires_grad_(False)
