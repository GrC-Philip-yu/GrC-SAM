import copy,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from grc_sam.losses import joint_loss
def write_json(path, val):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(val, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def apply_cfg(model, cfg):
    c = copy.deepcopy(cfg)
    model.cfg = c
    model.refiner.cfg = c
    if hasattr(model.refiner.evidence, "cfg"):
        model.refiner.evidence.cfg = c

def load_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)

def load_mask(path):
    p = Path(path)
    v = np.load(p, allow_pickle=False) if p.suffix.lower() == ".npy" else np.array(Image.open(p).convert("L"))
    return v > 0

def read_sample(item):
    rgb = load_rgb(item["image"])
    if "npz" in item:
        d = np.load(item["npz"], allow_pickle=False)
        m0 = d["initial"] > 0; gt = d["gt"] > 0; d.close()
        return rgb, m0, gt
    m0 = load_mask(item["init_mask"])
    gt = load_mask(item["gt_mask"]) if "gt_mask" in item else None
    return rgb, m0, gt

def mask_iou(pred, gt):
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return 1.0 if union == 0 else inter / union

def boundary_iou(pred, gt, ratio=0.02):
    from scipy.ndimage import binary_erosion
    H, W = gt.shape
    d = max(1, int(round(ratio * math.hypot(H, W))))
    p_er = binary_erosion(pred, iterations=d, border_value=0) if pred.any() else pred
    g_er = binary_erosion(gt, iterations=d, border_value=0) if gt.any() else gt
    pb = pred & ~p_er
    gb = gt & ~g_er
    inter = int((pb & gb).sum())
    union = int((pb | gb).sum())
    return 1.0 if union == 0 else inter / union

def lr_factor(step, total, warmup):
    u = min(step + 1, total)
    w = min(warmup, total)
    if w and u <= w:
        return u / w
    prog = (u - w) / max(1, total - w) if w else (u - 1) / max(1, total - 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

def compute_forced_defer_keys(m0, gt, rng, prob=0.6, max_k=12):
    if rng.random() > prob:
        return None
    err = (m0 != gt)
    if not err.any():
        return None
    H, W = m0.shape
    scored = []
    for gy in range(0, 256, 8):
        y0, y1 = gy * H // 256, (gy + 8) * H // 256
        if y1 <= y0 or not err[y0:y1].any():
            continue
        for gx in range(0, 256, 8):
            x0, x1 = gx * W // 256, (gx + 8) * W // 256
            if x1 <= x0:
                continue
            cnt = int(err[y0:y1, x0:x1].sum())
            if cnt > 0:
                scored.append((cnt, f"0:{gy}:{gx}:8"))
    if not scored:
        return None
    scored.sort(reverse=True)
    top = [k for _, k in scored[:max_k * 2]]
    rng.shuffle(top)
    return set(top[:max_k])

def save_ckpt(path, model, cfg, tau_add, tau_rem, epoch, step, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "thresholds": {"ADD": tau_add, "REMOVE": tau_rem},
        "epoch": epoch, "step": step, "metrics": metrics, "cfg": cfg,
    }, path)

def wrap_evidence_bias(evidence_module, add_logit_bias, rem_logit_bias):
    """Match run_lever_c_and_table2.py: shift logits AND refresh posteriors."""
    original = evidence_module.forward

    def biased_forward(*args, **kwargs):
        result = original(*args, **kwargs)
        if not isinstance(result, dict):
            return result
        patched = dict(result)
        if add_logit_bias != 0.0 and patched.get('add_logits') is not None:
            patched['add_logits'] = patched['add_logits'] + add_logit_bias
            if patched.get('p_add') is not None:
                patched['p_add'] = patched['add_logits'].sigmoid()
        if rem_logit_bias != 0.0 and patched.get('remove_logits') is not None:
            patched['remove_logits'] = patched['remove_logits'] + rem_logit_bias
            if patched.get('p_remove') is not None:
                patched['p_remove'] = patched['remove_logits'].sigmoid()
        return patched

    evidence_module.forward = biased_forward
    return original

def refinement_counters(refinement):
    counts = dict(root_A=0, root_R=0, root_D=0, child_A=0, child_R=0,
                  child_encodes=len(refinement.get('crop_metadata', [])),
                  delta_encoder_calls=int((refinement.get('memory_calls') or {}).get('delta_encoder', 0)))
    for event in refinement.get('trace', []):
        action, depth = event.get('action'), int(event.get('depth', 0))
        if depth == 0 and action in ('A', 'R', 'D'):
            counts['root_' + action] += 1
        elif depth > 0 and action in ('A', 'R'):
            counts['child_' + action] += 1
    return counts
