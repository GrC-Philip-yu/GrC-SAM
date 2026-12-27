import copy,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from grc_sam.losses import joint_loss
from grc_sam.utils.runtime import *
from grc_sam.evaluation import eval_split
NEW_PARAM_PREFIXES=('refiner.evidence.child_detail_encoder.', 'refiner.evidence.depth_embed.', 'refiner.evidence.child_add_res_head.', 'refiner.evidence.child_remove_res_head.', 'refiner.evidence.residual_risk_head.')
def train_phase_b_generic(tag, model, backend, train_items, val_items, cfg, tau_add, tau_rem, *,
                          epochs, lr_old, lr_new, warmup, val_rem_bias=0.0, disable_hook=None, seed=42, output_dir="outputs"):
    CKPT_DIR=Path(output_dir); CKPT_DIR.mkdir(parents=True,exist_ok=True)
    set_seed(seed)
    model.freeze_localization_parameters()
    restores = []
    if disable_hook == "A3":
        orig = model.refiner.local_delta_encoder.forward
        for p in model.refiner.local_delta_encoder.parameters(): p.requires_grad_(False)
        model.refiner.local_delta_encoder.forward = lambda x: x.new_zeros((x.shape[0], 64, x.shape[2], x.shape[3]))
        restores.append((model.refiner.local_delta_encoder, "forward", orig))
    elif disable_hook == "A5":
        orig = model.refiner.evidence.frequency.forward
        for p in model.refiner.evidence.frequency.parameters(): p.requires_grad_(False)
        model.refiner.evidence.frequency.forward = lambda x: x.new_zeros((x.shape[0], 64, 32, 32))
        restores.append((model.refiner.evidence.frequency, "forward", orig))

    old_params, new_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (new_params if n.startswith(NEW_PARAM_PREFIXES) else old_params).append(p)
    all_params = old_params + new_params
    opt = torch.optim.AdamW([
        {"params": old_params, "lr": lr_old, "weight_decay": 1e-4},
        {"params": new_params, "lr": lr_new, "weight_decay": 1e-4},
    ])
    total_updates = epochs * len(train_items)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_updates, warmup))
    rng = random.Random(seed)
    best_iou = -1.0
    best_ckpt = CKPT_DIR / f"{tag}_best.pt"
    step = 0; t0 = time.perf_counter()
    try:
        for ep in range(1, epochs + 1):
            order = list(range(len(train_items))); rng.shuffle(order)
            model.train()
            for pfx in model.localization_parameter_prefixes:
                model.get_submodule(pfx.rstrip(".")).eval()
            backend.base.eval(); apply_cfg(model, cfg)
            ep_loss = []; ooms = 0
            for idx in order:
                rgb, m0, gt = read_sample(train_items[idx])
                if not m0.any(): continue
                model.refiner._train_forced_defer_keys = compute_forced_defer_keys(m0, gt, rng, 0.6, 12)
                pred = losses = None
                try:
                    pred = model.forward(rgb, m0)
                    losses = joint_loss(pred, m0, gt, cfg)
                    if not bool(torch.isfinite(losses["total"]).all()):
                        raise RuntimeError(f"Nonfinite loss on {train_items[idx]['id']}")
                    if not losses["total"].requires_grad: continue
                    opt.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True)
                    opt.step(); sched.step(); step += 1
                    ep_loss.append(float(losses["total"].detach()))
                except torch.OutOfMemoryError:
                    ooms += 1; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                finally:
                    model.release_rollout(); del pred, losses
            val_s = eval_split(model, val_items, cfg, rem_bias=val_rem_bias, variant="Full", hook_name=None)
            imp = val_s["final_iou"] > best_iou
            if imp:
                best_iou = val_s["final_iou"]
                save_ckpt(best_ckpt, model, cfg, tau_add, tau_rem, ep, step, val_s)
            print(f"[{tag}] ep={ep}/{epochs} loss={np.mean(ep_loss) if ep_loss else -1:.4f} oom={ooms} "
                  f"val_iou={val_s['final_iou']:.5f} ({val_s['delta_iou_pp']:+.3f}pp) biou={val_s['delta_biou_pp']:+.3f}pp "
                  f"D={val_s['process_counters']['root_D']} best={imp} ({time.perf_counter()-t0:.0f}s)", flush=True)
    finally:
        for obj, attr, orig in reversed(restores):
            setattr(obj, attr, orig)
    return best_ckpt


def train_phase_b(tag, model, backend, train_items, val_items, cfg, tau_add, tau_rem, *,
                  epochs, lr_old, lr_new, warmup_updates, val_rem_bias=0.0, force_prob=0.6, force_max_k=12, seed=42, output_dir="outputs"):
    CKPT_DIR=Path(output_dir); CKPT_DIR.mkdir(parents=True,exist_ok=True); LOG_DIR=CKPT_DIR/"logs"
    set_seed(seed)
    model.freeze_localization_parameters()
    loc_snap = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n.startswith(model.localization_parameter_prefixes)}
    old_params, new_params = [], []
    cd_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(NEW_PARAM_PREFIXES):
            new_params.append(p)
        else:
            old_params.append(p)
        if n.startswith("refiner.evidence.child_detail_encoder."):
            cd_params.append(p)
    all_params = old_params + new_params
    opt = torch.optim.AdamW([
        {"params": old_params, "lr": lr_old, "weight_decay": 1e-4},
        {"params": new_params, "lr": lr_new, "weight_decay": 1e-4},
    ])
    total_updates = epochs * len(train_items)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_updates, warmup_updates))
    rng = random.Random(seed)
    log_path = LOG_DIR / f"{tag}_train.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    best_ckpt = CKPT_DIR / f"{tag}_best.pt"
    global_step = 0
    t_start = time.perf_counter()
    cd_grad_seen = False

    with open(log_path, "w") as lf:
        def emit(rec):
            lf.write(json.dumps(rec) + "\n"); lf.flush()
            print(f"[{tag}] {json.dumps(rec)}", flush=True)

        for ep in range(1, epochs + 1):
            order = list(range(len(train_items)))
            rng.shuffle(order)
            model.train()
            for prefix in model.localization_parameter_prefixes:
                model.get_submodule(prefix.rstrip(".")).eval()
            backend.base.eval()
            apply_cfg(model, cfg)
            ep_loss, ep_rho, ep_res = [], [], []
            ep_rd = ep_ce = oom_cnt = 0
            for idx in order:
                item = train_items[idx]
                rgb, m0, gt = read_sample(item)
                if not m0.any():
                    continue
                forced = compute_forced_defer_keys(m0, gt, rng, prob=force_prob, max_k=force_max_k)
                model.refiner._train_forced_defer_keys = forced
                pred = losses = None
                try:
                    pred = model.forward(rgb, m0)
                    c = refinement_counters(pred["refinement"])
                    ep_rd += c["root_D"]; ep_ce += c["child_encodes"]
                    losses = joint_loss(pred, m0, gt, cfg)
                    if not bool(torch.isfinite(losses["total"]).all()):
                        raise RuntimeError(f"Nonfinite loss on {item['id']}")
                    if not losses["total"].requires_grad:
                        continue
                    opt.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    for n, p in model.named_parameters():
                        if n.startswith(model.localization_parameter_prefixes) and p.grad is not None:
                            raise RuntimeError(f"Frozen locator got grad: {n}")
                    gnorm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0, error_if_nonfinite=True))
                    g_cd = sum(p.grad.detach().norm().item() for p in cd_params if p.grad is not None)
                    if g_cd > 0:
                        cd_grad_seen = True
                    opt.step(); sched.step()
                    global_step += 1
                    lv = float(losses["total"].detach())
                    rl = float(losses["residual_risk_loss"].detach())
                    r2 = float(losses["child_residual_l2"].detach())
                    ep_loss.append(lv); ep_rho.append(rl); ep_res.append(r2)
                    if global_step <= 10 or global_step % 150 == 0:
                        emit({
                            "type": "update", "ep": ep, "step": global_step, "id": item["id"],
                            "loss": round(lv, 4), "rho_loss": round(rl, 4), "res_l2": round(r2, 5),
                            "grad_norm": round(gnorm, 4), "grad_cd": round(g_cd, 5), "cd_grad_seen": cd_grad_seen,
                            "root_D": c["root_D"], "child_enc": c["child_encodes"],
                            "elapsed_s": round(time.perf_counter() - t_start, 1),
                        })
                except torch.OutOfMemoryError:
                    oom_cnt += 1
                    emit({"type": "oom_skip", "ep": ep, "step": global_step, "id": item["id"]})
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                finally:
                    model.release_rollout()
                    del pred, losses

            for n, exp in loc_snap.items():
                if not torch.equal(dict(model.named_parameters())[n].detach().cpu(), exp):
                    raise RuntimeError(f"Phase A drifted: {n}")

            val_sum = eval_split(model, val_items, cfg, variant="Full", rem_bias=val_rem_bias)
            improved = val_sum["final_iou"] > best_iou
            if improved:
                best_iou = val_sum["final_iou"]
                save_ckpt(best_ckpt, model, cfg, tau_add, tau_rem, ep, global_step, val_sum)
            save_ckpt(CKPT_DIR / f"{tag}_last.pt", model, cfg, tau_add, tau_rem, ep, global_step, val_sum)
            emit({
                "type": "epoch", "ep": ep, "step": global_step,
                "train_loss": round(float(np.mean(ep_loss)), 4) if ep_loss else None,
                "train_rho_loss": round(float(np.mean(ep_rho)), 4) if ep_rho else None,
                "train_res_l2": round(float(np.mean(ep_res)), 5) if ep_res else None,
                "train_root_D": ep_rd, "train_child_enc": ep_ce, "oom_cnt": oom_cnt, "cd_grad_seen": cd_grad_seen,
                "val_iou": round(val_sum["final_iou"], 6),
                "val_d_iou_pp": round(val_sum["delta_iou_pp"], 4),
                "val_d_biou_pp": round(val_sum["delta_biou_pp"], 4),
                "val_deg": round(val_sum["deg"], 4),
                "val_root_D": val_sum["process_counters"]["root_D"],
                "val_child_enc": val_sum["process_counters"]["child_encodes"],
                "val_rho_def": val_sum["rho_deferred"]["mean"] if val_sum["rho_deferred"] else None,
                "val_rho_nodef": val_sum["rho_non_deferred"]["mean"] if val_sum["rho_non_deferred"] else None,
                "best": improved, "elapsed_s": round(time.perf_counter() - t_start, 1),
            })
    return best_ckpt
