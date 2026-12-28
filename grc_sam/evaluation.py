import copy,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from grc_sam.losses import joint_loss
from grc_sam.utils.runtime import *
CHILD_GFLOPS_MEASURED=3.87211264
SINGLE_PASS_FROZEN_GFLOPS=1896.7
@torch.no_grad()
def eval_split(model, items, cfg, *, rem_bias=0.0, variant="Full", hook_name=None,
               b3_threshold=0.58, max_pass_seconds=1500.0, return_rows=False,
               export_dir=None, export_limit_traces=None):
    """Unified evaluator supporting GrC-SAM2 Full, B2, B3, A1-A9 hooks, B-PSR, Net ADD/REM, and optional mask/trace export."""
    model.eval()
    model.refiner._train_forced_defer_keys = None
    eval_cfg = copy.deepcopy(cfg)
    if variant == "B2" or hook_name == "A2":
        eval_cfg["max_depth"] = 0
    if hook_name == "A9":
        eval_cfg["use_residual_defer_risk"] = False
    apply_cfg(model, eval_cfg)

    restores = []
    if rem_bias != 0.0 and hook_name != "A1":
        orig_ev = wrap_evidence_bias(model.refiner.evidence, 0.0, rem_bias)
        restores.append(("ev_fwd", model.refiner.evidence, "forward", orig_ev))

    def _zero_wrap(mod, attr="forward"):
        orig = getattr(mod, attr)
        def zf(*args, **kwargs):
            return torch.zeros_like(orig(*args, **kwargs))
        setattr(mod, attr, zf)
        restores.append((attr, mod, attr, orig))

    if hook_name == "A3":
        _zero_wrap(model.refiner.local_delta_encoder)
    elif hook_name == "A4":
        _zero_wrap(model.refiner.memory_context)
    elif hook_name == "A5":
        _zero_wrap(model.refiner.evidence.frequency)
    elif hook_name == "A6":
        _zero_wrap(model.refiner.evidence.guide)
    elif hook_name == "A7":
        _zero_wrap(model.refiner.evidence.child_detail_encoder)
    elif hook_name == "A8":
        orig_f = model.refiner.evidence.forward
        def no_parent(*args, **kwargs):
            kwargs["parent_add"] = None
            kwargs["parent_remove"] = None
            return orig_f(*args, **kwargs)
        model.refiner.evidence.forward = no_parent
        restores.append(("ev_nop", model.refiner.evidence, "forward", orig_f))

    orig_choose = model.refiner.choose
    if variant == "B3":
        def b3_choose(cost, feasible):
            if feasible.get("D"):
                p = cost["wrong"].clamp(1e-6, 1 - 1e-6)
                ent = -(p * p.log() + (1 - p) * (1 - p).log()).mean() / math.log(2.0)
                if float(ent) >= b3_threshold:
                    return "D", cost["risks"].new_tensor([0.0, 0.0, 1.0])
            return orig_choose(cost, {**feasible, "D": False})
        model.refiner.choose = b3_choose

    if export_dir is not None:
        export_dir = Path(export_dir)
        (export_dir / "masks").mkdir(parents=True, exist_ok=True)
        (export_dir / "traces").mkdir(parents=True, exist_ok=True)

    rows = []
    totals = dict(root_A=0, root_R=0, root_D=0, child_A=0, child_R=0, child_encodes=0, delta_encoder_calls=0)
    inter_i = union_i = inter_f = union_f = 0
    add_fix = add_brk = rem_fix = rem_brk = 0
    rho_def, rho_nodef = [], []
    oom_ids = []
    aborted = None
    t_start = time.perf_counter()
    model.backend.synchronize(); torch.cuda.reset_peak_memory_stats() if model.backend.device.type == "cuda" else None

    try:
        for idx, item in enumerate(items):
            if time.perf_counter() - t_start > max_pass_seconds:
                aborted = f"timeout at {idx}/{len(items)}"
                print(f"[EVAL GUARD] {variant}/{hook_name} {aborted}", flush=True)
                break
            rgb, m0, gt = read_sample(item)
            model.backend.synchronize()
            t0 = time.perf_counter()
            pred = ref = None
            try:
                pred = model.forward(rgb, m0)
                ref = pred["refinement"]
                final = (np.asarray(ref["mask"]) > 0).copy()
                c = refinement_counters(ref)
                act_map = {e["grain_key"]: e["action"] for e in ref["trace"] if e.get("depth", 0) == 0}
                for rec in ref["evidence_records"]:
                    if int(rec.get("stage", 0)) == 0 and rec.get("residual_risk_ratio") is not None:
                        rv = float(rec["residual_risk_ratio"].detach())
                        if act_map.get(rec["grain"]) == "D":
                            rho_def.append(rv)
                        else:
                            rho_nodef.append(rv)
                if export_dir is not None:
                    np.save(export_dir / "masks" / f"{item['id']}.npy", final.astype(np.uint8))
                    if export_limit_traces is None or c["root_D"] > 0 or idx < export_limit_traces:
                        tr_out = []
                        for e in ref["trace"]:
                            tr_out.append({
                                "grain_key": e["grain_key"],
                                "parent_key": e.get("parent_key"),
                                "depth": e.get("depth", 0),
                                "action": e["action"],
                                "owner_bounds": list(e["owner_bounds"]) if e.get("owner_bounds") else None,
                                "child_keys": list(e.get("child_keys", [])),
                                "conditional_risks": e.get("conditional_risks"),
                            })
                        write_json(export_dir / "traces" / f"{item['id']}.json", {
                            "id": item["id"], "shape": list(m0.shape), "counters": c, "trace": tr_out
                        })
            except torch.OutOfMemoryError:
                oom_ids.append(item["id"])
                torch.cuda.empty_cache()
                model.release_rollout()
                final = m0.copy()
                c = dict(root_A=0, root_R=0, root_D=0, child_A=0, child_R=0, child_encodes=0, delta_encoder_calls=0)
            finally:
                del pred, ref
                model.release_rollout()
            model.backend.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0

            i_iou = mask_iou(m0, gt); f_iou = mask_iou(final, gt)
            i_biou = boundary_iou(m0, gt); f_biou = boundary_iou(final, gt)
            inter_i += int((m0 & gt).sum()); union_i += int((m0 | gt).sum())
            inter_f += int((final & gt).sum()); union_f += int((final | gt).sum())
            added = final & ~m0; removed = m0 & ~final
            add_fix += int((added & gt).sum()); add_brk += int((added & ~gt).sum())
            rem_fix += int((removed & ~gt).sum()); rem_brk += int((removed & gt).sum())
            for k in totals:
                totals[k] += c[k]
            rows.append({
                "id": item["id"], "init_iou": i_iou, "final_iou": f_iou, "delta_iou": f_iou - i_iou,
                "init_biou": i_biou, "final_biou": f_biou, "delta_biou": f_biou - i_biou,
                "root_D": c["root_D"], "child_encodes": c["child_encodes"], "latency_ms": lat_ms,
                "est_e2e_gflops": SINGLE_PASS_FROZEN_GFLOPS + c["child_encodes"] * CHILD_GFLOPS_MEASURED,
            })
    finally:
        model.release_rollout()
        model.refiner.choose = orig_choose
        for _, obj, attr, orig in reversed(restores):
            setattr(obj, attr, orig)
        apply_cfg(model, cfg)

    n = len(rows)
    def _rs(a):
        if not a: return None
        x = np.asarray(a, dtype=np.float64)
        return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)), "std": float(x.std())}
    init_iou = float(np.mean([r["init_iou"] for r in rows])) if n else 0.0
    final_iou = float(np.mean([r["final_iou"] for r in rows])) if n else 0.0
    init_biou = float(np.mean([r["init_biou"] for r in rows])) if n else 0.0
    final_biou = float(np.mean([r["final_biou"] for r in rows])) if n else 0.0
    gf_arr = [r["est_e2e_gflops"] for r in rows] or [0.0]
    summary = {
        "variant": variant, "hook": hook_name, "lambda_cu": float(cfg["defer_work_cost"]["scale"]),
        "rem_bias": float(rem_bias if hook_name != "A1" else 0.0),
        "n": n, "n_expected": len(items), "aborted_reason": aborted, "oom_ids": oom_ids,
        "init_iou": init_iou, "final_iou": final_iou, "delta_iou_pp": (final_iou - init_iou) * 100.0,
        "init_micro_iou": inter_i / max(1, union_i), "final_micro_iou": inter_f / max(1, union_f),
        "delta_micro_iou_pp": (inter_f / max(1, union_f) - inter_i / max(1, union_i)) * 100.0,
        "init_biou": init_biou, "final_biou": final_biou, "delta_biou_pp": (final_biou - init_biou) * 100.0,
        "psr": sum(1 for r in rows if r["delta_iou"] > 1e-12) / max(1, n),
        "b_psr": sum(1 for r in rows if r["delta_biou"] > 1e-12) / max(1, n),
        "deg": sum(1 for r in rows if r["delta_iou"] < -1e-12) / max(1, n),
        "net_add_px": int(add_fix - add_brk), "net_rem_px": int(rem_fix - rem_brk),
        "defer_rate": totals["root_D"] / max(1, totals["root_A"] + totals["root_R"] + totals["root_D"]),
        "child_enc_per_defer": totals["child_encodes"] / max(1, totals["root_D"]),
        "avg_latency_ms": float(np.mean([r["latency_ms"] for r in rows])) if n else 0.0,
        "median_latency_ms": float(np.median([r["latency_ms"] for r in rows])) if n else 0.0,
        "mean_e2e_gflops": float(np.mean(gf_arr)),
        "p90_e2e_gflops": float(np.percentile(gf_arr, 90)),
        "peak_vram_mb": (float(torch.cuda.max_memory_allocated()) if model.backend.device.type == "cuda" else 0.0) / 1024**2,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "rho_deferred": _rs(rho_def), "rho_non_deferred": _rs(rho_nodef),
        "process_counters": totals,
    }
    return (summary, rows) if return_rows else summary

def find_woken_roots(m0, m1, omap, roots_list, k):
    add_roots = set(); untouched = []
    for rid in range(1024):
        idx = omap.indices(roots_list[rid])
        if idx.size == 0: continue
        b = m0.ravel()[idx].astype(bool); a = m1.ravel()[idx].astype(bool)
        added = int((a & ~b).sum()); rem = int((~a & b).sum())
        if added == 0 and rem == 0:
            if float(b.mean()) < 0.5: untouched.append(rid)
        elif added > rem:
            add_roots.add(rid)
    if not add_roots or not untouched:
        return ()
    woken = []
    for rid in untouched:
        r, c = divmod(rid, 32)
        nbrs = sum(1 for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < 32 and 0 <= c + dc < 32 and ((r + dr) * 32 + (c + dc)) in add_roots)
        if nbrs >= k: woken.append(rid)
    return tuple(sorted(woken))


@torch.no_grad()
def evaluate_neighbor_wake(model,items,cfg,k):
    from grc_sam.utils.geometry import OwnerMap,roots
    from grc_sam.models.router import Selection
    if k not in (1,2,3,4):raise ValueError('Neighbor count must be between one and four')
    rows=[];original_router=model.router
    original=wrap_evidence_bias(model.refiner.evidence,0.,cfg['rem_bias'])
    model.eval();apply_cfg(model,cfg)
    class WakeRouter:
        thresholds=original_router.thresholds
        def __init__(self,ids):self.ids=ids
        def __call__(self,a,r):return Selection(self.ids,self.ids,(),self.thresholds['ADD'],self.thresholds['REMOVE'])
    try:
        for item in items:
            rgb,m0,gt=read_sample(item)
            try:m1=np.asarray(model(rgb,m0)['refinement']['mask']).astype(bool).copy()
            finally:model.release_rollout()
            ids=find_woken_roots(m0,m1,OwnerMap(*m0.shape),roots(),k)
            final=m1;encodes=0
            if ids:
                model.router=WakeRouter(ids)
                try:
                    prediction=model(rgb,m1);final=np.asarray(prediction['refinement']['mask']).astype(bool).copy()
                    encodes=refinement_counters(prediction['refinement'])['child_encodes']
                finally:model.release_rollout();model.router=original_router
            rows.append(dict(id=item['id'],base_iou=mask_iou(m1,gt),wake_iou=mask_iou(final,gt),base_biou=boundary_iou(m1,gt),wake_biou=boundary_iou(final,gt),woken_roots=len(ids),extra_child_encodes=encodes))
    finally:model.refiner.evidence.forward=original;model.router=original_router;model.release_rollout()
    return dict(n=len(rows),neighbor_count=k,base_iou=float(np.mean([r['base_iou'] for r in rows])),wake_iou=float(np.mean([r['wake_iou'] for r in rows])),woken_roots=sum(r['woken_roots'] for r in rows)),rows
