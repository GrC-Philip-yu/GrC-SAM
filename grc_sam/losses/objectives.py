"""Original half-direction BCE and Final Native Mask losses, after prediction."""
import numpy as np
import torch
from torch.nn import functional as F
from grc_sam.utils.descriptor import root_error_targets


def locator_loss(prediction, targets):
    device = prediction['add_logits'].device
    add = torch.as_tensor(targets['target_add'], device=device, dtype=torch.float32)
    remove = torch.as_tensor(targets['target_remove'], device=device, dtype=torch.float32)
    la = F.binary_cross_entropy_with_logits(prediction['add_logits'], add)
    lr = F.binary_cross_entropy_with_logits(prediction['remove_logits'], remove)
    return {'locator': .5*(la+lr), 'locator_add': la, 'locator_remove': lr}


def soft_repair_mask(result):
    """Training-only R posterior; hard state and A/D output are never modified."""
    hard=torch.as_tensor(result['mask'].copy(),device=result['mask_st'].device).float().reshape(-1)
    records={r['grain']:r for r in result['evidence_records']}
    if len(records)!=len(result['evidence_records']):raise ValueError('Duplicate Evidence identity')
    indices=[];values=[]
    for event in result['trace']:
        if event['action']!='R':continue
        record=records[event['grain']];ids=record['indices']
        H,W=result['mask'].shape
        bounds=event.get('owner_bounds')
        if not bounds or len(bounds)!=4:raise ValueError('Native R Owner bounds required')
        y0,y1,x0,x1=bounds
        if not (0<=y0<y1<=H and 0<=x0<x1<=W):raise ValueError('Invalid Native R Owner bounds')
        expected=(torch.arange(y0,y1,device=ids.device)[:,None]*W+torch.arange(x0,x1,device=ids.device)[None,:]).reshape(-1)
        if not torch.equal(ids,expected):raise ValueError('Soft-mask indices do not match Native R Owner')
        current=record['current_mask'].float()
        action=record.get('action_st')
        if action is None or action.shape!=(3,) or float(action[1].detach())!=1.:
            raise ValueError('Real R action ST required by soft-mask training contract')
        a=record['add_logits'].sigmoid();r=record['remove_logits'].sigmoid()
        posterior=(1-current)*a+current*(1-r)
        soft=current+action[1]*(posterior-current)
        indices.append(ids);values.append(soft)
    if not indices:return hard.reshape_as(result['mask_st'])
    ids=torch.cat(indices);soft=torch.cat(values)
    if ids.dtype!=torch.long or len(ids)!=len(torch.unique(ids)) or bool((ids<0).any()) or bool((ids>=len(hard)).any()):
        raise ValueError('Nonunique or invalid soft-mask Native Owner indices')
    if not torch.isfinite(soft).all() or bool(((soft.detach()<0)|(soft.detach()>1)).any()):
        raise ValueError('Invalid soft training posterior')
    return hard.scatter(0,ids,soft).reshape_as(result['mask_st'])


def refinement_loss(result, gt, cfg):
    hard_st = result['mask_st'].reshape(-1)
    y = torch.as_tensor(np.asarray(gt).copy(), device=hard_st.device, dtype=torch.bool).reshape(-1)
    if not torch.equal(hard_st.detach().cpu(), torch.as_tensor(result['mask'].copy()).float().reshape(-1)):
        raise ValueError('Final hard/ST mismatch')
    mode=cfg.get('training_mask_contract','hard_st_legacy')
    if mode not in ('hard_st_legacy','soft_r_owner'):raise ValueError('Unknown Mask training contract')
    mask=(soft_repair_mask(result).reshape(-1) if mode=='soft_r_owner' else hard_st)
    # Precompute 3px GT boundary band on GPU for boundary-aware t>=1 child supervision
    H, W = result['mask'].shape
    gt_f = y.view(1, 1, H, W).float()
    dil = F.max_pool2d(gt_f, kernel_size=7, stride=1, padding=3)
    ero = -F.max_pool2d(-gt_f, kernel_size=7, stride=1, padding=3)
    gt_bd = (dil - ero).reshape(-1) > 0.5
    bd_bonus = float(cfg.get('child_boundary_loss_bonus', 2.0))

    # No sum()*0 graph anchor: absent directions must not acquire dummy paths.
    zero = mask.new_tensor(0.)
    terms = {'ADD': [], 'REMOVE': []}
    weights = {'ADD': [], 'REMOVE': []}
    res_terms = []
    stage0_by_key = {}
    children_by_parent = {}
    for record in result['evidence_records']:
        st = int(record.get('stage', 0))
        if st == 0:
            stage0_by_key[record['grain']] = record
        elif st == 1 and record.get('parent_key') is not None:
            children_by_parent.setdefault(record['parent_key'], []).append(record)
        local = y[record['indices']]
        mt = record['current_mask']
        if st > 0 and bd_bonus > 0.0:
            pw = 1.0 + bd_bonus * gt_bd[record['indices']].float()
        else:
            pw = None
        for direction, logits, target, support in (
            ('ADD', record['add_logits'], local, ~mt),
            ('REMOVE', record['remove_logits'], ~local, mt)):
            n = int(support.sum())
            if n:
                bce_px = F.binary_cross_entropy_with_logits(logits[support], target[support].float(), reduction='none')
                if pw is not None:
                    w_px = pw[support]
                    terms[direction].append((bce_px * w_px).sum())
                    weights[direction].append(w_px.sum())
                else:
                    terms[direction].append(bce_px.sum())
                    weights[direction].append(bce_px.new_tensor(float(n)))
        if st > 0 and record.get('delta_add_logits') is not None and record.get('delta_remove_logits') is not None:
            res_terms.append(0.5 * (record['delta_add_logits'].pow(2).mean() + record['delta_remove_logits'].pow(2).mean()))

    losses = {
        d: torch.stack(terms[d]).sum() / torch.stack(weights[d]).sum().clamp_min(1e-6) if terms[d] else zero
        for d in terms
    }
    evidence = .5*(losses['ADD']+losses['REMOVE'])

    # Parent-anchored refinement: child residual L2 regularization (prevents jitter in low-gain regions)
    res_l2 = torch.stack(res_terms).mean() if res_terms else zero
    res_l2_w = float(cfg.get('child_residual_l2_weight', 0.01))

    # Parent-anchored refinement: self-supervised residual-risk ratio loss L_rho
    rho_terms = []
    for pkey, childs in children_by_parent.items():
        pr = stage0_by_key.get(pkey)
        if pr is None or pr.get('residual_risk_ratio') is None:
            continue
        with torch.no_grad():
            def _grain_mean_bce(rec):
                loc = y[rec['indices']]
                mt_r = rec['current_mask']
                s_sum = 0.0; s_cnt = 0
                for lg, tg, sp in (
                    (rec['add_logits'].detach(), loc, ~mt_r),
                    (rec['remove_logits'].detach(), ~loc, mt_r),
                ):
                    cnt = int(sp.sum())
                    if cnt:
                        s_sum = s_sum + float(F.binary_cross_entropy_with_logits(lg[sp], tg[sp].float(), reduction='sum'))
                        s_cnt += cnt
                return s_sum, s_cnt
            p_sum, p_cnt = _grain_mean_bce(pr)
            if p_cnt == 0:
                continue
            ell_p = p_sum / p_cnt
            c_sum = 0.0; c_cnt = 0
            for ch in childs:
                cs, cc = _grain_mean_bce(ch)
                c_sum += cs; c_cnt += cc
            if c_cnt == 0:
                continue
            ell_c = c_sum / c_cnt
            rho_target = pr['residual_risk_ratio'].new_tensor(max(0.0, min(1.0, ell_c / (ell_p + 1e-6))))
        rho_terms.append(F.smooth_l1_loss(pr['residual_risk_ratio'], rho_target))
    rho_loss = torch.stack(rho_terms).mean() if rho_terms else zero
    rho_w = float(cfg.get('residual_risk_loss_weight', 0.5))
    counts = {d: int(round(float(torch.stack(weights[d]).sum().detach()))) if weights[d] else 0 for d in terms}
    eps = cfg['loss_probability_epsilon']
    probability = eps+(1-2*eps)*mask
    bce = F.binary_cross_entropy(probability, y.float())
    dice = 1-(2*(mask*y).sum()+eps)/(mask.sum()+y.sum()+eps)
    hard_probability=eps+(1-2*eps)*hard_st.detach()
    hard_bce=F.binary_cross_entropy(hard_probability,y.float())
    hard_dice=1-(2*(hard_st.detach()*y).sum()+eps)/(hard_st.detach().sum()+y.sum()+eps)
    return {'evidence': evidence, 'evidence_add': losses['ADD'], 'evidence_remove': losses['REMOVE'],
            'final_mask': bce+dice, 'mask_bce': bce, 'mask_dice': dice,
            'hard_mask_bce_diagnostic':hard_bce,'hard_mask_dice_diagnostic':hard_dice,
            'residual_risk_loss': rho_loss, 'residual_risk_weighted': rho_w * rho_loss,
            'child_residual_l2': res_l2, 'child_residual_l2_weighted': res_l2_w * res_l2,
            'add_support': counts['ADD'], 'remove_support': counts['REMOVE']}


def joint_loss(prediction, m0, gt, cfg):
    targets = root_error_targets(m0, np.asarray(gt, dtype=bool))
    if cfg.get('freeze_locator_in_phase_b') is True:
        with torch.no_grad():losses = locator_loss(prediction['locator'], targets)
    else:losses = locator_loss(prediction['locator'], targets)
    losses.update(refinement_loss(prediction['refinement'], gt, cfg))
    losses['total'] = (
        losses['evidence']
        + losses['final_mask']
        + losses['residual_risk_weighted']
        + losses['child_residual_l2_weighted']
    )
    if cfg.get('freeze_locator_in_phase_b') is not True:
        losses['total'] = losses['locator']+losses['total']
    return losses
