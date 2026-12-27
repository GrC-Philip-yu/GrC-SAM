"""Round-frozen evidence, private mask assembly and one atomic state publication."""
from dataclasses import dataclass,field,replace
import math
import numpy as np
import torch
from grc_sam.models.memory_state import Delta,validate,sparse_mask_patch,assemble_final
from grc_sam.models.native_state import dense_edit,digest
from grc_sam.utils.spatial import root_window,child_window,centers,sample,warp,inside,area_project,intersects
from grc_sam.models.backbone import fine_batch_context


def defer_work(cfg,backend,depth):
    if depth>=cfg['max_depth']:return 0.,'LEAF_NO_DEFER'
    profile=cfg.get('defer_work_cost')
    if not isinstance(profile,dict) or not profile.get('unit'):
        raise ValueError('Explicit compute-work unit, scale and depth profile required; legacy seconds are not work units')
    if profile.get('fixture_only'):
        if not getattr(backend,'synthetic_fixture',False) or backend.device.type!='cpu':
            raise PermissionError('Synthetic work values are CPU fixture-only')
    elif profile.get('calibrated') is not True or not profile.get('binding'):
        raise ValueError('Production compute-work profile must have a verified unit/binding')
    scale=profile.get('scale')
    if not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<=0:raise ValueError('Invalid work risk scale')
    child=profile.get('per_child_by_depth',{}).get(str(depth+1))
    if not isinstance(child,dict) or set(child)!={'encoder','fine_evidence_s16'}:
        raise ValueError('Child work requires encoder and fine_evidence_s16 only; conditional Delta is not prepaid')
    if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in child.values()) or sum(child.values())<=0:
        raise ValueError('Invalid Child compute work')
    return 4*(child['encoder']+child['fine_evidence_s16']),profile['unit']


@dataclass
class Session:
    identity:str
    rgb:object
    m0:object
    frame:object
    g0:object
    atomic:object
    base_feature:object
    base_position:object
    initial:object
    image:object
    order:list
    records:list=field(default_factory=list)
    crops:list=field(default_factory=list)
    batches:list=field(default_factory=list)
    rounds:list=field(default_factory=list)
    writes:int=0
    reads:int=0
    skipped_terminal_writes:int=0
    parent_evidence:dict=field(default_factory=dict)


@dataclass
class Task:
    session:object
    view:object
    grain:object
    frame:object
    window:object
    crop_seconds:float=0.
    empty:bool=False
    ev:object=None
    indices:object=None
    add:object=None
    remove:object=None
    read:dict=field(default_factory=dict)
    cost:object=None
    action:object=None
    action_st:object=None
    prepared:object=None
    shell:object=None

    @property
    def key(self):return (self.session.identity,self.view.round_id,self.grain.key)


def activate(refiner,s):
    refiner.base_feature=s.base_feature;refiner.base_position=s.base_position
    refiner.global_frame=s.frame;refiner.native_shape=s.m0.shape


def run_sessions(refiner,sessions):
    from grc_sam.models.read_view import RoundReadView
    from grc_sam.models.scheduler import DependencyScheduler
    # One compute window at a time, without advancing the round's read state.
    scheduler=DependencyScheduler();chunk=int(refiner.cfg.get('evaluation_fine_chunk_size',16))
    if chunk is not None and (type(chunk) is not int or chunk<=0):raise ValueError('Positive compute chunk or null required')
    while any(s.order for s in sessions):
        tasks=[];stages=[]
        for s in sessions:
            if not s.order:continue
            activate(refiner,s)
            entry,private,tx,ledger=s.atomic.begin(s.identity+':round:'+str(len(s.rounds)),s.order)
            view=RoundReadView.capture(s.identity,len(s.rounds),entry[0][0],ledger,refiner)
            stages.append((s,entry,private,tx,view))
            for g in s.order:
                if not view.snapshot.owner.count(g):
                    tasks.append(Task(s,view,g,s.frame,None,empty=True));continue
                win=root_window(view.snapshot.owner,g,refiner.cfg) if g.stage==0 else child_window(view.snapshot.owner,g,refiner.cfg)
                # Packing uses global device/dtype; Child encoding is deferred.
                tasks.append(Task(s,view,g,s.frame,win))
        # No private transaction is advanced until every ready task has its evidence.
        for group in scheduler.groups([t for t in tasks if not t.empty],chunk):
            q=[];k=[];qp=[];kp=[];details=[]
            stage=group[0].grain.stage
            child_patches=[];child_enc_seconds=0.
            for t in group:
                activate(refiner,t.session);t.view.assert_unchanged(refiner)
                if t.grain.stage>0:
                    # Lightweight native-resolution Child path: reuse full-image F_G/F_L (ZERO Hiera re-encodes!)
                    t.frame=t.session.frame
                    cpatch=refiner.child_detail_patch(t.view.snapshot,t.view.ledger,t.grain,t.session.image,t.session.initial)
                    child_patches.append(cpatch)
                    t.crop_seconds=0.
                    t.session.crops.append(dict(grain=t.grain.key,round_id=t.view.round_id,
                        encoder_type='native_child_detail_64',hiera_reencode=False))
                values,detail=refiner.memory_inputs(t.frame,t.view.snapshot,t.view.ledger,t.grain,t.window)
                a,b,c,d=values;q.append(a);k.append(b);qp.append(c);kp.append(d);details.append(detail)
            start=refiner.clock();side=group[0].window.side
            context=fine_batch_context(refiner.backend,torch.cat(q,1),torch.cat(k,1),torch.cat(qp,1),torch.cat(kp,1),
                refiner.memory_context,side=side,stage=stage)
            child_detail=None
            if child_patches:
                ct0=refiner.clock()
                child_detail=refiner.evidence.child_detail_encoder(torch.cat(child_patches,0))
                child_enc_seconds=refiner.clock()-ct0
            seconds=refiner.clock()-start
            inputs=[];g0=[];local_context=[];observations=[];parent_adds=[];parent_rems=[];parent_chains=[]
            for i,t in enumerate(group):
                activate(refiner,t.session)
                tokens,ctx,obs=refiner.observation_inputs(t.frame,t.view.snapshot,t.view.ledger,t.grain,t.window,
                    context[i:i+1],t.session.image,t.session.initial)
                inputs.append(tokens);local_context.append(ctx);g0.append(t.session.g0);observations.append(obs)
                g=t.grain
                if g.stage>0:
                    pkey=f'{g.stage-1}:{(g.y//(2*g.size))*2*g.size}:{(g.x//(2*g.size))*2*g.size}:{2*g.size}'
                    pev=t.session.parent_evidence.get(pkey)
                    if pev is None:
                        raise RuntimeError(f'Missing parent_evidence for child {g.key} (parent {pkey})')
                    parent_adds.append(sample(pev['raw_add_logits'],pev['bounds'],obs['yy'],obs['xx']))
                    parent_rems.append(sample(pev['raw_remove_logits'],pev['bounds'],obs['yy'],obs['xx']))
                    parent_chains.append((pkey,pev['chain']))
                else:
                    parent_chains.append((None,()))
                t.read=dict(details[i],read_seconds=seconds if len(group)==1 else None,batch_read_seconds=seconds,
                    read_batch_size=len(group),read_timing_attribution='BATCH_TOTAL_NOT_DIVIDED',round_id=t.view.round_id,
                    read_native_version=t.view.snapshot.version,read_signature=t.view.snapshot.signature,
                    child_encoder_batch_seconds=(child_enc_seconds if i==0 else 0.) if child_patches else 0.)
            p_add_cat=torch.cat(parent_adds,0) if parent_adds else None
            p_rem_cat=torch.cat(parent_rems,0) if parent_rems else None
            output=refiner.evidence(
                torch.cat(inputs),torch.cat(g0),torch.cat(local_context),
                child_detail=child_detail,stage=stage,
                parent_add=p_add_cat,parent_remove=p_rem_cat,
            )
            record=dict(batch_size=len(group),side=side,stage=group[0].grain.stage,task_ids=[list(t.key) for t in group],seconds=seconds)
            for i,t in enumerate(group):
                t.view.assert_unchanged(refiner)
                ev={}
                for name,value in output.items():
                    if value is None:
                        ev[name]=None
                    elif value.ndim>=1 and value.shape[0]==len(group):
                        ev[name]=value[i:i+1]
                    else:
                        ev[name]=value
                ev.update(observations[i])
                pkey,pchain=parent_chains[i]
                ev['parent_key']=pkey
                ev['parent_chain']=pchain
                t.ev=ev
                t.indices=ev['indices']
                ny,nx=ev['native_y'],ev['native_x']
                if pchain and ev.get('delta_add_logits') is not None:
                    # Exact parent-anchored evaluation at native resolution (guaranteed zero resampling drift vs B2!)
                    base_a=None;base_r=None
                    for cb,ca,cr in pchain:
                        sa=sample(ca,cb,ny,nx).reshape(-1)
                        sr=sample(cr,cb,ny,nx).reshape(-1)
                        base_a=sa if base_a is None else base_a+sa
                        base_r=sr if base_r is None else base_r+sr
                    res_a=sample(ev['delta_add_logits'],ev['bounds'],ny,nx).reshape(-1)
                    res_r=sample(ev['delta_remove_logits'],ev['bounds'],ny,nx).reshape(-1)
                    # Apply external logit bias (e.g., rem_bias) EXACTLY ONCE
                    bias_a=sample(ev['add_logits']-ev['raw_add_logits'],ev['bounds'],ny,nx).reshape(-1)
                    bias_r=sample(ev['remove_logits']-ev['raw_remove_logits'],ev['bounds'],ny,nx).reshape(-1)
                    t.add=base_a+res_a+bias_a
                    t.remove=base_r+res_r+bias_r
                else:
                    t.add=sample(ev['add_logits'],ev['bounds'],ny,nx).reshape(-1)
                    t.remove=sample(ev['remove_logits'],ev['bounds'],ny,nx).reshape(-1)
                t.session.reads+=1
                # Evidence/autograd survive; the complete Child frame need not.
                t.frame=None
            for s in {id(t.session):t.session for t in group}.values():s.batches.append(record)
        for s,entry,private,tx,view in stages:
            activate(refiner,s);view.assert_unchanged(refiner)
            own=[t for t in tasks if t.session is s]
            for t in own:
                g=t.grain
                if t.empty:t.action='A'
                else:
                    ids=torch.as_tensor(t.indices.copy(),device=t.add.device,dtype=torch.long)
                    current=torch.as_tensor(view.snapshot.m.ravel()[t.indices].copy(),device=t.add.device)
                    rho_i=t.ev['residual_risk_ratio'].reshape(-1)[0]
                    s.records.append(dict(indices=ids,add_logits=t.add,remove_logits=t.remove,p_add=t.add.sigmoid(),p_remove=t.remove.sigmoid(),
                        current_mask=current,grain=g.key,parent_key=t.ev['parent_key'],stage=g.stage,
                        round_id=view.round_id,read_native_version=view.snapshot.version,
                        residual_risk_ratio=rho_i,
                        delta_add_logits=t.ev.get('delta_add_logits'),
                        delta_remove_logits=t.ev.get('delta_remove_logits')))
                    work,unit=defer_work(refiner.cfg,refiner.backend,g.stage)
                    t.cost=refiner.costs(t.add.sigmoid(),t.remove.sigmoid(),current,s.m0.size,work,residual_risk_ratio=rho_i)
                    t.cost.update(work_units=work,work_unit=unit,residual_risk_ratio=float(rho_i.detach()))
                    feasible=dict(A=True,R=bool(t.cost['flip'].any()),D=g.stage<refiner.cfg['max_depth'])
                    t.action,t.action_st=refiner.choose(t.cost,feasible)
                    forced=getattr(refiner,'_train_forced_defer_keys',None)
                    if refiner.training and forced and g.stage==0 and feasible['D'] and g.key in forced:
                        t.action='D'
                        # Soft straight-through anchor keeping action_st valid without blocking gradients
                        t.action_st=t.action_st.detach()*0.+t.action_st.new_tensor([0.,0.,1.])
                    s.records[-1]['action_st']=t.action_st
                    if t.action=='D':
                        if t.ev['parent_chain'] and t.ev.get('delta_add_logits') is not None:
                            new_chain=t.ev['parent_chain']+((t.ev['bounds'],t.ev['delta_add_logits'].detach(),t.ev['delta_remove_logits'].detach()),)
                        else:
                            new_chain=((t.ev['bounds'],t.ev['raw_add_logits'].detach(),t.ev['raw_remove_logits'].detach()),)
                        s.parent_evidence[g.key]=dict(
                            bounds=t.ev['bounds'],
                            raw_add_logits=t.ev['raw_add_logits'].detach(),
                            raw_remove_logits=t.ev['raw_remove_logits'].detach(),
                            chain=new_chain,
                        )
                before=tx.current
                # Owner disjointness preserves the frozen proposal's source pixels.
                indices=before.owner.indices(g)
                if not np.array_equal(before.m.ravel()[indices],view.snapshot.m.ravel()[indices]):raise ValueError('Overlapping round proposals')
                edit=dense_edit(before,g,t.cost['add'].detach().cpu().numpy(),t.cost['remove'].detach().cpu().numpy(),tx.branch) if t.action=='R' else None
                t.prepared=tx.prepare(g,t.action,edit);tx.accept_prepared(t.prepared)
            # All R masks are now assembled, still private. Evidence is already fixed.
            shells=[]
            for t in own:
                if t.action!='R':continue
                bounds=view.snapshot.owner.bounds(t.grain);idx=t.indices
                ids=torch.as_tensor(idx.copy(),device=t.add.device,dtype=torch.long)
                old=torch.as_tensor(view.snapshot.m.ravel()[idx].copy(),device=ids.device).float()
                hard=torch.as_tensor((private_mask(t.prepared).ravel()[idx].astype(np.float32)-view.snapshot.m.ravel()[idx]).copy(),device=ids.device)
                surrogate=t.action_st[1]*(1-2*old)*(t.cost['flip'].float()+t.cost['wrong']-t.cost['wrong'].detach())
                st=hard+(surrogate-surrogate.detach());h,w=bounds[1]-bounds[0],bounds[3]-bounds[2]
                if any(intersects(bounds,d.bounds) for d in view.ledger.deltas+tuple(shells)):raise ValueError('Overlapping Native R Owners')
                t.shell=Delta(bounds,ids,st.reshape(1,1,h,w),hard.reshape(1,1,h,w),None,t.grain.key,view.ledger.memory_version+len(shells)+1)
                shells.append(t.shell)
            count=len(shells)
            provisional=replace(view.ledger,decision_step=tx.current.version,mask_digest=digest(tx.current.z),
                mask_version=view.ledger.mask_version+count,memory_version=view.ledger.memory_version+count,deltas=view.ledger.deltas+tuple(shells))
            stages_data=dict(final_mask=tx.current,provisional=provisional,tasks=own,view=view)
            terminal_policy=refiner.cfg.get('terminal_memory_policy','preserve')
            if terminal_policy not in ('preserve','mask_only_after_last_round'):
                raise ValueError('Unknown terminal Memory policy')
            stages_data['skip_terminal_features']=(terminal_policy=='mask_only_after_last_round'
                and not any(t.action=='D' for t in own))
            s._round_commit=(entry,private,tx,stages_data)
        writes=[t for t in tasks if t.shell is not None and not t.session._round_commit[3]['skip_terminal_features']]
        for start in range(0,len(writes),chunk or max(1,len(writes))):
            group=writes[start:start+(chunk or len(writes))];xs=[];supports=[]
            for t in group:
                s=t.session;activate(refiner,s);_,_,_,commit=s._round_commit;ev=t.ev
                post=sparse_mask_patch(commit['final_mask'],commit['provisional'],ev['bounds'],ev['yy'],ev['xx'],t.add.device)
                edit=warp(t.shell.st,t.shell.bounds,ev['yy'],ev['xx'])
                support=inside(t.shell.bounds,ev['yy'],ev['xx']).to(post.dtype)
                xs.append(torch.cat((ev['fused'],ev['p_add'],ev['p_remove'],post,ev['m0'],edit,support),1));supports.append(support)
            encoded=refiner.local_delta_encoder(torch.cat(xs))
            for i,t in enumerate(group):
                h,w=t.shell.st.shape[-2:];yy,xx=centers(t.shell.bounds,h,w,t.add.device)
                feature=sample(encoded[i:i+1]*supports[i],t.ev['bounds'],yy,xx)
                if not torch.isfinite(feature).all():raise ValueError('Nonfinite round Delta')
                t.shell=replace(t.shell,feature=feature);t.session.writes+=1
        for s,entry,private,tx,view in stages:
            activate(refiner,s);own=s._round_commit[3]['tasks'];deltas=[t.shell for t in own if t.shell is not None]
            sums=view.ledger.summary_sum;weights=view.ledger.summary_weight
            terminal_only=s._round_commit[3]['skip_terminal_features']
            for d in deltas:
                if terminal_only:
                    s.skipped_terminal_writes+=1
                else:
                    add,weight=area_project(d.feature,d.bounds,s.m0.shape);sums=sums+add;weights=weights+weight
            ledger=replace(s._round_commit[3]['provisional'],deltas=view.ledger.deltas+tuple(deltas),summary_sum=sums,summary_weight=weights)
            events=[];version=view.ledger.memory_version
            for i,t in enumerate(own):
                previous=version;version+=int(t.action=='R')
                events.append(refiner.round_event(t,view.ledger.decision_step+i+1,previous,version,ledger.memory_version))
            ledger=replace(ledger,history=view.ledger.history+tuple(events),
                materialization='terminal_mask_only' if terminal_only else 'complete')
            # Native publication independently verifies the next frontier. Its
            # committed snapshot, not the private active list, validates finality.
            if not terminal_only:validate(tx.current,ledger)
            s.order=list(s.atomic.publish(entry,private,tx,ledger))
            s.rounds.append(dict(round_id=view.round_id,read_native_version=view.snapshot.version,read_memory_version=view.ledger.memory_version,
                published_native_version=s.atomic.bundle[0][0].version,published_memory_version=ledger.memory_version,
                grains=[t.grain.key for t in own],actions=[t.action for t in own],children=[g.key for g in s.order]))
            del s._round_commit
        refiner.last_progress=dict(active_instances=len(sessions),decisions_completed=sum(s.atomic.bundle[1].decision_step for s in sessions))
    results=[]
    for s in sessions:
        snapshot=s.atomic.bundle[0][0];ledger=s.atomic.bundle[1];validate(snapshot,ledger)
        results.append(dict(mask=snapshot.m,logits=snapshot.z,mask_st=assemble_final(snapshot,ledger,s.base_feature.device),
            evidence_records=s.records,trace=[dict(e,grain=e['grain_key'],reason='EMPTY_OWNER_TERMINAL_NOOP' if not e['owner_count'] else 'MINIMUM_CONDITIONAL_RISK',
                D_crop_calls=len(e['child_keys']),D_actual_encoder_seconds=e['crop_encoder_seconds']) for e in ledger.history],
            history=ledger.history,ledger=s.atomic.bundle[0][1],local_ledger=ledger,crop_metadata=s.crops,
            memory_calls=dict(base_encoder=1,delta_encoder=s.writes,attention=s.reads,primitive_benchmarks=0,
                attention_batches=len(s.batches)),G0_fixed=True,GT_in_decision=False,Native_production_commit=False,
            scope='ROUNDWISE_ROOT_FRONTIER',full_ST_assemblies=1,encoder_calls_instance=1+len(s.crops),
            formal_stage_publications=len(s.rounds),rounds=s.rounds,batch_records=s.batches,
            work_accounting=dict(defer_scope='NEXT_ROUND_REQUIRED_CHILD_ENCODER_AND_FINE_EVIDENCE',
                conditional_delta_encoded_records=s.writes,conditional_delta_prepaid_in_D=False,
                skipped_terminal_feature_encodes=s.skipped_terminal_writes,
                logical_delta_records=len(ledger.deltas),terminal_memory_materialization=ledger.materialization,
                conditional_delta_work_units=None,work_units_status='NOT_MEASURED'),
            execution_semantics='ROUNDWISE_SNAPSHOT_COMMIT',source=refiner.cfg['version']))
    return results


def private_mask(prepared):return prepared[4].m
