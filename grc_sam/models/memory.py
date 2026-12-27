"""Core2 Local State-Memory local: native square attention, sparse ST and atomicity."""
from dataclasses import dataclass,replace
import hashlib
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from grc_sam.models.evidence_head import GlobalLocalEvidence
from grc_sam.models.delta_encoder import LocalMemoryDeltaEncoder
from grc_sam.models.memory_state import Ledger,Delta,AtomicState,validate,sparse_mask_patch,assemble_final
from grc_sam.models.native_state import new_state,dense_edit,digest
from grc_sam.utils.spatial import support_bounds,root_window,child_window,centers,sample,inside,warp,intersects,area_project


@dataclass
class PreparedInitialMemory:
    base_feature:torch.Tensor
    base_position:torch.Tensor
    frame:object
    native_shape:tuple
    identity:str
    initial_digest:str
    parameter_versions:tuple
    frame_versions:tuple
    memory_versions:tuple
    generation:int
    seconds:float
    consumed:bool=False
    raw_base_feature:torch.Tensor=None


class SequentialThreeWayMemory(nn.Module):
    def __init__(self,evidence,backend,cfg):
        super().__init__();self.evidence=evidence;self.backend=backend;self.cfg=cfg
        self.memory_context=nn.Conv2d(256,64,1);self.memory_metadata=nn.Linear(15,64)
        self.local_delta_encoder=LocalMemoryDeltaEncoder()
        alpha=cfg['summary_alpha_initial'];self.summary_alpha_logit=nn.Parameter(torch.tensor(math.log(alpha/(1-alpha))))
        self.last_progress=None;self.working_ledger=None;self.delta_primitive_seconds=None
        self.calls=dict(base_encoder=0,delta_encoder=0,attention=0,primitive_benchmarks=0)

    def clock(self):self.backend.synchronize();return time.perf_counter()

    def calibrate_delta_primitive(self):
        # Timing-only pure operator benchmark, not a visual write or a policy
        # action. Actual R writes below always retain their complete gradients.
        start=self.clock()
        with torch.no_grad():out=self.local_delta_encoder(next(self.parameters()).new_zeros(1,70,32,32))
        self.delta_primitive_seconds=self.clock()-start;del out
        if self.delta_primitive_seconds<=0:raise ValueError('Missing measured local-write primitive timing')
        self.calls['primitive_benchmarks']+=1

    def prepare_initial_memory(self,frame,initial_mask,native_shape,identity):
        m0=initial_mask
        native_shape=tuple(native_shape)
        if m0.shape!=(1,1,*native_shape) or m0.dtype!=torch.float32 or not torch.isfinite(m0).all():
            raise ValueError('Prepared initial mask shape/dtype/finite')
        if not ((m0==0)|(m0==1)).all():raise ValueError('Prepared M0 must be binary')
        if tuple(frame.bounds)!=(0,native_shape[0],0,native_shape[1]):
            raise ValueError('Prepared frame must be original full-image bounds')
        start=self.clock()
        with torch.no_grad():
            mask=F.interpolate(m0,(1024,1024),mode='bilinear',align_corners=False)
            mask=mask*self.backend.base.sigmoid_scale_for_mem_enc+self.backend.base.sigmoid_bias_for_mem_enc
            enc=self.backend.base.memory_encoder(frame.fg,mask,skip_mask_sigmoid=True)
            raw=enc['vision_features'];pos=enc['vision_pos_enc'][0]
        if raw.shape!=(1,64,64,64) or pos.shape!=raw.shape:raise ValueError('Base Memory shape')
        base=raw+self.memory_metadata(raw.new_zeros(1,15))[...,None,None]
        if not torch.isfinite(base).all() or not torch.isfinite(pos).all():raise ValueError('Nonfinite Prepared Memory')
        self.calls['base_encoder']+=1
        self._prepared_generation=getattr(self,'_prepared_generation',0)+1
        initial_digest=hashlib.sha256(m0.detach().cpu().bool().contiguous().numpy().tobytes()).hexdigest()
        return PreparedInitialMemory(base,pos,frame,native_shape,json.dumps(identity,sort_keys=True),initial_digest,
            self._parameter_versions(),tuple((id(t),t._version) for t in (frame.fg,frame.fl,frame.pos)),
            tuple((id(t),t._version) for t in (base,pos,raw)),self._prepared_generation,self.clock()-start,
            raw_base_feature=raw)

    def _parameter_versions(self):
        return tuple((name,id(p),p._version,str(p.device),str(p.dtype)) for name,p in self.named_parameters())

    def _validate_prepared(self,prepared,frame,m0,identity):
        if not isinstance(prepared,PreparedInitialMemory) or prepared.consumed:
            raise ValueError('Foreign or already-consumed Prepared Memory')
        if prepared.generation!=getattr(self,'_prepared_generation',None):raise ValueError('Old rollout Prepared Memory')
        if prepared.frame is not frame or prepared.native_shape!=m0.shape:
            raise ValueError('Prepared frame/shape identity')
        if prepared.identity!=json.dumps(identity,sort_keys=True):raise ValueError('Prepared instance identity')
        if hashlib.sha256(np.ascontiguousarray(m0,dtype=bool).tobytes()).hexdigest()!=prepared.initial_digest:
            raise ValueError('Prepared initial M0 identity')
        if prepared.parameter_versions!=self._parameter_versions():raise ValueError('Prepared parameter/update version')
        if prepared.frame_versions!=tuple((id(t),t._version) for t in (frame.fg,frame.fl,frame.pos)):
            raise ValueError('Prepared visual frame version')
        tensors=(prepared.base_feature,prepared.base_position)
        if prepared.raw_base_feature is not None:tensors+=(prepared.raw_base_feature,)
        if prepared.memory_versions!=tuple((id(t),t._version) for t in tensors):
            raise ValueError('Prepared Memory tensor version')
        if prepared.base_feature.device!=frame.fg.device or prepared.base_feature.dtype!=torch.float32:
            raise ValueError('Prepared device/dtype')

    def _bind_prepared(self,prepared,native):
        self.base_feature=prepared.base_feature;self.base_position=prepared.base_position
        self.global_frame=prepared.frame;self.native_shape=prepared.native_shape;self.init_seconds=prepared.seconds
        prepared.consumed=True
        z=self.base_feature.new_zeros(1,64,8,8);w=self.base_feature.new_zeros(1,1,8,8)
        return Ledger(0,0,0,digest(native.z),(),z,w,())

    def initialize_global_base_memory(self,frame,m0,native):
        prepared=self.prepare_initial_memory(frame,m0,native.m.shape,{'legacy_init':True})
        return self._bind_prepared(prepared,native)

    def start_refinement(self,rgb,m0,*,prepared_initial_memory,frame,identity,active=None,g0=None,instance_id='local-state'):
        if identity.get('rgb_sha256')!=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest():
            raise ValueError('Prepared RGB identity')
        self._validate_prepared(prepared_initial_memory,frame,m0,identity)
        return self.refine(rgb,m0,frame=frame,active=active,g0=g0,instance_id=instance_id,
                           _prepared_initial_memory=prepared_initial_memory)

    def metadata(self,g,window,ledger):
        related=None
        for event in reversed(ledger.history):
            if event['decision_step']>ledger.decision_step:raise ValueError('Future history read')
            if intersects(tuple(event['owner_bounds']),window.bounds):related=event;break
        parent=None if g.stage==0 else type(g)(g.stage-1,(g.y//(2*g.size))*2*g.size,(g.x//(2*g.size))*2*g.size,2*g.size)
        vals=[float(related is not None and related['action']==a) for a in ('A','D','R')]
        vals += [g.x/256,g.y/256,g.size/256,g.stage/3]
        vals += [parent.x/256,parent.y/256,parent.size/256,parent.stage/3] if parent else [0.]*4
        vals += ([related['add_pixel_count']/max(1,related['owner_count']),related['remove_pixel_count']/max(1,related['owner_count']),
                  related['add_evidence_mean'],related['remove_evidence_mean']] if related else [0.]*4)
        return self.memory_metadata(self.base_feature.new_tensor(vals)[None])[...,None,None]

    def memory_inputs(self,frame,snapshot,ledger,g,window):
        if ledger.materialization!='complete':raise ValueError('Terminal mask-only ledger cannot be read as Memory')
        validate(snapshot,ledger);S=window.side
        yy,xx=centers(window.bounds,S,S,frame.fg.device)
        q=sample(frame.fg,frame.bounds,yy,xx)
        qp=sample(self.global_frame.pos,self.global_frame.bounds,yy,xx)
        kv=sample(self.base_feature,self.global_frame.bounds,yy,xx)
        kp=sample(self.base_position,self.global_frame.bounds,yy,xx)
        local_hits=0
        for delta in ledger.deltas:
            if intersects(window.bounds,delta.bounds):
                kv=kv+warp(delta.feature,delta.bounds,yy,xx);local_hits+=1
        summary=ledger.summary_sum/(ledger.summary_weight+self.cfg['summary_epsilon'])
        kv=kv+self.summary_alpha_logit.sigmoid()*sample(summary,self.global_frame.bounds,yy,xx)
        kv=kv+self.metadata(g,window,ledger)
        q=q.flatten(2).permute(2,0,1);qp=qp.flatten(2).permute(2,0,1)
        kv=kv.flatten(2).permute(2,0,1);kp=kp.flatten(2).permute(2,0,1)
        if q.shape[0]!=S*S or kv.shape[0]!=S*S or S>16:raise ValueError('Nonlocal Query or unequal QK')
        return (q,kv,qp,kp),dict(Nq=S*S,Nlocal=S*S,Nmem=S*S,self_pairs=S**4,cross_pairs=S**4,
            support_bounds=list(window.bounds),local_delta_hits=local_hits,
            memory_version_read=ledger.memory_version,mask_version_read=ledger.mask_version)

    def read_memory(self,frame,snapshot,ledger,g,window):
        start=self.clock();S=window.side
        (q,kv,qp,kp),details=self.memory_inputs(frame,snapshot,ledger,g,window)
        out=self.backend.base.memory_attention(curr=q,memory=kv,curr_pos=qp,memory_pos=kp,num_obj_ptr_tokens=0)
        if out.shape!=(S*S,1,256) or not torch.isfinite(out).all():raise ValueError('Local attention shape/finite')
        context=self.memory_context(out.permute(1,2,0).reshape(1,256,S,S))
        self.calls['attention']+=1;seconds=self.clock()-start
        return context,dict(details,read_seconds=seconds)

    def child_detail_patch(self,snapshot,ledger,g,image,initial):
        """Extract native-resolution [1, 5, 64, 64] patch (RGB + M_t + M_0) with halo margin; never upsampled to 1024."""
        bounds = support_bounds(snapshot.owner, g, self.cfg)
        device = image.device
        yy, xx = centers(bounds, 64, 64, device)
        H, W = self.native_shape
        current = sparse_mask_patch(snapshot, ledger, bounds, yy, xx, device)
        m0 = sample(initial, (0, H, 0, W), yy, xx)
        rgb = sample(image, (0, H, 0, W), yy, xx)
        patch = torch.cat((rgb, current, m0), 1).float()
        if patch.shape != (1, 5, 64, 64) or not torch.isfinite(patch).all():
            raise ValueError('Invalid native child detail patch')
        return patch

    def observation_inputs(self,frame,snapshot,ledger,g,window,context,image,initial):
        bounds=support_bounds(snapshot.owner,g,self.cfg);yy,xx=centers(bounds,32,32,frame.fg.device)
        H,W=self.native_shape
        current=sparse_mask_patch(snapshot,ledger,bounds,yy,xx,frame.fg.device)
        m0=sample(initial,(0,H,0,W),yy,xx)
        fl=sample(frame.fl,frame.bounds,yy,xx);rgb=sample(image,(0,H,0,W),yy,xx)
        a,b,c,d=snapshot.owner.bounds(g)
        coords=torch.stack(((xx+.5)/W,(yy+.5)/H,(xx+.5-c)/max(1,d-c),(yy+.5-a)/max(1,b-a)))[None].float()
        local_context=sample(context,window.bounds,yy,xx)
        idx=snapshot.owner.indices(g);y=torch.as_tensor(idx//W,device=frame.fg.device,dtype=torch.float64)
        x=torch.as_tensor(idx%W,device=frame.fg.device,dtype=torch.float64)
        return torch.cat((fl,rgb,current,m0,coords),1),local_context,dict(bounds=bounds,yy=yy,xx=xx,m0=m0,current=current,
            indices=idx,native_y=y[None],native_x=x[None])

    def observe(self,frame,snapshot,ledger,g,window,context,image,initial,g0):
        if getattr(self,'_roundwise_cache',None) is not None:
            return self._observe_static(frame,snapshot,ledger,g,window,context,image,initial,g0)
        bounds=support_bounds(snapshot.owner,g,self.cfg);yy,xx=centers(bounds,32,32,frame.fg.device)
        H,W=self.native_shape
        current=sparse_mask_patch(snapshot,ledger,bounds,yy,xx,frame.fg.device)
        m0=sample(initial,(0,H,0,W),yy,xx)
        fl=sample(frame.fl,frame.bounds,yy,xx);rgb=sample(image,(0,H,0,W),yy,xx)
        a,b,c,d=snapshot.owner.bounds(g)
        coords=torch.stack(((xx+.5)/W,(yy+.5)/H,(xx+.5-c)/max(1,d-c),(yy+.5-a)/max(1,b-a)))[None].float()
        local_context=sample(context,window.bounds,yy,xx)
        tokens=torch.cat((fl,rgb,current,m0,coords),1)
        ev=self.evidence(tokens,g0,local_context);ev.update(bounds=bounds,yy=yy,xx=xx,m0=m0,current=current)
        idx=snapshot.owner.indices(g);y=torch.tensor((idx//W).copy(),device=frame.fg.device,dtype=torch.float64)[None]
        x=torch.tensor((idx%W).copy(),device=frame.fg.device,dtype=torch.float64)[None]
        la=sample(ev['add_logits'],bounds,y,x).reshape(-1);lr=sample(ev['remove_logits'],bounds,y,x).reshape(-1)
        return ev,idx,la,lr

    def _observe_static(self,frame,snapshot,ledger,g,window,context,image,initial,g0):
        cache=self._roundwise_cache
        packet=cache.get(frame,snapshot.owner,g,window,image,initial,self._roundwise_generation())
        bounds,yy,xx=packet.bounds,packet.yy,packet.xx
        current=sparse_mask_patch(snapshot,ledger,bounds,yy,xx,frame.fg.device)
        tokens=packet.tokens(current)
        local_context=sample(context,window.bounds,yy,xx)
        guide=cache.guide(self.evidence.guide,g0,self._roundwise_generation())
        ev=self.evidence(tokens,g0,local_context,guide=guide)
        m0=packet.immutable[:,35:36]
        ev.update(bounds=bounds,yy=yy,xx=xx,m0=m0,current=current)
        la=sample(ev['add_logits'],bounds,packet.native_y,packet.native_x).reshape(-1)
        lr=sample(ev['remove_logits'],bounds,packet.native_y,packet.native_x).reshape(-1)
        return ev,packet.indices,la,lr

    def costs(self,add,remove,mask,total,compute_work,residual_risk_ratio=None):
        c=self.cfg;wrong=torch.where(mask,remove,add)
        miss=torch.where(mask,wrong.new_tensor(c['fp_cost']),wrong.new_tensor(c['fn_cost']))
        damage=torch.where(mask,wrong.new_tensor(c['fn_cost']),wrong.new_tensor(c['fp_cost']))
        keep=wrong*miss;edit=(1-wrong)*damage;flip=(keep>edit+c['risk_tolerance']).detach()
        scale=(c.get('defer_work_cost') or {}).get('scale')
        if not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<=0:raise ValueError('Explicit compute-work risk scale required')
        ra=keep.sum()/total;rr=torch.where(flip,edit,keep).sum()/total
        work_risk=wrong.new_tensor(compute_work*scale)
        if residual_risk_ratio is not None and c.get('use_residual_defer_risk',True):
            rho_val=residual_risk_ratio.detach().to(dtype=ra.dtype,device=ra.device).reshape(())
            rd=rho_val*torch.minimum(ra,rr).detach()+work_risk
        else:
            rd=work_risk
        p=wrong.mean();size=wrong.numel()/total;pp=(1-wrong).sum();pn=wrong.sum()
        rp=((1-wrong)*damage*flip).sum()/pp.clamp_min(1e-12)*size
        rn=(wrong*miss*(~flip)).sum()/pn.clamp_min(1e-12)*size
        an=(wrong*miss).sum()/pn.clamp_min(1e-12)*size
        matrix=torch.stack((torch.stack((wrong.sum()*0,an)),torch.stack((rd,rd)),torch.stack((rp,rn))))
        risks=torch.stack((ra,rr,rd))
        if not torch.allclose(matrix@torch.stack((1-p,p)),risks[[0,2,1]],rtol=1e-5,atol=1e-8):raise ValueError('Risk identity')
        if not torch.isfinite(risks).all():raise ValueError('Nonfinite risk')
        return dict(risks=risks,matrix=matrix,wrong=wrong,flip=flip,add=flip&~mask,remove=flip&mask)

    def choose(self,cost,feasible):
        names=('A','R','D');idx=[i for i,a in enumerate(names) if feasible[a]];risk=cost['risks']
        low=min(float(risk[i].detach()) for i in idx)
        win=next(i for i in idx if float(risk[i].detach())<=low+self.cfg['risk_tolerance'])
        hard=F.one_hot(torch.tensor(win,device=risk.device),3).to(risk.dtype)
        soft=torch.zeros_like(risk).scatter(0,torch.tensor(idx,device=risk.device),(-risk[idx]/self.cfg['softmin_temperature']).softmax(0))
        return names[win],hard+(soft-soft.detach())

    def round_event(self,task,step,before_version,after_version,published_version):
        g=task.grain;view=task.view;cost=task.cost;ev=task.ev
        parent=None if g.stage==0 else f'{g.stage-1}:{(g.y//(2*g.size))*2*g.size}:{(g.x//(2*g.size))*2*g.size}:{2*g.size}'
        return dict(decision_step=step,action=task.action,grain_key=g.key,parent_key=parent,depth=g.stage,
            owner_bounds=list(view.snapshot.owner.bounds(g)),owner_count=view.snapshot.owner.count(g),
            support_bounds=task.read.get('support_bounds'),mask_version_before=before_version,mask_version_after=after_version,
            memory_version_before=before_version,memory_version_after=after_version,published_memory_version=published_version,
            native_snapshot_version=task.prepared[4].version,read_native_version=view.snapshot.version,
            round_id=view.round_id,read_signature=view.snapshot.signature,
            add_pixel_count=int(cost['add'].sum()) if task.action=='R' else 0,
            remove_pixel_count=int(cost['remove'].sum()) if task.action=='R' else 0,
            add_evidence_mean=float(ev['p_add'].detach().mean()) if ev else 0.,
            remove_evidence_mean=float(ev['p_remove'].detach().mean()) if ev else 0.,
            conditional_risks=cost['risks'].detach().cpu().tolist() if cost else None,
            D_work_units=cost['work_units'] if cost else None,D_work_unit=cost['work_unit'] if cost else None,
            D_work_scope='NEXT_ROUND_REQUIRED_CHILD_ENCODER_AND_FINE_EVIDENCE',D_prepays_delta=False,
            measured_read_seconds=task.read.get('read_seconds'),measured_write_seconds=None,
            crop_encoder_seconds=task.crop_seconds,child_keys=[c.key for c in g.children()] if task.action=='D' else [],
            **{k:v for k,v in task.read.items() if k not in ('support_bounds','read_seconds','round_id','read_native_version','read_signature')})

    def make_session(self,rgb,m0,*,frame,active,g0,instance_id,prepared=None,identity=None):
        from grc_sam.models.controller import Session,defer_work
        if rgb.shape[:2]!=m0.shape or m0.dtype!=np.bool_:raise ValueError('Input identity/shape')
        defer_work(self.cfg,self.backend,0)
        device=next(self.parameters()).device
        initial=torch.as_tensor(m0.copy(),device=device)[None,None].float()
        image=torch.as_tensor(rgb.copy(),device=device).permute(2,0,1)[None].float()/255
        if g0 is None:g0=self.evidence.global_reference(frame,initial)
        if g0.shape!=(1,256) or g0.requires_grad or not torch.isfinite(g0).all():raise ValueError('Invalid fixed G0 binding')
        native=new_state(m0,instance_id,active)
        if prepared is None:ledger=self.initialize_global_base_memory(frame,initial,native.current)
        else:
            self._validate_prepared(prepared,frame,m0,identity);ledger=self._bind_prepared(prepared,native.current)
        atomic=AtomicState(native,ledger)
        return Session(instance_id,rgb,m0,frame,g0,atomic,self.base_feature,self.base_position,initial,image,list(native.current.active))

    def refine(self,rgb,m0,*,frame=None,active=None,g0=None,instance_id='local-state',_prepared_initial_memory=None):
        from grc_sam.models.controller import run_sessions
        frame=self.backend.encode(rgb) if frame is None else frame
        if _prepared_initial_memory is not None:
            identity=json.loads(_prepared_initial_memory.identity)
        else:identity=None
        session=self.make_session(rgb,m0,frame=frame,active=active,g0=g0,instance_id=instance_id,
            prepared=_prepared_initial_memory,identity=identity)
        result=run_sessions(self,[session])[0]
        self.atomic_state=session.atomic;self.working_ledger=session.atomic.bundle[1]
        return result
