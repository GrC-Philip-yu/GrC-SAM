"""Existing roundwise network with roundwise, shape-batched refinement execution."""
import hashlib,time
import numpy as np
import torch
from grc_sam.models.base import FusionRefinementModel
from grc_sam.utils.descriptor import build_root_feature_packet
from grc_sam.models.fusion_localizer import build_root_context
from grc_sam.models.evidence_head import GlobalLocalEvidence
from grc_sam.models.conditioner import LocalPatchEncoder,GlobalLocalConditioner
from grc_sam.models.frequency import SpatialFrequencyEvidence


class RoundwiseRefinementModel(FusionRefinementModel):
    def __init__(self,backend,cfg,tau_add,tau_remove):
        super().__init__(backend,cfg,tau_add,tau_remove)
        self.local_patch_encoder=LocalPatchEncoder();self.conditioner=GlobalLocalConditioner()
        self.refiner.evidence=SpatialFrequencyEvidence(self.refiner.evidence)
        self.use_static_packets=False;self._rollout_active=False;self._sessions=[];self._packet_cache=None
        self.refiner._roundwise_cache=None
        self.refiner._train_forced_defer_keys=None
    def addition_names(self):
        return {n for n,p in self.named_parameters() if n.startswith((
            'local_patch_encoder.','conditioner.','refiner.evidence.frequency.',
            'refiner.evidence.depth_embed.','refiner.evidence.child_detail_encoder.'))}

    def release_rollout(self):
        from grc_sam.utils.geometry import clear_digest_cache; clear_digest_cache()
        self._rollout_active=False;self._sessions=[];self._packet_cache=None
        self.refiner._roundwise_cache=None
        for name in ('working_ledger','atomic_state','base_feature','base_position','global_frame'):
            setattr(self.refiner,name,None)

    def forward(self,rgb,m0):return self.forward_batch([(rgb,m0)])[0]

    def localization_forward(self,rgb,m0):
        """Full fused localization only: no Router, Native session, Fine or D cost."""
        if self._rollout_active:raise RuntimeError('Release prior rollout before the next model call')
        self._rollout_active=True
        try:return self._localize(rgb,m0,'phase-A',localization_only=True)
        except BaseException:
            self.release_rollout();raise

    def forward_batch(self,inputs):
        if self._rollout_active:raise RuntimeError('Release prior rollout before the next model call')
        if self.use_static_packets:raise ValueError('Legacy observation cache is not a roundwise cache')
        if not inputs:raise ValueError('Nonempty instance batch required')
        from grc_sam.models.controller import run_sessions
        self._rollout_active=True;predictions=[];sessions=[];ids=set()
        try:
            for i,item in enumerate(inputs):
                if not isinstance(item,(tuple,list)) or len(item) not in (2,3):raise ValueError('RGB/M0 and optional identity only; no GT model input')
                rgb,m0=item[:2];identity=str(item[2]) if len(item)==3 else 'roundwise-instance-'+str(i)
                if identity in ids:raise ValueError('Duplicate instance identity')
                ids.add(identity);prediction,session=self._localize(rgb,m0,identity)
                predictions.append(prediction)
                if session is not None:sessions.append(session)
            self._sessions=sessions
            start=self.refiner.clock();results=run_sessions(self.refiner,sessions) if sessions else []
            fine_seconds=self.refiner.clock()-start;by_id={s.identity:r for s,r in zip(sessions,results)}
            for prediction in predictions:
                identity=prediction.pop('_instance_id');empty=prediction.pop('_empty')
                result=by_id[identity] if identity in by_id else empty
                selection=prediction.pop('_selected');base=prediction.pop('_base_selected');coarse=prediction.pop('_coarse')
                result.update(scope='ROUNDWISE_FUSION_SPARSE_ROOT_FRONTIER',selected_root_ids=selection.root_ids,
                    selected_add_root_ids=selection.add_ids,selected_remove_root_ids=selection.remove_ids,
                    screened_out=selection.screened_out,thresholds=self.router.thresholds)
                prediction['refinement']=result;trace=result['trace'];batches=result.get('batch_records',[])
                prediction['fusion']=dict(**coarse,localization_init_calls=1,final_K=len(selection.root_ids),
                    base_root_ids=base.root_ids,fused_root_ids=selection.root_ids,base_add_ids=base.add_ids,base_remove_ids=base.remove_ids,
                    fused_add_ids=selection.add_ids,fused_remove_ids=selection.remove_ids,
                    fine_root_calls=sum(e['depth']==0 and e['owner_count']>0 for e in trace),child_calls=len(result['crop_metadata']),
                    native_transaction_calls=len(trace),native_replay_step_calls=len(trace),native_stage_publish_calls=result.get('formal_stage_publications',0),
                    timings=dict(fine_inclusive_seconds=fine_seconds if len(inputs)==1 else None,
                        fine_instance_batch_total_seconds=fine_seconds,child_encoder_seconds=sum(e['crop_encoder_seconds'] for e in trace)))
                prediction['roundwise']=dict(static_observation_cache=False,cache_hits=0,cache_misses=0,static_channels=40,
                    batch_mode='ROUND_SHAPE_GROUPED',fine_chunk_size=self.cfg.get('fine_chunk_size'),
                    fine_batch_size_max=max((b['batch_size'] for b in batches),default=0),
                    instance_batch_size=len(inputs),execution_semantics='ROUNDWISE_SNAPSHOT_COMMIT')
            return predictions
        except BaseException:
            self.release_rollout();raise

    def _localize(self,rgb,m0,instance_id,*,localization_only=False):
        start=time.perf_counter();frame=self.backend.encode(rgb)
        initial=torch.as_tensor(np.asarray(m0).copy(),device=frame.fg.device)[None,None].float()
        g0=GlobalLocalEvidence.global_reference(frame,initial);packet=build_root_feature_packet(frame,rgb,m0)
        hidden=self.locator_bundle.forward_features(packet.descriptor,g0);base=self.locator_bundle.forward_heads(hidden)
        local=self.local_patch_encoder(packet.tokens).T.reshape(1,32,32,32)
        identity=dict(rgb_sha256=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
            m0_sha256=hashlib.sha256(np.ascontiguousarray(m0).tobytes()).hexdigest())
        # Keep Fine metadata differentiable even when the independent locator is frozen.
        # Frozen localization tensors already prevent autograd from recording their ops.
        prepared=self.refiner.prepare_initial_memory(frame,initial,m0.shape,identity)
        coarse_prepared,projection=self.localization_memory_view(prepared)
        context,coarse=build_root_context(coarse_prepared,self.backend,projection,self.cfg,chunk_size=256)
        guided=self.locator_bundle.forward_heads(self.conditioner(hidden,local,context))
        locator=self.fusion_adapter(context,guided)
        from grc_sam.models.router import router_scores
        scores={d:router_scores(locator[d+'_logits'],packet.geometry.areas,m0.size) for d in ('add','remove')}
        base_scores={d:router_scores(base[d+'_logits'],packet.geometry.areas,m0.size) for d in ('add','remove')}
        if localization_only:
            return dict(locator=locator,base_locator=base,scores=scores,base_scores=base_scores,
                geometry=packet.geometry,descriptor=packet.descriptor,frame=frame,g0=g0,
                localization_seconds=time.perf_counter()-start,phase='A',coarse=coarse)
        base_selected=self.router(base_scores['add'],base_scores['remove'])
        selected=self.router(scores['add'],scores['remove']);session=None;empty=None
        if selected.root_ids:
            session=self.refiner.make_session(rgb,m0,prepared=prepared,frame=frame,identity=identity,
                active=selected.active,g0=g0,instance_id=instance_id)
        else:
            hard=np.asarray(m0).copy()
            empty=dict(mask=hard,mask_st=torch.as_tensor(hard.copy(),device=frame.fg.device)[None,None].float(),
                logits=np.where(hard,1.,-1.),evidence_records=[],trace=[],history=(),ledger=(),
                memory_calls=dict(base_encoder=1,delta_encoder=0,attention=0,primitive_benchmarks=0,attention_batches=0),
                G0_fixed=True,GT_in_decision=False,Native_production_commit=False,encoder_calls_instance=1,
                crop_metadata=[],full_ST_assemblies=0,rounds=[],batch_records=[],execution_semantics='ROUNDWISE_SNAPSHOT_COMMIT')
        prediction=dict(locator=locator,base_locator=base,scores=scores,base_scores=base_scores,frame=frame,g0=g0,
            geometry=packet.geometry,descriptor=packet.descriptor,localization_seconds=time.perf_counter()-start,
            _instance_id=instance_id,_selected=selected,_base_selected=base_selected,_coarse=coarse,_empty=empty)
        return prediction,session

    def localization_memory_view(self,prepared):
        return prepared,self.refiner.memory_context
