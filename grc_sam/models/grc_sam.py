"""Independent trainable localization projections, sharing only frozen INIT data."""
from copy import deepcopy
from dataclasses import replace
import torch
from grc_sam.models.roundwise_model import RoundwiseRefinementModel

CONTRACT='roundwise-softmask-decoupled'


class GrCSAM(RoundwiseRefinementModel):
    repair_contract=CONTRACT
    localization_parameter_prefixes=('locator_bundle.','fusion_adapter.','local_patch_encoder.','conditioner.',
        'locator_memory_context.','locator_memory_metadata.')

    def __init__(self,backend,cfg,tau_add,tau_remove):
        if cfg.get('repair_contract')!=CONTRACT:raise ValueError('Explicit repaired model contract required')
        if cfg.get('training_mask_contract')!='soft_r_owner':
            raise ValueError('Repaired model requires the explicit soft-mask Loss contract')
        super().__init__(backend,cfg,tau_add,tau_remove)
        self.locator_memory_context=deepcopy(self.refiner.memory_context)
        self.locator_memory_metadata=deepcopy(self.refiner.memory_metadata)

    def freeze_localization_parameters(self):
        for name,parameter in self.named_parameters():
            parameter.requires_grad_(not name.startswith(self.localization_parameter_prefixes))
            if name.startswith(self.localization_parameter_prefixes):parameter.grad=None

    def forward_batch(self,inputs):
        predictions=super().forward_batch(inputs)
        for prediction in predictions:
            prediction['roundwise'].update(repair_contract=CONTRACT,training_mask_contract='soft_r_owner',
                localization_projections='INDEPENDENT_TRAINABLE_PROJECTIONS',trainable_parameters=sum(p.numel() for p in self.parameters()),
                terminal_memory_policy=self.cfg.get('terminal_memory_policy','preserve'),
                locator_frozen_in_phase_b=bool(self.cfg.get('freeze_locator_in_phase_b',False)))
        return predictions

    def addition_names(self):
        return super().addition_names() | {n for n,_ in self.named_parameters()
            if n.startswith(('locator_memory_context.','locator_memory_metadata.'))}

    def localization_memory_view(self,prepared):
        raw=prepared.raw_base_feature
        if raw is None or raw.requires_grad:raise ValueError('Frozen raw INIT Memory required for branch separation')
        base=raw+self.locator_memory_metadata(raw.new_zeros(1,15))[...,None,None]
        # This view is consumed immediately by Coarse, never bound into Fine.
        return replace(prepared,base_feature=base),self.locator_memory_context

    def initialize_fine_projections_from_locator(self):
        self.refiner.memory_context.load_state_dict(self.locator_memory_context.state_dict(),strict=True)
        self.refiner.memory_metadata.load_state_dict(self.locator_memory_metadata.state_dict(),strict=True)
