"""Graph-preserving immutable read witnesses for a complete decision round."""
from dataclasses import dataclass
from grc_sam.models.memory_state import validate


@dataclass(frozen=True)
class RoundReadView:
    instance_id:str
    round_id:int
    snapshot:object
    ledger:object
    tensor_versions:tuple
    parameters:tuple

    @classmethod
    def capture(cls,instance_id,round_id,snapshot,ledger,refiner):
        validate(snapshot,ledger)
        if ledger.materialization!='complete':raise ValueError('Cannot open a round from terminal mask-only Memory')
        tensors=[ledger.summary_sum,ledger.summary_weight,refiner.base_feature,refiner.base_position,
            refiner.global_frame.fg,refiner.global_frame.fl,refiner.global_frame.pos]
        for d in ledger.deltas:tensors.extend((d.st,d.hard,d.feature))
        return cls(instance_id,round_id,snapshot,ledger,tuple((t,t._version) for t in tensors),refiner._parameter_versions())

    def assert_unchanged(self,refiner):
        if refiner._parameter_versions()!=self.parameters:raise ValueError('Parameters changed inside processing rounds')
        if any(t._version!=version for t,version in self.tensor_versions):raise ValueError('Round read state mutated in place')
