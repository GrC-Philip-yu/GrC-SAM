"""Immutable sparse differentiable ledger and one-pointer Native/Memory publication."""
from dataclasses import dataclass
import torch
from grc_sam.models.native_state import CanonicalState,DenseStage,digest
from grc_sam.utils.spatial import centers,sample,warp,inside,intersects,area_project


@dataclass(frozen=True)
class Delta:
    bounds:tuple
    indices:torch.Tensor
    st:torch.Tensor
    hard:torch.Tensor
    feature:torch.Tensor
    grain:str
    memory_version:int


@dataclass(frozen=True)
class Ledger:
    decision_step:int
    mask_version:int
    memory_version:int
    mask_digest:str
    deltas:tuple
    summary_sum:torch.Tensor
    summary_weight:torch.Tensor
    history:tuple
    materialization:str='complete'


class AtomicState:
    def __init__(self,native,ledger):self.bundle=(native._bundle,ledger)

    def begin(self,branch,order):
        entry=self.bundle;private=CanonicalState.__new__(CanonicalState);private._bundle=entry[0]
        return entry,private,DenseStage(private,branch,order),entry[1]

    def publish(self,entry,private,transaction,ledger):
        if self.bundle is not entry:raise ValueError('Stale atomic entry')
        children=transaction.publish()
        validate(private.current,ledger)
        self.bundle=(private._bundle,ledger)
        return children


def validate(snapshot,ledger):
    if ledger.materialization not in ('complete','terminal_mask_only'):
        raise ValueError('Unknown Memory materialization contract')
    if snapshot.version!=ledger.decision_step or digest(snapshot.z)!=ledger.mask_digest:
        raise ValueError('Stale snapshot / memory digest')
    if ledger.mask_version!=ledger.memory_version or ledger.memory_version!=len(ledger.deltas):
        raise ValueError('Native/Memory counter mismatch')
    if ledger.materialization=='terminal_mask_only' and snapshot.active:
        raise ValueError('Unmaterialized Memory cannot have a successor frontier')


def hard_patch(snapshot,bounds,yy,xx,device):
    H,W=snapshot.m.shape;a,b,c,d=bounds
    a=max(0,int(a)-1);b=min(H,int(b)+1);c=max(0,int(c)-1);d=min(W,int(d)+1)
    t=torch.tensor(snapshot.m[a:b,c:d].copy(),device=device)[None,None].float()
    return sample(t,(a,b,c,d),yy,xx)


def sparse_mask_patch(snapshot,ledger,bounds,yy,xx,device,extra=None):
    hard=hard_patch(snapshot,bounds,yy,xx,device);result=hard
    for entry in ledger.deltas+((extra,) if extra is not None else ()):
        if intersects(bounds,entry.bounds):result=result+warp(entry.st-entry.hard,entry.bounds,yy,xx)
    if not torch.equal(result.detach(),hard):raise ValueError('Sparse current ST hard-forward mismatch')
    return result


def assemble_final(snapshot,ledger,device):
    hard=torch.tensor(snapshot.m.copy(),device=device)[None,None].float()
    if ledger.deltas:
        idx=torch.cat([d.indices for d in ledger.deltas]);value=torch.cat([(d.st-d.hard).reshape(-1) for d in ledger.deltas])
        if len(idx)!=len(torch.unique(idx)):raise ValueError('Overlapping sparse Native Owners')
        residual=hard.new_zeros(hard.numel()).scatter(0,idx,value).reshape_as(hard)
        result=hard+residual
    else:result=hard
    if not torch.equal(result.detach(),hard):raise ValueError('Final ST / Native exact mismatch')
    return result
