"""Native-authoritative state, immutable affine candidates and atomic stage routing."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np


class _TagArray(np.ndarray):
    # Thin ndarray subclass that never copies bytes unnecessarily when already read-only
    pass

_LARGE_TAG_MAP = {}
def clear_digest_cache():
    _LARGE_TAG_MAP.clear()

def register_array_tag(arr, tag):
    # All z_view objects in a round share one underlying buffer (zero extra array RAM);
    # cache is explicitly cleared in roundwise_model.release_rollout() after every image.
    _LARGE_TAG_MAP[(id(arr), arr.ctypes.data)] = (arr, tag)

def frozen(a, dtype=None):
    if isinstance(a, np.ndarray) and (dtype is None or a.dtype == np.dtype(dtype)) and a.flags.c_contiguous and not a.flags.writeable:
        return a
    out = np.array(a, dtype=dtype, copy=True, order='C')
    out.setflags(write=False)
    return out

def _array_token(p):
    if p.nbytes >= 65536 and not p.flags.writeable:
        key = (id(p), p.ctypes.data)
        hit = _LARGE_TAG_MAP.get(key)
        if hit is not None and hit[0] is p:
            return hit[1]
        # Hash once per immutable buffer (strided fast fingerprint + shape/dtype ONLY? NO — exact SHA-256 once!)
        h = hashlib.sha256()
        h.update(str((p.dtype.str, p.shape)).encode())
        arr = p if p.flags.c_contiguous else np.ascontiguousarray(p)
        h.update(memoryview(arr).cast('B'))
        val = 'SHA:' + h.hexdigest()
        register_array_tag(p, val)
        return val
    return None

def digest(*parts):
    if len(parts) == 1 and isinstance(parts[0], np.ndarray):
        tok = _array_token(parts[0])
        if tok is not None:
            return hashlib.sha256(tok.encode()).hexdigest()
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            tok = _array_token(p)
            if tok is not None:
                h.update(tok.encode())
            else:
                h.update(str((p.dtype.str, p.shape)).encode())
                arr = p if p.flags.c_contiguous else np.ascontiguousarray(p)
                h.update(memoryview(arr).cast('B'))
        else:
            h.update(repr(p).encode())
        h.update(b'\x00')
    return h.hexdigest()


@dataclass(frozen=True,order=True)
class Granule:
    stage:int
    y:int
    x:int
    size:int

    def __post_init__(self):
        if not all(type(v) is int for v in (self.stage,self.y,self.x,self.size)):
            raise ValueError('Integer granule coordinates required')
        if self.stage not in range(4) or self.size!=8//2**self.stage:
            raise ValueError('Invalid stage/size')
        if self.x%self.size or self.y%self.size or min(self.x,self.y)<0 or max(self.x,self.y)+self.size>256:
            raise ValueError('Invalid half-open work bounds')

    @property
    def key(self):return f'{self.stage}:{self.y}:{self.x}:{self.size}'

    @property
    def slices(self):return (slice(self.y,self.y+self.size),slice(self.x,self.x+self.size))

    def children(self):
        if self.size==1:raise ValueError('Leaf cannot Defer')
        k=self.size//2
        return tuple(Granule(self.stage+1,self.y+dy,self.x+dx,k) for dy in (0,k) for dx in (0,k))


def roots():return tuple(Granule(0,y,x,8) for y in range(0,256,8) for x in range(0,256,8))


@dataclass(frozen=True)
class OwnerMap:
    height:int
    width:int

    def __post_init__(self):
        if self.height<=0 or self.width<=0:raise ValueError('Empty native image')

    @property
    def shape(self):return self.height,self.width

    def grid(self):
        return frozen((np.arange(self.height)[:,None]*256//self.height)*256+np.arange(self.width)[None,:]*256//self.width,np.int64)

    def bounds(self,g):
        ceil=lambda n,d:(n+d-1)//d
        return (ceil(g.y*self.height,256),ceil((g.y+g.size)*self.height,256),
                ceil(g.x*self.width,256),ceil((g.x+g.size)*self.width,256))

    def indices(self,g):
        y0,y1,x0,x1=self.bounds(g)
        return frozen((np.arange(y0,y1)[:,None]*self.width+np.arange(x0,x1)[None,:]).ravel(),np.int64)

    def count(self,g):
        y0,y1,x0,x1=self.bounds(g);return (y1-y0)*(x1-x0)


@dataclass(frozen=True)
class ImageMeta:
    sample_id:str
    source_sha256:str
    height:int
    width:int


@dataclass(frozen=True)
class InitialEvidence:
    meta:ImageMeta
    m0:np.ndarray
    sam2_logits:np.ndarray

    def __post_init__(self):
        m=frozen(self.m0,bool);z=frozen(self.sam2_logits,np.float32)
        if m.shape!=(self.meta.height,self.meta.width) or z.shape!=(256,256) or not np.isfinite(z).all():
            raise ValueError('Invalid initial evidence')
        object.__setattr__(self,'m0',m);object.__setattr__(self,'sam2_logits',z)


@dataclass(frozen=True)
class Snapshot:
    initial:InitialEvidence
    z:np.ndarray
    m:np.ndarray
    terminal:np.ndarray
    active:tuple
    stage:int
    version:int
    signature:str

    @property
    def owner(self):return OwnerMap(*self.m.shape)


def snapshot(initial,z,terminal,active,stage,version,*,_prev_z=None,_prev_m=None,_z_tag=None,_m_tag=None,_skip_finite=False):
    same_z = (_prev_z is not None and z is _prev_z and _prev_m is not None)
    z = frozen(z, np.float64)
    if _z_tag is not None:
        register_array_tag(z, _z_tag)
    m = _prev_m if same_z else frozen(z>0, bool)
    if not same_z and _m_tag is not None:
        register_array_tag(m, _m_tag)
    terminal = frozen(terminal, bool); active = tuple(sorted(active))
    if not same_z and not _skip_finite and not np.isfinite(z).all():
        raise ValueError('Nonfinite current state')
    sig = digest(initial.meta, initial.m0, z, m, terminal, tuple(g.key for g in active), stage, version)
    return Snapshot(initial, z, m, terminal, active, stage, version, sig)


class CanonicalState:
    def __init__(self,evidence):
        self._bundle=(snapshot(evidence,np.where(evidence.m0,1.,-1.),np.zeros((256,256),bool),roots(),0,0),())

    @property
    def current(self):return self._bundle[0]

    @property
    def ledger(self):return tuple(dict(r) for r in self._bundle[1])

    def work_mask(self):
        m=self.current.m;h,w=m.shape
        return frozen(m[np.arange(256)[:,None]*h//256,np.arange(256)[None,:]*w//256],bool)


@dataclass(frozen=True)
class DeltaCandidate:
    granule:Granule
    version:int
    snapshot_signature:str
    native_shape:tuple
    theta:tuple
    indices:np.ndarray
    delta:np.ndarray
    proposed_z:np.ndarray
    finite:bool
    added:int
    removed:int
    signature:str


def candidate_signature(c):
    return digest(c.granule.key,c.version,c.snapshot_signature,c.native_shape,c.theta,
                  c.indices,c.delta,c.proposed_z,c.finite,c.added,c.removed)


def make_candidate(s,g,theta):
    if g not in s.active:raise ValueError('Candidate must belong to active snapshot')
    if len(theta)!=3:raise ValueError('Exactly three affine coefficients required')
    theta=tuple(float(v) for v in theta);indices=s.owner.indices(g)
    y,x=indices//s.owner.width,indices%s.owner.width
    xi=2*((x+.5)*256/s.owner.width-g.x)/g.size-1
    eta=2*((y+.5)*256/s.owner.height-g.y)/g.size-1
    with np.errstate(over='ignore',invalid='ignore'):
        delta=frozen(theta[0]+theta[1]*xi+theta[2]*eta,np.float64)
        proposed=frozen(s.z.ravel()[indices]+delta,np.float64)
    old=s.m.ravel()[indices];new=proposed>0
    finite=bool(np.isfinite(theta).all() and np.isfinite(delta).all() and np.isfinite(proposed).all())
    c=DeltaCandidate(g,s.version,s.signature,s.m.shape,theta,indices,delta,proposed,finite,
                     int((~old&new).sum()),int((old&~new).sum()),'')
    from dataclasses import replace
    return replace(c,signature=candidate_signature(c))


def child_theta(theta,quadrant):
    dy,dx=divmod(quadrant,2);a,ax,ay=theta
    return (a+((2*dx-1)*ax+(2*dy-1)*ay)/2,ax/2,ay/2)


def context_read(s,g,padding):
    grid=s.owner.grid();y,x=grid//256,grid%256
    take=(y>=max(0,g.y-padding))&(y<min(256,g.y+g.size+padding))&(x>=max(0,g.x-padding))&(x<min(256,g.x+g.size+padding))
    return frozen(s.z[take],np.float64)


class StageRouter:
    @staticmethod
    def begin_sequential(state,branch_id):
        return SequentialStageTransaction(state,branch_id)

    @staticmethod
    def fork_children(s,parent,branch_id):
        if parent not in s.active or parent.stage>=3 or s.owner.count(parent)==0:
            raise ValueError('Invalid lookahead parent')
        if s.terminal[parent.slices].any():raise ValueError('Terminal parent')
        child_state=CanonicalState.__new__(CanonicalState)
        child_state._bundle=(snapshot(s.initial,s.z,s.terminal,parent.children(),s.stage+1,s.version+1),())
        return SequentialStageTransaction(child_state,branch_id)

    @staticmethod
    def apply_groups(state,groups):return StageRouter.apply(state,[r for group in groups for r in group])

    @staticmethod
    def apply(state,decisions):
        s=state.current;decisions=list(decisions)
        if len(decisions)!=len(s.active) or len({g for g,a,c in decisions})!=len(decisions) or {g for g,a,c in decisions}!=set(s.active):
            raise ValueError('Stage must decide every active granule exactly once')
        if not s.active:raise ValueError('No active stage')
        # Validate the whole batch before any state, route or ledger mutation.
        occupied=np.zeros((256,256),bool);checked=[];next_active=[]
        for g,action,c in sorted(decisions,key=lambda r:r[0]):
            if g.stage!=s.stage or occupied[g.slices].any() or s.terminal[g.slices].any():
                raise ValueError('Owner/terminal conflict')
            occupied[g.slices]=True
            if action not in ['A','R','D']:raise ValueError('Unknown action')
            if action=='D':next_active.extend(g.children())
            if action=='R':
                if not isinstance(c,DeltaCandidate) or c.granule!=g or c.version!=s.version or c.snapshot_signature!=s.signature or c.native_shape!=s.m.shape:
                    raise ValueError('Candidate lineage/version/owner mismatch')
                if not c.finite or not np.isfinite(c.theta).all() or not np.isfinite(c.delta).all() or not np.isfinite(c.proposed_z).all():
                    raise ValueError('Nonfinite candidate')
                if candidate_signature(c)!=c.signature or make_candidate(s,g,c.theta).signature!=c.signature:
                    raise ValueError('Candidate shape/signature/values mismatch')
            checked.append((g,action,c))
        z=s.z.copy();terminal=s.terminal.copy();records=[]
        for g,action,c in checked:
            count=s.owner.count(g);added=removed=0;changed=0;outside_diff=0
            if action=='R':
                prior=z.copy();outside=np.ones(z.size,bool);outside[c.indices]=False
                old=z.ravel()[c.indices]>0
                z.ravel()[c.indices]=c.proposed_z
                new=z.ravel()[c.indices]>0
                added=int((~old&new).sum());removed=int((old&~new).sum());changed=added+removed
                outside_diff=int((z.ravel()[outside].view(np.uint64)!=prior.ravel()[outside].view(np.uint64)).sum())
                if outside_diff or (added,removed)!=(c.added,c.removed):raise AssertionError('Local write differs from evaluated candidate')
            if action in ['A','R']:terminal[g.slices]=True
            status='R_EMPTY_OWNER' if action=='R' and count==0 else 'R_NO_BINARY_CHANGE' if action=='R' and changed==0 else action
            records.append(dict(source_version=s.version,stage=s.stage,granule=g.key,action=action,
                candidate_hash=c.signature if action=='R' else '',owner_elements=count,added=added,removed=removed,changed=changed,
                outside_changed=outside_diff,status=status,snapshot_signature=s.signature,GT_read=False))
        next_s=snapshot(s.initial,z,terminal,next_active,s.stage+1,s.version+1)
        if not np.array_equal(next_s.m,next_s.z>0):raise AssertionError('Continuous/binary state mismatch')
        # One immutable snapshot pointer is the externally visible commit boundary.
        state._bundle=(next_s,state._bundle[1]+tuple(records))
        return records


class SequentialStageTransaction:
    """V2.1 extension: current-snapshot decisions, one checked publication.

    The legacy StageRouter.apply implementation is intentionally unchanged.
    Only this Native adapter owns the private publication pointer.
    """
    def __init__(self,state,branch_id):
        if not isinstance(branch_id,str) or not branch_id:raise ValueError('Branch identity required')
        self.state=state;self.entry_bundle=state._bundle;self.entry=state.current
        if not self.entry.active:raise ValueError('No active stage')
        self.branch_id=branch_id;self.current=self.entry;self.pending=list(sorted(self.entry.active,key=lambda g:(g.y,g.x,g.size)))
        self.next_active=[];self.records=[];self.applied=[];self.closed=False
        occupied=np.zeros((256,256),bool)
        for g in self.pending:
            if g.stage!=self.entry.stage or occupied[g.slices].any() or self.entry.terminal[g.slices].any():
                raise ValueError('Initial Owner/terminal conflict')
            occupied[g.slices]=True

    def step(self,g,action,candidate=None,direction=None):
        if self.closed or not self.pending or g!=self.pending[0]:raise ValueError('Fixed unprocessed grain order required')
        s=self.current
        if action not in ('A','R','D'):raise ValueError('Unknown action')
        if not s.owner.count(g) and action!='A':raise ValueError('Empty Owner is terminal-A only')
        if action!='R' and candidate is not None:raise ValueError('A/D cannot carry a candidate')
        if action=='D' and g.stage>=3:raise ValueError('Leaf cannot D')
        z=s.z.copy();terminal=s.terminal.copy();added=removed=0
        if action=='R':
            c=candidate
            if (not isinstance(c,DeltaCandidate) or c.granule!=g or c.version!=s.version
                    or c.snapshot_signature!=s.signature or c.native_shape!=s.m.shape):
                raise ValueError('Stale/foreign candidate')
            if not c.finite or candidate_signature(c)!=c.signature or make_candidate(s,g,c.theta).signature!=c.signature:
                raise ValueError('Invalid Native candidate')
            if direction not in ('ADD','REMOVE'):raise ValueError('Explicit R direction required')
            sign=1 if direction=='ADD' else -1
            if np.any(sign*c.delta < -1e-10):raise ValueError('Nonmonotone direction')
            total=c.proposed_z-np.where(s.initial.m0.ravel()[c.indices],1.,-1.)
            if len(total) and np.max(np.abs(total))>3+1e-10:raise ValueError('Cumulative Native B3 violated')
            if c.added+c.removed==0 or (direction=='ADD' and c.removed) or (direction=='REMOVE' and c.added):
                raise ValueError('Nonexecutable/wrong-direction R')
            z.ravel()[c.indices]=c.proposed_z;added,removed=c.added,c.removed
            outside=np.ones(z.size,bool);outside[c.indices]=False
            if not np.array_equal(z.ravel()[outside].view(np.uint64),s.z.ravel()[outside].view(np.uint64)):
                raise ValueError('Outside-owner write')
        if action in ('A','R'):terminal[g.slices]=True
        remaining=self.pending[1:]
        next_snapshot=snapshot(s.initial,z,terminal,remaining,s.stage,s.version+1)
        rec=dict(source_version=s.version,snapshot_signature=s.signature,branch_id=self.branch_id,stage=s.stage,
            granule=g.key,action=action,direction=direction if action=='R' else '',candidate_hash=candidate.signature if candidate else '',
            owner_elements=s.owner.count(g),added=added,removed=removed,changed=added+removed,outside_changed=0,GT_read=False)
        # No private field is changed until this microstep has been fully checked.
        self.pending=remaining;self.current=next_snapshot;self.records.append(rec);self.applied.append((g,action,candidate))
        if action=='D':self.next_active.extend(g.children())
        return rec

    def publish(self):
        if self.closed or self.pending:raise ValueError('Incomplete/closed transaction')
        if self.state._bundle is not self.entry_bundle:raise ValueError('Formal entry changed during transaction')
        if len(self.applied)!=len(self.entry.active) or {g for g,_,_ in self.applied}!=set(self.entry.active):
            raise ValueError('Stage coverage mismatch')
        # Revalidate the complete microstep history, including its immutable
        # source signatures, before publishing the sole formal state pointer.
        replay=SequentialStageTransaction(self.state,self.branch_id)
        if len(self.records)!=len(self.applied):raise ValueError('Ledger coverage mismatch')
        for (g,a,c),record in zip(self.applied,self.records):
            verified=replay.step(g,a,c,record.get('direction') if a=='R' else None)
            if verified!=record:raise ValueError('Ledger/source replay mismatch')
        if replay.current.signature!=self.current.signature:raise ValueError('Microstep snapshot mismatch')
        expected_z=self.entry.z.copy();expected_terminal=self.entry.terminal.copy();children=[]
        for g,a,c in self.applied:
            if a=='R':expected_z.ravel()[c.indices]=c.proposed_z
            if a in ('A','R'):expected_terminal[g.slices]=True
            else:children.extend(g.children())
        if tuple(sorted(children))!=tuple(sorted(self.next_active)):raise ValueError('Child frontier mismatch')
        if not np.array_equal(expected_z.view(np.uint64),self.current.z.view(np.uint64)) or not np.array_equal(expected_terminal,self.current.terminal):
            raise ValueError('Sequential replay mismatch')
        published=snapshot(self.entry.initial,expected_z,expected_terminal,children,self.entry.stage+1,self.current.version)
        occupied=np.zeros((256,256),bool)
        for g in children:
            if occupied[g.slices].any() or published.terminal[g.slices].any():raise ValueError('Invalid next frontier')
            occupied[g.slices]=True
        self.state._bundle=(published,self.entry_bundle[1]+tuple(dict(r) for r in self.records));self.closed=True
        self.current=published
        return published
