"""Dense infrastructure adapter over frozen G4 Owner/Snapshot, not a research head."""
from dataclasses import dataclass
import numpy as np
from grc_sam.utils.geometry import (
    CanonicalState, Granule, ImageMeta, InitialEvidence, digest, frozen, roots, snapshot,
)


def new_state(m0, instance_id='isolated', active=None):
    evidence = InitialEvidence(ImageMeta(instance_id, 'caller-bound-initial-mask', *m0.shape),
                               m0, np.zeros((256, 256), np.float32))
    state = CanonicalState(evidence)
    if active is not None:
        active = tuple(active)
        occupied = np.zeros((256, 256), bool)
        for grain in active:
            if grain.stage != active[0].stage or occupied[grain.slices].any():
                raise ValueError('Overlapping or mixed-depth initial Owners')
            occupied[grain.slices] = True
        state._bundle = (snapshot(evidence, state.current.z, state.current.terminal,
                                  active, active[0].stage, 0), ())
    return state


@dataclass(frozen=True)
class DenseEdit:
    grain: Granule
    version: int
    source_signature: str
    branch: str
    indices: np.ndarray
    add: np.ndarray
    remove: np.ndarray
    post: np.ndarray
    signature: str


def edit_signature(edit):
    return digest('dense-native-owner-v1', edit.grain.key, edit.version, edit.source_signature,
                  edit.branch, edit.indices, edit.add, edit.remove, edit.post)


def dense_edit(s, grain, add, remove, branch):
    if grain not in s.active or s.terminal[grain.slices].any():
        raise ValueError('Inactive or terminal Owner')
    idx = s.owner.indices(grain)
    add = frozen(add, bool); remove = frozen(remove, bool)
    if add.shape != idx.shape or remove.shape != idx.shape or (add & remove).any():
        raise ValueError('Dense support shape/overlap violation')
    old = s.m.ravel()[idx]
    if (add & old).any() or (remove & ~old).any():
        raise ValueError('Illegal ADD/REMOVE direction')
    post = s.z.ravel()[idx].copy()
    post[add] = 1.; post[remove] = -1.
    initial = np.where(s.initial.m0.ravel()[idx], 1., -1.)
    if not np.isfinite(post).all() or (len(post) and np.max(np.abs(post - initial)) > 3):
        raise ValueError('Nonfinite or cumulative B3 violation')
    from dataclasses import replace
    edit = DenseEdit(grain, s.version, s.signature, branch, frozen(idx), add, remove,
                     frozen(post), '')
    return replace(edit, signature=edit_signature(edit))


class DenseStage:
    """Private sequential updates and whole-frontier atomic publication.

    The old affine-only DeltaCandidate/StageRouter is deliberately not patched.
    All pixels and immutable snapshots use the original G4 Owner and hard rule.
    """
    def __init__(self, state, branch, order=None):
        self.state = state; self.branch = branch
        self.entry_bundle = state._bundle; self.entry = state.current
        self.current = self.entry
        self.pending = list(order if order is not None else self.entry.active)
        if set(self.pending) != set(self.entry.active) or len(self.pending) != len(set(self.pending)):
            raise ValueError('Frontier order/coverage mismatch')
        self.children = []; self.records = []; self.history = []; self.closed = False
        self._work_z = None; self._work_m = None

    def prepare(self, grain, action, edit=None):
        if self.closed or not self.pending or grain != self.pending[0]:
            raise ValueError('Stale, duplicate or out-of-order Owner')
        s = self.current
        if s.terminal[grain.slices].any() or grain not in s.active:
            raise ValueError('Terminal/inactive Owner')
        if action not in ('A', 'R', 'D'):
            raise ValueError('Unknown action')
        if not s.owner.count(grain) and action != 'A':
            raise ValueError('Empty Owner must terminal-A')
        if action == 'D' and grain.stage == 3:
            raise ValueError('Leaf cannot Defer')
        if action != 'R' and edit is not None:
            raise ValueError('A/D must not carry edits')
        z = s.z; terminal = s.terminal; added = removed = 0
        _z_tag = None; _m_tag = None; _skip_finite = False
        if action == 'R':
            if not isinstance(edit, DenseEdit) or edit.grain != grain or edit.branch != self.branch:
                raise ValueError('Foreign dense edit')
            if edit.version != s.version or edit.source_signature != s.signature:
                raise ValueError('Stale dense edit')
            rebuilt = dense_edit(s, grain, edit.add, edit.remove, self.branch)
            if edit.signature != edit_signature(edit) or rebuilt.signature != edit.signature:
                raise ValueError('Dense preview/rebuild mismatch')
            added = int(edit.add.sum()); removed = int(edit.remove.sum())
            if added + removed == 0:
                raise ValueError('Nonexecutable R')
            if not np.isfinite(edit.post).all():
                raise ValueError('Nonfinite edit.post')
            if self._work_z is None:
                self._work_z = np.array(s.z, copy=True, order='C')
                self._work_m = np.array(s.m, copy=True, order='C')
            # Safe because all granules in a single stage have mutually disjoint Owner pixels;
            # self.entry.z and self.entry.m are NEVER mutated.
            self._work_z.ravel()[edit.indices] = edit.post
            self._work_m.ravel()[edit.indices] = (edit.post > 0)
            z_view = self._work_z.view(); z_view.setflags(write=False)
            m_view = self._work_m.view(); m_view.setflags(write=False)
            z = z_view
            _z_tag = 'EDIT_Z:' + edit.signature
            _m_tag = 'EDIT_M:' + edit.signature
            _skip_finite = True
            from grc_sam.utils.geometry import register_array_tag
            register_array_tag(m_view, _m_tag)
            _prev_m_arg = m_view
        else:
            _prev_m_arg = s.m
        if action in ('A', 'R'):
            terminal = s.terminal.copy()
            terminal[grain.slices] = True
        remaining = self.pending[1:]
        if action == 'R':
            nxt = snapshot(s.initial, z, terminal, remaining, s.stage, s.version + 1,
                           _prev_z=z, _prev_m=_prev_m_arg, _z_tag=_z_tag, _m_tag=_m_tag, _skip_finite=True)
        else:
            nxt = snapshot(s.initial, z, terminal, remaining, s.stage, s.version + 1,
                           _prev_z=s.z, _prev_m=s.m)
        record = dict(grain=grain.key, action=action, version=s.version, next_version=nxt.version,
                      source_signature=s.signature, added=added, removed=removed,
                      branch=self.branch, outside_changed=0)
        return (s.signature, grain, action, edit, nxt, record)

    def accept_prepared(self, prepared):
        signature, grain, action, edit, nxt, record = prepared
        if signature != self.current.signature or not self.pending or grain != self.pending[0]:
            raise ValueError('Prepared step is stale')
        self.current = nxt; self.pending = self.pending[1:]
        if action == 'D':
            self.children.extend(grain.children())
        self.records.append(record); self.history.append((grain, action, edit))
        return record

    def step(self, grain, action, edit=None):
        return self.accept_prepared(self.prepare(grain, action, edit))

    def publish(self):
        if self.closed or self.pending or self.state._bundle is not self.entry_bundle:
            raise ValueError('Incomplete, stale or already-published stage')
        if self._work_z is not None:
            self._work_z.setflags(write=False)
            self._work_m.setflags(write=False)
        next_active = tuple(self.children)
        occupied = np.zeros((256, 256), bool)
        for grain in next_active:
            if occupied[grain.slices].any() or self.current.terminal[grain.slices].any():
                raise ValueError('Duplicate/terminal child Owner')
            occupied[grain.slices] = True
        published = snapshot(self.entry.initial, self.current.z, self.current.terminal,
                             next_active, self.entry.stage + 1, self.current.version)
        bundle = (published, self.entry_bundle[1] + tuple(self.records))
        self.state._bundle = bundle
        self.closed = True
        return next_active
