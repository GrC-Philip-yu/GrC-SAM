"""Rollout-scoped static observation packets, excluding Current/ST channel35."""
from dataclasses import dataclass
import torch
from grc_sam.utils.spatial import centers,support_bounds,sample_packed_views


@dataclass(frozen=True)
class FineStaticPacket:
    immutable:torch.Tensor
    bounds:tuple
    yy:torch.Tensor
    xx:torch.Tensor
    indices:object
    native_y:torch.Tensor
    native_x:torch.Tensor

    def tokens(self,current):
        if current.shape!=(1,1,32,32):raise ValueError('Live Current/ST shape')
        return torch.cat((self.immutable[:,:35],current,self.immutable[:,35:]),1)


class FineStaticCache:
    def __init__(self,instance,rollout,binding,generation,cfg):
        self.instance=instance;self.rollout=rollout;self.binding=binding
        self.generation=generation;self.packets={};self.guides={};self.closed=False
        self.hits=0;self.misses=0
        self.cfg=dict(cfg)

    def check(self,generation):
        if self.closed or generation!=self.generation:raise ValueError('Closed/stale rollout or parameter generation')

    def key(self,frame,grain,window,image,initial):
        return (self.instance,self.rollout,self.binding,self.generation,id(frame),grain.key,tuple(window.bounds),window.side,
            tuple(window.crop_bounds) if window.crop_bounds is not None else None,tuple(frame.bounds),frame.origin,
            tuple((id(t),t._version,str(t.device),str(t.dtype),tuple(t.shape)) for t in (frame.fl,frame.fg,frame.pos,image,initial)))

    def prepare(self,frame,owner,grains,windows,image,initial,generation):
        self.check(generation)
        if len(grains)!=len(windows) or len({g.key for g in grains})!=len(grains):raise ValueError('Unique grain/window packet mapping required')
        pending=[(g,w,self.key(frame,g,w,image,initial)) for g,w in zip(grains,windows)]
        pending=[x for x in pending if x[2] not in self.packets]
        if not pending:return
        H,W=owner.shape;device=frame.fl.device
        bounds=[support_bounds(owner,g,self.cfg) for g,w,k in pending]
        grids=[centers(b,32,32,device) for b in bounds]
        fl=sample_packed_views(frame.fl,frame.bounds,grids)
        rgb=sample_packed_views(image,(0,H,0,W),grids)
        m0=sample_packed_views(initial,(0,H,0,W),grids)
        coords=[]
        for (g,w,k),(yy,xx) in zip(pending,grids):
            a,b,c,d=owner.bounds(g)
            coords.append(torch.stack(((xx+.5)/W,(yy+.5)/H,(xx+.5-c)/max(1,d-c),(yy+.5-a)/max(1,b-a))).float())
        immutable=torch.cat((fl,rgb,m0,torch.stack(coords)),1)
        if immutable.shape!=(len(pending),40,32,32):raise ValueError('Immutable packet channel order')
        for i,((g,w,k),b,(yy,xx)) in enumerate(zip(pending,bounds,grids)):
            idx=owner.indices(g)
            ny=torch.tensor((idx//W).copy(),device=device,dtype=torch.float64)[None]
            nx=torch.tensor((idx%W).copy(),device=device,dtype=torch.float64)[None]
            self.packets[k]=FineStaticPacket(immutable[i:i+1],b,yy,xx,idx,ny,nx)

    def get(self,frame,owner,grain,window,image,initial,generation):
        self.check(generation);key=self.key(frame,grain,window,image,initial)
        if key in self.packets:self.hits+=1
        else:
            self.misses+=1;self.prepare(frame,owner,[grain],[window],image,initial,generation)
        return self.packets[key]

    def guide(self,module,g0,generation):
        self.check(generation);key=(id(g0),g0._version,tuple((id(p),p._version) for p in module.parameters()))
        if key not in self.guides:self.guides[key]=module(g0)
        return self.guides[key]

    def close(self):
        self.packets.clear();self.guides.clear();self.closed=True
