"""Native-edge geometry for equal square Query/KV, no explicit RoPE adapter."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F


def sample_packed_views(tensor,bounds,grids):
    """One shared frame, packed local grids; never B full feature-map copies."""
    if tensor.shape[0]!=1 or not grids:raise ValueError('Shared singleton frame and grids required')
    shape=grids[0][0].shape
    if any(y.shape!=shape or x.shape!=shape for y,x in grids):raise ValueError('Same-size grids required')
    yy=torch.cat([g[0] for g in grids],0);xx=torch.cat([g[1] for g in grids],0)
    out=sample(tensor,bounds,yy,xx)
    return out.reshape(1,tensor.shape[1],len(grids),*shape)[0].permute(1,0,2,3)


@dataclass(frozen=True)
class Window:
    bounds: tuple
    side: int
    crop_bounds: tuple = None
    native_support: tuple = None


def support_bounds(owner,g,cfg):
    y0,y1,x0,x1=owner.bounds(g)
    halo=max(cfg['minimum_halo_pixels'],round(cfg['halo_fraction']*max(y1-y0,x1-x0)))
    return max(0,y0-halo),min(owner.height,y1+halo),max(0,x0-halo),min(owner.width,x1+halo)


def root_window(owner,g,cfg):
    s=support_bounds(owner,g,cfg);h,w=owner.shape
    a=s[0]*64//h;b=(s[1]*64+h-1)//h;c=s[2]*64//w;d=(s[3]*64+w-1)//w
    need=max(b-a,d-c)
    side=8 if need<=8 else 16
    if need>16:raise ValueError(f'Root square exceeds16: {g.key} {owner.shape} {s} need={need}')
    y=max(0,min(64-side,math.floor((a+b-side)/2)));x=max(0,min(64-side,math.floor((c+d-side)/2)))
    bounds=(y*h/64,(y+side)*h/64,x*w/64,(x+side)*w/64)
    if not(bounds[0]<=s[0] and bounds[1]>=s[1] and bounds[2]<=s[2] and bounds[3]>=s[3]):
        raise ValueError('Root coverage mismatch')
    return Window(bounds,side,None,s)


def child_window(owner,g,cfg):
    a,b,c,d=support_bounds(owner,g,cfg);h=b-a;w=d-c;L=max(h,w)
    if L<=0:raise ValueError('Empty child query support')
    y=a-(L-h)//2;x=c-(L-w)//2
    query=(y,y+L,x,x+L)
    crop=(y-1.5*L,y+2.5*L,x-1.5*L,x+2.5*L)
    return Window(query,16,crop,(a,b,c,d))


def centers(bounds,h,w,device='cpu'):
    a,b,c,d=bounds
    y=a+(torch.arange(h,dtype=torch.float64,device=device)+.5)*(b-a)/h-.5
    x=c+(torch.arange(w,dtype=torch.float64,device=device)+.5)*(d-c)/w-.5
    return torch.meshgrid(y,x,indexing='ij')


def sample(tensor,bounds,yy,xx,padding='border'):
    a,b,c,d=bounds
    grid=torch.stack((2*(xx+.5-c)/(d-c)-1,2*(yy+.5-a)/(b-a)-1),-1).to(tensor.dtype)
    return F.grid_sample(tensor,grid[None],mode='bilinear',padding_mode=padding,align_corners=False)


def inside(bounds,yy,xx):
    a,b,c,d=bounds
    return ((yy+.5>=a)&(yy+.5<b)&(xx+.5>=c)&(xx+.5<d))[None,None]


def intersects(a,b):
    return max(a[0],b[0])<min(a[1],b[1]) and max(a[2],b[2])<min(a[3],b[3])


def warp(tensor,bounds,yy,xx):
    return sample(tensor,bounds,yy,xx,padding='zeros')*inside(bounds,yy,xx).to(tensor.dtype)


def area_project(feature,bounds,native_shape):
    # Ledger features are stored on exact Native Owner pixel cells.
    a,b,c,d=bounds;H,W=native_shape;h,w=feature.shape[-2:];device=feature.device
    yedges=torch.arange(9,device=device,dtype=torch.float64)*H/8
    xedges=torch.arange(9,device=device,dtype=torch.float64)*W/8
    p=torch.arange(h,device=device,dtype=torch.float64)+a
    q=torch.arange(w,device=device,dtype=torch.float64)+c
    wy=(torch.minimum(yedges[1:,None],p[None]+1)-torch.maximum(yedges[:-1,None],p[None])).clamp_min(0).to(feature.dtype)
    wx=(torch.minimum(xedges[1:,None],q[None]+1)-torch.maximum(xedges[:-1,None],q[None])).clamp_min(0).to(feature.dtype)
    sums=torch.einsum('ih,bchw,jw->bcij',wy,feature,wx)
    weight=(wy.sum(1)[:,None]*wx.sum(1)[None,:])[None,None]
    return sums,weight


def crop_rgb(rgb,window,mean):
    bounds=window.crop_bounds;L=round(window.bounds[1]-window.bounds[0]);n=4*L
    image=torch.as_tensor(np.array(rgb,copy=True)).permute(2,0,1)[None].float()/255
    yy,xx=centers(bounds,n,n)
    # Store the needed interpolation neighborhood directly in RGB space.
    # A dyadic canvas extent also preserves integer/half-integer crop centers
    # exactly when grid_sample converts FP32 normalized coordinates back.
    cy0=math.floor(float(yy.min()))-2;cx0=math.floor(float(xx.min()))-2
    need_h=math.ceil(float(yy.max()))+3-cy0;need_w=math.ceil(float(xx.max()))+3-cx0
    ch=1 << (need_h-1).bit_length();cw=1 << (need_w-1).bit_length()
    canvas=image.new_tensor(mean)[None,:,None,None].expand(1,3,ch,cw).clone()
    iy0=max(0,cy0);iy1=min(rgb.shape[0],cy0+ch)
    ix0=max(0,cx0);ix1=min(rgb.shape[1],cx0+cw)
    if iy1>iy0 and ix1>ix0:
        canvas[:,:,iy0-cy0:iy1-cy0,ix0-cx0:ix1-cx0]=image[:,:,iy0:iy1,ix0:ix1]
    out=sample(canvas,(cy0,cy0+ch,cx0,cx0+cw),yy,xx,padding='zeros')
    arr=out[0].permute(1,2,0).numpy().astype(np.float32)
    a,b,c,d=bounds
    meta=dict(crop_native_bounds=list(bounds),query_bounds=list(window.bounds),
        padding=dict(top=max(0.,-a),bottom=max(0.,b-rgb.shape[0]),left=max(0.,-c),right=max(0.,d-rgb.shape[1])),
        raster_hw=[n,n],crop_affine=[[1.,0.,c],[0.,1.,a]],
        resize_hw=[1024,1024],resize_scale=1024/n,FG_hw=[64,64],
        query_FG_center_indices=[24,39],neutral_rgb=list(mean),fractional_origin_allowed=True)
    return arr,meta
