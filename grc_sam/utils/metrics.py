import numpy as np
from grc_sam.utils.runtime import mask_iou, boundary_iou
def ece(probability,target,bins=15):
    p=np.asarray(probability).ravel();y=np.asarray(target).ravel()
    if p.size!=y.size or not p.size or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid probabilities')
    total=0.
    for i in range(bins):
        selected=(p>=i/bins)&((p<(i+1)/bins) if i<bins-1 else (p<=1))
        if selected.any():total+=selected.mean()*abs(p[selected].mean()-y[selected].mean())
    return float(total)
