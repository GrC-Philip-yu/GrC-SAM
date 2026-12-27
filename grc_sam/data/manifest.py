"""Portable instance manifests; all relative paths resolve from the manifest."""
import json
from pathlib import Path
def load_manifest(path,require_gt=True):
    path=Path(path);doc=json.loads(path.read_text())
    rows=doc['instances'] if isinstance(doc,dict) else doc
    out=[]
    for row in rows:
        item={'id':str(row['id'])}
        for key in ('image','init_mask','gt_mask','npz'):
            if key in row:
                p=Path(row[key]);item[key]=p if p.is_absolute() else path.parent/p
        if 'image' not in item or ('init_mask' not in item and 'npz' not in item):raise ValueError('Image and initial mask required')
        if require_gt and not ('gt_mask' in item or 'npz' in item):raise ValueError('Ground truth required')
        out.append(item)
    return out
