from _common import *
from grc_sam.evaluation import eval_split
def main():
    p=parser('Evaluate GrC-SAM2 on any initial-mask generator manifest')
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--variant',choices=['Full','B2','B3']+['A'+str(i) for i in range(1,10)],default='Full')
    p.add_argument('--limit',type=int);p.add_argument('--export-dir');p.add_argument('--neighbor-wake',type=int,default=0)
    a=p.parse_args();cfg,model=setup(a);items=load_manifest(a.manifest)
    if a.limit:items=items[:a.limit]
    if a.neighbor_wake:
        from grc_sam.evaluation import evaluate_neighbor_wake
        result=evaluate_neighbor_wake(model,items,cfg,a.neighbor_wake)
    else:
        result=eval_split(model,items,cfg,rem_bias=cfg['rem_bias'],variant=a.variant if not a.variant.startswith('A') else 'Full',hook_name=a.variant if a.variant.startswith('A') else None,return_rows=True,export_dir=a.export_dir)
    write_json(a.output,{'summary':result[0],'instances':result[1]})
if __name__=='__main__':main()
