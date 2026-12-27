from _common import *
def main():
    p=parser('Refine supplied initial masks without interactive prompts')
    p.add_argument('--image');p.add_argument('--initial-mask');p.add_argument('--manifest');p.add_argument('--output-dir',required=True)
    a=p.parse_args();cfg,model=setup(a)
    if a.manifest:items=load_manifest(a.manifest,require_gt=False)
    elif a.image and a.initial_mask:items=[{'id':Path(a.image).stem,'image':a.image,'init_mask':a.initial_mask}]
    else:p.error('Supply --manifest or --image and --initial-mask')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    wrap_evidence_bias(model.refiner.evidence,0.,cfg['rem_bias'])
    with torch.no_grad():
        for item in items:
            rgb=load_rgb(item['image']);m0=load_mask(item['init_mask'])
            try:
                mask=model(rgb,m0)['refinement']['mask'] if m0.any() else m0
                Image.fromarray(mask.astype(np.uint8)*255).save(out/(Path(item['id']).name+'.png'))
            finally:model.release_rollout()
if __name__=='__main__':main()
