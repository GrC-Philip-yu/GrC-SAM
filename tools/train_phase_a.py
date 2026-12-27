from _common import *
from grc_sam.models.grc_sam import GrCSAM
from grc_sam.models.backbone import SAM2Adapter
from grc_sam.utils.descriptor import root_error_targets
from grc_sam.losses import locator_loss
from grc_sam.utils.calibration import calibrate_thresholds
def main():
    p=parser('Train localization projections and calibrate directional thresholds')
    p.add_argument('--train-manifest',required=True);p.add_argument('--val-manifest',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--lr',type=float,default=1e-4)
    a=p.parse_args();cfg,model=setup(a)
    for n,v in model.named_parameters():v.requires_grad_(n.startswith(model.localization_parameter_prefixes))
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=1e-4)
    set_seed();train=load_manifest(a.train_manifest);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    for ep in range(1,a.epochs+1):
        model.train();model.backend.base.eval();random.shuffle(train)
        for item in train:
            rgb,m0,gt=read_sample(item)
            if not m0.any():continue
            try:
                pred=model.localization_forward(rgb,m0);loss=locator_loss(pred['locator'],root_error_targets(m0,gt))['locator']
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
            finally:model.release_rollout()
    records=[];model.eval()
    with torch.no_grad():
        for item in load_manifest(a.val_manifest):
            rgb,m0,gt=read_sample(item)
            if not m0.any():continue
            try:
                pred=model.localization_forward(rgb,m0);t=root_error_targets(m0,gt)
                records.append(dict(density_add=pred['locator']['add_logits'].sigmoid().detach().cpu().numpy().reshape(-1),density_remove=pred['locator']['remove_logits'].sigmoid().detach().cpu().numpy().reshape(-1),scores_add=pred['scores']['add'].detach().cpu().numpy().reshape(-1),scores_remove=pred['scores']['remove'].detach().cpu().numpy().reshape(-1),errors_add=t['errors_add'],errors_remove=t['errors_remove'],owner_area=t['owner_area']))
            finally:model.release_rollout()
    cal=calibrate_thresholds(records)
    th={d.upper():float(cal[d]['tau']) for d in ('add','remove')}
    save_ckpt(out/'localizer.pt',model,cfg,th['ADD'],th['REMOVE'],a.epochs,0,{})
    write_json(out/'calibration.json',{'thresholds':th})
if __name__=='__main__':main()
