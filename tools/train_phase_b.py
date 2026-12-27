from _common import *
from grc_sam.training import train_phase_b
def main():
    p=parser('Train or adapt the refiner with frozen localization')
    p.add_argument('--train-manifest',required=True);p.add_argument('--val-manifest',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--epochs',type=int,default=None);p.add_argument('--lr-old',type=float,default=None);p.add_argument('--lr-new',type=float,default=None);p.add_argument('--warmup',type=int,default=None)
    a=p.parse_args();cfg,model=setup(a);th=model.router.thresholds; training=cfg['training']
    train_phase_b('refiner',model,model.backend,load_manifest(a.train_manifest),load_manifest(a.val_manifest),cfg,th['ADD'],th['REMOVE'],epochs=a.epochs or training['epochs'],lr_old=a.lr_old or training['lr_old'],lr_new=a.lr_new or training['lr_new'],warmup_updates=a.warmup if a.warmup is not None else training['warmup'],val_rem_bias=cfg['rem_bias'],output_dir=a.output_dir)
if __name__=='__main__':main()
