from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from grc_sam.utils.config import load_config
from grc_sam.utils.checkpoint import load_model
from grc_sam.data.manifest import load_manifest
from grc_sam.utils.runtime import *
def parser(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--sam2-checkpoint');p.add_argument('--sam2-config');p.add_argument('--device',default='cuda:0')
    return p
def setup(a):
    cfg=load_config(a.config)
    if a.sam2_checkpoint:cfg['sam2_checkpoint']=a.sam2_checkpoint
    if a.sam2_config:cfg['sam2_config']=a.sam2_config
    if '${' in cfg['sam2_checkpoint']:raise ValueError('Set SAM2_CHECKPOINT or --sam2-checkpoint')
    return cfg,load_model(cfg,a.checkpoint,a.device)
