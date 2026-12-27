import os
from pathlib import Path
import yaml
def load_config(path):
    cfg=yaml.safe_load(os.path.expandvars(Path(path).read_text()))
    if not isinstance(cfg,dict): raise ValueError('Configuration must be a mapping')
    return cfg
