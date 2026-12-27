import copy
import torch
from grc_sam.models.grc_sam import GrCSAM
from grc_sam.models.router import SparseRouter
def load_model(cfg,checkpoint,device='cuda:0',backend=None):
    from grc_sam.models.backbone import SAM2Adapter
    backend=backend or SAM2Adapter(cfg,device=device)
    backend.fine_activation_recompute=False
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=GrCSAM(backend,copy.deepcopy(cfg),0.00003503378320601769,0.00003524266503518447).to(device)
    th=payload['thresholds']
    model.router=SparseRouter(float(th.get('ADD',th.get('add'))),float(th.get('REMOVE',th.get('remove'))))
    model.load_state_dict(payload['model'],strict=True)
    return model.eval()
