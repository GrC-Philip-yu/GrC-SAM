"""CPU contracts, with optional strict loading of externally supplied locked weights."""
import os,sys,unittest,importlib,pkgutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from grc_sam import GrCSAM
from grc_sam.models.evidence_head import GlobalLocalEvidence,NativeChildDetailEncoder
from grc_sam.models.memory import SequentialThreeWayMemory
from grc_sam.utils.geometry import OwnerMap,roots
from grc_sam.utils.config import load_config
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
class SmokeTests(unittest.TestCase):
 def test_imports(self):
  import grc_sam
  for m in pkgutil.walk_packages(grc_sam.__path__,'grc_sam.'):importlib.import_module(m.name)
 def test_configs(self):
  for name,lam,bias in [('coco2017',2e-5,-2.197225),('pascal_voc',5e-5,0.),('big_highres',1e-5,-2.197225)]:
   c=load_config(ROOT/'configs'/f'{name}.yaml')
   self.assertEqual(c['defer_work_cost']['scale'],lam);self.assertEqual(c['rem_bias'],bias)
 def test_parent_anchor_continuity(self):
  cfg=load_config(ROOT/'configs/coco2017.yaml');e=GlobalLocalEvidence(cfg)
  a=torch.randn(2,1,32,32);r=torch.randn_like(a)
  out=e(torch.randn(2,41,32,32),torch.randn(2,256),torch.randn(2,64,32,32),stage=1,parent_add=a,parent_remove=r,child_detail=e.child_detail_encoder(torch.randn(2,5,64,64)))
  self.assertTrue(torch.equal(out['add_logits'],a));self.assertTrue(torch.equal(out['remove_logits'],r))
  self.assertEqual(int(torch.count_nonzero(e.child_detail_encoder(torch.randn(1,5,64,64)))),0)
 def test_disjoint_owner_supports(self):
  owner=OwnerMap(359,517);ids=np.concatenate([owner.indices(g) for g in roots()])
  self.assertEqual(ids.size,359*517);self.assertEqual(np.unique(ids).size,ids.size)
  for g in roots()[::89]:
   children=np.concatenate([owner.indices(c) for c in g.children()])
   self.assertTrue(np.array_equal(np.sort(children),owner.indices(g)))
 def test_risk_matrix_identity(self):
  cfg=load_config(ROOT/'configs/coco2017.yaml');m=SequentialThreeWayMemory(GlobalLocalEvidence(cfg),object(),cfg)
  for fpc,fnc in [(1.,1.),(2.,0.75)]:
   m.cfg.update(fp_cost=fpc,fn_cost=fnc)
   mask=torch.arange(100)%2==0;add=torch.rand(100);remove=torch.rand(100)
   c=m.costs(add,remove,mask,1000,4.,torch.tensor(0.4));p=c['wrong'].mean()
   self.assertTrue(torch.allclose(c['matrix']@torch.stack([1-p,p]),c['risks'][[0,2,1]],rtol=1e-5,atol=1e-8))
 def test_strict_external_checkpoints(self):
  paths=os.environ.get('GRC_TEST_CHECKPOINTS','').split(os.pathsep)
  paths=[p for p in paths if p]
  if not paths:return
  from grc_sam.utils.checkpoint import load_model
  for p in paths:
   cfg=load_config(ROOT/'configs/coco2017.yaml')
   model=load_model(cfg,p,'cpu',backend=__import__('types').SimpleNamespace())
   self.assertEqual(len(model.state_dict()),101)
 def test_ece(self):
  from grc_sam.utils.metrics import ece
  self.assertAlmostEqual(ece([0.,1.],[0.,1.]),0.)
if __name__=='__main__':unittest.main(verbosity=2)
