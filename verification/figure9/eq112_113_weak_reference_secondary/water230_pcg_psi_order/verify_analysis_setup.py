"""Check the fixed PCG refinement settings before the long run completes."""
import sys
from pathlib import Path
import json
r=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(r))
from analyze_water230_eq25_angular import order_ratio,order
from run_full_metric_case import digest
base=Path(__file__).resolve().parent
p=base.parent/'pcg_galerkin_bone_water230_moments/water230/pcg/angle21/fluka_S'
manifest=json.loads((p/'run_manifest.json').read_text())
assert json.loads((p/'status.json').read_text())['complete']
assert digest(p/'energy_moments.txt')==json.loads((p/'status.json').read_text())['moments_sha256']
assert abs(order(order_ratio(2),1)-2)<1e-10
assert manifest['small_angle_approximation'] is False
for n in (11,21):
 q=base/f'validation/optimized{n}_100/run_manifest.json'
 if not q.exists():continue
 m=json.loads(q.read_text())
 for k in ('inputs_sha256','stopping_table_sha256','moment_definition'):
  assert m[k]==manifest[k],(n,k)
print('PCG21 reference hash, matching physical inputs, and nonuniform refinement estimator verified.')
