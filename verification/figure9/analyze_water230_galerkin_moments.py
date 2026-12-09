"""Compare water230 existing PCG11/Galerkin11 and new Galerkin11/21 vs FLUKA."""
import json,csv
from pathlib import Path
import numpy as np
from analyze_full_metric_cases import BASE,REFERENCE,load
from analyze_water_dst import normalized,crossing

OUT=BASE.parent/'water230_galerkin_psi_order'

def main():
    curves=[('pcg',11,load('water230','pcg',11))]
    for n in (11,21):
        p=OUT/f'angle{n}/fluka_S'
        assert json.loads((p/'status.json').read_text())['complete']
        d=np.genfromtxt(p/'dose_components_audit.csv',delimiter=',',names=True)
        assert len(d)==2000 and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        np.testing.assert_allclose(d['depth_cm'][-1],40,atol=1e-12)
        curves.append(('galerkin',n,{'x':d['depth_cm'],'primary':normalized(d['primary_continuous']),
           'total':normalized(d['primary_material']+d['secondary_material']),
           'manifest':json.loads((p/'run_manifest.json').read_text())}))
    baseline=curves[0][2]['manifest']
    for method,n,c in curves:
        for key in ('stopping_table_sha256','inputs_sha256','baseline_manifest_sha256'):
            assert c['manifest'][key]==baseline[key],(method,n,key)
    rows=[]
    for component in ('primary','total'):
        ref=np.loadtxt(REFERENCE/'water_230'/('idd_primary_output.txt' if component=='primary' else 'idd_secondary_difference.txt'))
        fy=normalized(ref[:,1 if component=='primary' else 3]);fx=ref[:,0]
        for method,n,c in curves:
            delta=100*(c[component]-np.interp(c['x'],fx,fy))
            mask=c['x']<=40
            rows.append({'case':'water230','component':component,'method':method,'angle':n,
              'full_mae_pp':float(np.mean(abs(delta[mask]))),
              'full_rmse_pp':float(np.sqrt(np.mean(delta[mask]**2))),
              'delta_r80_mm':10*(crossing(c['x'],c[component],.8)-crossing(fx,fy,.8))})
    with (OUT/'comparison_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'comparison_summary.json').write_text(json.dumps({'metrics':rows,'interval_cm':[0,40],
        'normalization':'own peak; display negatives clipped; no depth shift',
        'pcg21':'not computed'},indent=2)+'\n')
    for r in rows:print(r)

if __name__=='__main__':main()
