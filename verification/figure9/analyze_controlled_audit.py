"""Compare completed controlled water230 runs without fitting or depth shifts."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'controlled_audit'
def norm(y):
    y=np.maximum(y,0)
    return y/y.max()
def crossing(x,y,level=.8):
    p=int(np.argmax(y))
    k=np.flatnonzero(y[p:]<=level)
    if not len(k): return float('nan')
    i=p+k[0]
    return float(x[i-1]+(level-y[i-1])/(y[i]-y[i-1])*(x[i]-x[i-1]))

runs={'baseline':ROOT/'paper2000_xy14_angle11/water230'}
for s in sorted(OUT.glob('*/water230/status.json')):
    if json.loads(s.read_text()).get('complete') and not s.parent.parent.name.endswith('_notransport'):
        runs[s.parent.parent.name]=s.parent
labels={'baseline':'Baseline: literal penalty', 'weighted':'T-weighted penalty',
        'eq61':'Eq61 input slope restored','weighted_eq61':'T-weighted + Eq61',
        'projected':'Initial DG projection','weighted_projected':'T-weighted + initial DG projection',
        'reference_secondary':'Published independent secondary table',
        'weak_reference_secondary':'Weak source + independent table','weak_shared':'Weak source + shared table'}
fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
metrics=[]; validations={}
base=np.genfromtxt(runs['baseline']/'dose_components_audit.csv',delimiter=',',names=True)
ledger={'interval_cm':[float(base['depth_cm'][0]),float(base['depth_cm'][-1])],
        'nominal_injected_energy_MeV':230.0,
        'note':'Raw water scores for unit normalized initial mass. Trapezoidal integration excludes [0,0.02] cm. Source is the saved endpoint-centered source; this is a scoring diagnostic, not a complete lateral/angular boundary closure.'}
for key in ['primary_material','primary_continuous','secondary_material','source_energy']:
    ledger[key+'_integral']=float(np.trapezoid(base[key],base['depth_cm']))
ledger['material_total_integral']=ledger['primary_material_integral']+ledger['secondary_material_integral']
ledger['material_minus_source_integral']=ledger['material_total_integral']-ledger['source_energy_integral']
(OUT/'energy_ledger.json').write_text(json.dumps(ledger,indent=2))
lf,la=plt.subplots(figsize=(8,4.5),layout='constrained')
def cumulative(y):
    return np.r_[0,np.cumsum(.5*(y[1:]+y[:-1])*np.diff(base['depth_cm']))]
total=base['primary_material']+base['secondary_material']
la.plot(base['depth_cm'],cumulative(total),label='Material primary + secondary')
la.plot(base['depth_cm'],cumulative(total-base['source_energy']),label='Material minus source (diagnostic)')
la.axhline(230,color='k',ls='--',label='Injected kinetic energy: 230 MeV')
la.set(xlabel='Depth (cm)',ylabel='Cumulative raw score (MeV / injected proton)',
       title='Water 230 MeV | energy accounting, without peak normalization')
la.grid(alpha=.2);la.legend(fontsize=8)
lf.savefig(OUT/'energy_ledger.pdf');lf.savefig(OUT/'energy_ledger.png',dpi=170)
for name,folder in runs.items():
    d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
    n=json.loads((folder/'run_manifest.json').read_text())['user_grids']['nx']
    assert len(d)==n and all(np.isfinite(d[k]).all() for k in d.dtype.names)
    p=np.loadtxt(folder/'idd_output.txt'); t=np.loadtxt(folder/'idd_total_output.txt')
    residual=float(np.max(np.abs(t[:,1]-d['primary_material']-d['secondary_material'])))
    assert residual<1e-10
    validations[name]={'rows':len(d),'total_raw_sum_residual':residual,
        'primary_material_max_change_vs_baseline':float(np.max(np.abs(d['primary_material']-base['primary_material']))) if len(d)==len(base) else None}
    for col,mode in enumerate(['primary','total']):
        x=d['depth_cm']; raw=d['primary_material'] if mode=='primary' else t[:,1]; y=norm(raw)
        tx,ty=np.loadtxt(ROOT/'target'/f'water230_{mode}.csv',delimiter=',',skiprows=1).T
        mask=(tx>=x[0])&(tx<=x[-1])
        err=100*(np.interp(tx[mask],x,y)-ty[mask])
        braw=base['primary_material'] if mode=='primary' else base['primary_material']+base['secondary_material']
        delta=100*(y-np.interp(x,base['depth_cm'],norm(braw)))
        metrics.append({'variant':name,'mode':mode,'pdf_vertex_max_pp':float(abs(err).max()),
            'pdf_vertex_rmse_pp':float(np.sqrt(np.mean(err*err))),
            'pdf_delta_r80_mm':10*(crossing(x,y)-crossing(tx,ty)),
            'entrance_peak_ratio':float(y[0]),'raw_peak':float(max(raw)),
            'max_change_vs_baseline_pp':float(abs(delta).max())})
        for row in range(2):
            axes[row,col].plot(x,y,label=labels.get(name,name),lw=1.2)
        if name=='baseline':
            for row in range(2):
                axes[row,col].plot(tx,ty,'r--',label='Target PDF',lw=1.5)
for col,mode in enumerate(['primary','total']):
    reference=ROOT.parent.parent.parent/'BFPn_GPU/fluka_inputs/paper_homogeneous/water_230'
    fn='idd_primary_output.txt' if mode=='primary' else 'idd_secondary_difference.txt'
    f=np.loadtxt(reference/fn); fy=norm(f[:,1 if mode=='primary' else 3])
    for row in range(2):
        ax=axes[row,col]
        ax.plot(f[:,0],fy,'k:',label='FLUKA',lw=1)
        ax.set(xlabel='Depth (cm)',ylabel='Normalized IDD',xlim=(0,36 if row==0 else 6))
        ax.set_title(f'Water 230 MeV | {mode} | Eq112/113'+(' | entrance' if row else ''))
        ax.grid(alpha=.2); ax.legend(fontsize=7)
fig.savefig(OUT/'comparison.pdf');fig.savefig(OUT/'comparison.png',dpi=170)
with (OUT/'metrics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=metrics[0].keys());w.writeheader();w.writerows(metrics)
(OUT/'validation.json').write_text(json.dumps(validations,indent=2))
print(json.dumps(metrics,indent=2))

energy={}
for ng in [500,1000]:
    folder=OUT/f'energy{ng}_notransport/water230'
    status=folder/'status.json'
    if status.exists() and json.loads(status.read_text()).get('complete'):
        energy[ng]=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
if len(energy)==2:
    results=[]
    for mode in ['primary','total']:
        d0,d1=energy[500],energy[1000]
        def curve(d):
            return norm(d['primary_material'] if mode=='primary' else d['primary_material']+d['secondary_material'])
        x=d0['depth_cm'];y0=curve(d0);y1=curve(d1)
        results.append({'mode':mode,'ng1000_minus_500_max_pp':float(100*abs(y1-y0).max()),
            'delta_r80_mm':10*(crossing(x,y1)-crossing(x,y0))})
    (OUT/'energy_grid_diagnostic.json').write_text(json.dumps(results,indent=2))
    print('No-transport homogeneous Ng diagnostic:',json.dumps(results,indent=2))
