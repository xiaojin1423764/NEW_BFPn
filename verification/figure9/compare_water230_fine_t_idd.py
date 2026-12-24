"""Replay the measured-T IDD with denser FLUKA thin-foil input tables."""
import csv
import json
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from run_water230_fine_t import OUT, ROOT, sha, write_json


PRIOR = OUT.parent/'nominal'
REFERENCE = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt'


def normalized(y):
    return 100*np.maximum(y,0)/y.max()


def replay(tag, table, baseline):
    folder=OUT/'results'/'idd'/tag
    folder.mkdir(parents=True,exist_ok=True)
    cmd=baseline['command'].copy()
    cmd[cmd.index('--output-dir')+1]=str(folder)
    idx=cmd.index('--primary-straggling-scale-table')
    if tag!='previous_replay':
        cmd[idx:idx+2]=['--primary-straggling-absolute-table',str(table)]
    binary=Path(cmd[0])
    if sha(binary)!=baseline['binary_sha256']:
        raise ValueError(f'Executable no longer matches the archived experiment: {binary}')
    manifest=dict(command=cmd,binary_sha256=baseline['binary_sha256'],
                  environment=baseline['environment'],table_sha256=sha(table),
                  source_manifest_sha256=sha(PRIOR/'run_manifest.json'))
    mpath,dpath,spath=folder/'run_manifest.json',folder/'dose_components_audit.csv',folder/'status.json'
    if spath.exists():
        status=json.loads(spath.read_text())
        assert status['complete'] and status['dose_sha256']==sha(dpath)
        assert manifest==json.loads(mpath.read_text())
    else:
        assert not dpath.exists(), f'Unexpected prior output: {dpath}'
        write_json(mpath,manifest)
        env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
        env.update(baseline['environment'],OPENBLAS_NUM_THREADS='1')
        with (folder/'run.log').open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        audits=[dict(w.split('=',1) for w in line.split() if '=' in w)
                for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        assert len(audits)==2
        for a in audits:
            assert float(a['max_true_rel']) < 1e-9 and int(a['significant_breakdown'])==0
            assert int(a['significant_maxiter'])==0
        write_json(spath,dict(complete=True,dose_sha256=sha(dpath),pcg_audits=audits))
    return read_dose(dpath)


def read_dose(path):
    d=np.genfromtxt(path,delimiter=',',names=True)
    assert len(d)==2000 and np.isfinite(d['primary_continuous']).all(),path
    np.testing.assert_allclose(d['depth_cm'],.02*np.arange(1,2001),atol=1e-10,rtol=0)
    return d['depth_cm'],d['primary_continuous']


def plot_t():
    d=np.genfromtxt(OUT/'T_energy_nodes.csv',delimiter=',',names=True)
    e=d['energy_MeV']
    fig,(ax,low)=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for a in (ax,low):
        a.plot(e,d['T_original'],'k:',label='Original equation')
        a.plot(e,d['T_previous'],'--',color='#2877a5',label='Previous five-point input')
        a.plot(e,d['T_long'],'.',color='#888888',label='Long foil')
        a.errorbar(e,d['T_zero_path'],yerr=d['T_zero_path_se'],fmt='o-',ms=3,capsize=2,
                   color='#bd4828',label='New FLUKA, zero-path extrapolation ±1 SE')
        a.set(xlabel='Proton energy (MeV)',ylabel='Variance rate ρT (MeV²/cm)')
        a.grid(alpha=.2)
    ax.set(title='Full energy grid',xlim=(0,265))
    low.set(title='Low-energy detail',xlim=(.75,15.5))
    low.legend(fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'T_comparison.{ext}',dpi=170)
    plt.close(fig)


def main():
    plot_t()
    baseline=json.loads((PRIOR/'run_manifest.json').read_text())
    prior_table=OUT.parent/'nominal_T_scale.csv'
    assert sha(prior_table)==baseline['table_sha256']
    x,archived=read_dose(PRIOR/'dose_components_audit.csv')
    curves={}
    for tag,table in [('previous_replay',prior_table),
                      ('fine_zero_path',OUT/'zero_path_absolute_T.csv'),
                      ('fine_long_foil',OUT/'long_foil_absolute_T.csv')]:
        print(f'Replay {tag}',flush=True)
        x,y=replay(tag,table,baseline)
        curves[tag]=y
    np.testing.assert_allclose(curves['previous_replay'],archived,atol=5e-7,rtol=3e-7)
    ref=np.loadtxt(REFERENCE)
    rnorm=normalized(ref[:,1])
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    ax.plot(ref[:,0],1000*ref[:,1],color='black',ls=':',label='FLUKA primary')
    bx.axhline(0,color='black',lw=.9,ls=':')
    names=['depth_cm']
    data=[x]
    metrics=[]
    for (tag,y),color,label in zip(curves.items(),('#2877a5','#bd4828','#42845c'),
                                  ('Previous five-point T','Fine T, zero-path','Fine T, long foil')):
        yp=normalized(y)
        err=yp-np.interp(x,ref[:,0],rnorm)
        ax.plot(x,y,label=label,color=color)
        bx.plot(x,err,label=label,color=color)
        names+= [f'{tag}_MeV_per_cm',f'{tag}_minus_FLUKA_pp']
        data+=[y,err]
        j=int(y.argmax())
        metrics.append(dict(run=tag,peak_MeV_per_cm=y[j],peak_depth_cm=x[j],
                            mae_pp=np.abs(err).mean(),rmse_pp=np.sqrt(np.mean(err**2))))
    ax.set(title='Absolute continuous primary IDD',xlim=(30,34.5),ylabel='MeV/cm per incident proton')
    bx.set(title='Peak-normalized difference from FLUKA',xlim=(0,40),ylabel='Difference (pp)')
    for a in (ax,bx):
        a.set_xlabel('Depth in water (cm)')
        a.grid(alpha=.2)
    ax.legend(fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'IDD_comparison.{ext}',dpi=170)
    plt.close(fig)
    np.savetxt(OUT/'IDD_curves.csv',np.column_stack(data),delimiter=',',header=','.join(names),comments='')
    with (OUT/'IDD_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':
    main()
