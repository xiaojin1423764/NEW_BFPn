#!/usr/bin/env python3
"""Rescore archived Bone100/Bone230 psi with strict Eq. (10.8)+(10.9) moments."""
from pathlib import Path
import csv, json, hashlib, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from report_water230_matched_integral_20261227 import material_refs, DENSITY
from run_sigma101_material_cases import WORK

OUT=WORK/'analysis'/'bone_full_sigma101_moment_20261227'
CASES=('bone100','bone230')
X=(np.arange(2000)+.5)*.02

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(y):
    return np.maximum(y,0.)/np.max(y)
def err(y,r):
    delta=y-r
    return {'mae':float(np.mean(np.abs(delta))), 'rmse':float(np.sqrt(np.mean(delta**2)))}
def load(case):
    run=WORK/case/'angle11/full'
    audit=np.genfromtxt(run/'dose_components_audit.csv',names=True,delimiter=',')
    part=np.genfromtxt(run/'secondary_score_partition.csv',names=True,delimiter=',')
    assert len(audit)==len(part)==2000
    np.testing.assert_allclose(audit['depth_cm']-.01,X,rtol=0,atol=2e-11)
    np.testing.assert_allclose(audit['last_total'],audit['primary_material']+audit['secondary_material'],rtol=3e-13,atol=3e-13)
    np.testing.assert_allclose(audit['secondary_material'],part['secondary_material'],rtol=3e-13,atol=3e-13)
    den=DENSITY['bone']
    gpu_primary=den*audit['primary_material']
    gpu_total=den*audit['last_total']
    fluka_primary,fluka_total=material_refs(case)
    man=json.loads((run/'run_manifest.json').read_text())
    sigma=Path(man['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
    source=Path(man['environment']['BFPN_JOINT_BIRTH_SOURCE'])
    status=json.loads((run/'status.json').read_text())
    assert status['complete'] and status['steps']==2000
    assert '--eq15-straggling' in man['command']
    return dict(run=run,den=den,gp=gpu_primary,gt=gpu_total,fp=fluka_primary,ft=fluka_total,
                sigma=sigma,source=source,manifest=man)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results={c:load(c) for c in CASES}
    metrics={}
    csv_path=OUT/'bone100_bone230_full_moment_idd.csv'
    cols=[X]
    names=['depth_cm']
    for c,r in results.items():
        for key,y in [('FLUKA_primary',r['fp']),('GPU_primary_Eq108',r['gp']),('FLUKA_total_matched',r['ft']),('GPU_total_Eq108_Eq109',r['gt'])]:
            names.append(f'{c}_{key}_MeV_per_cm');cols.append(y)
        metrics[c]={}
        for label,gpu,fluka in [('primary',r['gp'],r['fp']),('total',r['gt'],r['ft'])]:
            metrics[c][label]={
                'absolute_MeV_per_cm':err(gpu,fluka),
                'each_peak_normalized_percentage_points':err(100*norm(gpu),100*norm(fluka)),
                'gpu_peak_MeV_per_cm':float(gpu.max()),'fluka_peak_MeV_per_cm':float(fluka.max()),
                'peak_bias_percent':float(100*(gpu.max()/fluka.max()-1)),
                'gpu_peak_depth_cm':float(X[gpu.argmax()]),'fluka_peak_depth_cm':float(X[fluka.argmax()])}
    np.savetxt(csv_path,np.column_stack(cols),delimiter=',',comments='',header=','.join(names))
    pdf=OUT/'bone100_bone230_full_moment_idd.pdf'
    pngs=[]
    with PdfPages(pdf) as pages:
        for c,r in results.items():
            fig,axs=plt.subplots(2,2,figsize=(11.69,8.27),layout='constrained',sharex=True)
            fig.suptitle(f'{c} · 11×11 · existing psi · full primary/secondary energy moments\n'
                         'paper Eq. (27) T · primary sigma101 · no transport rerun')
            for row,(score,title) in enumerate([('primary','Primary · Eq. (10.8), including primary removal'),('total','Total · Eq. (10.8)+(10.9)')]):
                gpu=r['gp'] if score=='primary' else r['gt']
                fluka=r['fp'] if score=='primary' else r['ft']
                for col,normalized in enumerate([False,True]):
                    ax=axs[row,col]
                    gy=100*norm(gpu) if normalized else gpu
                    fy=100*norm(fluka) if normalized else fluka
                    ax.plot(X,fy,'--',lw=1.35,color='#222222',label='FLUKA')
                    ax.plot(X,gy,lw=1.45,color='#187b67',label='GPU')
                    ax.set(xlim=(0,40),title=title+(' · own peak normalized' if normalized else ' · absolute'),xlabel='Depth (cm)',ylabel='Percent of own peak' if normalized else 'MeV/cm per incident proton')
                    if normalized: ax.yaxis.set_major_formatter(PercentFormatter(100))
                    ax.grid(alpha=.25);ax.legend(fontsize=9)
            pages.savefig(fig)
            png=OUT/f'{c}_full_moment_idd.png';fig.savefig(png,dpi=180);pngs.append(png)
            plt.close(fig)
    provenance={}
    for c,r in results.items():
        provenance[c]={
            'run_manifest':str(r['run']/'run_manifest.json'),
            'run_binary_sha256':r['manifest']['binary_sha256'],
            'dose_audit_sha256':sha(r['run']/'dose_components_audit.csv'),
            'primary_sigma101_path':str(r['sigma']),'primary_sigma101_sha256':sha(r['sigma']),
            'joint_101_source_path':str(r['source']),'joint_101_source_sha256':sha(r['source']),
            'T':'Eq. (27), generated by --eq15-straggling',
            'scoring':'GPU primary = density*primary_material; GPU total = density*last_total = density*(primary_material+secondary_material)',
            'metrics':metrics[c]}
    (OUT/'metrics_and_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(pdf)
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
