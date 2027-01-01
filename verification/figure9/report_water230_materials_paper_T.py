#!/usr/bin/env python3
"""Report corrected Water230 paper-T run on the shared materials solver/input path."""
import csv
import json
from pathlib import Path
import sys
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from compare_water230_joint_grid_dose import fluka

NEW = ROOT/'results/water230-paper-T-materials-20261227/angle11/gpu'
OLD = ROOT/'results/water230-paper-T-no-jump-20261227/angle11/gpu'
OUT = NEW.parent/'analysis'
X = (np.arange(2000)+.5)*.02


def load_gpu(path):
    assert 'Step 2000, t = 40/40' in (path/'run.log').read_text()
    p = np.genfromtxt(path/'dose_components_audit.csv', names=True, delimiter=',')
    s = np.genfromtxt(path/'secondary_score_partition.csv', names=True, delimiter=',')
    np.testing.assert_allclose(p['depth_cm']-.01, X, rtol=0, atol=2e-11)
    np.testing.assert_allclose(s['depth_cm'], p['depth_cm'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p['last_total'], p['primary_material']+p['secondary_material'], rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(s['secondary_material'], p['secondary_material'], rtol=2e-13, atol=2e-13)
    return {'primary': p['primary_material'], 'total': p['last_total']}


def normalize(y): return np.maximum(y, 0)/np.max(y)
def err(y, ref):
    d=y-ref
    return {'mae':float(np.mean(np.abs(d))), 'rmse':float(np.sqrt(np.mean(d*d)))}


def main():
    seeds, ref_seeds = fluka()
    ref={'primary':seeds['beam_primary'].mean(axis=0),
         'total':seeds['matched'].mean(axis=0)}
    corrected=load_gpu(NEW)
    old=load_gpu(OLD)
    assert (NEW/'run_manifest.json').is_file()
    table_hashes={name:{label:hashlib.sha256((folder/name).read_bytes()).hexdigest()
                         for label,folder in (('previous_path',OLD),('corrected_path',NEW))}
                  for name in ('sigma101_coefficients.csv','secondary_kernel_audit.csv','stopping_faces_audit.csv')}
    curves={'FLUKA':ref,'Previous Water230-specific path':old,'Corrected Water100 materials path':corrected}
    metrics={}
    for part in ('primary','total'):
        metrics[part]={}
        for name,c in curves.items():
            if name=='FLUKA': continue
            y=c[part]; r=ref[part]
            metrics[part][name]={
                'absolute_MeV_per_cm':err(y,r),
                'each_peak_normalized_percentage_points':err(100*normalize(y),100*normalize(r)),
                'FLUKA_peak_relative_percentage_points':err(100*(y-r)/r.max(),np.zeros_like(r)),
                'gpu_peak_MeV_per_cm':float(y.max()),'FLUKA_peak_MeV_per_cm':float(r.max()),
                'peak_bias_percent':float(100*(y.max()/r.max()-1)),
                'peak_depth_cm':float(X[y.argmax()]),'FLUKA_peak_depth_cm':float(X[r.argmax()])}
    OUT.mkdir(parents=True,exist_ok=True)
    cols=[X,ref['primary'],old['primary'],corrected['primary'],ref['total'],old['total'],corrected['total']]
    names=['depth_cm','FLUKA_primary','GPU_primary_previous_path','GPU_primary_corrected_materials_path',
           'FLUKA_primary_plus_matched_secondary','GPU_total_previous_path','GPU_total_corrected_materials_path']
    np.savetxt(OUT/'water230_11x11_corrected_paper_T_idd.csv',np.column_stack(cols),delimiter=',',comments='',header=','.join(names))
    meta={'case':'Water230 cuboid','grid':'11x11','T':'paper Eq. (27)','elastic_jump':'disabled',
          'corrected_solver_and_other_parameters':'same locked Water100 materials solver/config/input tables; only incident energy set to 230 MeV',
          'FLUKA_reference':'mean of the three audited Water230 chart-deposition seeds; primary=beam_primary; total=beam_primary+matched chart secondary',
          'fluka_reference_sha256':ref_seeds,
          'dose_formula':'strict Eq. (10.8) primary_material + Eq. (10.9) secondary_material; verified against last_total at every depth',
          'old_vs_corrected_path_table_sha256':table_hashes,
          'metrics':metrics}
    (OUT/'water230_11x11_corrected_paper_T_metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
    fig.suptitle('Water230 cuboid · 11×11 · paper Eq. (27) T · no elastic jump\nCorrected path uses the Water100 materials solver and water input tables')
    styles={'FLUKA':('#222222','--'),'Previous Water230-specific path':('#bd672b','-'),'Corrected Water100 materials path':('#187b67','-')}
    for row,part in enumerate(('primary','total')):
        title='Primary' if part=='primary' else 'Total: strict Eq. (10.8) + Eq. (10.9)'
        for name,c in curves.items():
            color,ls=styles[name]; y=c[part]
            axes[row,0].plot(X,y,label=name,color=color,ls=ls,lw=1.25)
            axes[row,1].plot(X,100*normalize(y),label=name,color=color,ls=ls,lw=1.25)
        axes[row,0].set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='MeV/cm per incident proton',title=f'{title} · absolute')
        axes[row,1].set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='Percent of each curve peak',title=f'{title} · each peak normalized')
        for ax in axes[row]: ax.grid(alpha=.25); ax.legend(fontsize=7.5)
    fig.savefig(OUT/'water230_11x11_corrected_paper_T_idd.png',dpi=180)
    with PdfPages(OUT/'water230_11x11_corrected_paper_T_idd.pdf') as pdf: pdf.savefig(fig)
    plt.close(fig)
    print(json.dumps(metrics,indent=2)); print(OUT/'water230_11x11_corrected_paper_T_idd.pdf')

if __name__=='__main__': main()
