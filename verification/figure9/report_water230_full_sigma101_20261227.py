#!/usr/bin/env python3
"""Strict-dose report for the full-coverage Water230 sigma101 rerun."""
from pathlib import Path
import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

from compare_water230_joint_grid_dose import fluka

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'results/water230-full-sigma101-20261227/angle11/gpu'
OUT=RUN.parent/'analysis'
X=(np.arange(2000)+.5)*.02

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(y): return np.maximum(y,0)/np.max(y)
def err(y,r):
 d=y-r
 return {'mae':float(np.mean(np.abs(d))),'rmse':float(np.sqrt(np.mean(d*d)))}

def main():
 log=(RUN/'run.log').read_text()
 assert 'Step 2000, t = 40/40' in log and 'Solver completed.' in log
 d=np.genfromtxt(RUN/'dose_components_audit.csv',names=True,delimiter=',')
 s=np.genfromtxt(RUN/'secondary_score_partition.csv',names=True,delimiter=',')
 assert len(d)==len(s)==2000
 np.testing.assert_allclose(d['depth_cm']-.01,X,rtol=0,atol=2e-11)
 np.testing.assert_allclose(d['last_total'],d['primary_material']+d['secondary_material'],rtol=2e-13,atol=2e-13)
 np.testing.assert_allclose(s['secondary_material'],d['secondary_material'],rtol=2e-13,atol=2e-13)
 fl,_=fluka(); fp=fl['beam_primary'].mean(0); ft=fl['matched'].mean(0)
 gpu={'primary':d['primary_material'],'total':d['last_total']}
 refs={'primary':fp,'total':ft}
 metrics={}
 for k in gpu:
  metrics[k]={'absolute_MeV_per_cm':err(gpu[k],refs[k]),
              'each_peak_normalized_percentage_points':err(100*norm(gpu[k]),100*norm(refs[k])),
              'FLUKA_peak_relative_percentage_points':err(100*(gpu[k]-refs[k])/np.max(refs[k]),np.zeros_like(refs[k])),
              'gpu_peak_MeV_per_cm':float(np.max(gpu[k])),'FLUKA_peak_MeV_per_cm':float(np.max(refs[k])),
              'peak_bias_percent':float(100*(np.max(gpu[k])/np.max(refs[k])-1)),
              'gpu_peak_depth_cm':float(X[np.argmax(gpu[k])]),'FLUKA_peak_depth_cm':float(X[np.argmax(refs[k])])}
 OUT.mkdir(parents=True,exist_ok=True)
 np.savetxt(OUT/'water230_11x11_full_sigma101_paper_T_idd.csv',np.column_stack([X,fp,gpu['primary'],ft,gpu['total'],d['secondary_material']]),delimiter=',',comments='',header='depth_cm,FLUKA_primary, GPU_primary_Eq108, FLUKA_total_matched, GPU_total_Eq108_plus_Eq109, GPU_secondary_Eq109')
 sigma=Path(json.loads((RUN/'run_manifest.json').read_text())['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
 source=Path(json.loads((RUN/'run_manifest.json').read_text())['environment']['BFPN_JOINT_BIRTH_SOURCE'])
 srcman=json.loads((source.parent/'joint_source_manifest.json').read_text())
 meta={'case':'Water230 cuboid','grid':'11x11','transport_depth_cm':40,'T':'paper Eq. (27), solver --eq15-straggling','elastic_jump':'disabled',
       'sigma101':{'path':str(sigma),'sha256':sha(sigma),'construction':'full Water230 FLUKA primary ICODE 101 count / actual primary path','reliable_support_MeV':[16.54,234.10],'incident_group_sigma_cm_inverse':0.00926562},
       'secondary_source':{'path':str(source),'sha256':sha(source),'manifest':str(source.parent/'joint_source_manifest.json'),'manifest_sha256':sha(source.parent/'joint_source_manifest.json'),'mode':srcman['mode'],'seeds':srcman['seeds'],'not_used':'Water100 110-MeV partial-coverage birth source'},
       'dose_formula':'Strict Eq. (10.8) primary_material + Eq. (10.9) secondary_material; last_total verified at all depth bins.',
       'FLUKA_reference':'mean of three audited Water230 chart-deposition seeds; primary=beam_primary; total=beam_primary+matched chart secondary.',
       'metrics':metrics}
 (OUT/'water230_11x11_full_sigma101_metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
 fig,axs=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
 fig.suptitle('Water230 · 11×11 · full Water230 σ₁₀₁ + matched primary-101 source · paper T · no jump')
 for row,k in enumerate(('primary','total')):
  title='Primary · Eq. (10.8)' if k=='primary' else 'Total · Eq. (10.8) + Eq. (10.9)'
  for label,y,color,ls in [('FLUKA',refs[k],'#222222','--'),('GPU full σ₁₀₁ + Water230 101 source',gpu[k],'#187b67','-')]:
   axs[row,0].plot(X,y,color=color,ls=ls,lw=1.35,label=label)
   axs[row,1].plot(X,100*norm(y),color=color,ls=ls,lw=1.35,label=label)
  axs[row,0].set(xlim=(0,40),xlabel='Depth (cm)',ylabel='MeV/cm per incident proton',title=f'{title} · absolute')
  axs[row,1].set(xlim=(0,40),xlabel='Depth (cm)',ylabel='Percent of own peak',title=f'{title} · peak normalized')
  axs[row,1].yaxis.set_major_formatter(PercentFormatter(100))
  for a in axs[row]:a.grid(alpha=.25);a.legend(fontsize=8)
 fig.savefig(OUT/'water230_11x11_full_sigma101_paper_T_idd.png',dpi=180)
 with PdfPages(OUT/'water230_11x11_full_sigma101_paper_T_idd.pdf') as pdf:pdf.savefig(fig)
 plt.close(fig)
 print(json.dumps(metrics,indent=2));print(OUT/'water230_11x11_full_sigma101_paper_T_idd.pdf')
if __name__=='__main__':main()
