#!/usr/bin/env python3
"""Plot Water100 baseline measured T and paper T against common FLUKA."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np
from report_sigma101_material_cases import gather, X

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'results/water100-paper-T-20261227/angle11/gpu'
OUT=RUN.parent/'analysis'

def norm(y):return np.maximum(y,0)/np.max(y)
def err(y,ref):
 d=y-ref
 return {'mae':float(np.mean(abs(d))),'rmse':float(np.sqrt(np.mean(d*d)))}
def main():
 log=(RUN/'run.log').read_text();assert 'Step 2000, t = 40/40' in log and 'Solver completed.' in log
 found=gather('water100');assert found is not None
 _,base_curves,provenance=found
 assert '11x11' in base_curves
 # gather() checks the archived baseline file hashes and converts it to MeV/cm.
 measured=base_curves['11x11']
 d=np.genfromtxt(RUN/'dose_components_audit.csv',names=True,delimiter=',')
 s=np.genfromtxt(RUN/'secondary_score_partition.csv',names=True,delimiter=',')
 assert len(d)==len(s)==2000
 np.testing.assert_allclose(d['depth_cm']-.01,X,rtol=0,atol=1e-11)
 paper={'primary':d['primary_continuous'],'matched_protons':d['primary_continuous']+s['secondary_continuous']}
 ref=base_curves['FLUKA']
 curves={'Measured T (Water100 baseline)':measured,'Paper Eq. (27) T':paper}
 metrics={}
 for part in ('primary','matched_protons'):
  metrics[part]={}
  for name,c in curves.items():
   metrics[part][name]={'absolute_MeV_per_cm':err(c[part],ref[part]),
    'FLUKA_peak_relative_percentage_points':err(100*(c[part]-ref[part])/ref[part].max(),np.zeros_like(ref[part])),
    'own_peak_normalized_percentage_points':err(100*norm(c[part]),100*norm(ref[part])),
    'gpu_peak':float(c[part].max()),'FLUKA_peak':float(ref[part].max()),
    'peak_bias_percent':float(100*(c[part].max()/ref[part].max()-1))}
 OUT.mkdir(parents=True,exist_ok=True)
 cols=[X,ref['primary'],measured['primary'],paper['primary'],ref['matched_protons'],measured['matched_protons'],paper['matched_protons']]
 names=['depth_cm','FLUKA_primary','GPU_primary_measured_T','GPU_primary_paper_T','FLUKA_matched_total','GPU_total_measured_T','GPU_total_paper_T']
 np.savetxt(OUT/'water100_11x11_T_comparison_idd.csv',np.column_stack(cols),delimiter=',',comments='',header=','.join(names))
 (OUT/'water100_11x11_T_comparison_metrics.json').write_text(json.dumps({'case':'water100 cuboid','grid':'11x11','T_inputs':{'baseline':'measured zero_path_absolute_T.csv','comparison':'paper Eq. (27), solver-generated'},'unchanged': ['sigma101','joint 101 birth source','stopping table','grid and transport settings'], 'FLUKA_provenance':provenance,'metrics':metrics},indent=2)+'\n')
 fig,axes=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
 fig.suptitle('Water100 cuboid · 11×11 · measured T vs paper Eq. (27) T')
 colors={'FLUKA':'#222222','Measured T (Water100 baseline)':'#bd672b','Paper Eq. (27) T':'#187b67'}
 for row,part in enumerate(('primary','matched_protons')):
  title='Primary' if part=='primary' else 'Total (primary + matched secondary)'
  series={'FLUKA':ref[part],**{k:v[part] for k,v in curves.items()}}
  for name,y in series.items():
   axes[row,0].plot(X,y,color=colors[name],ls='--' if name=='FLUKA' else '-',lw=1.25,label=name)
   axes[row,1].plot(X,100*norm(y),color=colors[name],ls='--' if name=='FLUKA' else '-',lw=1.25,label=name)
  axes[row,0].set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='MeV/cm per incident proton',title=f'{title} · absolute')
  axes[row,1].set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='Percent of each curve peak',title=f'{title} · each peak normalized')
  axes[row,1].yaxis.set_major_formatter(PercentFormatter(100))
  for ax in axes[row]:ax.grid(alpha=.25);ax.legend(fontsize=8)
 fig.savefig(OUT/'water100_11x11_T_comparison_idd.png',dpi=180)
 with PdfPages(OUT/'water100_11x11_T_comparison_idd.pdf') as pdf:pdf.savefig(fig)
 plt.close(fig)
 print(json.dumps(metrics,indent=2));print(OUT/'water100_11x11_T_comparison_idd.pdf')
if __name__=='__main__':main()
