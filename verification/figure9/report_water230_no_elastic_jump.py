#!/usr/bin/env python3
"""Compare Water230 cuboid 11x11 with the archived primary elastic jump disabled."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter

from compare_water230_joint_grid_dose import fluka
from compare_water230_primary_sigma101 import load

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'results/water230-no-elastic-jump-20261227/angle11/full'
JUMP = ROOT / 'results/water230-primary-sigma101-20261216/angle11/full'
OUT = RUN.parent / 'analysis'


def normalized(y):
    return y / np.max(y)


def errors(y, ref):
    d = y - ref
    return {'mae': float(np.mean(np.abs(d))), 'rmse': float(np.sqrt(np.mean(d*d)))}


def main():
    assert 'Step 2000, t = 40/40' in (RUN/'run.log').read_text()
    dose = np.genfromtxt(RUN/'dose_components_audit.csv', names=True, delimiter=',')
    sec = np.genfromtxt(RUN/'secondary_score_partition.csv', names=True, delimiter=',')
    assert len(dose) == len(sec) == 2000
    x = dose['depth_cm'] - .01
    np.testing.assert_allclose(dose['depth_cm'], sec['depth_cm'], atol=2e-12, rtol=0)
    nojump = {'primary': dose['primary_continuous'],
              'total': dose['primary_continuous'] + sec['secondary_continuous']}
    xj, pj, sj = load(JUMP, corrected=True)
    np.testing.assert_allclose(xj, x, atol=1e-12, rtol=0)
    jump = {'primary': pj, 'total': pj+sj}
    seeds, _ = fluka()
    ref = {'primary': seeds['beam_primary'].mean(axis=0),
           'total': seeds['matched'].mean(axis=0)}
    np.testing.assert_allclose(seeds['depth_cm'].mean(axis=0), x, atol=1e-12, rtol=0)
    metrics = {}
    for part in ('primary', 'total'):
        metrics[part] = {}
        for label, curve in (('no_jump', nojump[part]), ('with_jump_archive', jump[part])):
            metrics[part][label] = {
                'absolute_MeV_per_cm': errors(curve, ref[part]),
                'own_peak_normalized_percentage_points': errors(100*normalized(curve), 100*normalized(ref[part])),
                'gpu_peak_MeV_per_cm': float(curve.max()),
                'FLUKA_peak_MeV_per_cm': float(ref[part].max()),
                'peak_bias_percent': float(100*(curve.max()/ref[part].max()-1)),
                'own_peak_normalized_MAE_pp': float(np.mean(np.abs(100*normalized(curve)-100*normalized(ref[part])))),
                'own_peak_normalized_RMSE_pp': float(np.sqrt(np.mean((100*normalized(curve)-100*normalized(ref[part]))**2))),
            }
    OUT.mkdir(exist_ok=True)
    columns = [x, ref['primary'], jump['primary'], nojump['primary'],
               ref['total'], jump['total'], nojump['total']]
    names = ['depth_cm','FLUKA_primary','GPU_primary_with_jump','GPU_primary_no_jump',
             'FLUKA_matched_total','GPU_total_with_jump','GPU_total_no_jump']
    np.savetxt(OUT/'water230_cuboid_11x11_no_jump_idd.csv', np.column_stack(columns),
               delimiter=',', comments='', header=','.join(names))
    meta = {'case':'water230 cuboid','angles':'11x11','depth_steps':2000,
            'change':'unset BFPN_PRIMARY_ELASTIC_JUMP only',
            'archived_run':str(JUMP),'no_jump_run':str(RUN), 'metrics':metrics}
    (OUT/'water230_cuboid_11x11_no_jump_metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
    fig, axes = plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
    fig.suptitle('Water230 cuboid · 11×11 · elastic jump removed only')
    for row, part in enumerate(('primary','total')):
        axes[row,0].plot(x,ref[part],color='#111111',lw=1.5,label='FLUKA')
        axes[row,0].plot(x,jump[part],color='#bd672b',lw=1.1,label='GPU with jump (desktop baseline)')
        axes[row,0].plot(x,nojump[part],color='#187b67',lw=1.2,label='GPU without jump')
        axes[row,0].set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='MeV/cm per incident proton',title=f'{part.capitalize()} · absolute')
        for label,curve,color in (('FLUKA',ref[part],'#111111'),('with jump',jump[part],'#bd672b'),('no jump',nojump[part],'#187b67')):
            axes[row,1].plot(x,normalized(curve),color=color,lw=1.2,label=label)
        axes[row,1].set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='Percent of each curve peak',title=f'{part.capitalize()} · each curve peak normalized')
        axes[row,1].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in axes[row]: ax.grid(alpha=.25); ax.legend(fontsize=8)
    pdf=OUT/'water230_cuboid_11x11_no_jump_idd.pdf'
    png=OUT/'water230_cuboid_11x11_no_jump_idd.png'
    fig.savefig(pdf); fig.savefig(png,dpi=180); plt.close(fig)
    print(json.dumps(metrics,indent=2))
    print(pdf)

if __name__=='__main__': main()
