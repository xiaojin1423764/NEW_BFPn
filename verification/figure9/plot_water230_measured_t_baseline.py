"""Overlay saved Water230 continuous primary IDDs with a common FLUKA reference."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT/'measured_T_repair'/'baseline_overlay'
REFERENCE = ROOT.parents[1]/'docs/projected_boltzmann/fluka_reference/paper_homogeneous/water_230_idd_primary_output.txt'
CASES = (
    ('baseline_11', 'Current baseline: original T, 11×11', '#374151', '-.',
     ROOT/'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S'),
    ('original_T_41', 'Experiment control: original T, 41×41', '#2877a5', '--',
     ROOT/'original_equation_input_audit/pooled_g20_min11'),
    ('measured_T_41', 'Independent experiment: measured T, 41×41', '#c44827', '-',
     ROOT/'measured_T_repair/nominal'),
)


def normalize(y):
    return 100*np.maximum(y,0)/y.max()


def main():
    OUT.mkdir(exist_ok=True)
    ref = np.loadtxt(REFERENCE)
    fx, fy = ref[:,0], 1000*ref[:,1]  # archived FLUKA dose is GeV/cm
    ref_norm = normalize(fy)
    np.testing.assert_allclose(ref_norm,100*ref[:,2],atol=1e-10,rtol=0)
    fig, grid = plt.subplots(2,2,figsize=(13.2,8.2),layout='constrained')
    full, peak, raw, residual = grid.flat
    full.plot(fx,ref_norm,':',color='black',lw=2,label='FLUKA primary')
    peak.plot(fx,ref_norm,':',color='black',lw=2)
    raw.plot(fx,fy,':',color='black',lw=2)
    residual.axhline(0,color='black',lw=1,ls=':')
    x = .02*np.arange(1,2001)
    fyd = np.interp(x,fx,fy)
    fnd = np.interp(x,fx,ref_norm)
    rows = [x,fyd,fnd]
    names = ['depth_cm','fluka_MeV_per_cm','fluka_normalized_percent']
    metrics = dict(fluka=dict(peak_MeV_per_cm=float(fy.max()),peak_depth_cm=float(fx[fy.argmax()])))
    for key,label,color,style,path in CASES:
        assert json.loads((path/'status.json').read_text())['complete'], path
        d = np.genfromtxt(path/'dose_components_audit.csv',delimiter=',',names=True)
        np.testing.assert_allclose(d['depth_cm'],x,atol=1e-11,rtol=0)
        y = d['primary_continuous']
        assert np.isfinite(y).all() and y.max()>0, path
        yn = normalize(y)
        err = yn-fnd
        for ax,values in ((full,yn),(peak,yn),(raw,y),(residual,err)):
            ax.plot(x,values,ls=style,color=color,lw=1.8,label=label)
        metrics[key] = dict(peak_MeV_per_cm=float(y.max()),peak_depth_cm=float(x[y.argmax()]),
                            mae_pp=float(np.abs(err).mean()),rmse_pp=float(np.sqrt(np.mean(err**2))),
                            source=str(path.relative_to(ROOT)))
        rows.extend([y,yn,err])
        names.extend([f'{key}_MeV_per_cm',f'{key}_normalized_percent',f'{key}_minus_fluka_pp'])
    full.set(title='Full depth · each curve normalized to its own peak',xlim=(0,40),ylabel='IDD (% of peak)')
    full.legend(loc='upper left',fontsize=8.5)
    peak.set(title='Bragg peak · normalized',xlim=(30,34.5),ylabel='IDD (% of peak)')
    raw.set(title='Bragg peak · absolute dose',xlim=(30,34.5),ylabel='IDD (MeV/cm per incident proton)')
    residual.set(title='Difference from FLUKA · normalized',xlim=(0,40),ylabel='Solver − FLUKA (pp)')
    for ax in grid.flat:
        ax.set_xlabel('Depth in water (cm)')
        ax.grid(alpha=.2)
    fig.suptitle('Water230 | Continuous primary IDD',fontsize=17)
    fig.supxlabel('Baseline: full transport, 14×14 transverse cells.  Both 41×41 runs: primary only, no transverse transport.',fontsize=10)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'water230_primary_idd.{ext}',dpi=180)
    plt.close(fig)
    np.savetxt(OUT/'curves.csv',np.column_stack(rows),delimiter=',',header=','.join(names),comments='')
    summary = json.dumps(metrics,indent=2)
    (OUT/'metrics.json').write_text(summary+'\n')
    print(summary)


if __name__ == '__main__':
    main()
