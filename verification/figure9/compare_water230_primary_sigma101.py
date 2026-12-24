#!/usr/bin/env python3
"""Compare a completed primary-sigma101 control to its grid-matched run and FLUKA."""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
import numpy as np

from analyze_water230_joint_fluka_residual import OUT as CROSSING, compare as split_stopping, read, sha
from analyze_water230_joint_peak_attribution import spectrum_score
from compare_water230_joint_grid_dose import SEEDS, fluka, metrics, normalized, summary
from run_water230_primary_sigma101 import WORK, base, write
from summarize_range_shift import r80

COLORS = {'baseline': '#b5572c', 'sigma101': '#007b69', 'FLUKA': '#222222'}
LABELS = {'baseline': 'Original primary removal', 'sigma101': 'FLUKA primary 101 rate', 'FLUKA': 'FLUKA'}


def compare(x, y, ref):
    return {**metrics(x, y, ref), 'delta_peak_percent': float(100*(y.max()/ref.max()-1)),
            'R80_cm': r80(x, y), 'delta_R80_mm': 10*(r80(x, y)-r80(x, ref))}


def load(folder, corrected):
    status = json.loads((folder/'status.json').read_text())
    assert status['complete'] and status['steps'] == 2000
    h = status['hashes'] if corrected else status['output_sha256']
    for filename, digest in h.items():
        assert sha(folder/filename) == digest, filename
    dose, sec = [read(folder/f) for f in ('dose_components_audit.csv', 'secondary_score_partition.csv')]
    np.testing.assert_allclose(dose['depth_cm'], sec['depth_cm'], atol=2e-12, rtol=0)
    return dose['depth_cm']-.01, dose['primary_continuous'], sec['secondary_continuous']


def curve(ax, x, y, k):
    ax.plot(x, y, color=COLORS[k], label=LABELS[k], lw=1.5, ls='--' if k=='FLUKA' else '-')


def plot(path, n, x, scores, crossing):
    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(11.7,8.25), sharex='col', sharey='row', layout='constrained')
        fig.suptitle(f'Water230 | {n}×{n} | Primary removal table comparison\n'
                     'Hybrid total: modeled continuous proton scores + FLUKA complementary dose')
        for i, (row, ordinate) in enumerate(zip(axes, (lambda y:y, normalized))):
            for ax, lim in zip(row, ((0,40),(30,35))):
                for k,y in scores['hybrid_total'].items():
                    curve(ax,x, ordinate(y),k)
                ax.set_xlim(lim)
                ax.grid(alpha=.25)
                if i:
                    ax.yaxis.set_major_formatter(PercentFormatter(1))
                    ax.set_xlabel('Depth bin center (cm)')
                else:
                    ax.set_title('Full depth' if lim[0]==0 else 'Bragg peak')
            row[0].set_ylabel(('MeV/cm per incident proton','Percent of each curve’s peak')[i])
        axes[0,0].legend(fontsize=8)
        pdf.savefig(fig); plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11.7,8.25), layout='constrained')
        fig.suptitle(f'Water230 | {n}×{n} | Transport and score diagnostics')
        for ax, key, name in zip(axes[0], ('primary', 'secondary'),
                                  ('Primary proton score', 'Matched secondary proton score')):
            for k,y in scores[key].items():
                curve(ax,x,y,k)
            ax.set(ylabel='MeV/cm per incident proton',xlabel='Depth bin center (cm)',title=name,xlim=(0,40))
        ax = axes[1,0]
        for k in ('baseline','sigma101'):
            xx = [r['depth_cm'] for r in crossing]
            yy = [100*(r[k]['number']-r['FLUKA']['number']) for r in crossing]
            curve(ax,xx,yy,k)
            ax.scatter(xx,yy,color=COLORS[k],s=12)
        ax.axhline(0,color='.4',lw=.8)
        ax.set(ylabel='Excess per 100 incident protons',xlabel='Crossing depth (cm)',title='Primary crossing count minus FLUKA')
        ax = axes[1,1]
        for k in ('baseline','sigma101'):
            curve(ax, x, scores['hybrid_total'][k]-scores['hybrid_total']['FLUKA'],k)
        ax.axhline(0,color='.4',lw=.8)
        ax.set(ylabel='MeV/cm per incident proton',xlabel='Depth bin center (cm)',title='Hybrid total minus FLUKA',xlim=(0,40))
        for ax in axes.flat:
            ax.grid(alpha=.25); ax.legend(fontsize=8)
        pdf.savefig(fig); plt.close(fig)


def main(n):
    start, _ = base(n)
    fixed = WORK/f'angle{n}'/'full'
    out = fixed.parent/'analysis'
    out.mkdir(exist_ok=True)
    seeds, fluka_hash = fluka()
    f = {k:y.mean(axis=0) for k,y in seeds.items()}
    x = f['depth_cm']
    scores = dict(primary={'FLUKA':f['beam_primary']}, secondary={'FLUKA':f['chart']},
                  hybrid_total={'FLUKA':f['total']}, matched_protons={'FLUKA':f['matched']})
    stat = {'angular_grid':[n,n], 'FLUKA_reference_sha256':fluka_hash,
            'FLUKA_total': {**summary(x, f['total']), 'R80_cm':r80(x, f['total'])},
            'hybrid_definition':'Primary and accepted secondary continuous model scores + FLUKA complementary deposition.'}
    for (k, folder) in (('baseline', start), ('sigma101', fixed)):
        xm, p, s = load(folder, k=='sigma101')
        np.testing.assert_allclose(xm,x,rtol=0,atol=1e-11)
        scores['primary'][k],scores['secondary'][k] = p,s
        scores['matched_protons'][k],scores['hybrid_total'][k] = p+s,p+s+f['excluded']
        np.testing.assert_allclose(scores['hybrid_total'][k]-f['total'], (p-f['beam_primary'])+(s-f['chart']),atol=2e-12,rtol=0)
        stat[k] = {key:compare(x,vals[k],vals['FLUKA']) for key,vals in scores.items()}
        stat[k]['hybrid_by_seed'] = {str(seed):compare(x, p+s+seeds['excluded'][i],seeds['total'][i]) for i,seed in enumerate(SEEDS)}
        stat[k]['hashes'] = {file:sha(folder/file) for file in ('status.json','run_manifest.json','primary_crossing_spectrum.csv')}
        birth = read(folder/'joint_birth_ledger.csv')
        stat[k]['integrated_birth'] = {b:float(np.dot(birth[b],birth['dx_cm']))
                                       for b in ('transported_N','transported_E')}
        delta = scores['hybrid_total'][k]-f['total']
        stat[k]['hybrid_regions'] = {}
        for lo,hi in ((0,6),(6,20),(20,30),(30,34),(34,40)):
            a = delta[(x>=lo) & (x<hi)]
            stat[k]['hybrid_regions'][f'{lo}-{hi}'] = {'mean_signed':float(a.mean()),
                'mae':float(np.abs(a).mean()), 'rmse':float(np.sqrt(np.square(a).mean()))}
        i = int(np.argmax(f['total']))
        stat[k]['at_FLUKA_peak_bin'] = {key:float(vals[k][i]-vals['FLUKA'][i]) for key, vals in scores.items()}
    arrays = {'depth_cm':x, **{f'{key}_{k}':y for key,vals in scores.items() for k,y in vals.items()}}
    np.savetxt(out/'idd_curves.csv', np.column_stack(tuple(arrays.values())), delimiter=',',comments='',header=','.join(arrays))
    spec = read(fixed/'primary_crossing_spectrum.csv')
    ref = json.loads((CROSSING/'joint_fluka_primary_residual.json').read_text())
    for key in ('baseline', 'sigma101'):
        model_spec = read((start if key=='baseline' else fixed)/'primary_crossing_spectrum.csv')
        np.testing.assert_array_equal(model_spec['depth_cm'],spec['depth_cm'])
    stop = read(fixed/'stopping_faces_audit.csv')['primary_stopping_MeV_per_cm']
    stat['crossings'] = []
    audit = read(fixed/'dose_components_audit.csv')
    for r in ref['rows']:
        xx = r['depth_cm']
        b = r['model'][str(n)]
        m,_ = spectrum_score(spec[spec['depth_cm']==xx],stop)
        i = int(np.argmin(np.abs(x+.01-xx)))
        assert abs(x[i]+.01-xx) < 2e-12
        m['path_increment'] = float(audit['primary_stopping'][i]) - m['stopping_no_path'] - m['cutoff_no_path']
        m['difference_from_FLUKA'] = split_stopping(m, r['FLUKA'])
        stat['crossings'].append(dict(depth_cm=xx, baseline=b, sigma101=m, FLUKA=r['FLUKA']))
    write(out/'idd_metrics.json', stat)
    plot(out/'idd_primary_sigma101.pdf', n, x, scores, stat['crossings'])
    for key in ('baseline','sigma101'):
        print(key, json.dumps(stat[key]['hybrid_total'],indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angle', type=int, choices=(11,21), default=11)
    n = parser.parse_args().angle
    main(n)
    other_grid = 21 if n == 11 else 11
    if (WORK/f'angle{other_grid}'/'analysis/idd_metrics.json').is_file():
        from compare_water230_sigma101_angular_grids import main as compare_grids
        compare_grids()
