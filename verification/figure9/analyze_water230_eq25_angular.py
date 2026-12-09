"""Paper 2504.00340v1 Eq.(25) norm, adapted to water230 angular refinement."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_full_metric_case import digest

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'eq112_113_weak_reference_secondary/water230_galerkin_psi_order'
OUT=BASE/'eq25_angular_convergence'
ANGLES=(11,21,41)
DX=.02
DE=259./500


def order_ratio(p):
    """Stable (h11^p-h21^p)/(h21^p-h41^p), including p=0 limit."""
    a=math.log(22./12.)
    b=math.log(42./22.)
    if abs(p)<1e-8:
        return a/b*(1.+.5*(a+b)*p)
    return math.expm1(p*a)/(-math.expm1(-p*b))


def order(e1,e2):
    if e1<=0 or e2<=0:return None
    ratio=e1/e2
    if not order_ratio(-100.)<ratio<order_ratio(100.):return None
    return float(brentq(lambda p:math.log(order_ratio(p))-math.log(ratio),-100.,100.,xtol=1e-12))


def load(n):
    folder=BASE/f'angle{n}/fluka_S'
    status=json.loads((folder/'status.json').read_text())
    if not status['complete']:raise RuntimeError(f'Incomplete run: {folder}')
    path=folder/'energy_moments.txt'
    sha=digest(path)
    assert sha==status['moments_sha256']
    values=np.loadtxt(path)
    assert values.shape==(1000000,5) and np.isfinite(values).all()
    values=values.reshape(2000,500,5)
    np.testing.assert_array_equal(values[:,:,0],np.broadcast_to(np.arange(1,2001)[:,None],(2000,500)))
    np.testing.assert_array_equal(values[:,:,2],np.broadcast_to(np.arange(500),(2000,500)))
    np.testing.assert_allclose(values[:,:,1],np.broadcast_to(np.arange(1,2001)[:,None]*DX,(2000,500)),rtol=0,atol=1e-12)
    manifest=json.loads((folder/'run_manifest.json').read_text())
    assert manifest['grid']==dict(nx=2000,ny=14,nz=14,ng=500,nmu=n,nom=n)
    command=manifest['command']
    # Older moment manifests record these settings in the command/method.
    command_dt=float(command[command.index('--time')+1])/int(command[1])
    assert command_dt==DX
    if 'dt_cm' in manifest:assert manifest['dt_cm']==DX
    if 'small_angle_approximation' in manifest:
        assert manifest['small_angle_approximation'] is False
    else:
        assert manifest['angular_method']=='Full-metric Q1 nine-point weak form, weighted CN and Jacobi PCG'
    info={'path':str(path.resolve()),'sha256':sha,'manifest_sha256':digest(folder/'run_manifest.json'),
          'binary_sha256':manifest['binary_sha256'],'rows':status['moments_rows']}
    return values[:,:,3:5],manifest,info


def main(wait=False):
    OUT.mkdir(exist_ok=True)
    if wait:
        while True:
            folder=BASE/'angle41/fluka_S'
            state=json.loads((folder/'status.json').read_text())
            if state.get('complete'):break
            queue=json.loads((BASE/'energy_spatial_optimization/status.json').read_text())
            if queue.get('phase')=='failed':raise RuntimeError(queue)
            time.sleep(30)
    psi={};manifests={};inputs={}
    for n in ANGLES:psi[n],manifests[n],inputs[str(n)]=load(n)
    for n in (21,41):
        for key in ('inputs_sha256','stopping_table_sha256','moment_definition'):
            assert manifests[n][key]==manifests[11][key],(n,key)
        # Numerical implementations differ, but all physical command options must agree.
        def physical_command(m):
            c=m['command'][2:].copy()
            for flag in ('--nmu','--nom','--output-dir'):
                i=c.index(flag);del c[i:i+2]
            return c
        assert physical_command(manifests[n])==physical_command(manifests[11])
    x=np.arange(1,2001)*DX
    pairs=((11,21),(21,41),(11,41))
    density={};cumulative={}
    for a,b in pairs:
        density[(a,b)]=np.sum(np.abs(psi[a]-psi[b]),axis=1)*DE
        cumulative[(a,b)]=np.cumsum(density[(a,b)],axis=0)*DX
    rows=[]
    for endpoint in (2.,6.,10.,20.,25.,30.,32.,34.,36.,40.):
        i=round(endpoint/DX)-1
        for component,label in enumerate(('psi1','psi2')):
            e1=float(cumulative[(11,21)][i,component]);e2=float(cumulative[(21,41)][i,component])
            p=order(e1,e2)
            row={'component':label,'depth_end_cm':endpoint,'error_11_21':e1,'error_21_41':e2,
                'error_11_41':float(cumulative[(11,41)][i,component]),'error_ratio':e1/e2 if e2 else None,
                'observed_order_actual_spacing':p,'log2_ratio_for_comparison_only':math.log2(e1/e2) if e1>0 and e2>0 else None,
                'interpretation':('decreasing Cauchy differences' if e1>e2 else 'Cauchy difference does not decrease')}
            rows.append(row)
    with (OUT/'eq25_errors_and_order.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    matrix=[x];names=['depth_cm']
    for a,b in pairs:
        for k,label in enumerate(('psi1','psi2')):
            matrix.extend((density[(a,b)][:,k],cumulative[(a,b)][:,k]))
            names.extend((f'{label}_difference_{a}_{b}_per_cm',f'{label}_cumulative_error_{a}_{b}'))
    np.savetxt(OUT/'eq25_error_by_depth.csv',np.column_stack(matrix),delimiter=',',header=','.join(names),comments='')
    full=[r for r in rows if r['depth_end_cm']==40.]
    # Optional common-reference errors are descriptive only; they are not used
    # to fit order because treating N=41 as exact introduces finite-reference bias.
    for r in full:print(json.dumps(r),flush=True)
    summary={'paper':'docs/projected_boltzmann/references/2504.00340v1.pdf, Eq.(25), Section 4.1',
      'scope':'Eq.(25) L1 Cauchy error adapted to angular refinement; NOT a depth/energy order experiment',
      'psi_definition':manifests[11]['moment_definition'],
      'error_formula':'E_l(N,M) = Delta_x Delta_E sum_{s=1}^{2000} sum_{g=0}^{499} abs(Psi_l[N,s,g]-Psi_l[M,s,g])',
      'depth_step_cm':DX,'energy_step_MeV':DE,'energy_interval_MeV':[1.,260.],
      'angular_nodes_per_axis':list(ANGLES),'angular_step':{str(n):2./(n+1) for n in ANGLES},
      'refinement_ratios':[22./12.,42./22.],
      'order_equation':'E(11,21)/E(21,41) = (h11^p-h21^p)/(h21^p-h41^p)',
      'order_method':'nonuniform-spacing three-grid Richardson/Cauchy effective order; solve scalar equation',
      'ideal_second_order_error_ratio':order_ratio(2.),'full_depth_results':full,'depth_windows':rows,'inputs':inputs,
      'limitations':['Three grids and integrated moments alone do not establish asymptotic convergence of the full phase-space solution.',
        'For these unequal grid ratios, a positive fitted order near zero can coexist with E(21,41) greater than E(11,21); inspect both differences.',
        'The Richardson relation assumes a shared leading error term C*h^p; Galerkin spectral error need not follow a fixed power law.',
        'Absolute values are taken AFTER the yzuv integral as in Eq.(25); phase-space cancellation is possible.',
        'Energy/depth/lateral resolution and incoming-beam angular representation remain finite. Initial angular normalization depends on the grid.',
        'Original secondary-source zero-angle Gamma PDF sampling handling at 41 nodes is inherited; no claim of source-discretization convergence.']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':10})
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for k,label in enumerate(('psi1','psi2')):
        ax,ap=axes[k]
        for pair,color in (((11,21),'#bf5327'),((21,41),'#087f8c')):
            ax.plot(x,cumulative[pair][:,k],label=f'{pair[0]} vs {pair[1]}',color=color)
        ax.set(xlabel='Integration depth limit (cm)',ylabel=f'{label}: cumulative Eq. (25) error')
        ax.legend();ax.grid(alpha=.25)
        p=[order(float(a),float(b)) for a,b in zip(cumulative[(11,21)][:,k],cumulative[(21,41)][:,k])]
        ap.plot(x,[np.nan if v is None else v for v in p],color='#087f8c')
        ap.axhline(2.,ls='--',color='#555555',label='p = 2')
        ap.set(xlabel='Integration depth limit (cm)',ylabel=f'{label}: effective angular order p')
        ap.legend();ap.grid(alpha=.25)
    fig.suptitle('Water 230 MeV: Eq. (25) error norm under angular refinement')
    fig.savefig(OUT/'eq25_angular_convergence.pdf');fig.savefig(OUT/'eq25_angular_convergence.png',dpi=180);plt.close(fig)
    lines=['# Water230: Eq.(25) angular Cauchy errors and effective order','',
      'The paper tests depth/energy refinement in Eq.(25). Here the same integrated-moment error norm is applied to angular grids 11/21/41. All 2000 depths and 500 energy groups are used.',
      '',r'E_l(N,M) = 0.02 * (259/500) * sum_{s,g} |Psi_l(N,s,g) - Psi_l(M,s,g)|.',
      '', 'Psi is integrated over dy dz du dv before taking the absolute difference, with no angular Jacobian, clipping or peak normalization.',
      '', 'Actual angular steps are h11=2/12, h21=2/22 and h41=2/42. They are not exact factor-two refinements. Order is obtained by solving',
      '', 'E(11,21)/E(21,41) = (h11^p - h21^p)/(h21^p - h41^p).',
      '', '| Component | E(11,21) | E(21,41) | Ratio | Effective p |', '| --- | ---: | ---: | ---: | ---: |']
    for r in full:
        p=r['observed_order_actual_spacing'];ps='undefined' if p is None else f'{p:.8f}'
        lines.append(f"| {r['component']} | {r['error_11_21']:.12g} | {r['error_21_41']:.12g} | {r['error_ratio']:.8g} | {ps} |")
    lines.extend(['','This is an observed order of the integrated angular Cauchy differences, not a verified depth/energy order and not a full phase-space norm. Three grids do not establish an asymptotic power law. A nonpositive fitted p is not evidence of convergence.','',
      'Outputs: eq25_errors_and_order.csv (depth windows), eq25_error_by_depth.csv (all depth points), summary.json (formula, assumptions, hashes), and PDF/PNG plots.',''])
    (OUT/'README.md').write_text('\n'.join(lines))
    (OUT/'analysis_status.json').write_text(json.dumps({'complete':True,'script_sha256':digest(Path(__file__)),'summary_sha256':digest(OUT/'summary.json')},indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    main(args.wait)
