"""Integrated P1 Cauchy orders for separate water230 depth/energy refinement.

Main errors use one fixed comparison grid for BOTH pairs. Energy coefficients
are exactly L2-restricted to the same P1 basis, never compared by group index.
Pairwise-coarse-grid errors are supplementary (especially psi2 changes scale).
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_low_energy_stopping_audit import digest
from run_water230_depth_energy_order import DEFAULT_OUTPUT


def restrict(values):
    """Fine P1 -> paired coarse cells, exact L2 restriction on uniform grids."""
    left=values[:,0::2,:];right=values[:,1::2,:]
    result=np.empty_like(left)
    result[:,:,0]=.5*(left[:,:,0]+right[:,:,0])
    result[:,:,1]=.75*(right[:,:,0]-left[:,:,0])+.25*(left[:,:,1]+right[:,:,1])
    return result


def check_restriction():
    # A global affine function has the same representation after restriction.
    nf=16;h=1/nf;x=(np.arange(nf)+.5)*h
    fine=np.stack((2+3*x,np.full(nf,3*h/2)),axis=-1)[None,:,:]
    result=restrict(fine)
    np.testing.assert_allclose(result[0,:,0],2+3*(np.arange(nf//2)+.5)*2*h,rtol=0,atol=1e-14)
    np.testing.assert_allclose(result[0,:,1],3*h,rtol=0,atol=1e-14)
    # Independent GL quadrature on each half-cell, with signed arbitrary data.
    rng=np.random.default_rng(20261203);v=rng.normal(size=(3,16,2));out=restrict(v)
    z,w=np.polynomial.legendre.leggauss(3)
    reference=np.zeros_like(out)
    for offset in (0,1):
        local=v[:,offset::2,:]
        coarse_xi=(z+(1 if offset else -1))/2
        y=local[:,:,0,None]+local[:,:,1,None]*z
        reference[:,:,0]+=np.sum(y*w,axis=2)/4
        reference[:,:,1]+=3*np.sum(y*w*coarse_xi,axis=2)/4
    np.testing.assert_allclose(out,reference,rtol=1e-14,atol=1e-14)


def load(out,nx,ng):
    folder=out/f'nx{nx}_ng{ng}';st=json.loads((folder/'status.json').read_text())
    assert st['complete'];path=folder/'energy_moments.txt';sha=digest(path)
    assert st['moments_sha256']==sha
    a=np.loadtxt(path).reshape(nx,ng,5)
    assert np.isfinite(a).all()
    manifest=json.loads((folder/'run_manifest.json').read_text())
    assert manifest['grid']==dict(nx=nx,ny=14,nz=14,ng=ng,nmu=11,nom=11)
    return a[:,:,3:5],manifest,{'path':str(path.resolve()),'sha256':sha,
        'manifest_sha256':digest(folder/'run_manifest.json'),'binary_sha256':manifest['binary_sha256']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=p.parse_args();out=args.output.resolve();check_restriction()
    arrays={};inputs={};manifests={}
    for nx,ng in ((1000,500),(2000,500),(4000,500),(500,500),(500,1000),(500,2000)):
        key=f'nx{nx}_ng{ng}';arrays[nx,ng],manifests[key],inputs[key]=load(out,nx,ng)
    ref=manifests['nx2000_ng500']
    for m in manifests.values():
        for field in ('inputs_sha256','stopping_table_sha256','binary_sha256','moment_definition'):
            assert m[field]==ref[field],field
        # No unrecorded physical option changes.
        def canonical(m):
            c=m['command'][2:].copy()
            for flag in ('--ng','--time','--lx','--output-dir'):
                i=c.index(flag);del c[i:i+2]
            return c
        assert canonical(m)==canonical(ref)
    # Each main comparison uses exactly the same norm, nodes and basis.
    depth=[arrays[1000,500],arrays[2000,500][1::2],arrays[4000,500][3::4]]
    energy=[arrays[500,500],restrict(arrays[500,1000]),restrict(restrict(arrays[500,2000]))]
    rows=[];per_depth={};all_main=[]
    experiments=(('depth',depth,.04,259/500,[.04,.02,.01]),
                 ('energy',energy,.08,259/500,[259/500,259/1000,259/2000]))
    for direction,values,dx,de,spacings in experiments:
        x=np.arange(1,len(values[0])+1)*dx
        pairs=((0,1),(1,2),(0,2));cum={}
        for a,b in pairs:
            density=de*np.sum(abs(values[a]-values[b]),axis=1)
            cum[a,b]=np.cumsum(density,axis=0)*dx
        matrix=[x];names=['depth_cm']
        for a,b in pairs:
            for k in range(2):matrix.append(cum[a,b][:,k]);names.append(f'psi{k+1}_cumulative_error_{a}_{b}')
        np.savetxt(out/f'{direction}_error_by_depth.csv',np.column_stack(matrix),delimiter=',',header=','.join(names),comments='')
        for endpoint in (2,6,10,20,25,30,32,34,36,40):
            i=round(endpoint/dx)-1
            for k in range(2):
                e1=float(cum[0,1][i,k]);e2=float(cum[1,2][i,k]);ratio=e1/e2 if e2 else None
                order=math.log2(ratio) if ratio and ratio>0 else None
                r={'direction':direction,'comparison':'fixed_common_grid','component':f'psi{k+1}',
                    'depth_end_cm':endpoint,'error_coarse_medium':e1,'error_medium_fine':e2,
                    'error_coarse_fine':float(cum[0,2][i,k]),'ratio':ratio,'order':order,
                    'cauchy_differences_decrease':bool(e2<e1)}
                rows.append(r)
                if endpoint==40:all_main.append(r)
        per_depth[direction]=(x,cum,spacings)
    # Supplementary adjacent-pair norms on each pair's coarse grid.
    # Psi2 is a cell-width-scaled modal coefficient: changing its comparison
    # basis between pairs can alter the apparent energy order. Main uses 500.
    pair_results=[]
    d1=abs(arrays[1000,500]-arrays[2000,500][1::2]).sum(axis=(0,1))*.04*(259/500)
    d2=abs(arrays[2000,500]-arrays[4000,500][1::2]).sum(axis=(0,1))*.02*(259/500)
    e1=abs(arrays[500,500]-restrict(arrays[500,1000])).sum(axis=(0,1))*.08*(259/500)
    e2=abs(arrays[500,1000]-restrict(arrays[500,2000])).sum(axis=(0,1))*.08*(259/1000)
    for direction,a,b in (('depth',d1,d2),('energy',e1,e2)):
        for k in range(2):pair_results.append({'direction':direction,'component':f'psi{k+1}',
            'error_coarse_medium':float(a[k]),'error_medium_fine':float(b[k]),
            'order':float(np.log2(a[k]/b[k])),'comparison':'pairwise_coarse_grid'})
    with (out/'errors_and_order.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    # Extra reconstructed-function norm on a fixed comparison grid, to expose
    # cancellation or modal-coordinate effects. Piecewise P1 values are
    # restricted, so this still measures projected integrated solutions.
    z,w=np.polynomial.legendre.leggauss(8);reconstructed=[]
    for direction,values,dx,de,spacings in experiments:
        errors=[]
        for a,b in ((0,1),(1,2)):
            v=values[a]-values[b]
            errors.append(float(np.sum(abs(v[:,:,0,None]+v[:,:,1,None]*z)*w)*dx*de/2))
        reconstructed.append({'direction':direction,'error_coarse_medium':errors[0],
            'error_medium_fine':errors[1],'order':math.log2(errors[0]/errors[1]),
            'definition':'GL8 estimate of integral |P1 difference| dx dE after common-grid restriction'})
    summary={'complete':True,'case':'water230','method':'full-metric Q1/CN PCG, unchanged baseline binary and inputs',
        'psi_definition':ref['moment_definition'],'main_results':all_main,'depth_windows':rows,
        'depth_grid':{'nx':[1000,2000,4000],'ng':500,'dx_cm':[.04,.02,.01],'common_depth_nodes':1000},
        'energy_grid':{'nx':500,'ng':[500,1000,2000],'dx_cm':.08,'de_MeV':[259/500,259/1000,259/2000],'common_energy_cells':500},
        'angular_grid':[11,11],'lateral_cells':[14,14],'depth_domain_cm':[0,40],'energy_domain_MeV':[1,260],
        'error_formula':'dx_common*dE_common*sum_{s,g}|Psi_l,A - Psi_l,B| on one fixed common grid for both pairs',
        'order_formula':'log2(E(coarse,medium)/E(medium,fine))',
        'energy_restriction':'exact L2 P1 restriction: mean=(left.mean+right.mean)/2; slope=3*(right.mean-left.mean)/4+(left.slope+right.slope)/4; applied recursively',
        'pairwise_coarse_grid_supplement':pair_results,'reconstructed_P1_supplement':reconstructed,
        'projection_checks':'global affine reproduction and independent Gauss restriction passed',
        'limitations':['Integrated moments, not full phase-space error; cancellations precede absolute value.',
            'Three levels provide effective self-convergence orders, not proof of asymptotic convergence or agreement with FLUKA.',
            'Energy refinement uses the original solver table-resampling and source-discretization rules; these are included in measured energy order.',
            'Common-grid restriction suppresses differences unresolved on 500 cells. Pairwise psi2 basis changes with cell width, so its apparent energy order is not directly comparable.',
            'Other grids remain finite; energy tests have dx=0.08 cm, depth tests have 500 energy groups.'],
        'inputs':inputs,'analyzer_sha256':digest(__file__)}
    write_summary=json.dumps(summary,indent=2)+'\n';(out/'summary.json').write_text(write_summary)
    with PdfPages(out/'psi_depth_energy_order.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        fig.suptitle('Water230 PCG11 | depth and energy self-convergence | fixed common-grid norm')
        for col,direction in enumerate(('depth','energy')):
            x,cum,spacings=per_depth[direction]
            for k in range(2):
                ax=axes[k,col];e1=cum[0,1][-1,k];e2=cum[1,2][-1,k]
                ax.loglog(spacings[:2],[e1,e2],'o-',label=f'psi{k+1}, p={math.log2(e1/e2):.4f}')
                ax.loglog(spacings[:2],[e1,e1/4],'--',color='gray',label='p=2 guide')
                ax.set(xlabel='Depth step (cm)' if direction=='depth' else 'Energy step (MeV)',ylabel='Integrated L1 Cauchy error',title=f'{direction}, psi{k+1}')
                ax.legend();ax.grid(alpha=.25,which='both')
        pdf.savefig(fig);fig.savefig(out/'psi_depth_energy_order.png',dpi=170);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        for col,direction in enumerate(('depth','energy')):
            x,cum,spacings=per_depth[direction]
            for k in range(2):
                ax=axes[k,col]
                ax.plot(x,cum[0,1][:,k],label='coarse vs medium');ax.plot(x,cum[1,2][:,k],label='medium vs fine')
                ax.set(title=f'{direction}: psi{k+1}',xlabel='Depth integration limit (cm)',ylabel='Cumulative L1 error');ax.legend();ax.grid(alpha=.25)
        pdf.savefig(fig);plt.close(fig)
    lines=['# Water230 PCG11: depth and energy self-convergence','',
        'Primary+secondary integrated DG coefficients; no clipping, normalization or angular Jacobian. Full depth domain 0-40 cm, energy domain 1-260 MeV, lateral grid 14x14.', '',
        '- Depth: Nx=1000/2000/4000, Ng=500. Compare at the same 1000 coarse depth nodes.',
        '- Energy: Nx=500, Ng=500/1000/2000. Restrict all three solutions exactly to the same 500-cell P1 energy basis.', '',
        'Errors use the same common-grid quadrature and same modal basis for both adjacent differences. Effective order is log2(E_coarse,medium/E_medium,fine).', '',
        '| Refined direction | Coefficient | E(coarse,medium) | E(medium,fine) | Ratio | Effective p |',
        '|---|---|---:|---:|---:|---:|']
    lines += [f"| {r['direction']} | {r['component']} | {r['error_coarse_medium']:.12g} | {r['error_medium_fine']:.12g} | {r['ratio']:.6g} | {r['order']:.6f} |" for r in all_main]
    lines += ['', '## Energy-grid mapping', '',
        'Psi2 is a slope coefficient in local xi=2(E-Eg)/dE. It must not be compared by cell index across energy grids. Exact L2 restriction maps both coefficients into the same coarse basis, including the mean-difference contribution to the slope.',
        'Restriction: mean=(left.mean+right.mean)/2; slope=3*(right.mean-left.mean)/4+(left.slope+right.slope)/4. Affine reproduction and independent Gauss integration checks passed.', '',
        'Supplementary pairwise-coarse-grid results are in summary.json. In that energy norm the psi2 basis changes between the two pairs, so the apparent order can differ from the fixed-basis main result.', '',
        '## Limits', '',*['- '+s for s in summary['limitations']], '',
        'All original input tables and binary hashes are checked. Each run validates finite moment histories, coordinate alignment, stopping faces and independent true PCG residuals. The Nx2000/Ng500 baseline is reused without mutation.', '',
        '## Reproduce','', '```bash',
        'verification/figure9/venv/bin/python verification/figure9/run_water230_depth_energy_order.py --output /path/to/new/output',
        '```','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps({'main_results':all_main,'pairwise_coarse_grid_supplement':pair_results},indent=2),flush=True)


if __name__=='__main__':main()
