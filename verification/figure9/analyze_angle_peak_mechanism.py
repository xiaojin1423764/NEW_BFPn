"""Trace angular-grid peak growth to angular dispersion and energy coupling."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.sparse import diags,eye,bmat
from scipy.sparse.linalg import expm_multiply,splu

from run_angle_peak_mechanism import OUT
from run_low_energy_stopping_audit import ROOT,BASELINE,digest
from analyze_water230_peak_refinement import write_csv
from analyze_water_dst import crossing
from diagnose_delta_angle_diffusion import angular_geometry,water_sigma_tr


def energy_moment(m,edges):
    h=np.diff(edges);mid=(edges[:-1]+edges[1:])/2
    return np.sum(m[:,:,0]*h*mid+m[:,:,1]*h*h/6,axis=1)


def main():
    assert json.loads((OUT/'status.json').read_text())['complete']
    labels=[f'n{n}_{mode}' for mode in ('full','flat_energy') for n in (11,21,41)]
    labels+=['n11_full_no_angle','n41_full_no_angle','n41_full_sub2']
    edges=np.linspace(1,260,501);h=np.diff(edges);mid=(edges[:-1]+edges[1:])/2
    faces=np.loadtxt(BASELINE/'stopping_faces_audit.csv',delimiter=',',skiprows=1)[:,1]
    weights=np.column_stack((h*(faces[:-1]+faces[1:])/2,h*(faces[1:]-faces[:-1])/6))
    metrics=[];profiles=[];stage=[];hashes={};data={}
    for label in labels:
        folder=OUT/label
        manifest=json.loads((folder/'run_manifest.json').read_text());diag=manifest['diagnostic']
        assert json.loads((folder/'status.json').read_text())['complete']
        m=np.fromfile(folder/'primary_moments.bin').reshape(2000,500,8)
        before=np.fromfile(folder/'before_angle_moments.bin').reshape(2000,500,8)
        after=np.fromfile(folder/'after_angle_moments.bin').reshape(2000,500,8)
        y=np.loadtxt(folder/'idd_output.txt');x=y[:,0];raw=y[:,1]
        score=m[:,:,:2] if diag['flat_energy'] else m[:,:,2:4]
        stop=np.einsum('ngk,gk->n',score,weights)+faces[0]*(score[:,0,0]-score[:,0,1])
        # The strict score also includes loss and T; stopping is reconstructed independently.
        energy=energy_moment(m[:,:,:2],edges)
        rows={'case':label,'n':manifest['grid']['nmu'],'flat_energy':diag['flat_energy'],
            'no_angle':diag['no_transport'] and 'no_angle' in label,'angle_substeps':diag['angle_substeps'],
            'peak':float(max(raw)),'peak_depth_cm':float(x[np.argmax(raw)]),
            'fwhm_mm':10*(crossing(x,raw/max(raw),.5)-crossing(x,raw/max(raw),.5,False)),
            'plateau_mean':float(np.mean(raw[(x>=.5)&(x<=6)])),
            'integrated_endpoint_material':float(np.trapezoid(raw,x)),
            'stopping_at_material_peak':float(stop[np.argmax(raw)])}
        metrics.append(rows);data[label]=(x,raw,m,stop)
        for depth in (6.,20.,30.,32.,32.56,33.2):
            i=int(round(depth/.02))-1;np.testing.assert_allclose(x[i],depth,atol=1e-10)
            mm=m[i];mass=float(sum(mm[:,0]*h));r2=float(sum(mm[:,4]*h));r4=float(sum(mm[:,6]*h))
            E=float(sum(mm[:,0]*h*mid+mm[:,1]*h*h/6))
            E2=float(sum(h*(mid*mid+h*h/12)*mm[:,0]+mid*h*h/3*mm[:,1]))
            profiles.append({'case':label,'depth_cm':depth,'current_mass':mass,'mean_energy':E/mass,
                'signed_energy_variance':E2/mass-(E/mass)**2,'mean_r2':r2/mass,'mean_r4':r4/mass,
                'angular_radial_kurtosis':r4*mass/(r2*r2) if r2 else None,
                'mean_sqrtq':float(sum(mm[:,2]*h)/mass)})
            for lo,hi in ((1.,10.),(10.,20.),(20.,50.),(50.,100.),(100.,260.)):
                use=(mid>=lo)&(mid<hi)
                old=before[i];new=after[i]
                stage.append({'case':label,'depth_cm':depth,'energy_band':f'{lo:g}-{hi:g}',
                    'delta_current_mass':float(sum((new[use,0]-old[use,0])*h[use])),
                    'delta_stopping_weighted_mass':float(sum((new[use,2]-old[use,2])*h[use])),
                    'delta_r2_current':float(sum((new[use,4]-old[use,4])*h[use])),
                    'delta_r4_current':float(sum((new[use,6]-old[use,6])*h[use]))})
        audits=[dict(x.split('=',1) for x in line.split() if '=' in x) for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
        for a in audits:
            assert int(a['over_1e-9'])==int(a['significant_breakdown'])==int(a['significant_maxiter'])==0
            assert float(a['max_true_rel'])<1e-9
        for name in ('primary_moments.bin','idd_output.txt','run_manifest.json'):
            hashes[str(folder/name)]=digest(folder/name)
    # Exact-in-time isolated angular evolution: no energy, source or transverse transport.
    angular=[];angular_curves={}
    for n in (11,21,41,81):
        step,w,G,initial=angular_geometry(n)
        grid=-1+(np.arange(n)+1)*step;u,v=np.meshgrid(grid,grid);r2=(u*u+v*v).ravel()
        # Validate the independent Python assembly against the captured C++ geometry.
        if n<=41:
            ref=ROOT/f'eq112_113_weak_reference_secondary/water230_pcg_psi_order/kernel_validation'
            np.testing.assert_allclose(w,np.fromfile(ref/f'weight{n}.bin'),atol=2e-15)
            stencil=np.fromfile(ref/f'stencil{n}.bin').reshape(n*n,9)
            D=diags(w)@G
            for a in range(n*n):
                j,i=divmod(a,n)
                for dj in (-1,0,1):
                    for di in (-1,0,1):
                        if 0<=j+dj<n and 0<=i+di<n:
                            np.testing.assert_allclose(D[a,a+dj*n+di],stencil[a,(dj+1)*3+di+1],atol=1e-10)
        sigma=water_sigma_tr(230.)
        end=expm_multiply(.5*sigma*32*G,initial)
        measure=lambda a:float(step*step*np.dot(w,a))
        mass=measure(end);m2=measure(r2*end)/mass;m4=measure(r2*r2*end)/mass
        rhs=.5*sigma*(G@initial)
        rate2=measure(r2*rhs);rate4=measure(r2*r2*rhs)
        row={'n':n,'h':step,'fixed_energy':230.,'depth_cm':32.,'mass':mass,'mean_r2':m2,'mean_r4':m4,
            'radial_kurtosis':m4/m2**2,'initial_r2_rate':rate2,'initial_r4_rate':rate4,
            'relative_r2_rate_vs_small_angle':rate2/(2*sigma)-1,
            'negative_mass':measure(np.minimum(end,0))}
        # Feynman-Kac moment equations for accumulated excess path length:
        # z0'=L z0; z1'=L z1+a*z0; z2'=L z2+2*a*z1.
        # For the physical chi density, left measure is h^2 W.
        L=.5*sigma*G;A=diags(np.sqrt(1+r2)-1,format='csc')
        augmented=bmat([[L,None,None],[A,L,None],[None,2*A,L]],format='csc')
        z0=np.r_[initial,np.zeros(2*n*n)]
        evolved=expm_multiply(32*augmented,z0).reshape(3,n*n)
        path_mean=measure(evolved[1])/measure(evolved[0])
        path_variance=measure(evolved[2])/measure(evolved[0])-path_mean**2
        row['excess_path_mean_cm']=path_mean
        row['excess_path_variance_cm2']=path_variance
        row['excess_path_std_cm']=float(np.sqrt(max(path_variance,0)))
        if n<=41:
            dt=.02;A=splu(eye(n*n,format='csc')-.25*sigma*dt*G)
            B=eye(n*n,format='csc')+.25*sigma*dt*G;cn=initial.copy()
            for _ in range(1600):cn=A.solve(B@cn)
            row['cn_relative_L1_vs_exact']=measure(abs(cn-end))/measure(abs(end))
        angular.append(row);angular_curves[n]=(grid,end.reshape(n,n),step,w)
    write_csv(OUT/'peak_metrics.csv',metrics);write_csv(OUT/'profiles.csv',profiles)
    write_csv(OUT/'angle_stage_changes.csv',stage);write_csv(OUT/'isolated_angle_moments.csv',angular)
    with PdfPages(OUT/'angle_peak_mechanism.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        fig.suptitle('Primary only, no transverse transport | identical full-metric angular solver')
        for col,mode in enumerate(('full','flat_energy')):
            for n in (11,21,41):
                x,y,_,_=data[f'n{n}_{mode}']
                axes[0,col].plot(x,y,label=f'{n}x{n}');axes[1,col].plot(x,y,label=f'{n}x{n}')
            axes[0,col].set(xlim=(0,40),title=mode)
            axes[1,col].set(xlim=(31,34),title='Bragg peak')
        for ax in axes.flat:ax.set(xlabel='Depth (cm)',ylabel='Raw primary material IDD');ax.grid(alpha=.25);ax.legend()
        pdf.savefig(fig);fig.savefig(OUT/'coupling_control.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for n in (11,21,41,81):
            grid,end,_,_=angular_curves[n]
            axes[0].plot(grid,end[n//2,:],label=f'N={n}')
        axes[0].set(xlim=(-.4,.4),title='Exact-time discrete angle solve: 230 MeV, 32 cm',xlabel='u at v=0',ylabel='chi')
        axes[1].plot([r['h'] for r in angular],[r['radial_kurtosis'] for r in angular],'o-')
        axes[1].axhline(2,color='grey',ls=':',label='Small-angle Gaussian guide')
        axes[1].set(title='Angular radial kurtosis <r4>/<r2>^2',xlabel='Angular step h')
        for ax in axes:ax.grid(alpha=.25);ax.legend()
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        ns=[r['n'] for r in angular]
        axes[0].plot(ns,[10*r['excess_path_mean_cm'] for r in angular],'o-')
        axes[1].plot(ns,[10*r['excess_path_std_cm'] for r in angular],'o-')
        axes[0].set(title='Mean accumulated excess path',ylabel='Mean (mm)')
        axes[1].set(title='Angular discretization changes path fluctuations',ylabel='Standard deviation (mm)')
        for ax in axes:ax.set(xlabel='Angular nodes per axis N',xticks=ns);ax.grid(alpha=.25)
        fig.suptitle('Exact-time angular evolution; fixed 230 MeV coefficient, 32 cm')
        pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for n in (11,21,41):
            rows=[r for r in profiles if r['case']==f'n{n}_full']
            for ax,key in zip(axes,('mean_sqrtq','signed_energy_variance')):
                ax.plot([r['depth_cm'] for r in rows],[r[key] for r in rows],'o-',label=f'N={n}')
        axes[0].set(ylabel='Mean sqrt(q)',title='Path-length factor, full coupling')
        axes[1].set(ylabel='Energy variance (MeV2)',title='Signed P1 spectrum variance')
        for ax in axes:ax.set(xlabel='Depth (cm)');ax.grid(alpha=.25);ax.legend()
        pdf.savefig(fig);plt.close(fig)
    notes=[
        'Isolated runs use original primary energy/S/T/loss and Q1/CN/PCG angle implementation, Nx2000 Ng500. Transverse transport and secondary are disabled; Ny=Nz=1, lateral initial state normalized. No physical inputs are fitted.',
        'Flat-energy control replaces explicit sqrt(q) in primary energy evolution AND matching material score by 1. Full angular metric, J quadrature and angular solver remain unchanged. This is a mechanism control, not a physical correction.',
        'The no-angle controls retain the same discretized central incident beam. The angle-substep control uses two dt/2 CN angle updates within each unchanged outer depth step.',
        'Recorded J and q^-1 primary P1 moments use signed values. Energy bands in stage tables select cell centers; exact band endpoint splits are not claimed.',
        'Standalone angular experiment evolves the discrete angle generator exactly in time for a fixed 230 MeV coefficient and a discrete delta; it is not a slowing-down proton trajectory.',
        'The Python angular stiffness/weight assembly is independently checked against C++ dumped geometry at all 11/21/41 nodes.',
        'Small-angle Gaussian kurtosis=2 is an explanatory guide, not the exact full-metric finite-domain solution. Nonzero initial r4 rate on a delta measures the discrete angular jump size; it should vanish with h.',
        'Reduced runs isolate primary energy-angle coupling; they do not quantify all secondary/source/angular-quadrature/transverse-escape changes in the full Figure9 calculation.']
    summary={'complete':True,'metrics':metrics,'profiles':profiles,'isolated_angle':angular,'notes':notes,'input_sha256':hashes}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Water230: how the angle solver changes the Bragg peak','',*notes,'',
        '| Case | Peak | Peak depth (cm) | FWHM (mm) |','|---|---:|---:|---:|']
    for r in metrics:lines.append(f"| {r['case']} | {r['peak']:.9f} | {r['peak_depth_cm']:.4f} | {r['fwhm_mm']:.6f} |")
    lines+=['','## Exact-time discrete angular diffusion at fixed 230 MeV, 32 cm','',
        '| N | Mean r2 | Mean r4 | Radial kurtosis | Initial r4 rate | CN L1 error vs exact time |',
        '|---|---:|---:|---:|---:|---:|']
    for r in angular:lines.append(f"| {r['n']} | {r['mean_r2']:.9g} | {r['mean_r4']:.9g} | {r['radial_kurtosis']:.6f} | {r['initial_r4_rate']:.9g} | {r.get('cn_relative_L1_vs_exact','n/a')} |")
    lines+=['','## Accumulated excess path at fixed 230 MeV over 32 cm','',
        'Exact-in-time augmented moment equations for integral (sqrt(q)-1) dx. This diagnostic keeps energy fixed; it isolates angular discretization of path fluctuations.',
        '', '| N | Mean excess path (cm) | Excess path standard deviation (cm) |', '|---|---:|---:|']
    for r in angular:lines.append(f"| {r['n']} | {r['excess_path_mean_cm']:.9g} | {r['excess_path_std_cm']:.9g} |")
    lines+=['','## Interpretation','',
        'With no transverse transport or secondary/source, refining the angle grid still raises the primary peak. Without angle evolution, both grids give identical curves. Suppressing sqrt(q) only in energy evolution and its matching score removes almost all angular-grid dependence.',
        'The coarse angular operator produces a strongly non-Gaussian distribution with a large center and sparse long angular jumps: the second moment is nearly converged while the fourth moment and accumulated path variance are much larger. Via sqrt(q), this produces spurious dispersion of energy-loss histories and broadens/lowers the coarse-grid Bragg peak.',
        'This is a spatial angular-resolution mechanism present even with exact time evolution, not a PCG residual failure. Two angle CN substeps have a much smaller effect on the peak than 11->41 angular refinement.',
        'This evidence argues for resolving the narrow incident/transported angular distributions, or a validated more accurate angular representation, while retaining geometric energy coupling. Setting q=1 is only a control and is not a physical fix.']
    lines+=['','Artifacts: angle_peak_mechanism.pdf, peak_metrics.csv, profiles.csv, angle_stage_changes.csv, isolated_angle_moments.csv.',
        '', 'Reproduce: `verification/figure9/venv/bin/python verification/figure9/run_angle_peak_mechanism.py` then `verification/figure9/venv/bin/python verification/figure9/analyze_angle_peak_mechanism.py`.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':main()
