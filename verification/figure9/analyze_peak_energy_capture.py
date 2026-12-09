"""Resolve peak stopping changes into energy bands, state/coefficient changes and cutoff."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_peak_energy_capture import OUT
from analyze_water230_peak_refinement import write_csv
from run_low_energy_stopping_audit import digest

BANDS=np.array([1.,2.,5.,10.,20.,50.,100.,260.])
DEPTHS=(6.,31.2,32.,32.56,33.2,34.)


def at_depth(x,m,depth):
    i=np.clip(np.searchsorted(x,depth)-1,0,len(x)-2)
    t=(depth-x[i])/(x[i+1]-x[i])
    return (1-t)*m[i]+t*m[i+1]


def volume(edges,faces,m,lo,hi,score_edges=None,score_faces=None):
    """Exact integral of P1 state times piecewise linear S, split at both grids."""
    if score_edges is None:score_edges,score_faces=edges,faces
    knots=np.unique(np.r_[lo,edges[(edges>lo)&(edges<hi)],
                          score_edges[(score_edges>lo)&(score_edges<hi)],hi])
    z,w=np.polynomial.legendre.leggauss(2)
    E=(knots[:-1,None]+knots[1:,None])/2+np.diff(knots)[:,None]/2*z
    g=np.clip(np.searchsorted(edges,E,side='right')-1,0,len(edges)-2)
    xi=2*(E-(edges[g]+edges[g+1])/2)/(edges[g+1]-edges[g])
    psi=m[g,0]+xi*m[g,1]
    return float(np.sum(np.diff(knots)/2*np.sum(w*psi*np.interp(E,score_edges,score_faces),axis=1)))


def main():
    assert json.loads((OUT/'status.json').read_text())['complete']
    data={}; validation=[]; band_rows=[]; spectra=[]; hashes={}
    for nx,ng in ((1000,500),(2000,500),(500,500),(500,1000)):
        folder=OUT/f'nx{nx}_ng{ng}'
        assert json.loads((folder/'status.json').read_text())['complete']
        d=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        m=np.fromfile(folder/'physical_stopping_moments.bin').reshape(nx,ng,4)[:,:,:2]
        table=np.loadtxt(folder/'stopping_faces_audit.csv',delimiter=',',skiprows=1)
        e,s=table[:,0],table[:,1];h=np.diff(e)
        weights=np.column_stack((h*(s[:-1]+s[1:])/2,h*(s[1:]-s[:-1])/6))
        v=np.einsum('ngk,gk->n',m,weights)
        cutoff=e[0]*s[0]*(m[:,0,0]-m[:,0,1])
        error=float(max(abs(v+cutoff-d['primary_stopping'])))
        np.testing.assert_allclose(v+cutoff,d['primary_stopping'],atol=1e-10,rtol=1e-10)
        validation.append({'nx':nx,'ng':ng,'max_reconstruction_error':error})
        data[nx,ng]=(d['depth_cm'],e,s,m,cutoff,d)
        for depth in DEPTHS:
            mm=at_depth(d['depth_cm'],m,depth)
            mid=(e[:-1]+e[1:])/2
            mass=float(np.sum(h*mm[:,0]))
            mean=float(np.sum(h*mid*mm[:,0]+h*h/6*mm[:,1])/mass)
            second=float(np.sum(h*(mid*mid+h*h/12)*mm[:,0]+mid*h*h/3*mm[:,1])/mass)
            variance=second-mean*mean
            spectra.append({'nx':nx,'ng':ng,'depth_cm':depth,'physical_fluence_integral':mass,
                            'mean_energy_MeV':mean,'signed_energy_variance_MeV2':variance,
                            'energy_std_MeV':float(np.sqrt(variance)) if variance>=0 else None})
            bands=[volume(e,s,mm,lo,hi) for lo,hi in zip(BANDS[:-1],BANDS[1:])]
            cut=e[0]*s[0]*(mm[0,0]-mm[0,1])
            stop=float(np.interp(depth,d['depth_cm'],d['primary_stopping']))
            np.testing.assert_allclose(sum(bands)+cut,stop,atol=1e-10)
            for lo,hi,value in zip(BANDS[:-1],BANDS[1:],bands):
                band_rows.append({'nx':nx,'ng':ng,'depth_cm':depth,'term':f'{lo:g}-{hi:g}MeV',
                                  'value':value,'fraction_of_stopping_percent':100*value/stop})
            band_rows.append({'nx':nx,'ng':ng,'depth_cm':depth,'term':'cutoff_1MeV',
                              'value':float(cut),'fraction_of_stopping_percent':float(100*cut/stop)})
        for name in ('physical_stopping_moments.bin','stopping_faces_audit.csv','dose_components_audit.csv'):
            hashes[str(folder/name)]=digest(folder/name)
    changes=[]
    pairs={'depth':((1000,500),(2000,500)), 'energy':((500,500),(500,1000))}
    for direction,(a,b) in pairs.items():
        xa,ea,sa,ma,_,da=data[a]; xb,eb,sb,mb,_,db=data[b]
        for depth in DEPTHS:
            aa=at_depth(xa,ma,depth);bb=at_depth(xb,mb,depth)
            for lo,hi in zip(BANDS[:-1],BANDS[1:]):
                coarse=volume(ea,sa,aa,lo,hi)
                fine=volume(eb,sb,bb,lo,hi)
                fine_coarse_S=volume(eb,sb,bb,lo,hi,ea,sa)
                changes.append({'direction':direction,'depth_cm':depth,'term':f'{lo:g}-{hi:g}MeV',
                    'coarse':coarse,'fine':fine,'delta':fine-coarse,
                    'state_change_using_coarse_S':fine_coarse_S-coarse,
                    'S_representation_change_using_fine_state':fine-fine_coarse_S})
            ca=ea[0]*sa[0]*(aa[0,0]-aa[0,1]);cb=eb[0]*sb[0]*(bb[0,0]-bb[0,1])
            changes.append({'direction':direction,'depth_cm':depth,'term':'cutoff_1MeV',
                'coarse':float(ca),'fine':float(cb),'delta':float(cb-ca),
                'state_change_using_coarse_S':float(cb-ca),'S_representation_change_using_fine_state':0.})
            selected=[r for r in changes if r['direction']==direction and r['depth_cm']==depth]
            actual=np.interp(depth,xb,db['primary_stopping'])-np.interp(depth,xa,da['primary_stopping'])
            np.testing.assert_allclose(sum(r['delta'] for r in selected),actual,atol=1e-10)
            for r in selected:
                np.testing.assert_allclose(r['delta'],r['state_change_using_coarse_S']+r['S_representation_change_using_fine_state'],atol=1e-12)
    write_csv(OUT/'energy_bands.csv',band_rows);write_csv(OUT/'energy_band_changes.csv',changes)
    write_csv(OUT/'reconstruction_validation.csv',validation)
    write_csv(OUT/'spectrum_moments.csv',spectra)
    with PdfPages(OUT/'peak_energy.pdf') as pdf:
        for direction,(a,b) in pairs.items():
            fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
            fig.suptitle(f'Water230 | {direction} refinement | primary stopping; physical energy bands')
            for ax,depth in zip(axes.flat,(6.,32.,32.56,33.2)):
                rows=[r for r in changes if r['direction']==direction and r['depth_cm']==depth]
                xx=np.arange(len(rows));ax.bar(xx-.18,[r['state_change_using_coarse_S'] for r in rows],.36,label='State change, coarse S')
                ax.bar(xx+.18,[r['S_representation_change_using_fine_state'] for r in rows],.36,label='S representation, fine state')
                ax.set(xticks=xx,xticklabels=[r['term'] for r in rows],title=f'Depth {depth:g} cm',ylabel='Fine minus coarse (MeV / cm / proton)')
                ax.tick_params(axis='x',rotation=45);ax.grid(axis='y',alpha=.25);ax.legend(fontsize=7)
            pdf.savefig(fig);fig.savefig(OUT/f'{direction}_energy_bands.png',dpi=150);plt.close(fig)
        for direction,(a,b) in pairs.items():
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            fig.suptitle(f'{direction}: physical energy spectra at fixed depths; signed P1 states')
            for col,depth in enumerate((32.56,33.2)):
                for case in (a,b):
                    x,e,s,m,_,_=data[case];mm=at_depth(x,m,depth)
                    edges=np.linspace(1,61,121);mid=(edges[1:]+edges[:-1])/2
                    stop=np.array([volume(e,s,mm,lo,hi) for lo,hi in zip(edges[:-1],edges[1:])])/np.diff(edges)
                    fluence=np.array([volume(e,np.ones_like(s),mm,lo,hi) for lo,hi in zip(edges[:-1],edges[1:])])/np.diff(edges)
                    label=f'Nx={case[0]} Ng={case[1]}'
                    axes[0,col].plot(mid,fluence,label=label);axes[1,col].plot(mid,stop,label=label)
                axes[0,col].set(title=f'{depth:g} cm: q^-1 weighted primary fluence',ylabel='Integrated psi per MeV')
                axes[1,col].set(title='Stopping volume spectrum; cutoff excluded',ylabel='Stopping / MeV')
            for ax in axes.flat:
                ax.set(xlabel='Energy (MeV)',xlim=(1,61));ax.grid(alpha=.25);ax.legend(fontsize=8)
            pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for ax,(direction,(a,b)) in zip(axes,pairs.items()):
            for case in (a,b):
                x,e,s,m,cut,d=data[case]
                ax.plot(x,100*cut/d['primary_stopping'],label=f'Nx={case[0]} Ng={case[1]}')
            ax.set(xlim=(30,35),xlabel='Depth (cm)',ylabel='Cutoff / primary stopping (%)',title=direction)
            ax.grid(alpha=.25);ax.legend()
        pdf.savefig(fig);plt.close(fig)
    notes=[
        'Physical primary moments integrate q^-1 psi over transverse and angular coordinates. All transport operators and physical inputs unchanged.',
        'Stopping = integral S_h(E) psi_h(E) dE + Emin*S(Emin)*psi_h(Emin+). Cutoff shown separately, not hidden in the first energy band.',
        'Energy bands use exact Gauss integration split at both P1 energy grids and band endpoints. Band volumes are physical stopping-volume contributions, not individual DG cell energy-operator moments.',
        'Matched depths use linear interpolation of physical moments. Depth 32.56 cm is a native node on every grid. No peak alignment or amplitude normalization.',
        'P1 states are signed, with no positivity clipping. A negative signed spectral variance is recorded as such and its standard deviation is left undefined; spectral moments are diagnostics, not probability guarantees.',
        'Energy delta is exactly decomposed along coarse state/coarse S -> fine state/coarse S -> fine state/fine S. Attribution depends on this stated order; the total difference does not.',
        'Depth pair 1000->2000 at Ng500; energy pair 500->1000 at Nx500. Angle11 throughout. No angular refinement inference from these captures.',
        'Reconstruction validates saved stopping scores over all depths; diagnostic replay dose columns and PCG residuals checked in each run status.']
    summary={'complete':True,'validation':validation,'input_sha256':hashes,'notes':notes,'changes':changes,'spectrum_moments':spectra}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Water230 energy-resolved stopping peak audit','',*notes,'',
           '## Fixed depth 32.56 cm', '', '| Direction | Band / term | Coarse | Fine | Delta | State delta | S representation delta |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in changes:
        if r['depth_cm']==32.56:
            lines.append(f"| {r['direction']} | {r['term']} | "+' | '.join(f"{r[k]:.9g}" for k in ('coarse','fine','delta','state_change_using_coarse_S','S_representation_change_using_fine_state'))+' |')
    lines+=['','## Attribution at 32.56 cm','',
            '| Direction | Total stopping increment | 1-10 MeV volume increment | 10-20 MeV increment | 20-50 MeV increment | Cutoff increment | State increment | S representation increment |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for direction in pairs:
        rows=[r for r in changes if r['direction']==direction and r['depth_cm']==32.56]
        lookup={r['term']:r for r in rows}
        vals=[sum(r['delta'] for r in rows),sum(lookup[t]['delta'] for t in ('1-2MeV','2-5MeV','5-10MeV')),
              lookup['10-20MeV']['delta'],lookup['20-50MeV']['delta'],lookup['cutoff_1MeV']['delta'],
              sum(r['state_change_using_coarse_S'] for r in rows),sum(r['S_representation_change_using_fine_state'] for r in rows)]
        lines.append('| '+direction+' | '+' | '.join(f'{v:.9g}' for v in vals)+' |')
    lines+=['','Artifacts: peak_energy.pdf, energy_bands.csv, energy_band_changes.csv, reconstruction_validation.csv, summary.json.',
            '', 'Reproduce: `verification/figure9/venv/bin/python verification/figure9/run_peak_energy_capture.py` then `verification/figure9/venv/bin/python verification/figure9/analyze_peak_energy_capture.py`.']
    lines+=['','## Interpretation','',
        'At the fixed native node 32.56 cm, depth refinement increases the 1-20 MeV volume contributions and decreases the 20-50 MeV contribution. Energy refinement instead decreases 1-10 MeV volume contributions and increases 10-50 MeV contributions. Peak growth therefore does not have a universal explanation in terms of increasing lowest-energy fluence.',
        'For energy refinement at that node, the state-change term is +0.0775896991, while changing S representation on the fine state gives -0.00935127699. Their sum is +0.0682384221. Direct refinement of the stopping score coefficient opposes, rather than explains, the rising score in this comparison.',
        'The 1 MeV cutoff increment is +0.0378153551 for depth refinement and +0.0230425649 for energy refinement, about one third of each net stopping increment. This identifies boundary outflow as a sensitive part of the score; it does not prove the cutoff model is wrong.',
        'The exact reconstructed stopping score agrees with the GPU output to below 1.6e-13 over all saved depths. This validates the score/moment reconstruction, not agreement with FLUKA local deposition or the physical boundary model.',
        'Distal 34 cm signed P1 spectra have negative signed variances, and the Nx500 cases have negative integrated primary fluence there. These are nonpositive numerical tail states; no clipping was used in this audit. They merit separate transport/positivity investigation, but do not establish the cause of the positive peak increment at 32.56 cm.',
        'A focused next control is varying Emin with comparable energy resolution and consistent residual-energy deposition, and separating changes in propagated states from score-only changes. No Emin modification has been performed here.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':main()
