"""Attribute cross-project P1 spectra to stencil, angular metric, energy metric."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_angle_solver_bridge import OUT, MECHANISM
from run_low_energy_stopping_audit import digest, write

H=259/500
E=1+(np.arange(500)+.5)*H
X=np.arange(1,2001)*.02
DEPTHS=[6.,20.,30.,32.56]
LABELS=['old_dst','flat_fd_flat_energy','flat_fd_full_energy','flat_q1_flat_energy',
        'flat_q1_full_energy','full_flat_energy','full_full_energy','new_noangle','old_noangle']


def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load(label):
    folder=OUT/label
    status=json.loads((folder/'status.json').read_text());assert status['complete']
    for name,sha in status['outputs_sha256'].items():assert digest(folder/name)==sha
    if label.startswith('old'):
        a=np.loadtxt(folder/'energy_moments.txt').reshape(2000,500,5)[:,:,3:5]*.25
        return {'coordinate':a,'model_current':a}
    m=np.fromfile(folder/'primary_moments.bin').reshape(2000,500,10)
    current=m[:,:,:2] if label.startswith('full') or label=='new_noangle' else m[:,:,8:10]
    return {'coordinate':m[:,:,8:10],'model_current':current,'all':m}


def rel(a,b,axes):
    return np.sum(abs(b-a),axis=axes)/np.maximum(np.sum(abs(a),axis=axes),1e-300)


def state(p):
    n=H*np.sum(p[:,0]);m=np.sum(H*E*p[:,0]+H*H/6*p[:,1])
    m2=np.sum((H*E*E+H**3/12)*p[:,0]+E*H*H/3*p[:,1])
    return dict(N=float(n),mean_energy_MeV=float(m/n),variance_MeV2=float(m2/n-(m/n)**2))


def rounding(a,b):
    raw=4*a;bound=np.zeros_like(a);use=raw!=0
    bound[use]=.125*10.**(np.floor(np.log10(abs(raw[use])))-5)
    return dict(relative_L1=rel(a,b,(0,1)).tolist(),
                max_absolute_excess_over_old_rounding=float(np.maximum(abs(a-b)-bound,0).max()))


def main():
    assert json.loads((OUT/'status.json').read_text())['complete']
    data={label:load(label) for label in LABELS}
    comparisons=[
        ('common_equation_PCG_vs_DST','old_dst','flat_fd_flat_energy'),
        ('flat_energy_stencil','flat_fd_flat_energy','flat_q1_flat_energy'),
        ('flat_energy_angular_metric','flat_q1_flat_energy','full_flat_energy'),
        ('FD_energy_metric','flat_fd_flat_energy','flat_fd_full_energy'),
        ('Q1_energy_metric','flat_q1_flat_energy','flat_q1_full_energy'),
        ('full_geometry_energy_metric','full_flat_energy','full_full_energy'),
        ('full_energy_stencil','flat_fd_full_energy','flat_q1_full_energy'),
        ('full_energy_angular_metric','flat_q1_full_energy','full_full_energy'),
        ('cross_project','old_dst','full_full_energy'),
        ('noangle','old_noangle','new_noangle')]
    differences=[];states=[];global_rows=[];coefficients=[]
    for pair,left,right in comparisons:
        for measure in ['coordinate','model_current']:
            a=data[left][measure];b=data[right][measure]
            r=rel(a,b,(0,1))
            global_rows.append(dict(comparison=pair,reference=left,case=right,measure=measure,
                psi1_relative_L1=float(r[0]),psi2_relative_L1=float(r[1])))
            for d in DEPTHS:
                i=round(d/.02)-1;r=rel(a[i],b[i],0)
                differences.append(dict(comparison=pair,reference=left,case=right,measure=measure,depth_cm=d,
                    psi1_relative_L1=float(r[0]),psi2_relative_L1=float(r[1])))
    for label in LABELS:
        for measure in ['coordinate','model_current']:
            p=data[label][measure]
            for d in DEPTHS:
                i=round(d/.02)-1
                states.append(dict(case=label,measure=measure,depth_cm=d,**state(p[i])))
                for g in range(500):
                    coefficients.append(dict(case=label,measure=measure,depth_cm=d,energy_MeV=float(E[g]),
                        psi1=float(p[i,g,0]),psi2=float(p[i,g,1])))
    checks={}
    for title,old,new in [('common_equation','old_dst','flat_fd_flat_energy'),('noangle','old_noangle','new_noangle')]:
        checks[title]=rounding(data[old]['coordinate'],data[new]['coordinate'])
        assert max(checks[title]['relative_L1'])<5e-6
        # Noangle should agree to rounding. With active angular iteration the
        # finite PCG tolerance can exceed rounding for small individual tails.
        if title=='noangle':assert checks[title]['max_absolute_excess_over_old_rounding']<1e-12
    # Default full transport exactly replays the pre-existing unmodified model.
    m=data['full_full_energy']['all'][:,:,:8]
    prior=np.fromfile(MECHANISM/'n41_full/primary_moments.bin').reshape(2000,500,8)
    checks['default_regression_max_abs']=float(abs(m-prior).max())
    assert checks['default_regression_max_abs']<1e-12
    prior_flat=np.fromfile(MECHANISM/'n41_flat_energy/primary_moments.bin').reshape(2000,500,8)
    checks['flat_energy_regression_max_abs']=float(abs(data['full_flat_energy']['all'][:,:,:8]-prior_flat).max())
    assert checks['flat_energy_regression_max_abs']<1e-12
    # Stage conservation is an independent indicator of which mass is conserved.
    stages=[]
    for label in LABELS:
        if label.startswith('old'):continue
        folder=OUT/label
        a=np.fromfile(folder/'before_angle_moments.bin').reshape(2000,500,10)
        b=np.fromfile(folder/'after_angle_moments.bin').reshape(2000,500,10)
        jslice=slice(0,2) if label.startswith('full') or label=='new_noangle' else slice(8,10)
        aa=a[:,:,jslice];bb=b[:,:,jslice]
        for d in DEPTHS:
            i=round(d/.02)-1
            stages.append(dict(case=label,depth_cm=d,
                model_current_psi1_relative_L1=float(rel(aa[i],bb[i],0)[0]),
                model_current_psi2_relative_L1=float(rel(aa[i],bb[i],0)[1]),
                delta_N=float(H*np.sum(bb[i,:,0]-aa[i,:,0])),
                delta_first_energy_moment=float(np.sum(H*E*(bb[i,:,0]-aa[i,:,0])+H*H/6*(bb[i,:,1]-aa[i,:,1])))))
    csvout('spectral_differences.csv',differences);csvout('global_differences.csv',global_rows)
    csvout('depth_state.csv',states);csvout('psi_coefficients.csv',coefficients);csvout('angular_stage_changes.csv',stages)
    kernel=json.loads((OUT/'kernel_validation/validation.json').read_text());assert kernel['complete']
    write(OUT/'summary.json',dict(complete=True,T='original',checks=checks,global_differences=global_rows,
        independent_kernel_validation=kernel,
        scope='Water230 primary-only; Ny=Nz=1; no transverse; uniform41; old S/T/loss; 2000 depths; Ng500',
        interpretation='flat_fd/full_energy and full/flat_energy are diagnostic hybrid equations, not physical repairs',
        model_current='Flat angle: coordinate integral; full angle: q^-3/2 integral. Coordinate results also provided for every comparison.'))
    colors={'old_dst':'black','flat_fd_flat_energy':'#66a61e','flat_fd_full_energy':'#e6ab02',
            'flat_q1_flat_energy':'#7570b3','flat_q1_full_energy':'#e7298a',
            'full_flat_energy':'#1b9e77','full_full_energy':'#d95f02'}
    names={'old_dst':'Old FD / DST; flat energy','flat_fd_flat_energy':'FD / PCG; flat energy',
           'flat_fd_full_energy':'FD / PCG; sqrt(q) energy','flat_q1_flat_energy':'Flat Q1; flat energy',
           'flat_q1_full_energy':'Flat Q1; sqrt(q) energy','full_flat_energy':'Full Q1; flat energy',
           'full_full_energy':'Full Q1; sqrt(q) energy'}
    with PdfPages(OUT/'angle_solver_bridge.pdf') as pdf:
        fig,axes=plt.subplots(2,4,figsize=(16,7.5),layout='constrained')
        fig.suptitle('Water230, original T | Angular stencil vs metric vs energy coupling | Raw signed P1 coefficients')
        for c,d in enumerate(DEPTHS):
            i=round(d/.02)-1
            for label in colors:
                p=data[label]['model_current']
                for k in range(2):
                    axes[k,c].plot(E,p[i,:,k],color=colors[label],label=names[label],lw=1.2,
                        ls='--' if 'flat_energy' in label else '-')
            old=data['old_dst']['model_current'][i,:,0]
            full=data['full_full_energy']['model_current'][i,:,0]
            use=np.flatnonzero(np.maximum(abs(old),abs(full))>.0005*max(abs(old).max(),abs(full).max()))
            for k in range(2):
                axes[k,c].set(xlim=(max(1,E[use[0]]-2),min(260,E[use[-1]]+2)),
                    xlabel='Energy (MeV)',ylabel=f'Integrated psi{k+1}',title=f'{d:g} cm')
                axes[k,c].grid(alpha=.2)
        axes[0,0].legend(fontsize=6)
        pdf.savefig(fig);fig.savefig(OUT/'psi_bridge.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for pair,left,right in comparisons:
            if pair in ['noangle','common_equation_PCG_vs_DST']:continue
            a=data[left]['model_current'];b=data[right]['model_current']
            r=rel(a,b,1)
            for k in range(2):axes[k].plot(X,100*r[:,k],label=pair)
        for k in range(2):
            axes[k].set(xlim=(0,33),ylim=(0,30),xlabel='Depth (cm)',ylabel='Spectral relative L1 (%)',title=f'psi{k+1}')
            axes[k].grid(alpha=.2);axes[k].legend(fontsize=6)
        fig.suptitle('Controlled changes; these L1 differences are not additive error fractions')
        pdf.savefig(fig);fig.savefig(OUT/'difference_attribution.png',dpi=160);plt.close(fig)
        fig,ax=plt.subplots(figsize=(14,7));ax.axis('off')
        rows=[]
        for pair,_,_ in comparisons:
            if pair=='noangle':continue
            rr=[r for r in differences if r['comparison']==pair and r['measure']=='model_current']
            row=[pair]
            row += [f"{100*r['psi1_relative_L1']:.6f} / {100*r['psi2_relative_L1']:.6f}" for r in rr]
            rows.append(row)
        table=ax.table(cellText=rows,colLabels=['Controlled comparison']+[f'{d:g} cm: psi1 / psi2 (%)' for d in DEPTHS],
            cellLoc='center',loc='center',colWidths=[.29]+[.1775]*4)
        table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,2.2)
        ax.set_title('Relative L1 spectrum differences | Water230, original T, uniform 41x41',pad=20)
        fig.text(.05,.08,'Same current for common-equation controls. Full angular geometry uses q^(-3/2); flat uses its own flat measure.\nAll coordinate-integral comparisons are also saved in CSV. No clipping, peak normalization or fitted physics.',fontsize=9)
        pdf.savefig(fig);plt.close(fig)
    print(json.dumps({'checks':checks,'depth32.56':[r for r in differences if r['depth_cm']==32.56 and r['measure']=='model_current']},indent=2))


if __name__=='__main__':main()
