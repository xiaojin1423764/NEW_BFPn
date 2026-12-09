"""Raw signed P1 coefficients and physical-current comparison across projects."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from run_cross_project_psi import ROOT,OUT,BASE
from run_low_energy_stopping_audit import digest,write

H=259/500
ENERGY=1+(np.arange(500)+.5)*H
DEPTHS=[6.,20.,30.,32.56]


def csvout(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def rebin(p,group):
    """Exact P1 projection on aligned coarse groups; preserve mass and energy."""
    ng=500//group;coarse_h=H*group
    energy=1+(np.arange(ng)+.5)*coarse_h
    a=p.reshape(*p.shape[:-2],ng,group,2)
    offset=(ENERGY.reshape(ng,group)-energy[:,None])
    out=np.stack((a[...,0].mean(axis=-1),
        6*H/coarse_h**2*np.sum(a[...,0]*offset,axis=-1)
        +H**2/coarse_h**2*a[...,1].sum(axis=-1)),axis=-1)
    mass0=H*p[...,0].sum(axis=-1);mass1=coarse_h*out[...,0].sum(axis=-1)
    energy0=np.sum(H*ENERGY*p[...,0]+H**2/6*p[...,1],axis=-1)
    energy1=np.sum(coarse_h*energy*out[...,0]+coarse_h**2/6*out[...,1],axis=-1)
    np.testing.assert_allclose(mass0,mass1,atol=1e-13)
    np.testing.assert_allclose(energy0,energy1,atol=1e-11)
    return energy,out


def load(label):
    folder=OUT/label
    status=json.loads((folder/'status.json').read_text());assert status['complete']
    assert digest(folder/'energy_moments.txt')==status['moments_sha256']
    meta=json.loads((folder/'run_manifest.json').read_text())
    a=np.loadtxt(folder/'energy_moments.txt').reshape(2000,500,5)
    raw=a[:,:,3:]*meta['old_energy_moments_correction']
    physical=raw.copy()
    if label.startswith('new'):
        m=np.memmap(folder/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8))
        assert np.isfinite(m).all()
        physical=np.array(m[:,:,:2])
        if label=='new_noangle':
            np.testing.assert_allclose(raw,physical,atol=1e-13)
    return raw,physical


def state(p):
    mass=H*p[:,0].sum()
    first=(H*ENERGY*p[:,0]+H**2/6*p[:,1]).sum()
    second=((H*ENERGY**2+H**3/12)*p[:,0]+H**2*ENERGY/3*p[:,1]).sum()
    return dict(mass=float(mass),mean_MeV=float(first/mass),variance_MeV2=float(second/mass-(first/mass)**2),
                psi1_abs_integral=float(H*np.abs(p[:,0]).sum()),
                psi2_abs_integral=float(H*np.abs(p[:,1]).sum()))


def main():
    labels=['old_matched','new_matched','old_noangle','new_noangle','old_published_T']
    data={label:load(label) for label in labels}
    # Actual recent current-project run. Only the correctly weighted capture
    # is used: legacy energy_moments text omits nonuniform angular areas.
    current_folder=BASE
    s=json.loads((current_folder/'status.json').read_text());assert s['complete']
    m=np.memmap(current_folder/'primary_moments.bin',dtype='float64',mode='r',shape=(2000,500,8))
    assert np.isfinite(m).all()
    data['new_current_alpha3']=(None,np.array(m[:,:,:2]))
    x=np.arange(1,2001)*.02
    depth_rows=[];difference_rows=[];coefficient_rows=[];verification={}
    for label,(raw,physical) in data.items():
        for depth in DEPTHS:
            i=round(depth/.02)-1
            for measure,p in [('coordinate_integral',raw),('physical_current',physical)]:
                if p is None:continue
                depth_rows.append(dict(case=label,measure=measure,depth_cm=depth,**state(p[i])))
                for group in [1,10]:
                    energy,v=rebin(p[i],group)
                    for g,e in enumerate(energy):
                        coefficient_rows.append(dict(case=label,measure=measure,depth_cm=depth,
                            group_width_MeV=H*group,energy_MeV=e,psi1=v[g,0],psi2=v[g,1]))
    pairs=[('noangle','old_noangle','new_noangle'),('matched','old_matched','new_matched'),
           ('current_vs_old_published_T','old_published_T','new_current_alpha3')]
    for pair,old,new in pairs:
        for measure,j in [('coordinate_integral',0),('physical_current',1)]:
            a=data[old][j];b=data[new][j]
            if a is None or b is None:continue
            delta=b-a
            component_rel=np.sum(abs(delta),axis=(0,1))/np.sum(abs(a),axis=(0,1))
            l2=np.sqrt(np.sum(delta[:,:,0]**2+delta[:,:,1]**2/3)/np.sum(a[:,:,0]**2+a[:,:,1]**2/3))
            verification[pair+'_'+measure]=dict(psi1_global_relative_L1=float(component_rel[0]),
                psi2_global_relative_L1=float(component_rel[1]),reconstructed_psi_relative_L2=float(l2),
                max_absolute_psi1=float(abs(delta[:,:,0]).max()),max_absolute_psi2=float(abs(delta[:,:,1]).max()))
            for depth in DEPTHS:
                i=round(depth/.02)-1
                sa=state(a[i]);sb=state(b[i])
                for k in range(2):
                    difference_rows.append(dict(comparison=pair,measure=measure,depth_cm=depth,
                        component='psi'+str(k+1),relative_L1=float(abs(delta[i,:,k]).sum()/abs(a[i,:,k]).sum()),
                        max_abs=float(abs(delta[i,:,k]).max()),old_mass=sa['mass'],new_mass=sb['mass'],
                        old_mean_MeV=sa['mean_MeV'],new_mean_MeV=sb['mean_MeV'],
                        old_variance_MeV2=sa['variance_MeV2'],new_variance_MeV2=sb['variance_MeV2']))
    # Six-digit predecessor text diagnostics bound the no-angle comparison.
    assert verification['noangle_coordinate_integral']['psi1_global_relative_L1']<5e-6
    assert verification['noangle_coordinate_integral']['psi2_global_relative_L1']<5e-6
    a=data['old_noangle'][0];b=data['new_noangle'][0]
    saved_old=4*a
    rounding=np.zeros_like(a);nonzero=abs(saved_old)>0
    rounding[nonzero]=.125*10.**(np.floor(np.log10(abs(saved_old[nonzero])))-5)
    excess=float(np.maximum(abs(a-b)-rounding,0).max())
    assert excess<1e-12
    verification['noangle_predecessor_rounding_bound']=dict(
        max_absolute_difference_beyond_six_digit_rounding=excess,
        rule='Old diagnostic rounds uncorrected values to6 significant digits; after the exact1/4 yz quadrature conversion, error bound=.125*10^(floor(log10(abs(old_saved)))-5).',
        complete=True)
    csvout('depth_state.csv',depth_rows);csvout('coefficient_differences.csv',difference_rows)
    csvout('psi_coefficients.csv',coefficient_rows)
    colors={'old_matched':'#2c7bb6','new_matched':'#d95f02','old_published_T':'#777777',
            'new_current_alpha3':'#7b3294','old_noangle':'#2c7bb6','new_noangle':'#d95f02'}
    names={'old_matched':'BFPn_GPU, matched inputs','new_matched':'new-bfpn, matched inputs',
           'old_published_T':'BFPn_GPU, published T table',
           'new_current_alpha3':'new-bfpn, current clustered41',
           'old_noangle':'BFPn_GPU, no angular diffusion','new_noangle':'new-bfpn, no angular diffusion'}
    with PdfPages(OUT/'psi_comparison.pdf') as pdf:
        for measure,j,title in [('coordinate_integral',0,'Same coordinate integral: integral psi dy dz du dv'),
                                ('physical_current',1,'Physical current: new integral q^(-3/2) psi; old small-angle integral psi')]:
            fig,axes=plt.subplots(2,4,figsize=(16,7.5),layout='constrained')
            fig.suptitle('Water 230 MeV primary | '+title,fontsize=13)
            for col,depth in enumerate(DEPTHS):
                i=round(depth/.02)-1
                for label in ['old_matched','new_matched','old_published_T','new_current_alpha3']:
                    p=data[label][j]
                    if p is None:continue
                    for row in range(2):
                        ax=axes[row,col]
                        ax.plot(ENERGY,p[i,:,row],label=names[label],color=colors[label],
                                lw=1.5,ls='--' if label in ['old_published_T','new_current_alpha3'] else '-')
                old=data['old_matched'][j][i,:,0]
                new=data['new_matched'][j][i,:,0]
                support=np.flatnonzero(np.maximum(abs(old),abs(new))>.001*max(abs(old).max(),abs(new).max()))
                lo=max(1,ENERGY[support[0]]-2);hi=min(260,ENERGY[support[-1]]+2)
                for row in range(2):
                    axes[row,col].set(xlim=(lo,hi),xlabel='Energy (MeV)',ylabel=f'psi{row+1} integral / MeV',title=f'Depth {depth:g} cm')
                    axes[row,col].grid(alpha=.2)
                if col==0:axes[0,col].legend(fontsize=7)
            pdf.savefig(fig)
            fig.savefig(OUT/f'{measure}_spectra.png',dpi=160)
            plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        fig.suptitle('Primary energy coefficients | Matched-input comparison',fontsize=15)
        for col,depth in enumerate([20.,32.56]):
            i=round(depth/.02)-1
            for label in ['old_matched','new_matched','new_current_alpha3']:
                p=data[label][1]
                for row in range(2):
                    axes[row,col].plot(ENERGY,p[i,:,row],label=names[label],color=colors[label],
                                      ls='--' if label=='new_current_alpha3' else '-',lw=1.8)
            support=abs(data['old_matched'][1][i,:,0])>.0001*abs(data['old_matched'][1][i,:,0]).max()
            e=ENERGY[support]
            for row in range(2):
                axes[row,col].set(xlim=(max(1,e.min()-1),min(260,e.max()+1)),xlabel='Energy (MeV)',
                    ylabel=rf'$\Psi_{{{row+1},g}}$ (integrated coefficient / MeV)',title=f'Depth {depth:g} cm')
                axes[row,col].grid(alpha=.2)
                if row==0:axes[row,col].legend(fontsize=8)
        fig.supxlabel('Physical-current measure: new-bfpn includes the angular Jacobian; BFPn_GPU uses its small-angle approximation.',fontsize=9)
        pdf.savefig(fig);fig.savefig(OUT/'psi_at_depths.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for row,depth in enumerate([20.,32.56]):
            i=round(depth/.02)-1
            for label in ['old_noangle','new_noangle']:
                p=data[label][0]
                for col in range(2):
                    axes[row,col].plot(ENERGY,p[i,:,col],label=names[label],color=colors[label],
                                      ls='--' if label.startswith('new') else '-',lw=1.7)
            support=abs(data['old_noangle'][0][i,:,0])>.0001*abs(data['old_noangle'][0][i,:,0]).max()
            e=ENERGY[support]
            for col in range(2):
                axes[row,col].set(xlim=(max(1,e.min()-1),min(260,e.max()+1)),xlabel='Energy (MeV)',
                                  ylabel=f'psi{col+1} integral / MeV',title=f'No angular diffusion, depth {depth:g} cm')
                axes[row,col].grid(alpha=.2);axes[row,col].legend(fontsize=8)
        pdf.savefig(fig);fig.savefig(OUT/'noangle_validation.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
        for label,(raw,p) in data.items():
            if label in ['old_noangle','new_noangle']:continue
            mass=H*p[:,:,0].sum(axis=1)
            mean=np.sum(H*ENERGY*p[:,:,0]+H**2/6*p[:,:,1],axis=1)/np.maximum(mass,1e-15)
            axes[0].plot(x,mass,label=names[label],color=colors[label])
            axes[1].plot(x,mean,label=names[label],color=colors[label])
        a=data['old_matched'][1];b=data['new_matched'][1]
        for k in range(2):
            denom=abs(a[:,:,k]).sum(axis=1)
            axes[2].plot(x,abs(b[:,:,k]-a[:,:,k]).sum(axis=1)/np.maximum(denom,1e-15),label='psi'+str(k+1))
        axes[0].set(xlim=(0,35),ylabel='Physical current mass',title='Primary survival')
        axes[1].set(xlim=(0,33.5),ylim=(0,240),ylabel='Conditional mean energy (MeV)',title='Energy mean')
        axes[2].set(xlim=(0,33.5),ylim=(0,1),ylabel='Relative spectral L1 difference',title='Matched-input difference')
        for ax in axes:ax.set_xlabel('Depth (cm)');ax.grid(alpha=.2);ax.legend(fontsize=7)
        pdf.savefig(fig);fig.savefig(OUT/'depth_comparison.png',dpi=160);plt.close(fig)
    write(OUT/'summary.json',dict(complete=True,verification=verification,
        depths=DEPTHS,depth_state=depth_rows,
        current_capture_sha256=digest(BASE/'primary_moments.bin'),
        limits=['Primary only, no transverse transport; Ny=Nz=1 and uniform41 for matched-input comparisons.',
                'Old published T case changes only T to the published fitted table; it is not a replay of the full old Figure9 configuration.',
                'Current alpha3 snapshot uses correctly area-weighted physical-current capture, not legacy uniform-angle energy_moments text.',
                'Agreement in the no-angle subproblem tests the common energy evolution and modal definitions; it is not absolute validation against continuum transport or FLUKA.',
                'No full six-dimensional pointwise state or secondary comparison is claimed.']))
    print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
