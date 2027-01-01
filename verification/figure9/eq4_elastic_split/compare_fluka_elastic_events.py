#!/usr/bin/env python3
"""Compare archived Water230 ICODE 100 events with the exact Eq. (4) input kernel."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
import numpy as np

FIG9=Path(__file__).resolve().parents[1]
ARCH=FIG9/'primary_elastic_jump_audit/fluka_continuation'
STUDY=FIG9/'results/water230-eq4-elastic-split'
OUT=STUDY/'fluka_event_audit'
CUTS=(5,10,15,20,30,45,90)
# Edges are aligned to the physical energy boundaries used by the track scorer.
ENERGY_EDGES=np.array([0,18,95,191,287,345,423,450])


def read(path):
    return np.genfromtxt(path,delimiter=',',names=True)


def save(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def kernel(energy):
    """Match the CUDA Appendix A.3 constants. Returns rho*A, b=2*screening."""
    mp,me,speed,charge=1.673e-27,9.10956e-31,2.998e8,1.6e-19
    beta2=energy*(energy+2*938.3)/(energy+938.3)**2
    v=speed*np.sqrt(beta2);p=mp*v/np.sqrt(1-beta2)
    amplitudes=[];screening=[]
    for z,a,w in [(1,1,.1111),(8,16,.8889)]:
        mu=a*mp/(a+1)
        length=z*charge**2/(4*np.pi*8.8541878128e-12*mu*v**2)
        amplitudes.append(w*6.02214076e23/a*length**2*1e4)  # rho=1 g/cm^3
        screening.append(2*np.maximum(z**(2/3)*(me*speed/(137*p))**2,1e-10))
    return np.array(amplitudes),np.array(screening)


def rutherford_rate(a,b,cut):
    t=2*np.sin(np.deg2rad(cut)/2)**2
    return np.sum(2*np.pi*a*(2-t)/((t+b)*(2+b)),axis=0)


def main():
    OUT.mkdir(exist_ok=True)
    meta=json.loads((ARCH/'status.json').read_text()); assert meta['complete'] and meta['histories']==200000
    prefix=ARCH/'continuation001_'
    events, tracks=[read(str(prefix)+k+'.csv') for k in ('ELASTIC_CONTINUATION','PRIMARY_REMOVAL')]
    cand=read(str(prefix)+'ELASTIC_CANDIDATES.csv')
    theta=events['theta_deg'];loss=events['incoming_MeV']-events['outgoing_MeV']
    group=np.floor((events['incoming_MeV']-1)/.518).astype(int)
    np.testing.assert_array_equal(events['event'],np.arange(1,len(events)+1))
    np.testing.assert_array_equal(np.bincount(group,minlength=500),tracks['elastic_100_count'])
    margin=events['second_matching_residual_MeV']-events['matching_residual_MeV']
    assert np.max(events['matching_residual_MeV'])<.001 and np.min(margin)>.001
    assert np.all((theta>=0)&(theta<=180)&(loss>=0)&(events['outgoing_MeV']>=0))
    ids,idx=np.unique(cand['event'],return_index=True);np.testing.assert_array_equal(ids,events['event'])
    assert np.all(np.diff(cand['event'])>=0)
    leading=np.maximum.reduceat(cand['outgoing_MeV'],idx); not_leading=int((leading-events['outgoing_MeV']>1e-5).sum())
    length=tracks['track_length_cm'];energy=tracks['energy_mid_mev']
    np.testing.assert_allclose(energy,1+(np.arange(500)+.5)*.518,atol=1e-9,rtol=0)
    a,b=kernel(energy)
    tr=np.sum(2*np.pi*a*(np.log1p(2/b)-2/(2+b)),axis=0)
    mat=read(STUDY/'split15/eq4_split_matrix.csv');tr_table=read(STUDY/'split15/eq4_sigma_tr_full.csv')
    np.testing.assert_allclose(mat['sigma_large_cm_inverse'],rutherford_rate(a,b,15),rtol=2e-12,atol=0)
    np.testing.assert_allclose(tr_table['sigma_tr_full_mass'],tr,rtol=2e-12,atol=0)
    rows=[];joint=[]
    for lo,hi in zip(ENERGY_EDGES[:-1],ENERGY_EDGES[1:]):
        local=(group>=lo)&(group<hi);z=theta[local];q=loss[local]; L=length[lo:hi].sum(); E=events['incoming_MeV'][local];m=len(z)
        row=dict(E_lo_MeV=1+lo*.518,E_hi_MeV=1+hi*.518,events=m,path_cm=L,rate_all_cm_inv=m/L,
                 angle_median_deg=np.median(z),energy_loss_mean_MeV=q.mean(),energy_loss_median_MeV=np.median(q),
                 energy_loss_p90_MeV=np.quantile(q,.9),energy_loss_p99_MeV=np.quantile(q,.99),
                 rate_loss_gt_5MeV_cm_inv=np.sum(q>5)/L,rate_loss_gt_20MeV_cm_inv=np.sum(q>20)/L,
                 fraction_loss_gt_5MeV=np.mean(q>5),fraction_loss_gt_20MeV=np.mean(q>20),
                 fluka_transport_cm_inv=np.sum(1-np.cos(np.deg2rad(z)))/L,
                 rutherford_transport_cm_inv=np.dot(tr[lo:hi],length[lo:hi])/L,
                 angle_loss_Pearson=np.corrcoef(z,q)[0,1],
                 loss_moment_MeV_per_cm=np.sum(q)/L,
                 angle_gt20_loss_gt5_fraction_of_all=np.mean((z>20)&(q>5)),
                 angle_gt20_loss_gt5_rate_cm_inv=np.sum((z>20)&(q>5))/L)
        for c in CUTS:
            n=int(np.sum(z>c)); sr=np.dot(rutherford_rate(a[:,lo:hi],b[:,lo:hi],c),length[lo:hi])/L
            row.update({f'fluka_count_gt{c}':n,f'fluka_rate_gt{c}_cm_inv':n/L,
                        f'rutherford_rate_gt{c}_cm_inv':sr,f'rate_ratio_gt{c}':n/(L*sr)})
        for low,high in [(0,10),(10,20),(20,30),(30,45),(45,90),(90,180)]:
            mask=(z>=low)&(z<high);v=q[mask];n=len(v)
            joint.append(dict(E_lo_MeV=row['E_lo_MeV'],E_hi_MeV=row['E_hi_MeV'],angle_lo_deg=low,angle_hi_deg=high,
                events=n,rate_cm_inv=n/L,loss_median_MeV=np.median(v) if n else None,loss_p10_MeV=np.quantile(v,.1) if n else None,
                loss_p90_MeV=np.quantile(v,.9) if n else None,loss_gt5_fraction=np.mean(v>5) if n else None,
                representative_input_MeV=np.median(E[mask]) if n else None))
        rows.append(row)
    save(OUT/'rates_by_energy.csv',rows); save(OUT/'angle_energy_loss_joint.csv',joint)
    def val(k):return np.array([r[k] for r in rows])
    def markers(ax):ax.grid(alpha=.24);ax.legend(fontsize=8)
    x=(val('E_lo_MeV')+val('E_hi_MeV'))/2
    with PdfPages(OUT/'water230_fluka_vs_rutherford_elastic_events.pdf') as pdf:
        fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for k,c in enumerate((15,20,30,45)):
            color=f'C{k}'
            ax[0,0].plot(x,val(f'fluka_rate_gt{c}_cm_inv'),'o-',color=color,label=f'FLUKA {c}°')
            ax[0,0].plot(x,val(f'rutherford_rate_gt{c}_cm_inv'),'--',color=color,label=f'Rutherford {c}°')
            ax[0,1].plot(x,val(f'rate_ratio_gt{c}'),'o-',color=color,label=f'>{c}°')
        ax[0,0].set(yscale='log',ylabel='Events above threshold / physical path (cm$^{-1}$)')
        ax[0,1].axhline(1,color='0.5',ls=':');ax[0,1].set(yscale='log',ylabel='FLUKA / Rutherford event rate')
        for k,c in enumerate((.5,.9,.99)):
            name={.5:'median',.9:'p90',.99:'p99'}[c];ax[1,0].plot(x,val(f'energy_loss_{name}_MeV'),'o-',label=name)
        ax[1,0].axhline(0,color='black',ls=':',label='Eq. (4): unchanged energy');ax[1,0].set(ylabel='Single-event energy loss (MeV)')
        ax[1,1].plot(x,val('fluka_transport_cm_inv'),'o-',label='FLUKA ICODE 100 only')
        ax[1,1].plot(x,val('rutherford_transport_cm_inv'),'--',label='Rutherford (all angles)')
        ax[1,1].set(yscale='log',ylabel=r'Transport moment (cm$^{-1}$)')
        for t in ax.flat:t.set_xlabel('Incoming energy bin center (MeV)');markers(t)
        fig.suptitle('Water230 · FLUKA event rates against the screened Rutherford kernel in Eq. (4)')
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained',sharey=True)
        for ax,j in zip(axs,(-3,-2)):
            r=rows[j];m=(events['incoming_MeV']>=r['E_lo_MeV'])&(events['incoming_MeV']<r['E_hi_MeV'])
            p=ax.hexbin(theta[m],loss[m],gridsize=42,norm=LogNorm(),mincnt=1,cmap='viridis',extent=(0,180,0,r['E_hi_MeV']))
            fig.colorbar(p,ax=ax,label='Events / hexagon');ax.axvline(20,color='white',lw=1,ls='--')
            ax.set(xlabel='Single elastic deflection relative to incident direction (degrees)',title=f"Incoming E: {r['E_lo_MeV']:.2f}–{r['E_hi_MeV']:.2f} MeV")
        axs[0].set_ylabel('Energy loss of continuing primary (MeV)')
        fig.suptitle('FLUKA ICODE 100 · joint angle and energy loss before the Bragg peak')
        pdf.savefig(fig);plt.close(fig)
    result={'histories':meta['histories'],'events':len(events),'events_not_highest_energy_candidate':not_leading,
            'maximum_matching_residual_MeV':float(np.max(events['matching_residual_MeV'])),
            'smallest_matching_margin_MeV':float(np.min(margin)),
            'normalization':'Counts per true initial-primary path in incoming energy bin; analytical kernel averaged with the same FLUKA track lengths in 0.518-MeV bins.',
            'scope':'ICODE 100 vs paper screened Rutherford, not FLUKA complete Coulomb+nuclear kernel; do not add the rates without checking physical overlap. Energy-loss comparison is against the fixed-energy Eq. (4) treatment.',
            'rates':rows}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'{len(events)} events, {not_leading} not highest-energy candidate. {OUT}')
    for r in rows[-4:]:
        print(f"{r['E_lo_MeV']:.3f}–{r['E_hi_MeV']:.3f} MeV: n={r['events']}, >20: {r['fluka_rate_gt20_cm_inv']:.5g} vs {r['rutherford_rate_gt20_cm_inv']:.5g}, ratio={r['rate_ratio_gt20']:.4g}; loss median={r['energy_loss_median_MeV']:.3g} / p90={r['energy_loss_p90_MeV']:.3g} MeV; P(loss>5)={r['fraction_loss_gt_5MeV']:.3g}; P(loss>20)={r['fraction_loss_gt_20MeV']:.3g}")


if __name__=='__main__':
    main()
