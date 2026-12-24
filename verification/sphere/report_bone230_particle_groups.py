#!/usr/bin/env python3
"""Publish a non-proton dose and missing reverse-source audit for Bone230."""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results/bone230-radial-secondary-audit'
GROUP=ROOT/'particle-groups'
BASE=HERE/'results/sigma101-mirror-dual-20261217/bone230/fluka/radial/C'
GPU=HERE/'results/bone230-radial-wide-forward-source-chart8/bone230/gpu/radial/C/radial'
LEDGER=GPU/'joint_birth_ledger.csv'
OUT=ROOT/'analysis'; OUT.mkdir(parents=True,exist_ok=True)

def load(path): return np.genfromtxt(path,delimiter=',',names=True)
def main():
    total=load(BASE/'idd_total.csv'); proton=load(BASE/'idd_all_protons.csv')
    charged=load(GROUP/'idd_all_charged.csv'); neutral=load(GROUP/'idd_all_neutral.csv')
    gpu=load(GPU/'idd_wide_source.csv')
    x=total['AB_depth_cm']
    for a in (proton,charged,neutral,gpu): np.testing.assert_allclose(a[a.dtype.names[0]],x,atol=1e-9,rtol=0)
    # FLUKA values are MeV cm^2 g^-1 per primary. Multiply each 0.02-cm bin
    # by 0.02 cm * 1.757 g cm^-3 to obtain deposited MeV per primary.
    keep=x<=18; fac=.02*1.757
    table=np.column_stack((x,total['MeV_cm2_per_g_per_primary'],proton['MeV_cm2_per_g_per_primary'],
        charged['MeV_cm2_per_g_per_primary'],neutral['MeV_cm2_per_g_per_primary'],
        gpu['GPU_wide_uv_total'],gpu['FLUKA_total']))
    np.savetxt(OUT/'bone230_species_and_gpu_idd.csv',table,delimiter=',',comments='',
        header='AB_depth_cm,FLUKA_total,FLUKA_all_protons,FLUKA_all_charged,FLUKA_all_neutral,GPU_forward_chart8,FLUKA_reference')
    ints={name:float(table[keep,i].sum()*fac) for i,name in enumerate(['depth','total','all_protons','all_charged','all_neutral','gpu_chart8','fluka_total']) if name!='depth'}
    ints['fluka_total']=float(table[keep,1].sum()*fac)
    ints['gpu_reference_total_integral']=float(table[keep,6].sum()*fac)
    ints['GPU_minus_FLUKA_total']=ints['gpu_chart8']-ints['fluka_total']
    ints['FLUKA_reference_run_integral_difference']=ints['gpu_reference_total_integral']-ints['fluka_total']
    ints['nonproton_charged']=ints['all_charged']-ints['all_protons']
    ints['all_nonproton']=ints['fluka_total']-ints['all_protons']
    metrics=json.loads((GROUP/'metrics.json').read_text()); ints['species_bin_closure_rel_RMSE']=metrics['closure_rel_rmse']; ints['species_integral_closure_MeV']=metrics['closure_integral_residual']
    led=load(LEDGER)
    denom=float(led['all_E'].sum()); ints['birth_energy_backward_fraction']=float(led['backward_E'].sum()/denom)
    ints['birth_energy_outside_forward_chart_fraction']=float(led['outside_chart_E'].sum()/denom)
    ints['birth_energy_transported_fraction']=float(led['transported_E'].sum()/denom)
    ints['interpretation']='Birth-energy fraction is not dose fraction; reverse transport still needs to be modeled.'
    (OUT/'metrics.json').write_text(json.dumps(ints,indent=2)+'\n')
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.22,'figure.dpi':150})
    pdf=OUT/'bone230_reverse_protons_and_nonproton_dose.pdf'
    with PdfPages(pdf) as pages:
        fig,ax=plt.subplots(figsize=(11.7,8.3)); fig.subplots_adjust(left=.09,right=.97,top=.88,bottom=.14)
        ax.plot(x,total['MeV_cm2_per_g_per_primary'],'k',lw=1.7,label='FLUKA total')
        ax.plot(x,proton['MeV_cm2_per_g_per_primary'],color='#2364aa',lw=1.5,label='FLUKA all protons')
        ax.plot(x,charged['MeV_cm2_per_g_per_primary']-proton['MeV_cm2_per_g_per_primary'],color='#d97706',lw=1.4,label='Charged non-proton (all charged − protons)')
        ax.plot(x,neutral['MeV_cm2_per_g_per_primary'],color='#7b2cbf',lw=1.4,label='All neutral')
        ax.axvspan(0,18,color='#888888',alpha=.07,label='Integral window 0–18 cm')
        ax.set(xlim=(0,40),xlabel='AB depth (cm)',ylabel='Dose score (MeV cm² g⁻¹ / incident proton)',title='Bone230 sphere, radial C incidence: FLUKA dose by scoring group')
        ax.legend(loc='upper right',fontsize=8)
        ax.text(.02,.96,'0–18 cm integrals (MeV / incident proton):\n'
            f"Total {ints['fluka_total']:.3f}; all protons {ints['all_protons']:.3f};\n"
            f"charged non-proton {ints['nonproton_charged']:.3f}; neutral {ints['all_neutral']:.3f};\n"
            f"species closure residual {ints['species_integral_closure_MeV']:.2e}.",transform=ax.transAxes,va='top',ha='left',
            bbox=dict(facecolor='white',edgecolor='#bbbbbb',alpha=.92))
        fig.suptitle('Non-proton dose is a real, separately measurable part of the sphere residual',fontsize=15,y=.96)
        fig.text(.09,.05,'AUXSCORE DOSE with ALL-CHAR and ALL-NEUT; all-proton and total curves use the archived same-geometry FLUKA reference. These are scoring groups, not a birth-channel decomposition.',fontsize=8.5)
        pages.savefig(fig); plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(11.7,8.3),sharex=True); fig.subplots_adjust(left=.09,right=.97,top=.87,bottom=.12,hspace=.25)
        axes[0].plot(x,gpu['GPU_wide_uv_total'],color='#078080',lw=1.5,label='GPU forward secondary-proton chart ±4')
        axes[0].plot(x,total['MeV_cm2_per_g_per_primary'],'k--',lw=1.5,label='FLUKA total all particles')
        axes[0].plot(x,proton['MeV_cm2_per_g_per_primary'],color='#2364aa',lw=1.3,label='FLUKA all protons')
        axes[0].set(xlim=(0,40),ylabel='Dose score (MeV cm² g⁻¹ / primary)',title='Total discrepancy: GPU protons versus FLUKA total and proton-only')
        axes[0].legend(fontsize=8)
        axes[1].plot(x,total['MeV_cm2_per_g_per_primary']-proton['MeV_cm2_per_g_per_primary'],color='#d97706',label='FLUKA non-proton difference')
        axes[1].plot(x,charged['MeV_cm2_per_g_per_primary']-proton['MeV_cm2_per_g_per_primary'],color='#d97706',ls='--',label='Charged non-proton')
        axes[1].plot(x,neutral['MeV_cm2_per_g_per_primary'],color='#7b2cbf',ls=':',lw=1.5,label='Neutral')
        axes[1].set(xlabel='AB depth (cm)',ylabel='Dose score (MeV cm² g⁻¹ / primary)',title='Non-proton part is nearly all charged non-proton dose; neutral dose is small')
        axes[1].legend(fontsize=8)
        pages.savefig(fig); plt.close(fig)
        fig,ax=plt.subplots(figsize=(11.7,8.3)); ax.axis('off')
        fig.suptitle('Two separate implementation tracks',fontsize=16,y=.95)
        text=(
        '1. Reverse secondary protons\n'
        f"The current chart ledger classifies {ints['birth_energy_backward_fraction']*100:.2f}% of sampled 101-child kinetic energy as backward relative to the primary axis; {ints['birth_energy_outside_forward_chart_fraction']*100:.2f}% is outside the positive chart. These are source birth-energy fractions, not a prediction of deposited dose. The current forward-only projected solver drops the backward class, so extending its positive (u,v) bounds cannot recover it.\n\n"
        'Implementation: add a separate negative-stream solve with the sphere surface as the correct inflow boundary for μ<0, feed the backward 101 source with its measured energy-angle-spatial distribution, use the same collision/stopping tables, and add its scored dose exactly once. Verify first against FLUKA all-proton IDD and energy balance; do not tune a scale factor.\n\n'
        '2. Non-proton secondary dose\n'
        f"FLUKA's non-proton dose in 0–18 cm is {ints['all_nonproton']:.3f} MeV/primary. {ints['nonproton_charged']:.3f} is assigned to charged non-protons and {ints['all_neutral']:.3f} to neutral particles. The aggregate categories close to the independent total to {ints['species_integral_closure_MeV']:.2e} MeV/primary.\n\n"
        'Implementation: derive separate secondary birth/energy-transfer operators for charged non-protons and neutral secondaries, transport them with species-appropriate stopping, scattering and interaction data, then score their local and nonlocal deposited energy. Keep this dose contribution independent of the 101 proton source. For first validation, match the FLUKA per-depth ALL-CHAR−PROTON and ALL-NEUT profiles, then check total-dose closure.\n\n'
        'Important limit: AUXSCORE here assigns deposited energy to the particle class doing the transport step. It does not identify which upstream reaction created the particle. The current result quantifies the missing dose by species group, while a source-resolved production model remains a separate follow-up.')
        ax.text(.06,.86,text,transform=ax.transAxes,va='top',ha='left',fontsize=11,linespacing=1.5,wrap=True)
        pages.savefig(fig); plt.close(fig)
    print(json.dumps({'pdf':str(pdf),'csv':str(OUT/'bone230_species_and_gpu_idd.csv'),'metrics':ints},indent=2))
if __name__=='__main__':main()
