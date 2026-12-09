"""Independent collision-spectrum integration and local-data check of the T table.

The numerical integral is per electron and includes the spin-1/2 term.
Neither quadrature nor the absolute prediction uses the existing R function.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

from analyze_local_coefficient_audit import relativistic_variance_ratio
from run_local_coefficient_audit import ROOT, OUT as DATA, digest

OUT=ROOT/'local_coefficient_audit/theory_verification'
TABLE=ROOT/'local_coefficient_audit/pcg_controls/free_electron_relativistic_T.csv'
ME=.51099895
MP=938.3
RE=2.8179403262e-13
NA=6.02214076e23
MIXTURES={
    'water':(1.,[(1,1,.1111),(8,16,.8889)]),
    'bone':(1.757,[(1,1,.042),(6,12,.194),(7,14,.04),(8,16,.425),
                   (11,23,.001),(12,24,.002),(15,31,.092),(16,32,.003),(20,40,.201)])}


def kinematics(energy):
    total=MP+energy
    beta2=energy*(energy+2*MP)/total**2
    # Wmax = 2 me p^2 / s, computed without the ratio function's gamma form.
    wmax=2*ME*energy*(energy+2*MP)/(MP**2+ME**2+2*ME*total)
    return total,beta2,wmax


def spectrum(w,energy,spin=True):
    total,beta2,wmax=kinematics(energy)
    bracket=1-beta2*w/wmax
    if spin:
        bracket+=w*w/(2*total*total)
    return 2*np.pi*RE**2*ME/beta2*bracket/(w*w)


def integrated_per_electron(energy,spin=True):
    total,beta2,wmax=kinematics(energy)
    bohr=4*np.pi*RE**2*ME**2
    # Divide before quadrature to use O(1) integrands and tolerances.
    value,error=quad(lambda x:(x*wmax)**2*spectrum(x*wmax,energy,spin)*wmax/bohr,
                     0.,1.,epsabs=2e-13,epsrel=2e-13)
    return value*bohr,error*bohr


def electron_density(material):
    rho,mixture=MIXTURES[material]
    return rho*NA*sum(w*z/a for z,a,w in mixture)


def original_t(energy,material):
    rho,mixture=MIXTURES[material]
    _,beta2,_=kinematics(energy)
    weighted=0.
    for z,a,w in mixture:
        excitation=(19 if z==1 else (11.2+11.7*z if z<=13 else 52.8+8.71*z))*1e-6
        bound=4*excitation/(3*ME*beta2)*np.log(2*ME*beta2/excitation)
        weighted+=w*z/a*(1+bound)
    return rho*NA*4*np.pi*RE**2*ME**2*weighted


def dump_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    energies=np.r_[np.geomspace(1,260,61),5,10,25,100,230]
    bohr_per_electron=4*np.pi*RE**2*ME**2
    quadrature=[]
    for energy in energies:
        integral,error=integrated_per_electron(energy)
        _,beta2,wmax=kinematics(energy)
        # Geant4 fluctuations Eq.(38), unrestricted Tc = Tmax, omits spin term.
        g4=2*np.pi*RE**2*ME/beta2*wmax*(1-beta2/2)
        no_spin,_=integrated_per_electron(energy,spin=False)
        ratio=integral/bohr_per_electron
        table_formula=float(relativistic_variance_ratio(energy))
        assert abs(ratio/table_formula-1)<2e-13
        assert abs(no_spin/g4-1)<2e-13
        quadrature.append(dict(energy_MeV=float(energy),R_numerical=ratio,R_formula=table_formula,
            relative_error=ratio/table_formula-1,spin_relative_contribution=integral/g4-1,
            quadrature_relative_error=error/integral))
    dump_csv(OUT/'collision_spectrum_integral.csv',quadrature)
    table=np.loadtxt(TABLE,delimiter=',')
    assert table.shape==(10001,2)
    direct=relativistic_variance_ratio(table[:,0])
    np.testing.assert_allclose(table[:,1],direct,atol=0,rtol=2e-15)
    probes=np.linspace(1,260,100003)
    interpolation_error=float(np.max(abs(np.interp(probes,table[:,0],table[:,1])/
                                             relativistic_variance_ratio(probes)-1)))
    assert interpolation_error<1e-8
    for material,(rho,mixture) in MIXTURES.items():
        # Per mass: MeV^2 cm^2/g. Density is applied by the existing solver.
        per_mass=NA*sum(w*z/a for z,a,w in mixture)*bohr_per_electron
        absolute=per_mass*relativistic_variance_ratio(table[:,0])
        np.savetxt(OUT/f'{material}_free_electron_absolute_T.csv',
                   np.column_stack((table[:,0],absolute)),delimiter=',',fmt='%.17g',
                   header='energy_MeV,T_MeV2_cm2_per_g')
    with (DATA/'moments.csv').open() as f:
        measured=list(csv.DictReader(f))
    # A repeated shorter run of one seed is not an independent observation.
    largest={}
    for r in measured:
        key=(r['material'],float(r['energy']),int(r['seed']))
        largest[key]=max(largest.get(key,0),int(r['histories']))
    comparisons=[]
    for r in measured:
        material=r['material'];energy=float(r['energy']);seed=int(r['seed'])
        if r['sample']!='no_nuclear' or int(r['histories'])!=largest[(material,energy,seed)]:
            continue
        old=float(r['model_T']);observed=float(r['T']);se=float(r['T_se'])
        assert abs(original_t(energy,material)/old-1)<2e-14
        bohr=bohr_per_electron*electron_density(material)
        free=integrated_per_electron(energy)[0]*electron_density(material)
        multiplier=free/bohr
        # The existing candidate multiplies the binding contribution too.
        candidate=old*multiplier
        # Alternative for exposing the cross term, NOT a derived bound model.
        additive=free+(old-bohr)
        comparisons.append(dict(case=r['case'],material=material,energy_MeV=energy,
            thickness_cm=float(r['thickness']),seed=seed,histories=int(r['histories']),
            measured_T=observed,measured_se=se,old_T=old,bohr_T=bohr,
            numerical_free_T=free,multiplicative_candidate_T=candidate,
            additive_assumption_T=additive,binding_fraction=old/bohr-1,
            measured_over_old=observed/old,free_over_old=free/old,
            multiplicative_over_old=candidate/old,additive_over_old=additive/old,
            free_error_percent=100*(free/observed-1),
            candidate_error_percent=100*(candidate/observed-1),
            candidate_minus_additive_percent_of_old=100*(candidate-additive)/old,
            candidate_z=(candidate-observed)/se))
    dump_csv(OUT/'local_T_comparison.csv',comparisons)
    # Show each independently seeded estimate; no fit to IDD or local variance.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    summaries=[]
    for ax,material in zip(axes,['water','bone']):
        observed=[r for r in comparisons if r['material']==material]
        for energy in sorted({r['energy_MeV'] for r in observed}):
            a=[r for r in observed if r['energy_MeV']==energy]
            # Use thickest sampled layer for this display; all layers in CSV.
            thickness=max(r['thickness_cm'] for r in a)
            a=[r for r in a if r['thickness_cm']==thickness]
            weights=np.array([r['histories'] for r in a],float);weights/=weights.sum()
            mean=float(sum(w*r['measured_over_old'] for w,r in zip(weights,a)))
            se=float(np.sqrt(sum((w*r['measured_se']/r['old_T'])**2 for w,r in zip(weights,a))))
            ax.errorbar(energy,mean,yerr=2*se,fmt='o',color='black',capsize=3)
            summaries.append(dict(material=material,energy_MeV=energy,thickness_cm=thickness,
                independent_histories=sum(r['histories'] for r in a),
                measured_ratio=mean,ratio_se=se,free_ratio=a[0]['free_over_old'],
                candidate_ratio=a[0]['multiplicative_over_old'],binding_fraction=a[0]['binding_fraction']))
        grid=np.geomspace(1,260,301)
        old=np.array([original_t(e,material) for e in grid])
        free=np.array([integrated_per_electron(e)[0]*electron_density(material) for e in grid])
        ax.plot(grid,relativistic_variance_ratio(grid),label='R * original T (candidate)')
        ax.plot(grid,free/old,label='Free-electron spectrum integral')
        ax.axhline(1,color='grey',ls='--',label='Original T')
        ax.set(xscale='log',xlabel='Incident energy (MeV)',ylabel='T / original T',title=material)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'T_theory_vs_local.pdf')
    fig.savefig(OUT/'T_theory_vs_local.png',dpi=170)
    plt.close(fig)
    dump_csv(OUT/'selected_layers.csv',summaries)
    summary=dict(
        complete=True,quadrature_points=len(quadrature),
        max_quadrature_formula_relative_error=max(abs(r['relative_error']) for r in quadrature),
        max_spin_relative_contribution=max(r['spin_relative_contribution'] for r in quadrature),
        max_table_interpolation_relative_error=interpolation_error,
        table_sha256=digest(TABLE),moments_sha256=digest(DATA/'moments.csv'),
        sources={
            'Geant4_fluctuations':'https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/energy_loss/fluctuations.html#equation-sig-fluc',
            'Geant4_hadron_ionisation':'https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/charged_hadron_incident/hion.html#equation-hion-i',
            'paper_Eq27':'2504.00340v1, Appendix A.2, Eq.(27)'},
        source_snapshot_sha256={f.name:digest(f) for f in
            [OUT/'geant4_fluctuations.html',OUT/'geant4_hadron_ionisation.html'] if f.exists()},
        selected_layers=summaries,
        interpretation='R is relative to the free-electron nonrelativistic Bohr coefficient. Multiplying the original bound-electron T by R is an unvalidated composition assumption; exact integration does not validate that assumption or the full FLUKA model.')
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-pcg',action='store_true',help='Also run the isolated absolute-free-electron water230 control')
    args=parser.parse_args()
    main()
    if args.run_pcg:
        from run_relativistic_coefficient_controls import run, BASE
        original=json.loads((BASE/'run_manifest.json').read_text())['command'][0]
        run(original,OUT/'water_free_electron_absolute_T.csv','free_electron_absolute_T',
            rel_t=True,absolute_t=True)
