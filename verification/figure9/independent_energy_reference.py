"""Independent conservative Fokker-Planck reference, no imported DG algebra.

This diagnostic solves the primary energy subsystem only, with a fitted-flux
finite-volume method and CN. It does NOT replace the projected 6D solver.
The physical S,T are the paper's material formulas and sigma is frozen to the
original 500-cell table, so refining this reference does not refit sigma.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg.lapack import dgttrf,dgttrs

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--ng',type=int,default=64000)
parser.add_argument('--dx',type=float,default=.02)
parser.add_argument('--material',choices=('water','bone'),default='water')
parser.add_argument('--energy',type=float,default=230)
parser.add_argument('--length',type=float,default=40)
parser.add_argument('--stopping-excitation-ev',type=float,
                    help='Diagnostic compound excitation energy for S only; T is unchanged.')
parser.add_argument('--stopping-table',type=Path,
                    help='CSV with energy_MeV,stopping_MeV_per_cm; replaces S only, with no extrapolation.')
parser.add_argument('--straggling-scale',type=float,default=1.,
                    help='Diagnostic multiplier on T only (default 1).')
args=parser.parse_args()
if args.stopping_table is not None and args.stopping_excitation_ev is not None:
    parser.error('Use either a stopping table or a stopping excitation energy.')
if args.ng < 3 or args.dx <= 0 or args.length <= 0 or args.straggling_scale <= 0:
    parser.error('ng must be >=3; dx, length and straggling scale must be positive.')
stopping_table=None
if args.stopping_table is not None:
    stopping_table=np.genfromtxt(args.stopping_table,delimiter=',',names=True)
    required=('energy_MeV','stopping_MeV_per_cm')
    if not all(k in (stopping_table.dtype.names or ()) for k in required):
        parser.error('Stopping table requires energy_MeV,stopping_MeV_per_cm columns.')
    se,ss=(np.atleast_1d(stopping_table[k]) for k in required)
    if len(se)<2 or not np.isfinite(se).all() or not np.isfinite(ss).all() or not np.all(np.diff(se)>0) or not np.all(ss>0):
        parser.error('Stopping table needs increasing finite energies and positive finite stopping power.')
    if se[0]>1 or se[-1]<260:
        parser.error('Stopping table must cover the full 1..260 MeV energy domain.')
OUT=ROOT/'independent_energy_reference'
if args.material != 'water' or args.energy != 230:
    OUT=OUT/f'{args.material}_{args.energy:g}'
if args.stopping_excitation_ev is not None:
    OUT=OUT/f'I{args.stopping_excitation_ev:g}'
if args.stopping_table is not None:
    OUT=OUT/args.stopping_table.stem
if args.straggling_scale != 1:
    OUT=OUT/f'T{args.straggling_scale:g}'
OUT.mkdir(parents=True,exist_ok=True)

COMPOSITIONS={
    'water': [(1,1,.1111),(8,16,.8889)],
    'bone': [(1,1,.042),(6,12,.194),(7,14,.040),(8,16,.425),
             (11,23,.001),(12,24,.002),(15,31,.092),(16,32,.003),(20,40,.201)],
}
DENSITY={'water':1.,'bone':1.757}
def excitation(Z):
    return 19 if Z==1 else (11.2+11.7*Z if Z<=13 else 52.8+8.71*Z)
za=sum(mass*Z/A for Z,A,mass in COMPOSITIONS[args.material])
effective_I=np.exp(sum(mass*Z/A*np.log(excitation(Z))
                      for Z,A,mass in COMPOSITIONS[args.material])/za)
I_scale=1 if args.stopping_excitation_ev is None else args.stopping_excitation_ev/effective_I

def physical(E):
    b=E*(E+2*938.3)/(E+938.3)**2
    S=np.zeros_like(E);T=np.zeros_like(E)
    pref=4*np.pi*(2.8179403262e-13*.51099895)**2*6.02214076e23
    for Z,A,mass in COMPOSITIONS[args.material]:
        I=excitation(Z)
        S+=mass*.307*(Z/A)/b*(np.log(2*.51099895e6*b/(1-b)/(I*I_scale))-b)
        T+=mass*pref*(Z/A)*(1+4*(I*1e-6)/(3*.51099895*b)*np.log(2*.51099895*b/(I*1e-6)))
    S=DENSITY[args.material]*S
    if stopping_table is not None:
        if E.min()<se[0] or E.max()>se[-1]:
            raise ValueError('Stopping table extrapolation is prohibited')
        S=np.interp(E,se,ss)
    return S,DENSITY[args.material]*T*args.straggling_scale

def bernoulli(z):
    # z>=0 here; the other Bernoulli value follows B(-z)=B(z)+z.
    return np.where(z>50,z*np.exp(-z),z/np.expm1(np.minimum(z,50)))

def run(ng,dx,constant=False):
    h=259/ng;faces=np.linspace(1,260,ng+1);E=.5*(faces[1:]+faces[:-1])
    if constant:
        Sf=np.full(ng+1,5.0);Tf=np.full(ng+1,.1);sig=np.full(ng,.01)
    else:
        Sf,Tf=physical(faces)
        table=np.loadtxt(ROOT.parents[2]/f'BFPn_GPU/BFPn_CPU_Solver/{args.material}/cross_total.txt')
        sig=table[np.clip(((E-1)/(259/len(table))).astype(int),0,len(table)-1)]
    drift=Sf+.5*np.gradient(Tf,h,edge_order=2)
    diffus=.5*Tf
    pe=drift*h/diffus
    assert np.all(pe>0)
    B=bernoulli(pe)
    # j_face = right*f_right - left*f_left; df/dx = div(j)-sigma*f.
    right=diffus/h*(B+pe);left=diffus/h*B
    lower=left[1:-1]/h;upper=right[1:-1]/h
    diag=-(left[1:]+right[:-1])/h-sig
    dt=dx/2
    dl,dd,du,du2,ipiv,info=dgttrf(-dt/2*lower,1-dt/2*diag,-dt/2*upper)
    assert info==0
    initial_energy=230 if constant else args.energy
    F=np.exp(-.5*((E-initial_energy)/1)**2)/np.sqrt(2*np.pi)
    F/=h*F.sum()
    # Exact discrete energy moment of this independent flux operator.
    w=E*diag
    w[:-1]+=E[1:]*lower;w[1:]+=E[:-1]*upper
    dose_weights=-h*w
    rows=[];negative_mass=0.
    for step in range(round((40 if constant else args.length)/dx)):
        for half in range(2):
            rhs=(1+dt/2*diag)*F
            rhs[1:]+=dt/2*lower*F[:-1]
            rhs[:-1]+=dt/2*upper*F[1:]
            F,info=dgttrs(dl,dd,du,du2,ipiv,rhs,overwrite_b=1)
            assert info==0
        x=(step+1)*dx
        mass=float(h*F.sum());mean=float(h*np.dot(E,F)/mass) if mass>1e-20 else 0
        negative_mass=max(negative_mass,float(-h*np.minimum(F,0).sum()))
        rows.append([x,np.dot(dose_weights,F),h*np.dot(E*sig,F),mass,mean])
    if constant:
        # Whole-line Gaussian exact solution away from the energy boundary.
        mask=np.array(rows)[:,0]<20
        a=np.array(rows)[mask]
        survival=np.exp(-.01*a[:,0]);expected_mean=230-5*a[:,0]
        assert np.max(abs(a[:,3]-survival))<1e-6
        assert np.max(abs(a[:,4]-expected_mean))<1e-5
    return np.array(rows),negative_mass

t=time.monotonic()
# Independent manufactured check: constant drift/diffusion/loss, far from cutoff.
run(4000,.04,True)
d,neg=run(args.ng,args.dx)
tag=f'ng{args.ng}_dx{args.dx:g}'
np.savetxt(OUT/f'{tag}.csv',d,delimiter=',',header='depth_cm,dose_eq112,catastrophic_loss,mass,mean_energy',comments='')
summary={'ng':args.ng,'dx':args.dx,'material':args.material,'energy_MeV':args.energy,
         'stopping_excitation_ev':args.stopping_excitation_ev,
         'stopping_table':str(args.stopping_table.resolve()) if args.stopping_table else None,
         'stopping_table_sha256':hashlib.sha256(args.stopping_table.read_bytes()).hexdigest() if args.stopping_table else None,
         'straggling_scale':args.straggling_scale,
         'length_cm':args.length,'seconds':time.monotonic()-t,
         'manufactured_constant_coefficients':'passed','max_negative_mass':neg,
         'dose_peak':float(d[:,1].max()),'peak_depth_cm':float(d[d[:,1].argmax(),0])}
(OUT/f'{tag}.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary),flush=True)
