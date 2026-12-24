"""One-dimensional matched-moment test of electronic hard losses; no GPU solver edits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg.lapack import dgttrf, dgttrs
from scipy.sparse import coo_matrix

from verify_straggling_theory import electron_density, kinematics, spectrum


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'local_coefficient_audit' / 'eq2_truncation'
STOPPING = ROOT / 'fluka_unrestricted_stopping' / 'water' / 'paper_water_230_stopping001_PWATER_GETLET.csv'


def tri_step(down, up, dt):
    diag = -(down + up)
    sub, sup = up[:-1], down[1:]
    h = dt/2
    dl, d, du, du2, piv, info = dgttrf(-h*sub, 1-h*diag, -h*sup)
    if info:
        raise ValueError(f'Tridiagonal factorization failed: {info}')
    invdiag = 1+h*diag
    bel, abo = h*sub, h*sup

    def step(f):
        b = invdiag*f
        b[1:] += bel*f[:-1]
        b[:-1] += abo*f[1:]
        f, info = dgttrs(dl, d, du, du2, piv, b, overwrite_b=1)
        if info:
            raise ValueError(f'Tridiagonal solve failed: {info}')
        return f

    return step


def jump_operator(e, h, cut, order):
    _, _, wmax = kinematics(e)
    idx = np.flatnonzero(wmax > cut)
    nodes, weights = leggauss(order)
    wid = (wmax[idx]-cut)/2
    w = cut+wid[:, None]*(1+nodes)
    rate = (electron_density('water')*spectrum(w, e[idx, None]))*(wid[:, None]*weights)
    offset = w/h
    k = np.floor(offset).astype(int)
    frac = offset-k
    src = np.broadcast_to(idx[:, None], w.shape)
    dst = src-k
    if dst.min() < 1:
        raise ValueError('Hard transitions into cutoff require explicit boundary accounting')
    gain = coo_matrix((np.concatenate([(rate*(1-frac)).ravel(), (rate*frac).ravel()]),
                       (np.concatenate([dst.ravel(), (dst-1).ravel()]),
                        np.tile(src.ravel(), 2))), shape=(len(e), len(e))).tocsr()
    coordinates = gain.tocoo()
    w_grid = h*(coordinates.col-coordinates.row)

    def summed(z):
        return np.bincount(coordinates.col, weights=z, minlength=len(e))

    # Measure the two actual moments of the matrix, including transfer between nodes.
    return gain, summed(coordinates.data), [summed(coordinates.data*w_grid**n) for n in (1,2,3)]


def value_at(y, x, val):
    i = np.flatnonzero(y <= val)[0]
    return float(np.interp(val, y[i-1:i+1][::-1], x[i-1:i+1][::-1]))


def compare(x, a, b):
    amax, bmax = a.max(), b.max()
    d = 100*(b/bmax-a/amax)
    da, db = int(a.argmax()), int(b.argmax())
    j = int(np.abs(d).argmax())
    result = dict(peak_A=float(amax), peak_B=float(bmax), peak_pct=float(100*(bmax/amax-1)),
                  shape_MAE_pp=float(np.abs(d).mean()), shape_RMSE_pp=float(np.sqrt(np.mean(d*d))),
                  shape_max_pp=float(d[j]), shape_max_at_cm=float(x[j]),
                  R80_A_cm=value_at(a[da:],x[da:],.8*amax), R80_B_cm=value_at(b[db:],x[db:],.8*bmax),
                  R50_A_cm=value_at(a[da:],x[da:],.5*amax), R50_B_cm=value_at(b[db:],x[db:],.5*bmax))
    result.update({f'{key}_delta_mm':10*(result[key+'_B_cm']-result[key+'_A_cm']) for key in ('R80','R50')})
    return result


def plot_comparison(path, depth, dose, cuts):
    import matplotlib.pyplot as plt

    fig,(ax,diff)=plt.subplots(2,1,figsize=(7.2,6.2),layout='constrained')
    norm=100*dose/dose.max(axis=0)
    ax.plot(depth,norm[:,0],color='black',label='Second order')
    diff.axhline(0,color='0.4',lw=.8)
    for i,cut in enumerate(cuts,1):
        label=f'Hard loss ≥ {cut:g} MeV'
        ax.plot(depth,norm[:,i],ls='--',label=label)
        diff.plot(depth,(norm[:,i]-norm[:,0]),label=label)
    ax.set(xlabel='Water depth (cm)',ylabel='Dose / peak (%)',title='Water230: matched mean and variance')
    diff.set(xlabel='Water depth (cm)',ylabel='Change (percentage points)',xlim=(30,35))
    ax.legend()
    for panel in (ax,diff):
        panel.grid(alpha=.2)
    fig.savefig(path)
    plt.close(fig)


def run(ng, dx, cuts, order, sigma):
    h = 239/ng
    e = 1+h*np.arange(1,ng+1)
    table = np.genfromtxt(STOPPING, delimiter=',', names=True)
    s = np.interp(e, table['energy_MeV'], table['stopping_MeV_per_cm'])
    measured = np.genfromtxt(OUT/'pooled.csv', delimiter=',', names=True, encoding='utf-8', dtype=None)
    rows = measured[measured['sample']=='no_nuclear']
    energies = np.unique(rows['energy'])
    # Predeclared local measurements: thickest foil per incident energy, no IDD fit.
    t_samples = [max(rows[rows['energy']==en], key=lambda r:r['thickness'])['T'] for en in energies]
    t = np.interp(e, energies, t_samples)
    pe = 2*s*h/t
    up = (t/(2*h*h))*pe/np.expm1(pe)
    down = up+s/h
    up[-1] = 0  # reflecting far above the input beam; monitored in the output
    base = tri_step(down, up, dx/2)
    models = []
    hard_stats = []
    for cut in cuts:
        gain, rate, (s_h,t_h,k3_h) = jump_operator(e,h,cut,order)
        d = down - .5*(t_h/h**2+s_h/h)
        u = up - .5*(t_h/h**2-s_h/h)
        u[-1] = 0
        if min(d.min(),u.min()) < 0 or t_h.max() <= 0 or np.any(t_h >= t) or np.any(s_h >= s):
            raise ValueError(f'Nonpositive residual rates at cut {cut:g} MeV and cell width {h:g} MeV')
        np.testing.assert_allclose((d[:-1]-u[:-1])*h+s_h[:-1], (down[:-1]-up[:-1])*h, atol=3e-12)
        np.testing.assert_allclose((d[:-1]+u[:-1])*h*h+t_h[:-1], (down[:-1]+up[:-1])*h*h, atol=3e-12)
        if dx*rate.max()>=1:
            raise ValueError('Explicit jump step violates positivity bound')
        models.append((tri_step(d,u,dx/2),gain,rate))
        values = [np.interp(230,e,a) for a in [s_h,t_h,k3_h]]
        hard_stats.append(dict(cut_MeV=cut,S_hard_230=values[0],T_hard_230=values[1],K3_hard_230=values[2]))

    f = np.exp(-.5*((e-230)/sigma)**2)
    states = [f/f.sum() for _ in range(len(models)+1)]
    xx = np.linspace(0,40,round(40/dx)+1)
    dose, prob, energy = (np.empty((len(xx),len(states))) for _ in range(3))
    neg, top = 0.,0.
    for i in range(len(xx)):
        for j,f in enumerate(states):
            dose[i,j] = s@f
            prob[i,j] = f.sum()
            # Include the 1 MeV residual at the absorbing energy cutoff in the
            # energy ledger only; local proxy reports electronic loss above it.
            energy[i,j] = (e-1)@f
            neg = max(neg, -np.minimum(f,0).sum())
            top = max(top, abs(f[-1]))
        if i==len(xx)-1:
            break
        states[0] = base(base(states[0]))
        for j,(soft,gain,rate) in enumerate(models,1):
            f = soft(states[j])
            mid = (1-dx*rate)*f+dx*(gain@f)
            states[j] = soft(.5*(f+(1-dx*rate)*mid+dx*(gain@mid)))

    if neg>1e-8 or top>1e-10:
        raise ValueError(f'Unexpected negative mass ({neg:g}) or population at upper edge ({top:g})')
    balance = np.max(np.abs(energy[0]-energy[-1]-np.trapezoid(dose,xx,axis=0)))
    if balance > .005:
        raise ValueError(f'Energy ledger did not close: {balance:g} MeV')
    metrics = [dict(**phys,**compare(xx,dose[:,0],dose[:,i])) for i,phys in enumerate(hard_stats,1)]
    with STOPPING.open('rb') as f:
        stopping_digest=hashlib.file_digest(f,'sha256').hexdigest()
    summary = dict(ng=ng,dE_MeV=h,dx_cm=dx,quadrature_order=order,sigma_energy_MeV=sigma,
                   T_energy=energies.tolist(),T_values=[float(v) for v in t_samples],
                   energy_ledger_max_abs_MeV=float(balance), max_negative_mass=float(neg),
                   max_top_population=float(top), stopping_csv_sha256=stopping_digest,
                   comparisons=metrics)
    return xx,dose,prob,energy,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ng',type=int,default=64000)
    p.add_argument('--dx',type=float,default=.02)
    p.add_argument('--cut',type=float,nargs='+',default=[.10,.20])
    p.add_argument('--order',type=int,default=12)
    p.add_argument('--sigma',type=float,default=1.)
    p.add_argument('--tag',required=True)
    p.add_argument('--plot',action='store_true')
    args=p.parse_args()
    x,dose,prob,energy,summary=run(args.ng,args.dx,args.cut,args.order,args.sigma)
    dest=OUT/'results'/'jump_comparison'
    dest.mkdir(parents=True,exist_ok=True)
    labels=['A',*(f'B_cut{v:g}' for v in args.cut)]
    header=','.join(['depth_cm',*(f'{v}_{k}' for k in ['dose','number','energy_above_cutoff'] for v in labels)])
    np.savetxt(dest/f'{args.tag}.csv',np.column_stack((x,dose,prob,energy)),delimiter=',',header=header,comments='')
    text=json.dumps(summary,indent=2)
    (dest/f'{args.tag}.json').write_text(text+'\n')
    if args.plot:
        plot_comparison(dest/f'{args.tag}.pdf',x,dose,args.cut)
    print(text,flush=True)


if __name__=='__main__':
    main()
