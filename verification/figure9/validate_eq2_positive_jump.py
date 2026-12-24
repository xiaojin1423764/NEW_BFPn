"""Positive nonuniform energy-node control for the electronic part of paper eq. (2)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix

from audit_eq2_p1dg_jump import T_FILE
from compare_eq2_energy_jump import OUT, STOPPING, compare, tri_step
from verify_straggling_theory import ME, RE, electron_density, kinematics, spectrum


def exact_moments(e, cut):
    """Analytical hard moments per actual cm, independent of the remapping quadrature."""
    total, beta2, wmax = kinematics(e)
    upper = np.maximum(wmax, cut)
    log_ratio = np.log(upper/cut)
    primitive = lambda p: log_ratio if p == 0 else cut**p*np.expm1(p*log_ratio)/p
    coeff = electron_density('water') * 2*np.pi*RE**2*ME/beta2
    return np.array([coeff*(primitive(n-1) - beta2/wmax*primitive(n)
                           + primitive(n+1)/(2*total**2)) for n in range(4)])


def build_grid(stopping, straggling, cuts, safety):
    coarse = np.linspace(1, 260, 501)
    probe = np.linspace(coarse[:-1], coarse[1:], 17).T
    s, t = stopping(probe), straggling(probe)
    allowable = t/s
    for cut in cuts:
        moment = exact_moments(probe, cut)
        assert np.all(s > moment[1]) and np.all(t > moment[2]), 'Nonpositive continuous soft coefficient'
        allowable = np.minimum(allowable, (t-moment[2])/(s-moment[1]))
    count = np.ceil(np.diff(coarse)/(safety*allowable.min(axis=1))).astype(int)
    e = np.r_[np.concatenate([np.linspace(a,b,n,endpoint=False)
                              for a,b,n in zip(coarse[:-1],coarse[1:],count)]), coarse[-1]]
    return e


def hard_operator(e, cut, order=4):
    """Integrate gain as piecewise-linear positive interpolation in destination energy."""
    x, w = leggauss(order)
    _, _, wmax = kinematics(e)
    active = np.flatnonzero(wmax > cut)
    active = active[(active > 0) & (active < len(e)-1)]
    mins = np.searchsorted(e, e[active] - wmax[active], side='right') - 1
    maxs = np.searchsorted(e, e[active] - cut, side='left') - 1
    if mins.min() < 0:
        raise ValueError('Hard gains below 1 MeV need a separate residual-energy score')
    gains, cols, rows = [], [], []
    reference = np.zeros((4, len(e)))
    density = electron_density('water')
    for i, j0, j1 in zip(active, mins, maxs):
        j = np.arange(j0, j1+1)
        lo = np.maximum(e[j], e[i] - wmax[i])
        hi = np.minimum(e[j+1], e[i] - cut)
        b = (hi - lo)/2
        target = lo[:, None] + b[:, None]*(x+1)
        loss = e[i] - target
        q = density*spectrum(loss, e[i])*b[:, None]*w
        wr = (target-e[j, None])/(e[j+1, None]-e[j, None])
        gain = np.r_[np.sum(q*(1-wr), axis=1), 0.]
        gain[1:] += np.sum(q*wr, axis=1)
        reference[:, i] = [np.sum(q*loss**p) for p in range(4)]
        gains.append(gain)
        cols.append(np.full(len(gain), i, dtype=np.int32))
        rows.append(np.arange(j0, j1+2, dtype=np.int32))
    data, col, row = [np.concatenate(v) for v in (gains, cols, rows)]
    if data.min() < 0:
        raise ValueError('Negative gain')
    gain = csr_matrix((data, (row, col)), shape=(len(e), len(e)))
    remap_loss = e[col] - e[row]
    assert remap_loss.min() >= 0
    discrete = np.array([np.bincount(col, data*remap_loss**p, minlength=len(e)) for p in range(4)])
    ref = exact_moments(e, cut)
    ref[:, [0, -1]] = 0.
    np.testing.assert_allclose(reference, ref, rtol=1e-8, atol=2e-10)
    np.testing.assert_allclose(discrete[:2], ref[:2], rtol=1e-8, atol=2e-10)
    assert np.min(discrete[2]-ref[2]) > -2e-10
    return gain, discrete, ref


def nearest_rates(e, s, t):
    """Recover prescribed raw loss moments using jumps to both adjacent nodes."""
    h = np.diff(e)
    hm, hp = h[:-1], h[1:]
    up = (t[1:-1]-hm*s[1:-1])/(hp*(hm+hp))
    down = (t[1:-1]+hp*s[1:-1])/(hm*(hm+hp))
    if min(up.min(), down.min()) < 0:
        raise ValueError(f'Negative soft rate ({min(up.min(),down.min()):g}); refine energy grid')
    return np.r_[0., down, 0.], np.r_[0., up, 0.]


def rate_moments(e, down, up):
    h = np.diff(e)
    return np.array([down[1:-1]*h[:-1]-up[1:-1]*h[1:],
                     down[1:-1]*h[:-1]**2+up[1:-1]*h[1:]**2])


def stress(e, cut, discrete, ref, soft, t, dx):
    checks = dict(maximum_hard_event_probability=float(dx*discrete[0].max()),
                  min_soft_T=float(soft[1][1:-1].min()),
                  max_hard_inflation_over_total_T_pp=float(100*np.max((discrete[2]-ref[2])[1:-1]/t[1:-1])),
                  hard_T_230_physical=float(np.interp(230, e, ref[2])),
                  hard_T_230_discrete=float(np.interp(230, e, discrete[2])),
                  hard_K3_230_physical=float(np.interp(230, e, ref[3])),
                  hard_K3_230_discrete=float(np.interp(230, e, discrete[3])))
    assert checks['hard_T_230_discrete'] > 0 and checks['maximum_hard_event_probability'] < 1.
    assert checks['max_hard_inflation_over_total_T_pp'] < .2
    # These distributions probe the actual subcell remap on both sides of a 500-group interval.
    a = (1+np.floor((230.-1)/.518)*.518)
    masks = {'gaussian_1': np.exp(-.5*((e-230.)/1.)**2),
             'gaussian_0.2': np.exp(-.5*((e-230.)/.2)**2),
             'gaussian_0.05': np.exp(-.5*((e-230.)/.05)**2),
             'left_ramp': np.where((e>=a)&(e<=a+.518), a+.518-e, 0.),
             'right_ramp': np.where((e>=a)&(e<=a+.518), e-a, 0.)}
    widths = (np.r_[0., np.diff(e)] + np.r_[np.diff(e),0.])/2
    checks['states'] = {}
    for name, weight in masks.items():
        prob = weight*widths
        prob /= prob.sum()
        checks['states'][name] = dict(hard_T_relative_error_pp=float(100*((discrete[2]-ref[2])@prob)/(ref[2]@prob)),
                                      hard_T=float(discrete[2]@prob))
    return dict(cut_MeV=cut, **checks)


def advance(e, s, t, cuts, dx, sigma):
    base = nearest_rates(e, s, t)
    np.testing.assert_allclose(rate_moments(e, *base), np.array([s, t])[:, 1:-1], atol=1e-12)
    base_cn = tri_step(*base, dx/2)
    variants, checks = [], []
    for cut in cuts:
        gain, d, ref = hard_operator(e, cut)
        soft = np.array([s,t]) - d[1:3]
        rates = nearest_rates(e, *soft)
        actual = rate_moments(e, *rates) + d[1:3, 1:-1]
        target = np.array([s,t])[:, 1:-1]
        np.testing.assert_allclose(actual, target, atol=1e-12)
        audit = stress(e, cut, d, ref, soft, t, dx)
        audit['discrete_total_moment_residual_max'] = np.max(np.abs(actual-target),axis=1).tolist()
        checks.append(audit)
        variants.append((tri_step(*rates, dx/2), gain, d))
    widths = (np.r_[0., np.diff(e)] + np.r_[np.diff(e),0.])/2
    f = np.exp(-.5*((e-230.)/sigma)**2)*widths
    f[[0,-1]] = 0.
    f /= f.sum()
    s = s.copy(); s[[0,-1]] = 0.
    states = [f.copy() for _ in range(len(variants)+1)]
    x = np.linspace(0, 40, round(40/dx)+1)
    score, survive, kinetic = (np.empty((len(x),len(states))) for _ in range(3))
    max_neg = max_top = max_number = 0.
    exact_loss = np.zeros(len(states))
    snapshots = {}
    for i, depth in enumerate(x):
        for j, y in enumerate(states):
            score[i,j] = s@y
            survive[i,j] = y[1:-1].sum()
            kinetic[i,j] = (e-1)@y
            max_neg = max(max_neg, -np.minimum(y,0).sum())
            max_top = max(max_top, abs(y[-1]))
            max_number = max(max_number, abs(y.sum()-1))
        if any(abs(depth-z) < 1e-9 for z in (0., 30., 32., 32.50, 33., 34.)):
            snapshots[f'{depth:.2f}'] = np.column_stack(states)
        if i == len(x)-1:
            break
        y = base_cn(states[0]); end = base_cn(y)
        max_neg = max(max_neg, -np.minimum(y,0).sum())
        exact_loss[0] += dx/4 * ((s @ states[0]) + 2*(s@y) + (s@end))
        states[0] = end
        for j, (step, gain, d) in enumerate(variants, 1):
            soft = s-d[1]
            y = step(states[j]); stage = (1-dx*d[0])*y+dx*(gain@y)
            mid = .5*(y+(1-dx*d[0])*stage+dx*(gain@stage))
            end = step(mid)
            for part in (y, stage, mid, end):
                max_neg = max(max_neg, -np.minimum(part,0).sum())
            exact_loss[j] += dx/4 * ((soft@states[j])+(soft@y)+(soft@mid)+(soft@end)) + dx/2*(d[1]@(y+stage))
            states[j] = end
    ledger = np.max(np.abs(kinetic[0]-kinetic[-1]-exact_loss))
    assert max_neg < 1e-8 and max_top < 1e-10 and max_number < 1e-8 and ledger < 1e-7, (max_neg, max_top, max_number, ledger)
    summary = dict(nodes=len(e), min_spacing_MeV=float(np.diff(e).min()), max_spacing_MeV=float(np.diff(e).max()),
                   sigma_MeV=sigma, dx_cm=dx, max_negative_mass=float(max_neg), max_top=float(max_top),
                   max_number_error=float(max_number), stage_energy_ledger_max_abs_MeV=float(ledger),
                   comparisons=[dict(**q, **compare(x, score[:,0],score[:,j])) for j,q in enumerate(checks, 1)])
    return x,score,survive,kinetic,snapshots,summary


def inspect_p1_compression(path):
    """Audit one-time restriction of the saved interior spectra to 500 P1 cells."""
    data = np.load(path)
    coarse = np.linspace(1, 260, 501)
    h = coarse[1]-coarse[0]
    centers = (coarse[1:]+coarse[:-1])/2
    e = data['energy_MeV'][1:-1]  # omit both sinks
    dest = np.searchsorted(coarse, e, side='right')-1
    at_face = e == coarse[dest]
    frac = np.where(at_face, .5, 1.)
    left = np.maximum(dest-1, 0)
    result = {}
    for depth in data.files:
        if depth in ('energy_MeV','labels'):
            continue
        result[depth] = {}
        for label, y in zip(data['labels'], data[depth][1:-1].T):
            lump = lambda a,b: (np.bincount(dest, weights=y*frac*a, minlength=500)
                               + np.bincount(left, weights=y*(1-frac)*b, minlength=500))
            v, u = e-centers[dest], e-centers[left]
            mass = lump(1., 1.)
            z = lump(v, u)  # first moment about local cell center
            second = lump(v*v, u*u)
            slope = 6*np.abs(z)/(h*h)
            avg = mass/h
            entirely_negative = avg <= -slope
            crosses_zero = (avg < slope) & ~entirely_negative
            excess = slope[crosses_zero]-avg[crosses_zero]
            negative_mass = (-mass[entirely_negative].sum()
                             + h/4*np.sum(excess*(excess/slope[crosses_zero])))
            cap = mass.clip(min=0.)*h/6
            z_limited = np.clip(z, -cap, cap)
            mean = (centers@mass + z.sum()) / mass.sum()
            variance = (second.sum() + (centers-mean)**2 @ mass + 2*(centers-mean)@z)/mass.sum()
            dv = (mass*h*h/12-second).sum()/mass.sum()  # unchanged mean before limiting
            result[depth][str(label)] = dict(survival=float(mass.sum()), original_variance_MeV2=float(variance),
                variance_change_unlimited_MeV2=float(dv), negative_mass_unlimited=float(negative_mass),
                negative_input_mass=float(-np.minimum(y,0.).sum()),
                negative_cell_mean_mass=float(-np.minimum(mass,0.).sum()),
                mean_change_with_slope_limit_MeV=float((z_limited-z).sum()/mass.sum()))
    return result


def plot_transfer(path, depth, transfer, cuts):
    import matplotlib.pyplot as plt

    fig, (absolute, shape, difference) = plt.subplots(3, 1, figsize=(7.4, 8.4), layout='constrained')
    norm = 100 * transfer/transfer.max(axis=0)
    labels = ['Second-order energy operator', *(f'Explicit losses ≥ {c:g} MeV' for c in cuts)]
    for j, label in enumerate(labels):
        style = {} if j else {'color': 'black'}
        absolute.plot(depth, transfer[:, j], label=label, **style)
        shape.plot(depth, norm[:, j], **style)
        difference.plot(depth, norm[:, j]-norm[:, 0], **style)
    absolute.set(title='Water230: one-dimensional electronic energy transfer', xlabel='Depth (cm)',
                 ylabel='MeV/cm per incident proton', xlim=(30, 35))
    shape.set(xlabel='Depth (cm)', ylabel='Own-peak normalized (%)', xlim=(0, 40))
    difference.set(xlabel='Depth (cm)', ylabel='Shape change (percentage points)', xlim=(30, 35))
    absolute.legend()
    for panel in (absolute, shape, difference):
        panel.grid(alpha=.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dx',type=float,default=.01)
    p.add_argument('--safety',type=float,default=.65)
    p.add_argument('--cut',nargs='+',type=float,default=[.05,.10])
    p.add_argument('--sigma',type=float,default=1.)
    p.add_argument('--tag')
    p.add_argument('--inspect-spectra',type=Path)
    p.add_argument('--plot',action='store_true')
    args=p.parse_args()
    if args.inspect_spectra:
        print(json.dumps(inspect_p1_compression(args.inspect_spectra),indent=2))
        return
    if not args.tag:
        p.error('Require --tag for transport runs')
    if not 0 < args.safety < 1 or not 0 < args.dx <= .02 or not np.isclose(40/args.dx,round(40/args.dx)) or any(v < .05 or v > .2 for v in args.cut) or args.sigma <= 0:
        p.error('Require 0<safety<1, dx<=.02 dividing 40 cm, .05<=cut<=.2, and positive sigma')
    st=np.genfromtxt(STOPPING,delimiter=',',names=True)
    tt=np.genfromtxt(T_FILE,delimiter=',',names=True)
    stop=lambda e: np.interp(e,st['energy_MeV'],st['stopping_MeV_per_cm'])
    strag=lambda e: np.interp(e,tt['energy_MeV'],tt['straggling_MeV2_per_cm'])
    e=build_grid(stop,strag,args.cut,args.safety)
    print(f'Using {len(e)} energy nodes and {round(40/args.dx)} path steps',flush=True)
    x,dose,survive,kinetic,snapshots,summary=advance(e,stop(e),strag(e),args.cut,args.dx,args.sigma)
    dest=OUT/'results'/'positive_jump'; dest.mkdir(parents=True,exist_ok=True)
    file=dest/args.tag
    labels=['A',*(f'B_cut{v:g}' for v in args.cut)]
    summary.update(safety=args.safety, stopping_sha256=hashlib.sha256(STOPPING.read_bytes()).hexdigest(),
                   straggling_sha256=hashlib.sha256(T_FILE.read_bytes()).hexdigest())
    cols=['depth_cm',*(f'{v}_{k}' for k in ('transfer','surviving_protons','energy_above_cutoff') for v in labels)]
    np.savetxt(file.with_suffix('.csv'),np.column_stack((x,dose,survive,kinetic)),delimiter=',',header=','.join(cols),comments='')
    np.savez_compressed(dest/f'{args.tag}_spectra.npz', energy_MeV=e, labels=labels, **snapshots)
    file.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    if args.plot:
        plot_transfer(file.with_suffix('.pdf'),x,dose,args.cut)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
