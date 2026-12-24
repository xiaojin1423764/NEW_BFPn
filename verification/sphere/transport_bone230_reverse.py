#!/usr/bin/env python3
"""Matched-event CSDA transport of direct backward 101 protons in the Bone230 sphere."""
import argparse
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'
ARCHIVE = RESULTS/'bone230-radial-matched-birth-audit/local'
STOPPING = HERE.parent/'figure9/fluka_unrestricted_stopping/paper_bone_230_primary_stopping001_PBONE_GETLET.csv'
OUT = RESULTS/'bone230-radial-secondary-audit/reverse-csda'
RADIUS, DENSITY, NBINS = 20., 1.757, 2000
AXIS = np.array([-np.sin(np.deg2rad(10)), 0., np.cos(np.deg2rad(10))])  # FLUKA x,y,z


def read_csv(path):
    return np.genfromtxt(path, delimiter=',', names=True)


def transport(positions, directions, kinetic, weights, energies, stopping, edges, radius):
    """Energy deposited on ray segments between exact AB bin/sphere intersections."""
    if np.any(kinetic > energies[-1]) or np.any(kinetic < 0):
        raise ValueError('Birth kinetic energies are out of the stopping table')
    # Below the first nonzero tabulated energy, continue the stopping at 1 MeV
    # down to zero; 1 MeV corresponds to only ~26 micrometers by this rule.
    energies = np.r_[0., energies]
    inverse = 1./np.r_[stopping[0], stopping]
    ranges = np.r_[0., np.cumsum(np.diff(energies)*(.5*(inverse[1:]+inverse[:-1])))]
    initial_range = np.interp(kinetic, energies, ranges)
    norm = np.linalg.norm(directions, axis=1)
    radius_gap = radius**2-np.sum(positions**2, axis=1)
    if np.any(radius_gap < -1e-8) or np.any(np.abs(norm-1.) > 1e-10):
        raise ValueError('Births must be inside the sphere with unit directions')
    along = np.einsum('ij,ij->i', positions, directions)
    surface = np.maximum(0., np.sqrt(along**2+np.maximum(0., radius_gap))-along)
    stop = np.minimum(initial_range, surface)
    escaped = np.interp(initial_range-stop, ranges, energies)
    dose = np.zeros(len(edges)-1)
    for xyz, omega, r0, length, weight in zip(positions, directions, initial_range, stop, weights):
        if length == 0:
            continue
        depth0, mu_ab = xyz[2]+radius, omega[2]
        depth1 = depth0+mu_ab*length
        lo = np.searchsorted(edges, min(depth0, depth1), side='right')
        hi = np.searchsorted(edges, max(depth0, depth1), side='left')
        internal = edges[lo:hi]
        crossings = (internal-depth0)/mu_ab if internal.size else np.empty(0)
        t = np.r_[0., np.sort(crossings), length]
        depth_mid = depth0+mu_ab*(.5*(t[1:]+t[:-1]))
        bins = np.clip(np.searchsorted(edges, depth_mid, side='right')-1, 0, len(dose)-1)
        e = np.interp(np.maximum(0., r0-t), ranges, energies)
        np.add.at(dose, bins, -np.diff(e)*weight)
    np.testing.assert_allclose(dose.sum()+escaped@weights, kinetic@weights, atol=1e-7, rtol=1e-12)
    return dose, float(escaped@weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    births = read_csv(ARCHIVE/'local001_BIRTHS.csv')
    group_scores = read_csv(ARCHIVE/'local001_GROUP_SCORES.csv')
    summary = (ARCHIVE/'local001_AUDIT_SUMMARY.dat').read_text().splitlines()[0].split()
    primaries = int(summary[0])
    directions = np.column_stack([births[k] for k in ('dx','dy','dz')])
    mask = directions@AXIS < 0
    np.testing.assert_array_equal(mask, births['group']==2)
    reverse = births[mask]
    xyz = np.column_stack([reverse[k] for k in ('x','y','z')])
    e, w = reverse['energy_MeV'], reverse['weight']
    edges = np.linspace(0.,2*RADIUS,NBINS+1)
    depth = .5*(edges[:-1]+edges[1:])
    stop = read_csv(STOPPING)
    deposit, escape = transport(xyz, directions[mask], e, w, stop['energy_MeV'], stop['stopping_MeV_per_cm'], edges, RADIUS)
    high = e >= 1.
    transported, escaped_high = transport(xyz[high], directions[mask][high], e[high], w[high], stop['energy_MeV'], stop['stopping_MeV_per_cm'], edges, RADIUS)
    g = group_scores[group_scores['group']==2]
    np.testing.assert_allclose(g['depth_cm'], depth, atol=1e-10, rtol=0)
    reference = g['deposit_inside_MeV']+g['deposit_outside_MeV']
    at_birth = np.histogram(xyz[:,2]+RADIUS, bins=edges, weights=e*w)[0]
    cols = np.column_stack((depth, deposit, transported, reference, at_birth))
    cols[:,1:] /= primaries*DENSITY*np.diff(edges)[:,None]
    np.savetxt(args.output/'idd.csv',cols,delimiter=',',comments='',header=(
        'AB_depth_cm,csda_reverse,csda_reverse_above_1MeV,fluka_direct_reverse_protons,birth_local_comparator'))
    region = depth<=18.
    def compare(score):
        delta = (score-reference)/(primaries*DENSITY*np.diff(edges))
        return dict(integral_0_18_MeV_per_primary=score[region].sum()/primaries,
                    integral_whole_MeV_per_primary=score.sum()/primaries,
                    mae_0_18=float(np.mean(np.abs(delta[region]))),
                    rmse_0_18=float(np.sqrt(np.mean(delta[region]**2))))
    result = dict(incident_histories=primaries, backward_births=len(reverse), backward_births_above_1MeV=int(high.sum()),
                  weighted_birth_energy_MeV_per_primary=float(e@w)/primaries,
                  csda_escaped_MeV_per_primary=escape/primaries,
                  csda_above_1MeV_escaped_MeV_per_primary=escaped_high/primaries,
                  fluka_escaped_MeV_per_primary=float(summary[5])/primaries,
                  fluka=compare(reference), csda=compare(deposit), csda_above_1MeV=compare(transported),
                  local_birth_comparator=compare(at_birth),
                  model='Straight-ray CSDA using archive FLUKA births; exact sphere exit and conservative AB crossings. No elastic scattering, straggling, or further production in this pass.',
                  reference='Same tagged FLUKA tracks, direct backward-at-birth 101 protons only, without descendant dose.')
    (args.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
