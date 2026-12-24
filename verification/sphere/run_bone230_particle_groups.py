#!/usr/bin/env python3
"""Rescore the archived Bone230 sphere with particle-filtered FLUKA DOSE bins."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

import fluka_reference as fr

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'results/sigma101-mirror-dual-20261217/bone230/fluka/radial/C'
OUT = HERE/'results/bone230-radial-secondary-audit/particle-groups'
BASE = {51: ('total', None), 52: ('beam_primary', 'BEAMPART'), 53: ('all_protons', 'PROTON')}
GROUPS = {54: ('all_charged', 'ALL-CHAR'), 55: ('all_neutral', 'ALL-NEUT')}
DETAIL = {56: ('ions', 'ALL-IONS'), 57: ('electrons_positrons', 'E+&E-'),
          58: ('neutrons', 'NEUTRON'), 59: ('photons', 'PHOTON'),
          60: ('deuterons', 'DEUTERON'), 61: ('tritons', 'TRITON'),
          62: ('helium3', '3-HELIUM'), 63: ('alpha', '4-HELIUM')}


def score(out, fluka, env, unit, name, cycles):
    files = [out/f'sphere{i:03d}_fort.{unit}' for i in range(1, cycles+1)]
    if not all(p.is_file() for p in files):
        raise RuntimeError(f'Missing FLUKA scores for {name}')
    bnn, lis = out/f'{name}.bnn', out/f'{name}.lis'
    with (out/f'process_{name}.log').open('w') as log:
        for command, text in [('usbsuw', '\n'.join(map(str, files))+f'\n\n{bnn}\n'),
                              ('usbrea', f'{bnn}\n{lis}\n')]:
            subprocess.run([str(fluka/'bin'/command)], input=text, text=True, cwd=out, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    data = fr.parse_lis(lis, 20)
    if data.shape != (2000, 3) or not np.isfinite(data).all() or np.any(data[:,1] < 0):
        raise ValueError(f'Invalid FLUKA scores for {name}')
    np.savetxt(out/f'idd_{name}.csv', data, delimiter=',',
               header='AB_depth_cm,MeV_cm2_per_g_per_primary,relative_SE_percent')
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--detail', action='store_true')
    p.add_argument('--no-hadron-delta', action='store_true',
                   help='Disable discrete hadron delta production in PBONE only')
    p.add_argument('--no-nuclear-elastic', action='store_true',
                   help='Diagnostic: set the hadron elastic threshold above the beam energy')
    p.add_argument('--fluka', type=Path, default=fr.FLUKA)
    args = p.parse_args()
    out, fluka = args.output.resolve(), args.fluka.resolve()
    groups = {**GROUPS, **(DETAIL if args.detail else {})}
    manifest = json.loads((SOURCE/'run_manifest.json').read_text())
    cycles, histories, seed = (manifest[k] for k in ('cycles', 'histories_per_cycle', 'seed'))
    source = SOURCE/'sphere.inp'
    base, tail = source.read_text(), f'RANDOMIZ,1,{seed}\n'
    if base.count(tail) != 1 or fr.digest(source) != manifest['input_sha256']:
        raise ValueError('Unexpected archive input')
    cards = ['DELTARAY,-1,0,0,PBONE,PBONE,1'] if args.no_hadron_delta else []
    if args.no_nuclear_elastic:
        cards.append('THRESHOLD,0,0,2,0,0,0')
    for unit, (_, particle) in groups.items():
        det = f'D{unit}'
        cards.extend([f'USRBIN,10,DOSE,-{unit},20,20,20,{det}',
                      'USRBIN,-20,-20,-20,1,1,2000,&',
                      f'AUXSCORE,USRBIN,{particle},0,{det},{det}'])
    out.mkdir(parents=True, exist_ok=False)
    inp = out/'sphere.inp'
    inp.write_text(base.replace(tail, '\n'.join(cards)+'\n'+tail))
    env = dict(os.environ, FLUPRO=str(fluka))
    command = [str(fluka/'bin/rfluka'), '-e', str(fluka/'bin/fluka'), '-M', str(cycles), 'sphere']
    manifest = dict(status='running', source_input=str(source), source_input_sha256=fr.digest(source),
                    input_sha256=fr.digest(inp), cycles=cycles, histories_per_cycle=histories, seed=seed,
                    fluka_version=(fluka/'Version.tag').read_text(), groups={**BASE, **groups},
                    hadron_delta_enabled=not args.no_hadron_delta,
                    default_hadron_elastic_threshold=not args.no_nuclear_elastic, command=command)
    fr.write(out/'run_manifest.json', manifest)
    start = time.monotonic()
    try:
        with (out/'run.log').open('w') as log:
            subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        for i in range(1, cycles+1):
            text = (out/f'sphere{i:03d}.out').read_text(errors='replace')
            found = re.search(r'Total number of primaries run:\s*(\d+)', text)
            if not found or int(found[1]) != histories or 'End of FLUKA' not in text:
                raise RuntimeError(f'Incomplete FLUKA cycle {i}')
        data = {name: score(out, fluka, env, unit, name, cycles)
                for unit, (name, _) in {**BASE, **groups}.items()}
        x = data['total'][:,0]
        for score_data in data.values():
            np.testing.assert_array_equal(score_data[:,0], x)
        if not args.no_hadron_delta and not args.no_nuclear_elastic:
            for name, _ in BASE.values():
                np.testing.assert_array_equal(data[name], fr.parse_lis(SOURCE/f'{name}.lis', 20))
        keep = x <= 18
        values = {name: d[keep,1] for name, d in data.items()}
        total, charged, neutral, protons = [values[n] for n in ('total','all_charged','all_neutral','all_protons')]
        fac = .02*1.757
        result = {name+'_integral_0_18': float(a.sum()*fac) for name, a in values.items()}
        delta = charged+neutral-total
        result.update(charged_minus_protons_integral_0_18=float((charged-protons).sum()*fac),
                      closure_rel_rmse=float(np.sqrt(np.mean(delta**2))/np.mean(total)),
                      closure_integral_residual=float(delta.sum()*fac), seconds=time.monotonic()-start)
        if abs(result['closure_integral_residual']) > .02 or result['closure_rel_rmse'] > 1e-4:
            raise RuntimeError(f'Particle scoring groups do not close: {result}')
        fr.write(out/'metrics.json', result)
    except Exception as exc:
        fr.write(out/'run_manifest.json', {**manifest, 'status': 'failed', 'error': repr(exc)})
        raise
    fr.write(out/'run_manifest.json', {**manifest, 'status': 'complete', 'seconds': result['seconds']})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
