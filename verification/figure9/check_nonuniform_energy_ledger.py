"""Read-only CN ledger on verified nonuniform coupled primary/secondary code.

Full spatial-grid 10-step regression, then 2000-step no-transverse control.
"""
import json
import os
import subprocess
import time

import numpy as np

import run_discrete_energy_ledger as ledger
from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT/'three_bias_sources_checked/energy_ledger'
SOURCE = ROOT/'water230_nonuniform_primary_verified/source'


def launch(binary, label, reduced=False, instrumented=False):
    folder = OUT/label
    if (folder/'status.json').exists() and json.loads((folder/'status.json').read_text()).get('complete'):
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    template = json.loads((ROOT/'water230_nonuniform_full_verified/n41_alpha3/run_manifest.json').read_text())
    command = template['command'].copy(); command[0] = str(binary)
    command[command.index('--output-dir')+1] = str(folder)
    if reduced:
        for flag, val in (('--ny', 1), ('--nz', 1), ('--ly', .6), ('--lz', .6)):
            command[command.index(flag)+1] = str(val)
        command += ['--no-transport']
    else:
        command[1] = '10'
        for flag in ('--time', '--lx'):
            command[command.index(flag)+1] = '.2'
    env = {k: v for k, v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1', BFPN_ANGLE_MESH_ALPHA='3')
    write(folder/'run_manifest.json', {**template, 'command': command,
          'binary_sha256': digest(binary), 'read_only_ledger': instrumented,
          'scope': 'coupled, no transverse transport' if reduced else 'full transverse grid, ten steps'})
    write(folder/'status.json', {'complete': False})
    start = time.monotonic(); print('Start '+label, flush=True)
    with (folder/'run.log').open('w') as log:
        subprocess.run(command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    d = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    assert len(d) == (2000 if reduced else 10)
    assert all(np.isfinite(d[k]).all() for k in d.dtype.names)
    audits = [dict(v.split('=', 1) for v in line.split() if '=' in v)
              for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits) == 2
    for a in audits:
        assert float(a['max_true_rel']) < 1e-9
        assert all(int(a[k]) == 0 for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'))
    write(folder/'status.json', {'complete': True, 'seconds': time.monotonic()-start, 'pcg_audits': audits})
    print('Finish '+label, flush=True)
    return folder


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ledger.OUT = OUT; ledger.SOURCE = SOURCE
    binary = ledger.prepare()
    original = ROOT/'water230_nonuniform_primary_verified/build/bfp_full_metric_solver'
    for prefix, reduced in (('full10', False), ('coupled_no_transport', True)):
        baseline = launch(original, prefix+'_baseline', reduced)
        captured = launch(binary, prefix+'_ledger', reduced, True)
        a = np.genfromtxt(baseline/'dose_components_audit.csv', delimiter=',', names=True)
        b = np.genfromtxt(captured/'dose_components_audit.csv', delimiter=',', names=True)
        errors = {k: float(abs(a[k]-b[k]).max()) for k in a.dtype.names}
        assert max(errors.values()) < 1e-10, errors
        write(captured/'regression.json', errors)
    import analyze_discrete_energy_ledger as analysis
    analysis.OUT = OUT
    rows, summary, hashes = analysis.read_case('coupled_no_transport_ledger', 2000)
    write(OUT/'summary.json', {'complete': True, 'ledger': summary, 'hashes': hashes,
          'scope': 'Nonuniform sinh41 alpha3 coupled primary/secondary, Nx2000 Ng500, no transverse transport. Full14x14 spatial-grid regression covers only first ten steps.'})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
