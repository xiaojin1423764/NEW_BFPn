#!/usr/bin/env python3
"""Run locked cuboid cases with only sigma101 replaced, after the Water230 sphere finishes."""
import argparse
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import time

import numpy as np

from verify_cuboid_baseline import LOCK, ROOT, read_json, resolve, sha256, verify

CAL = ROOT/'results/sigma101-water-bone-aligned500-20261230'
OUT = CAL/'cuboid_angle11'
SPHERE = ROOT/'results/water-fresh-sigma101-330-250-20261230'
GATE = SPHERE/'sphere_complete.json'
EXT = ROOT.parents[2]/'BFPn_GPU'
CASES = ('bone230', 'water230', 'water100')
SIGMA_KEY = 'BFPN_WATER230_PRIMARY_SIGMA101'
BIRTH_KEY = 'BFPN_JOINT_BIRTH_SOURCE'
X = (np.arange(2000) + .5)*.02


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def table(path):
    return np.genfromtxt(path, names=True, delimiter=',')


def reference(case, paths):
    if case == 'water230':
        path, = (p for p in paths if p.parent.parent.name == 'angle11')
        a = table(path)
        np.testing.assert_allclose(a['depth_cm'], X, rtol=0, atol=2e-11)
        p, t = a['primary_FLUKA'], a['matched_protons_FLUKA']
    else:
        assert len(paths) == 2, paths
        curves = []
        for path in paths:
            a = table(path)
            np.testing.assert_allclose(a['depth_cm'].reshape(2000,2).mean(1), X, rtol=0, atol=2e-11)
            curves.append([a[k].reshape(2000,2).mean(1) for k in ('beam_primary','chart')])
        p,s = np.mean(curves, axis=0)
        t = p+s
    assert all(np.isfinite(v).all() and v.max() > 0 for v in (p,t)), case
    return p,t


def plans():
    lock = read_json(LOCK)
    verify(lock, CASES, (11,), EXT)
    result = {}
    for case in CASES:
        material = case.rstrip('0123456789')
        out = OUT/case/'gpu'
        config = lock['cases'][case]
        run = config['runs']['11']
        def expand(v):
            if v.startswith('@path:'):
                return str(resolve(v[6:], EXT))
            return str(out) if v == '@output' else v
        command = list(map(expand, run['command']))
        original_env = {k:expand(v) for k,v in run['environment'].items()}
        original_sigma = Path(original_env[SIGMA_KEY])
        birth = Path(original_env[BIRTH_KEY])
        with birth.open('rb') as stream:
            assert struct.unpack('<6i',stream.read(24))[:4] == (812303,500,11,11), birth
        sigma = CAL/material/'primary_sigma101_gpu500_cm_inverse.txt'
        calibration = read_json(sigma.parent/'manifest.json')
        assert calibration['material'] == material and calibration['energy_groups'] == 500
        assert calibration['energy_edges_MeV'] == [1.,260.] and sha256(sigma) == calibration['table_sha256']
        v = np.loadtxt(sigma)
        assert v.shape == (500,) and np.all(np.isfinite(v) & (v>=0) & (v<1)), sigma
        for flag, expected in (('--ng',500),('--energy-min',1),('--time',40),('--nmu',11),('--nom',11),
                               ('--energy',int(case[len(material):])),('--ly',8),('--lz',8),('--lu',2),('--lv',2)):
            assert float(command[command.index(flag)+1]) == expected, (case,flag)
        assert command[1] == '2000' and '--eq15-straggling' in command and '--straggling-table' not in command
        refs = [resolve(p,EXT) for p in config['reference_sha256']]
        reference(case,refs)
        if case == 'water230':
            refs = [p for p in refs if p.parent.parent.name=='angle11']
        file_args = ('--stopping-table','--data','--secondary-data')
        inputs = [sigma,original_sigma,birth,Path(command[0]),*refs,sigma.parent/'manifest.json']
        for flag in file_args:
            if flag in command:
                p = Path(command[command.index(flag)+1])
                inputs.extend(sorted(p.glob('*.txt')) if p.is_dir() else [p])
        result[case] = dict(case=case,command=command, environment={**original_env, SIGMA_KEY:str(sigma)},
            original_sigma101=str(original_sigma),fluka_references=[str(p) for p in refs],
            baseline_lock_sha256=sha256(LOCK), T='paper Eq. (27)',primary_elastic_jump=False,
            density_g_cm3=calibration['density_g_cm3'], input_sha256={str(p):sha256(p) for p in inputs})
    return result


def check_gate():
    marker = read_json(GATE)
    assert marker['state'] == 'complete' and set(marker['cases']) == {'radial','tilted5'}, GATE
    assert len(marker['metrics']) == 4 and all(r['BRAGG_peak_observed'] for r in marker['metrics']), GATE
    for name, files in marker['cases'].items():
        assert len(files) == 7, (GATE,name)
        for path,digest in files.items():
            p = (SPHERE/path).resolve()
            assert p.is_relative_to(SPHERE/'sphere_water230'/name) and sha256(p) == digest, p
        run = SPHERE/'sphere_water230'/name/'gpu'/'C'
        assert str((run/'complete.json').relative_to(SPHERE)) in files
        log = (run/'run.log').read_text()
        assert 'Step 2000, t =' in log and 'Solver completed.' in log, run
    return sha256(GATE)


def score(manifest, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    case = manifest['case']
    g = out/'gpu'
    p, s = (table(g/k) for k in ('dose_components_audit.csv','secondary_score_partition.csv'))
    for a in (p,s):
        np.testing.assert_allclose(a['depth_cm']-.01,X, rtol=0,atol=2e-11)
    rho = manifest['density_g_cm3']
    gpu_p, gpu_s = rho*p['primary_continuous'],rho*s['secondary_continuous']
    ref_p, ref_t = reference(case, list(map(Path,manifest['fluka_references'])))
    def normalized(y):
        assert np.isfinite(y).all() and y.max()>0, case
        return 100*np.maximum(y,0)/y.max()
    def err(d):
        return dict(MAE=float(np.mean(abs(d))),RMSE=float(np.sqrt(np.mean(d*d))))
    fig,axs = plt.subplots(2,2,figsize=(11.69,8.27),layout='constrained',sharex=True)
    sample = manifest.get('sigma101_histories_per_run')
    sample_label = f', {sample:,} protons per seed' if sample else ''
    fig.suptitle(f'{case.capitalize()} cuboid | direct 500-group sigma101{sample_label} | paper T(E), no jump')
    metrics = {}
    for row,(name,gg,ff) in enumerate((('Primary',gpu_p,ref_p),('Total',gpu_p+gpu_s,ref_t))):
        gn,fn = normalized(gg),normalized(ff)
        metrics[name] = dict(peak_normalized_pp=err(gn-fn),raw_MeV_per_cm_per_incident=err(gg-ff),
            raw_peak_bias_percent=float(100*(gg.max()/ff.max()-1)),
            GPU_peak_depth_cm=float(X[gg.argmax()]),FLUKA_peak_depth_cm=float(X[ff.argmax()]))
        for col,(a,b,unit) in enumerate(((gg,ff,'MeV/cm per incident proton'),(gn,fn,'% of own peak'))):
            ax=axs[row,col]
            ax.plot(X,b,'k--',label='FLUKA')
            ax.plot(X,a,label='GPU')
            ax.set(xlim=(0,40),xlabel='Depth (cm)',ylabel=unit,title=name)
            ax.legend(); ax.grid(alpha=.2)
    path=out/'analysis'; path.mkdir(exist_ok=True)
    fig.savefig(path/'idd.pdf'); plt.close(fig)
    np.savetxt(path/'idd.csv', np.column_stack([X,gpu_p,ref_p,gpu_p+gpu_s,ref_t]),delimiter=',',comments='',
        header='depth_cm,GPU_primary,FLUKA_primary,GPU_total,FLUKA_total')
    write_json(path/'metrics.json', metrics)
    return metrics


def run_case(manifest, gate_hash, *, output_root=OUT):
    case = manifest['case']; out = output_root/case
    inputs = manifest['input_sha256']
    assert sha256(GATE)==gate_hash and sha256(LOCK)==manifest['baseline_lock_sha256']
    assert all(sha256(Path(p))==h for p,h in inputs.items()), case
    status = out/'complete.json'
    if status.exists():
        result = read_json(status)
        assert result['manifest'] == manifest and result['sphere_marker_sha256'] == gate_hash
        return result['metrics']
    gpu = out/'gpu'; gpu.mkdir(parents=True,exist_ok=False)
    write_json(out/'run_manifest.json',{**manifest,'sphere_marker_sha256':gate_hash})
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(manifest['environment'])
    print(f'START {case} GPU',flush=True)
    with (gpu/'run.log').open('x') as log:
        subprocess.run(['stdbuf','-oL',*manifest['command']],cwd=gpu,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(gpu/'run.log').read_text()
    assert 'Step 2000, t =' in log and 'Solver completed.' in log and not (gpu/'primary_elastic_energy_ledger.csv').exists(), case
    coeff=table(gpu/'sigma101_coefficients.csv')
    np.testing.assert_allclose(coeff['primary_loss'],np.loadtxt(manifest['environment'][SIGMA_KEY]),rtol=2e-14,atol=0)
    metrics = score(manifest,out)
    write_json(status,dict(manifest=manifest,sphere_marker_sha256=gate_hash,metrics=metrics))
    print(f'DONE {case}: {metrics}',flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='validate inputs without starting GPU work')
    args = parser.parse_args()
    prepared=plans()
    if args.check_only:
        print(f'Validated {len(prepared)} cuboid cases without launching GPU')
        return
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'queue_plan.json',dict(gate=str(GATE),cases=prepared))
    write_json(OUT/'status.json',dict(state='waiting_for_sphere',gate=str(GATE),pid=os.getpid()))
    print(f'WAIT for completed radial and tilted sphere cases: {GATE}',flush=True)
    while not GATE.is_file():
        time.sleep(20)
    gate_hash=check_gate()
    fields=['case','score','MAE_pp','RMSE_pp','MAE_MeV_per_cm','RMSE_MeV_per_cm','peak_bias_percent']
    rows=[]
    for case,m in prepared.items():
        write_json(OUT/'status.json',dict(state='running',case=case,sphere_marker_sha256=gate_hash,pid=os.getpid()))
        for score_name,r in run_case(m,gate_hash).items():
            pp=r['peak_normalized_pp']; raw=r['raw_MeV_per_cm_per_incident']
            rows.append((case,score_name,pp['MAE'],pp['RMSE'],raw['MAE'],raw['RMSE'],r['raw_peak_bias_percent']))
        tmp=OUT/'metrics.tmp'
        with tmp.open('w',newline='') as f:
            w=csv.writer(f); w.writerow(fields); w.writerows(rows)
        tmp.replace(OUT/'metrics.csv')
    write_json(OUT/'status.json',dict(state='complete',sphere_marker_sha256=gate_hash,cases=list(prepared)))


if __name__=='__main__':
    main()
