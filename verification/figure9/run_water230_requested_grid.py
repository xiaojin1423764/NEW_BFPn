#!/usr/bin/env python3
"""Run the dossier's locked cuboid Water230 model at 2000/1000/11/20x20."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_dose_formula_matrix import COMPONENTS, errors, refs
from analyze_water_dst import normalized
from run_low_energy_stopping_audit import BASELINE, ROOT, SOURCE, digest, write


def metrics(folder, nx):
    data = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    x = data['depth_cm']
    assert len(x) == nx and all(np.isfinite(data[k]).all() for k in data.dtype.names)
    np.testing.assert_allclose(x, np.arange(1, nx+1)*.02, rtol=0, atol=2e-11)
    fx, reference, hashes = refs('water230')
    rows = []
    for component, (field, _) in COMPONENTS.items():
        raw = data[field]
        full = normalized(raw)
        target = np.interp(x, fx, normalized(reference[component]))
        for name, selection in [('native_2000_nodes', np.arange(nx)),
                                ('common_500_nodes', np.arange(3, nx, 4))]:
            if not len(selection):
                continue
            mae, rmse = errors(100*full[selection], 100*target[selection])
            rows.append(dict(component=component, sampling=name, nodes=len(selection),
                             mae_pp=mae, rmse_pp=rmse, raw_peak=float(raw.max()),
                             peak_depth_cm=float(x[raw.argmax()])))
    return rows, data, (fx, reference, hashes)


def verify_reference_convention():
    rows, _, _ = metrics(BASELINE, 2000)
    stored = json.loads((ROOT/'water230_depth_energy_order_angle11/dose_vs_fluka/summary.json').read_text())['metrics']
    for row in rows:
        component = 'total' if row['component'] == 'total_eq108_109' else row['component']
        sampling = 'native_nodes' if row['sampling'] == 'native_2000_nodes' else row['sampling']
        old = next(r for r in stored if r['direction']=='depth' and r['nx']==2000
                   and r['component']==component and r['sampling']==sampling)
        np.testing.assert_allclose([row['mae_pp'], row['rmse_pp']],
                                   [old['full_mae_pp'], old['full_rmse_pp']], rtol=0, atol=1e-12)
    return rows


def finalize(folder, nx):
    data = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    assert len(data)==nx and all(np.isfinite(data[k]).all() for k in data.dtype.names)
    total = np.loadtxt(folder/'idd_total_output.txt', ndmin=2)
    np.testing.assert_allclose(data['primary_material']+data['secondary_material'], total[:,1],
                               rtol=0, atol=1e-10)
    faces = np.loadtxt(folder/'stopping_faces_audit.csv', delimiter=',', skiprows=1)
    base = json.loads((BASELINE/'run_manifest.json').read_text())
    table = np.loadtxt(base['stopping_table'], delimiter=',', skiprows=1)
    assert faces.shape == (1001,3)
    np.testing.assert_allclose(faces[:,1], np.interp(faces[:,0], table[:,0], table[:,1]), rtol=1e-12)
    np.testing.assert_array_equal(faces[:,1], faces[:,2])
    moment = np.loadtxt(folder/'energy_moments.txt').reshape(nx,1000,5)
    assert np.isfinite(moment).all()
    np.testing.assert_array_equal(moment[:,:,0], np.broadcast_to(np.arange(1,nx+1)[:,None],(nx,1000)))
    np.testing.assert_array_equal(moment[:,:,2], np.broadcast_to(np.arange(1000),(nx,1000)))
    np.testing.assert_allclose(moment[:,:,1], np.broadcast_to(np.arange(1,nx+1)[:,None]*.02,(nx,1000)),
                               rtol=0, atol=2e-11)
    audits = [dict(item.split('=',1) for item in line.split() if '=' in item)
              for line in (folder/'run.log').read_text().splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits)==2
    for audit in audits:
        assert all(int(audit[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
        assert float(audit['max_true_rel']) < 1e-9
    if nx!=2000:
        return dict(smoke_only=True, pcg_audits=audits)
    rows, data, (fx, reference, hashes) = metrics(folder,nx)
    with (folder/'metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    baseline = verify_reference_convention()
    result = dict(case='water230', geometry='40x8x8 cm cuboid',
                  grid=dict(nx=2000,ng=1000,nmu=11,nom=11,ny=20,nz=20),
                  spacings=dict(dx_cm=.02,dy_cm=.4,dz_cm=.4,dE_MeV=.259,du=1/6,dv=1/6),
                  convention='Clip negative dose, normalize each curve to its native maximum; normalize FLUKA before interpolating; no depth shift; 0<x<=40 cm; units pp.',
                  metrics=rows, baseline_nx2000_ng500_yz14=baseline,
                  pcg_audits=audits, reference_sha256=hashes,
                  baseline_convention_regression='All 8 baseline MAE/RMSE pairs reproduce dossier values within 1e-12',
                  output_sha256={name:digest(folder/name) for name in ('idd_total_output.txt','dose_components_audit.csv','energy_moments.txt','metrics.csv')})
    write(folder/'comparison.json',result)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,(component,(field,title)) in zip(axes.flat,COMPONENTS.items()):
        ax.plot(fx,100*normalized(reference[component]),'k--',label='FLUKA')
        ax.plot(data['depth_cm'],100*normalized(data[field]),label='2000 / 1000 / 11 / 20x20')
        row=next(r for r in rows if r['component']==component and r['sampling']=='native_2000_nodes')
        ax.set(title=f"{title}\nMAE {row['mae_pp']:.6f}, RMSE {row['rmse_pp']:.6f} pp",
               xlabel='Depth (cm)',ylabel='Peak-normalized dose (%)',xlim=(0,40))
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Water 230 MeV | locked cuboid model | old T, FLUKA S | full primary + secondary')
    fig.savefig(folder/'comparison.pdf');fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)
    lines=['# Water230：2000 / 1000 / 11 / 20×20','',
           '沿用汇编第7页的长方体模型及原二进制；仅修改能群数和横向区间数。',
           '区域40×8×8 cm；dx=0.02 cm，dy=dz=0.4 cm。旧T、FLUKA S、sigma与源项拟合不变。',
           '横向高斯源sigma=0.3 cm。截负、各曲线原生峰归一、参考先归一再插值；不平移深度。','',
           '| 分量 | 采样 | MAE (pp) | RMSE (pp) |','|---|---|---:|---:|']
    lines += [f"| {r['component']} | {r['sampling']} | {r['mae_pp']:.6f} | {r['rmse_pp']:.6f} |" for r in rows]
    lines += ['', '报告中的深度序列Ng=500，能量序列Nx=500；本次同时改变Ng和yz网格，不能视作单因素收敛点。',
              '运行命令、源码/二进制/材料哈希见run_manifest.json；验证见comparison.json。','']
    (folder/'README.md').write_text('\n'.join(lines))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2000,help='Shorten final time only for a preflight smoke run')
    args=parser.parse_args()
    assert 0<args.steps<=2000
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=False)
    base=json.loads((BASELINE/'run_manifest.json').read_text())
    binary=Path(base['command'][0])
    assert digest(binary)==base['binary_sha256']
    for path,sha in base['inputs_sha256'].items():assert digest(path)==sha,path
    assert digest(base['stopping_table'])==base['stopping_table_sha256']
    for relative,sha in base['source_files_sha256'].items():assert digest(SOURCE/relative)==sha,relative
    baseline_check=verify_reference_convention()
    command=base['command'].copy()
    assert command[1]=='2000'
    overrides={'--ng':'1000','--ny':'20','--nz':'20','--output-dir':str(folder)}
    if args.steps!=2000:overrides['--time']=str(.02*args.steps)
    for flag,value in overrides.items():command[command.index(flag)+1]=value
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    started=time.time()
    manifest={**base,'command':command,'grid':dict(nx=2000,ng=1000,ny=20,nz=20,nmu=11,nom=11),
              'dt_cm':.02,'energy_step_MeV':.259,'started_unix':started,
              'baseline_manifest_sha256':digest(BASELINE/'run_manifest.json'),
              'runner_sha256':digest(__file__),'expected_steps':args.steps,
              'environment':{k:env[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
              'removed_inherited_BFPN_variables':sorted(k for k in os.environ if k.startswith('BFPN_')),
              'changed_command_flags':overrides,'baseline_metric_regression':baseline_check,
              'note':'Exact dossier baseline binary and physical inputs; no sphere geometry, no new fit, no additional physical switches.'}
    write(folder/'run_manifest.json',manifest)
    state=dict(complete=False,phase='solver',driver_pid=os.getpid(),started_unix=started)
    write(folder/'status.json',state)
    try:
        with (folder/'run.log').open('w') as log:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            state['solver_pid']=process.pid;write(folder/'status.json',state)
            rc=process.wait()
        assert rc==0,f'Solver failed: {rc}'
        state.update(phase='verification');write(folder/'status.json',state)
        result=finalize(folder,args.steps)
        state.update(complete=True,phase='complete',finished_unix=time.time(),seconds=time.time()-started,
                     metrics=result.get('metrics'),moments_sha256=digest(folder/'energy_moments.txt'))
        print(json.dumps(state,indent=2),flush=True)
    except BaseException as exc:
        state.update(phase='failed',error=repr(exc),seconds=time.time()-started)
        raise
    finally:
        write(folder/'status.json',state)


if __name__=='__main__':main()
