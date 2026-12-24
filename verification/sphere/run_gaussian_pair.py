#!/usr/bin/env python3
"""Run both Gaussian sphere incidences, audit cuboid dose, and plot components."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run_sphere import HERE, ROOT


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finalize(folder, reference, nx):
    manifest=json.loads((folder/'run_manifest.json').read_text())
    if manifest['status']!='complete':
        raise ValueError('Incomplete sphere solve')
    audit=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True,ndmin=1)
    if len(audit)!=nx or not all(np.isfinite(audit[name]).all() for name in audit.dtype.names):
        raise ValueError('Invalid dose audit history')
    # The cuboid's primary and secondary material functionals must still sum
    # to its reported total, with no alternate sphere-only scoring formula.
    np.testing.assert_allclose(audit['primary_material']+audit['secondary_material'],
                               audit['last_total'],rtol=2e-12,atol=1e-10)
    np.testing.assert_allclose(audit['primary_material'],audit['last_primary'],rtol=2e-12,atol=1e-10)
    pcg=[]
    for line in re.findall(r'^PCG_AUDIT id=.*$',(folder/'run.log').read_text(),re.MULTILINE):
        fields=dict(item.split('=',1) for item in line.split() if '=' in item)
        if any(int(fields[key]) for key in ('over_1e-9','significant_breakdown','significant_maxiter')):
            raise ValueError('PCG audit failed: '+line)
        if not np.isfinite(float(fields['max_true_rel'])) or float(fields['max_true_rel'])>1e-9:
            raise ValueError('Invalid PCG true residual: '+line)
        pcg.append(fields)
    if len(pcg)!=2:
        raise ValueError('Missing primary/secondary angular solver audits')
    primary=np.loadtxt(folder/'idd_output.txt',ndmin=2)
    total=np.loadtxt(folder/'idd_total_output.txt',ndmin=2)
    np.testing.assert_array_equal(primary[:,0],total[:,0])
    if not np.isfinite(primary).all() or not np.isfinite(total).all():
        raise ValueError('Nonfinite IDD')
    components=np.column_stack((primary[:,0],primary[:,1],total[:,1]-primary[:,1],total[:,1]))
    np.savetxt(folder/'idd_secondary_output.txt',components[:,[0,2]],header='AB_depth_cm secondary_idd')
    np.savetxt(folder/'idd_components.csv',components,delimiter=',',
               header='AB_depth_cm,primary,secondary,total',comments='')
    ref=json.loads((reference/'run_manifest.json').read_text())
    if ref['status']!='complete' or ref['beam'].get('sigma_yz_cm')!=manifest['source']['sigma_yz_cm']:
        raise ValueError('FLUKA source does not match')
    if ref['geometry']['tilt_deg']!=manifest['geometry']['tilt_deg']:
        raise ValueError('FLUKA incidence does not match')
    fluka={name:np.loadtxt(reference/filename,delimiter=',')
           for name,filename in (('primary','idd_beam_primary.csv'),('total','idd_total.csv'))}
    curves={}
    for column,name in enumerate(('primary','secondary','total'),1):
        peak=int(np.argmax(components[:,column]))
        curves[name]=dict(peak_AB_cm=float(components[peak,0]),peak=float(components[peak,column]),
                          minimum=float(components[:,column].min()),
                          integral=float(components[:,column].sum()*np.median(np.diff(components[:,0]))))
    cmd=manifest['command']
    value=lambda flag:cmd[cmd.index(flag)+1]
    if float(value('--energy')) != ref['beam']['energy_MeV']:
        raise ValueError('FLUKA energy does not match')
    expected_material = 'PBONE' if value('--material') == 'bone' else 'PWATER'
    if expected_material not in (reference/'sphere.inp').read_text():
        raise ValueError('FLUKA material does not match')
    display_end=min(2*manifest['geometry']['radius_cm'],12 if float(value('--energy'))<=100 else 30)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    for ax,column,name,title in [(axes[0],1,'primary','Primary'),(axes[1],3,'total','Total')]:
        ax.plot(components[:,0],100*components[:,column]/components[:,column].max(),label='GPU '+name,color='#176b9a',lw=1.3)
        ref_values=fluka[name]
        label='FLUKA primary (BEAMPART)' if name=='primary' else 'FLUKA total (all particles)'
        ax.plot(ref_values[:,0],100*ref_values[:,1]/ref_values[:,1].max(),'k--',lw=1.2,label=label)
        ax.set(xlim=(0,display_end),title=title)
    for ax in axes:
        ax.set(xlabel='AB depth X + R [cm]',ylabel='Peak-normalized IDD [%]')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"{value('--material').title()} {value('--energy')} MeV Gaussian beam, sigma={value('--sigma-yz')} cm | {folder.name}\n"
                 f"Nx={nx}, Ny={value('--ny')}, Nz={value('--nz')}, Ng={value('--ng')}, angles={value('--nmu')}² | cuboid dose functional",
                 fontsize=10)
    for suffix in ('pdf','png'):
        fig.savefig(folder/f'idd_components.{suffix}',dpi=180)
    plt.close(fig)
    result=dict(curves=curves,pcg_audits=pcg,dose_audit='primary_material + secondary_material = last_total',
                remapping=manifest['verification'],fluka_reference=str(reference),
                note='Raw signed dose; no smoothing, clipping or peak normalization. Spatial/angular convergence unverified.',
                output_sha256={name:digest(folder/name) for name in ('idd_components.csv','idd_secondary_output.txt','idd_components.pdf')})
    write(folder/'component_summary.json',result)
    return result


def comparison(output):
    manifest=json.loads((output/'radial/run_manifest.json').read_text())
    cmd=manifest['command'];value=lambda flag:cmd[cmd.index(flag)+1]
    display_end=min(2*manifest['geometry']['radius_cm'],12 if float(value('--energy'))<=100 else 30)
    fig,axes=plt.subplots(2,1,figsize=(9,7),layout='constrained',sharex=True)
    for case,color in [('radial','#176b9a'),('tilted','#c86024')]:
        values=np.loadtxt(output/case/'idd_components.csv',delimiter=',',skiprows=1)
        for row,(name,column) in enumerate((('Primary',1),('Total',3))):
            axes[row].plot(values[:,0],100*values[:,column]/values[:,column].max(),label=case,color=color,lw=1.4)
            axes[row].set(title=name,ylabel='Peak-normalized IDD [%]',xlim=(0,display_end))
            axes[row].grid(alpha=.2)
            axes[row].legend()
    axes[-1].set_xlabel('AB depth X + R [cm]')
    fig.suptitle(f"GPU | Gaussian sigma={value('--sigma-yz')} cm, {value('--energy')} MeV, {value('--material')} sphere\nEach curve normalized to its own peak (100%)")
    for suffix in ('pdf','png'):
        fig.savefig(output/f'idd_radial_tilted_components.{suffix}',dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--binary',type=Path,default=HERE/'build-gaussian-production/build/bfp_full_metric_solver')
    parser.add_argument('--fluka',type=Path,default=HERE/'results/fluka-water100-gaussian-sigma03-20261210')
    parser.add_argument('--material',choices=['water','bone'],default='water')
    parser.add_argument('--energy',type=float,default=100)
    parser.add_argument('--nx',type=int,default=2000)
    parser.add_argument('--ny',type=int,default=32)
    parser.add_argument('--nz',type=int,default=32)
    parser.add_argument('--ng',type=int,default=1000)
    parser.add_argument('--angles',type=int,default=11)
    parser.add_argument('--seconds-per-step',type=float,default=0)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',pid=os.getpid(),started_at_utc=now(),
               grid=dict(nx=args.nx,ny=args.ny,nz=args.nz,ng=args.ng,angles=args.angles),
               material=args.material,energy_MeV=args.energy,sigma_yz_cm=.3,ly_cm=8,lz_cm=8,
               initial_estimated_seconds=2*args.nx*args.seconds_per_step,
               runner_sha256=digest(Path(__file__)),cases={},
               dose='Unchanged cuboid primary/secondary material dose functional',
               note='One GPU, sequential incidences; both species enabled. Convergence is not established by this run.')
    path=output/'job_manifest.json'
    write(path,state)
    started=time.monotonic()
    env={key:value for key,value in os.environ.items() if not key.startswith('BFPN_')}
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
    try:
        for index,case in enumerate(('radial','tilted')):
            cmd=[sys.executable,str(HERE/'run_sphere.py'),'--output',str(output),'--incidence',case,
                 '--binary',str(args.binary.resolve()),'--material',args.material,
                 '--energy',str(args.energy),'--sigma-yz','.3',
                 '--ly','8','--lz','8','--nx',str(args.nx),'--ny',str(args.ny),'--nz',str(args.nz),
                 '--ng',str(args.ng),'--angles',str(args.angles),'--preview']
            state.update(current_case=case,phase='solver')
            state['cases'][case]=dict(status='running',command=cmd,started_at_utc=now())
            case_started=time.monotonic()
            with (output/f'{case}_driver.log').open('w') as log:
                process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                state['cases'][case]['runner_pid']=process.pid
                write(path,state)
                while process.poll() is None:
                    audit=output/case/'dose_components_audit.csv'
                    lines=audit.read_bytes().count(b'\n') if audit.exists() else 0
                    steps=max(0,lines-1)
                    elapsed=time.monotonic()-case_started
                    per_step=elapsed/steps if steps>=50 else args.seconds_per_step
                    state.update(elapsed_seconds=time.monotonic()-started,
                                 estimated_remaining_seconds=max(0,((2-index)*args.nx-steps)*per_step))
                    state['cases'][case].update(completed_steps=steps,elapsed_seconds=elapsed)
                    write(path,state)
                    time.sleep(15)
                if process.returncode:
                    raise RuntimeError(f'{case} solver/mapper failed: see {output}/{case}_driver.log')
            state['phase']='verification_and_plots'
            write(path,state)
            result=finalize(output/case,args.fluka.resolve()/case,args.nx)
            state['cases'][case].update(status='complete',completed_steps=args.nx,
                                         elapsed_seconds=time.monotonic()-case_started,result=result)
            write(path,state)
        comparison(output)
        state.update(status='complete',phase='complete',finished_at_utc=now(),
                     elapsed_seconds=time.monotonic()-started,estimated_remaining_seconds=0)
    except BaseException as error:
        state.update(status='failed',phase='failed',error=repr(error),finished_at_utc=now())
        raise
    finally:
        write(path,state)


if __name__=='__main__':
    main()
