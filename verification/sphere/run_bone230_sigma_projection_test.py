#!/usr/bin/env python3
"""Compare physical-path sigma101 with a diagnostic AB-depth rate at C."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_bone230_offaxis_control import (CASES, DENSITY, OUT, ROOT, X,
    continuous_planes, logged, table, write, digest)
from run_bone230_ab_geometry_control import OLD
from run_sphere import SphereGeometry
from run_bone230_offaxis_control import remap

CASE='radial'
GEOMETRY=CASES[CASE]
OUTPUT=OUT/'gpu'/'radial_sigma101_times_sec10'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait',action='store_true',help='wait for the unchanged C-point physical-path control')
    a=p.parse_args()
    base=OUT/'gpu'/'radial'
    while True:
        status_path=base/'status.json'
        if status_path.is_file():
            status=json.loads(status_path.read_text())
            if status.get('state')=='complete':
                break
            if status.get('state')=='failed':
                raise RuntimeError(f'physical-path control failed: {status}')
        if not a.wait:
            raise RuntimeError('Finish the physical-path C-point control first, or pass --wait')
        time.sleep(15)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    m=json.loads((base/'manifest.json').read_text())
    base_command=m['command']
    if base_command[base_command.index('--energy')+1]!='230':
        raise ValueError('Unexpected energy in the controlled C-point run')
    rate_path=Path(m['environment']['BFPN_WATER230_PRIMARY_SIGMA101'])
    original=np.loadtxt(rate_path)
    angle=abs(GEOMETRY.source_angle_deg+GEOMETRY.tilt_deg)
    factor=1/np.cos(np.deg2rad(angle))
    projected=OUTPUT/'primary_sigma101_AB_diagnostic_cm_inverse.txt'
    np.savetxt(projected,original*factor,fmt='%.17g')
    cmd=list(base_command)
    cmd[cmd.index('--output-dir')+1]=str(OUTPUT)
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(m['environment'])
    env['BFPN_WATER230_PRIMARY_SIGMA101']=str(projected)
    env['BFPN_SPHERE_PRIMARY_LOSS_ONCE']='1'
    geom=GEOMETRY.metadata()
    write(OUTPUT/'manifest.json',dict(state='prepared',command=cmd,geometry=geom,
        sigma_reference=str(rate_path),sigma_reference_sha256=digest(rate_path),
        coordinate_transform='sigma101_AB(E)=sigma101_physical(E)/cos(10 deg)',
        factor=float(factor),birth_table=m['environment']['BFPN_JOINT_BIRTH_SOURCE'],
        note='Diagnostic perturbation only: solver depth remains beam coordinate s; this intentionally tests treating the AB rate as though it were the transport coordinate.'))
    write(OUTPUT/'status.json',dict(state='running',factor=float(factor)))
    runlog=OUTPUT/'run.log'
    finished=runlog.is_file() and 'Step 2000,' in runlog.read_text(errors='replace')
    if not finished:
        logged(['stdbuf','-oL',*cmd],OUTPUT,'run.log',env)
    np.testing.assert_array_equal(np.loadtxt(projected),original*factor)
    coeff=table(OUTPUT/'sigma101_coefficients.csv')
    np.testing.assert_allclose(coeff['primary_loss'],original*factor,rtol=1e-15,atol=0)
    for name in ('stopping_faces_audit.csv','straggling_audit.csv'):
        np.testing.assert_array_equal(table(OUTPUT/name),table(base/name))
    planes=continuous_planes(OUTPUT)
    ab,beam=remap(GEOMETRY,planes,verify_native=False)
    np.savetxt(OUTPUT/'idd_AB.csv',np.column_stack([X,ab]),delimiter=',',comments='',header='depth_cm,primary,total')
    np.savetxt(OUTPUT/'idd_beam.csv',np.column_stack([GEOMETRY.march_length/40*X,beam]),delimiter=',',comments='',header='depth_cm,primary,total')
    ref=[]
    for seed in (1230763,2230763):
        f=np.genfromtxt(OUT/'fluka'/'radial'/str(seed)/'idd.csv',delimiter=',',names=True)
        ref.append(np.column_stack([f['beam_primary'],f['beam_primary']+f['chart']]))
    reference=np.mean(ref,axis=0)
    g0=np.genfromtxt(base/'idd_AB.csv',delimiter=',',names=True)
    g1=np.genfromtxt(OUTPUT/'idd_AB.csv',delimiter=',',names=True)
    report={}
    for species in ('primary','total'):
        f=reference[:,('primary','total').index(species)]
        fn=np.maximum(f,0)/f.max()
        item={}
        for label,data in (('physical_sigma',g0),('sigma101_times_sec10',g1)):
            y=data[species]
            yn=np.maximum(y,0)/y.max()
            err=100*(yn-fn)
            item[label]={'peak_bias_pct':float(100*(y.max()/f.max()-1))}
            item[label]['regions']={str(hi):{'mae_pp':float(np.abs(err[X<hi]).mean()),
                'rmse_pp':float(np.sqrt(np.mean(err[X<hi]**2)))} for hi in (6,18,40)}
        report[species]=item
    write(OUTPUT/'comparison_metrics.json',report)
    write(OUTPUT/'status.json',dict(state='complete',steps=2000,factor=float(factor)))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
