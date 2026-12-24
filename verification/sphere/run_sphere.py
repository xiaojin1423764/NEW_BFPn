#!/usr/bin/env python3
"""Run and remap both spherical incidence cases using the isolated CUDA build."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULT_BINARY=HERE/'build-cuda-gaussian/build/bfp_full_metric_solver'
sys.path.insert(0,str(ROOT/'docs/projected_boltzmann/solver'))
from spherical_geometry import SphereGeometry
from spherical_scoring import ab_bin_fractions


def remap(folder, geometry, bins, expected_steps=None, dy=None, *, plane_file=None):
    """Conservative right-endpoint beam-slab quadrature into AB-depth bins."""
    edges=np.linspace(0,2*geometry.radius,bins+1)
    scores=np.zeros((2,bins))
    rows=np.loadtxt(plane_file or folder/'sphere_dose_planes.csv',delimiter=',',skiprows=1,ndmin=2)
    depths=(geometry.march_length*np.arange(1,expected_steps+1)/expected_steps
            if expected_steps is not None else np.unique(rows[:,0]))
    # The last tangent plane can contain no Cartesian node at all.
    # It still contributes a zero plane, and is present in the solver IDD.
    if expected_steps is not None and np.any(rows[:,0]>depths[-1]*(1+1e-12)):
        raise ValueError('Unexpected depth in spherical dose history')
    if np.any(np.diff(rows[:,0])<0):
        raise ValueError('Dose planes must be ordered by beam depth')
    row_depths, row_starts, row_counts=np.unique(rows[:,0],return_index=True,return_counts=True)
    previous=0.0
    if dy is None:
        unique_y=np.unique(rows[:,1])
        if len(unique_y)<2: raise ValueError('pass dy when fewer than two y nodes are present')
        dy=np.min(np.diff(unique_y))
    beam=[]
    with (folder/'dose_world.csv').open('w') as handle:
        writer=csv.writer(handle)
        writer.writerow(['s_cm','X_cm','Y_cm','Z_cm','AB_depth_cm','primary_area_dose','total_area_dose'])
        for s in depths:
            position=np.searchsorted(row_depths,s)
            choices=[i for i in (position-1,position) if 0<=i<len(row_depths)
                     and np.isclose(row_depths[i],s,rtol=1e-12,atol=1e-14)]
            if choices:
                i=choices[0]
                slab=rows[row_starts[i]:row_starts[i]+row_counts[i]]
            else:
                slab=rows[:0]
            local=np.column_stack((slab[:,0],slab[:,1],slab[:,2]))
            xyz=geometry.to_world(local)
            if not np.all(geometry.contains(local)):
                raise ValueError('Dose outside sphere')
            ab=xyz[:,0]+geometry.radius
            unique_y,y_index=np.unique(slab[:,1],return_inverse=True)
            fractions=ab_bin_fractions(geometry,previous,s,unique_y,dy,edges)
            for channel in range(2):
                area_dose=np.bincount(y_index,weights=slab[:,3+channel],minlength=len(unique_y))
                scores[channel]+=fractions.T@(area_dose*(s-previous))/np.diff(edges)
            beam.append([s,*slab[:,3:5].sum(axis=0)])
            writer.writerows(np.column_stack((slab[:,0],xyz,ab,slab[:,3:5])))
            previous=s
    beam=np.asarray(beam)
    expected=np.sum(beam[:,1:]*np.diff(np.r_[0,beam[:,0]])[:,None],axis=0)
    actual=scores@np.diff(edges)
    if not np.allclose(actual,expected,rtol=1e-11,atol=1e-12):
        raise ValueError('AB remapping lost integrated dose')
    # Original CUDA IDDs are along e_s, and must be retained with that label.
    matched_original=0
    for channel,name in enumerate(['idd_output.txt','idd_total_output.txt']):
        original=folder/name
        preserved=folder/('beam_'+name)
        reference_path=preserved if preserved.exists() else original
        is_ab=False
        if reference_path.exists():
            with reference_path.open() as header:
                is_ab=header.readline().startswith('# AB_depth_cm')
        if reference_path.exists() and not is_ab:
            reference=np.loadtxt(reference_path,ndmin=2)
            if reference.shape[0]!=beam.shape[0] or not np.allclose(reference[:,0],beam[:,0],rtol=1e-5,atol=1e-7):
                raise ValueError('CUDA depth history mismatch')
            # Legacy text uses limited precision; the plane uses 17-digit output.
            if not np.allclose(reference[:,1],beam[:,channel+1],rtol=2e-5,atol=1e-8):
                raise ValueError(f'Plane integral does not reproduce {name}')
            matched_original+=1
            if not preserved.exists(): original.rename(preserved)
        np.savetxt(original,np.column_stack((0.5*(edges[:-1]+edges[1:]),scores[channel])),
                   header='AB_depth_cm '+('primary_idd' if channel==0 else 'total_idd'))
    np.savetxt(folder/'idd_beam.csv',beam,delimiter=',',header='s_cm,primary_idd,total_idd')
    return dict(plane_integral_matches_original_idd=matched_original==2,
                ab_conservation_absolute_error=(actual-expected).tolist(),
                primary_integral=float(scores[0]@np.diff(edges)),
                total_integral=float(scores[1]@np.diff(edges)),
                remap='right-endpoint beam slabs, analytic projected-cell AB overlaps, cm')


def command(args,geometry,folder):
    base=ROOT/'verification/figure9/eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S/run_manifest.json'
    cmd=json.loads(base.read_text())['command']
    cmd[0]=str(args.binary.resolve());cmd[1]=str(args.nx)
    if args.material=='bone':
        bone_base=ROOT/'verification/figure9/eq112_113_weak_reference_secondary/centered_fd_bone230/fluka_stopping/angle11/full/run_manifest.json'
        bone_cmd=json.loads(bone_base.read_text())['command']
        # Reuse only material tables, never the centered-FD angular override.
        for flag in ('--material','--data','--secondary-data','--stopping-table'):
            cmd[cmd.index(flag)+1]=bone_cmd[bone_cmd.index(flag)+1]
    updates={'--ny':args.ny,'--nz':args.nz,'--nmu':args.angles,'--nom':args.angles,
             '--ng':args.ng,'--time':geometry.march_length,'--lx':geometry.march_length,
             '--ly':args.ly,'--lz':args.lz,'--energy':args.energy,
             '--sigma-yz':1e-6 if getattr(args,'point_source',False) else getattr(args,'sigma_yz',0.3),
             '--output-dir':folder.resolve()}
    for flag,value in updates.items(): cmd[cmd.index(flag)+1]=str(value)
    if getattr(args,'point_source',False): cmd+=['--discrete-angle-delta']
    if args.primary_only: cmd+=['--primary-only']
    return cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=DEFAULT_BINARY)
    p.add_argument('--output',type=Path,default=HERE/'results/cuda')
    p.add_argument('--incidence',choices=['both','radial','tilted'],default='both')
    p.add_argument('--radius',type=float,default=20)
    p.add_argument('--source-angle-deg',type=float,default=10)
    p.add_argument('--tilt-deg',type=float,default=-5)
    p.add_argument('--energy',type=float,default=230)
    p.add_argument('--sigma-yz',type=float,default=0.3,help='Gaussian transverse sigma in cm, matching the cuboid beam')
    p.add_argument('--point-source',action='store_true',help='Reproduce the earlier spatial point source')
    p.add_argument('--material',choices=['water','bone'],default='water')
    p.add_argument('--nx',type=int,default=2000)
    p.add_argument('--ny',type=int,default=32)
    p.add_argument('--nz',type=int,default=32)
    p.add_argument('--ly',type=float,default=8,help='Full local y width in cm (default: -4 to 4 cm)')
    p.add_argument('--lz',type=float,default=8,help='Full local z width in cm (default: -4 to 4 cm)')
    p.add_argument('--ng',type=int,default=500)
    p.add_argument('--angles',type=int,default=11)
    p.add_argument('--primary-only',action='store_true')
    p.add_argument('--sigma101',type=Path,help='Primary removal rates in cm^-1')
    p.add_argument('--joint-birth',type=Path,help='Matched grid projection of the ICODE 101 birth kernel')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--preview',action='store_true',help='Label these results as a grid preview')
    args=p.parse_args()
    if min(args.nx,args.ny,args.nz,args.ng,args.angles)<=0 or not args.angles%2:
        p.error('positive counts required and angular count must be odd')
    if args.point_source and (args.ny%2 or args.nz%2):
        p.error('the point-source option requires a centered transverse node (even Ny/Nz)')
    if not np.all(np.isfinite([args.ly,args.lz])) or min(args.ly,args.lz)<=0:
        p.error('ly/lz must be finite positive widths in cm')
    if not np.isfinite(args.sigma_yz) or args.sigma_yz<=0:
        p.error('sigma-yz must be finite and positive')
    if (args.sigma101 is None) != (args.joint_birth is None) or (args.sigma101 and args.primary_only):
        p.error('sigma101 and joint-birth must be used together in a coupled run')
    options = {}
    if args.sigma101:
        options = {'BFPN_WATER230_PRIMARY_SIGMA101': str(args.sigma101.resolve(strict=True)),
                   'BFPN_JOINT_BIRTH_SOURCE': str(args.joint_birth.resolve(strict=True))}
    cases=['radial','tilted'] if args.incidence=='both' else [args.incidence]
    for case in cases:
        geometry=SphereGeometry(args.radius,args.source_angle_deg,0 if case=='radial' else args.tilt_deg)
        folder=args.output/case
        cmd=command(args,geometry,folder)
        source=dict(spatial='point' if args.point_source else 'gaussian',
                    sigma_yz_cm=1e-6 if args.point_source else args.sigma_yz,
                    sigma_energy_MeV=float(cmd[cmd.index('--sigma-e')+1]),
                    angular='discrete delta' if args.point_source else 'cuboid sampled Gaussian, sigma=1e-6',
                    entrance='C reference plane; deferred incident rays enter at the curved surface')
        env=dict({k:v for k,v in os.environ.items() if not options or not k.startswith('BFPN_')},
                 BFPN_SPHERE_RADIUS=str(geometry.radius),
                 BFPN_SPHERE_SOURCE_DEG=str(geometry.source_angle_deg),BFPN_SPHERE_TILT_DEG=str(geometry.tilt_deg),
                 OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
        env.update(options)
        # The existing application uses local NVIDIA wheel runtime libraries.
        libdirs=sorted((ROOT/'verification/figure9/venv/lib').glob('python*/site-packages/nvidia/*/lib'))
        env['LD_LIBRARY_PATH']=':'.join([*(str(d) for d in libdirs),env.get('LD_LIBRARY_PATH','')])
        if args.dry_run:
            print(json.dumps(dict(geometry=geometry.metadata(),source=source,command=cmd,physics_environment=options),indent=2));continue
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'geometry.json').write_text(json.dumps(geometry.metadata(),indent=2)+'\n')
        inputs=[Path(cmd[cmd.index('--stopping-table')+1]),*map(Path,options.values())]
        for flag in ('--data','--secondary-data'):
            inputs.extend(p for p in Path(cmd[cmd.index(flag)+1]).glob('*.txt') if p.name!='README.txt')
        manifest=dict(command=cmd,geometry=geometry.metadata(),source=source,status='running',material=args.material,preview=args.preview,
                      runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      scoring_sha256=hashlib.sha256((ROOT/'docs/projected_boltzmann/solver/spherical_scoring.py').read_bytes()).hexdigest(),
                      binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                      inputs_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                      environment={k:v for k,v in env.items() if k.startswith('BFPN_')})
        (folder/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        with (folder/'run.log').open('w') as log:
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        manifest['returncode']=result.returncode
        manifest['status']='solver_finished' if result.returncode==0 else 'failed'
        (folder/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        result.check_returncode()
        manifest['verification']=remap(folder,geometry,args.nx,args.nx,args.ly/args.ny)
        manifest['status']='complete'
        (folder/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(folder,flush=True)

if __name__=='__main__':main()
