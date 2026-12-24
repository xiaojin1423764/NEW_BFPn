#!/usr/bin/env python3
"""Independent FLUKA sphere reference and AB-depth dose comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'docs/projected_boltzmann/solver'))
from spherical_geometry import SphereGeometry

FLUKA=Path('/home/xiaojin/Downloads/fluka4-5.2')
CHANNELS={51:'total',52:'beam_primary',53:'all_protons'}
MATERIALS={
    'water': ('PWATER', 1.0, [
        'MATERIAL,0,0,1,0,0,0,PWATER',
        'COMPOUND,-0.1111,HYDROGEN,-0.8889,OXYGEN,0,0,PWATER']),
    'bone': ('PBONE', 1.757, [
        'MATERIAL,15,0,2.2,0,0,0,PHOSPHO',
        'MATERIAL,16,0,2.0,0,0,0,SULFUR',
        'MATERIAL,0,0,1.757,0,0,0,PBONE',
        'COMPOUND,-0.042,HYDROGEN,-0.194,CARBON,-0.04,NITROGEN,PBONE',
        'COMPOUND,-0.425,OXYGEN,-0.001,SODIUM,-0.002,MAGNESIU,PBONE',
        'COMPOUND,-0.092,PHOSPHO,-0.003,SULFUR,-0.201,CALCIUM,PBONE']),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2)+'\n')


def make_input(geometry,energy,sigma_energy,histories,seed,bins,sigma_yz=0.0,material='water'):
    r=geometry.radius
    material_name, density, material_cards = MATERIALS[material]
    if not np.isfinite(sigma_yz) or sigma_yz<0:
        raise ValueError('sigma_yz must be finite and nonnegative')
    # FLUKA (x,y,z) = laboratory (Y,Z,X); its z is the AB axis.
    inset=-1e-6 if sigma_yz>0 else 1e-6
    position=geometry.source+inset*geometry.direction
    x,y,z=position[[1,2,0]]
    ux,uy,uz=geometry.direction[[1,2,0]]
    if uz<=0: raise ValueError('This reference requires a positive laboratory X beam direction')
    mass=938.2720813
    momentum=np.sqrt(energy*(energy+2*mass))
    beta=momentum/(energy+mass)
    fwhm_p=2*np.sqrt(2*np.log(2))*sigma_energy/beta/1000
    fwhm_yz=2*np.sqrt(2*np.log(2))*sigma_yz
    # BEAM widths are signed FWHMs. For a rotated finite-width beam, FLUKA
    # requires BEAMAXES and BEAMPOS direction cosines in that beam frame.
    beam_cards=[f'BEAM,{-energy/1000:.16g},{-fwhm_p:.16g},0,{-fwhm_yz:.16g},{-fwhm_yz:.16g},1,PROTON']
    if sigma_yz>0:
        ex=geometry.rotation[:,1][[1,2,0]]
        beam_cards.extend([
            'BEAMAXES,'+','.join(f'{v:.16g}' for v in [*ex,ux,uy,uz]),
            f'BEAMPOS,{x:.16g},{y:.16g},{z:.16g},0,0,0'])
        regions=['END','regBH     5 -world','regVac    5 +world -target','regTarg   5 +target','END','GEOEND']
        assignments=[f'ASSIGNMAT,{material_name},regTarg','ASSIGNMAT,VACUUM,regVac','ASSIGNMAT,BLCKHOLE,regBH']
    else:
        beam_cards.append(f'BEAMPOS,{x:.16g},{y:.16g},{z:.16g},{ux:.16g},{uy:.16g},0')
        regions=['END','regBH     5 +world -target','regTarg   5 +target','END','GEOEND']
        assignments=[f'ASSIGNMAT,{material_name},regTarg','ASSIGNMAT,BLCKHOLE,regBH']
    lines=[
        '* Independent sphere reference; lengths cm, kinetic energy GeV.',
        '* FLUKA x=lab Y, y=lab Z, z=lab X. Report AB depth z+R.',
        'TITLE',f'{material.title()} sphere R={r:g} cm E={energy:g} MeV tilt={geometry.tilt_deg:g} deg',
        'FREE','DEFAULTS,0,0,0,0,0,0,HADROTHE',
        *beam_cards,
        'GEOBEGIN,0,0,0,0,0,0,COMBNAME',
        '  0 0          Sphere with incident beam',
        f'SPH world 0 0 0 {5*r:.16g}',f'SPH target 0 0 0 {r:.16g}',
        *regions,
        *material_cards,
        *assignments,
        '* USRBIN uses full Cartesian bin volume; multiply by (2R)^2 and 1000 for MeV cm2/g.',
    ]
    for unit,name in CHANNELS.items():
        detector={51:'DoseTot',52:'DosePrim',53:'DoseProt'}[unit]
        lines.extend([f'USRBIN,10,DOSE,{-unit},{r:.16g},{r:.16g},{r:.16g},{detector}',
                      f'USRBIN,{-r:.16g},{-r:.16g},{-r:.16g},1,1,{bins},&'])
        if unit!=51:
            particle='BEAMPART' if unit==52 else 'PROTON'
            lines.append(f'AUXSCORE,USRBIN,{particle},0,{detector},{detector}')
    lines.extend([f'RANDOMIZ,1,{seed}',f'START,{histories}','STOP'])
    return '\n'.join(lines)+'\n',dict(
        source_inset_cm=inset,fluka_source_cm=[float(x),float(y),float(z)],
        fluka_direction=[float(ux),float(uy),float(uz)],
        spatial='gaussian' if sigma_yz>0 else 'point',sigma_yz_cm=sigma_yz,
        transverse_FWHM_cm=float(fwhm_yz),angular_divergence_mrad=0,
        exterior='vacuum to world boundary, then blackhole' if sigma_yz>0 else 'blackhole',
        energy_MeV=energy,nominal_sigma_energy_MeV=sigma_energy,
        momentum_FWHM_GeV_c=float(fwhm_p),
        energy_sampling='FLUKA Gaussian momentum; width matches sigma_E through dE/dp=beta. Not an exact Gaussian in kinetic energy.')


def parse_lis(path,radius):
    lines=path.read_text().splitlines()
    axes={}
    for i,line in enumerate(lines):
        match=re.search(r'([XYZ]) coordinate: from\s+([-+0-9.E]+) to\s+([-+0-9.E]+) cm,\s+(\d+) bins',line)
        if match: axes[match[1]]=(float(match[2]),float(match[3]),int(match[4]))
        if 'Data follow in a matrix' in line:
            start=i+1;break
    else:raise ValueError(f'No USRBIN matrix in {path}')
    if set(axes)!={'X','Y','Z'} or axes['X'][2]!=1 or axes['Y'][2]!=1:
        raise ValueError('Expected 1x1xN AB-depth bins')
    tokens=lambda text:[float(v.replace('D','E')) for v in re.findall(r'[-+]?\d+\.\d+[ED][-+]?\d+',text)]
    n=axes['Z'][2]
    split=next(i for i in range(start,len(lines)) if 'Percentage errors follow' in lines[i])
    values=np.asarray(tokens('\n'.join(lines[start:split]))[:n])
    errors=np.asarray(tokens('\n'.join(lines[split+1:]))[:n])
    if len(values)!=n or len(errors)!=n:raise ValueError('Incomplete USRBIN data or statistics')
    lo,hi,n=axes['Z'];depth=lo+(np.arange(n)+.5)*(hi-lo)/n+radius
    area=(axes['X'][1]-axes['X'][0])*(axes['Y'][1]-axes['Y'][0])
    return np.column_stack((depth,values*area*1000,errors))


def run_case(case,args,*,geometry=None,seed=None):
    if geometry is None:
        geometry=SphereGeometry(args.radius,10,0 if case=='radial' else -5)
    if seed is None:
        seed=args.seed+(0 if case=='radial' else 10000)
    folder=(args.output/case).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    text,beam=make_input(geometry,args.energy,args.sigma_energy,args.histories,
                         seed,args.bins,args.sigma_yz,args.material)
    (folder/'sphere.inp').write_text(text)
    command=[str(args.fluka/'bin/rfluka'),'-e',str(args.fluka/'bin/fluka'),'-M',str(args.cycles),'sphere']
    env=dict(os.environ,FLUPRO=str(args.fluka))
    manifest=dict(status='running',geometry=geometry.metadata(),beam=beam,
        histories_per_cycle=args.histories,cycles=args.cycles,total_histories=args.histories*args.cycles,
        seed=seed,bins=args.bins,
        material=args.material,fluka_material=MATERIALS[args.material][0],
        density_g_per_cm3=MATERIALS[args.material][1],material_cards=MATERIALS[args.material][2],
        input_sha256=digest(folder/'sphere.inp'),binary_sha256=digest(args.fluka/'bin/fluka'),
        runner_sha256=digest(__file__),fluka_version=(args.fluka/'Version.tag').read_text(),command=command)
    write(folder/'run_manifest.json',manifest)
    start=time.monotonic();print('FLUKA start',case,flush=True)
    with (folder/'run.log').open('w') as log:
        done=subprocess.run(command,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT)
    manifest['returncode']=done.returncode
    if done.returncode: manifest['status']='failed'
    write(folder/'run_manifest.json',manifest)
    done.check_returncode()
    outputs=sorted(folder.glob('sphere[0-9][0-9][0-9].out'))
    if len(outputs)!=args.cycles:raise RuntimeError(f'{case}: missing cycle logs')
    for path in outputs:
        text=path.read_text(errors='replace')
        if 'End of FLUKA' not in text:raise RuntimeError(f'Incomplete FLUKA cycle: {path}')
        number=re.search(r'Total number of primaries run:\s*(\d+)',text)
        if not number or int(number[1])!=args.histories:raise RuntimeError('FLUKA history count mismatch')
    for unit,name in CHANNELS.items():
        files=sorted(folder.glob(f'sphere[0-9][0-9][0-9]_fort.{unit}'))
        if len(files)!=args.cycles:raise RuntimeError(f'Missing fort.{unit}')
        bnn=folder/f'{name}.bnn';lis=folder/f'{name}.lis'
        with (folder/f'process_{unit}.log').open('w') as log:
            subprocess.run([str(args.fluka/'bin/usbsuw')],input='\n'.join(map(str,files))+f'\n\n{bnn}\n',
                text=True,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([str(args.fluka/'bin/usbrea')],input=f'{bnn}\n{lis}\n',
                text=True,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        data=parse_lis(lis,geometry.radius)
        if not np.isfinite(data).all() or data[:,1].min()<-1e-12:raise RuntimeError('Invalid FLUKA scores')
        np.savetxt(folder/f'idd_{name}.csv',data,delimiter=',',header='AB_depth_cm,MeV_cm2_per_g_per_primary,relative_SE_percent')
    manifest.update(status='complete',seconds=time.monotonic()-start,
        output_sha256={p.name:digest(p) for p in folder.glob('idd_*.csv')})
    write(folder/'run_manifest.json',manifest)
    print('FLUKA finish',case,flush=True)
    return folder


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fluka',type=Path,default=FLUKA)
    p.add_argument('--output',type=Path,default=HERE/'results/fluka-water100-gaussian')
    p.add_argument('--radius',type=float,default=20)
    p.add_argument('--energy',type=float,default=100)
    p.add_argument('--material',choices=tuple(MATERIALS),default='water')
    p.add_argument('--sigma-yz',type=float,default=0.3,help='Transverse Gaussian sigma in cm; 0 reproduces the old point source')
    p.add_argument('--sigma-energy',type=float,default=1)
    p.add_argument('--histories',type=int,default=50000)
    p.add_argument('--cycles',type=int,default=4)
    p.add_argument('--bins',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1231811)
    p.add_argument('--incidence',choices=['both','radial','tilted'],default='both')
    args=p.parse_args()
    args.fluka=args.fluka.resolve()
    args.output=args.output.resolve()
    if min(args.histories,args.cycles,args.bins)<=0: p.error('positive histories, cycles and bins required')
    if not np.isfinite(args.sigma_yz) or args.sigma_yz<0 or not np.isfinite(args.sigma_energy) or args.sigma_energy<0:
        p.error('source sigmas must be finite and nonnegative')
    cases=['radial','tilted'] if args.incidence=='both' else [args.incidence]
    args.output.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda case:run_case(case,args),cases))

if __name__=='__main__':main()
