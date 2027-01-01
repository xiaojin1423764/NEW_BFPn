"""Capture matched transverse position, direction and energy at primary crossing planes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np

from audit_cuboid_primary_crossings import ROOT, WORK as PARENT, FLUKA, call, read

WORK=ROOT/'results/cuboid-primary-phase-20261227'
PLANES={'water230': (6.,20.,28.), 'bone230': (3.76,12.52,17.54)}
SEEDS=(1305141,2305141)
N=100000


def fluka(case,seed):
    out=WORK/case/f'fluka-{seed}';out.mkdir(parents=True,exist_ok=True)
    if case=='water230':
        p=ROOT/'primary_history_attribution/n200000_s1231307'
        deck=(p/'attribution.inp').read_text()
        src=(p.parent/'attribution.f').read_text()
    else:
        p=PARENT/case/f'fluka-{seed}'
        deck=(p/'audit.inp').read_text()
        src=(p/'audit.f').read_text()
    deck=re.sub(r'(?m)^RANDOMIZ.+$',f'RANDOMIZ         1.0{seed:10d}',deck)
    deck=re.sub(r'(?m)^START.+$',f'START     {N:10.1f}',deck)
    src=src.replace("     &    'prior_elastic100,prior_inelastic101,prior_delta103'", "     &    'prior_elastic100,prior_inelastic101,prior_delta103,' //\n     &    'lateral1_cm,lateral2_cm,cos_lateral1,cos_lateral2'")
    old='     &                      LTRACK,JTRACK,MREG,NEWREG,N100,N101,N103\n 100           FORMAT(I10,\',\',I3,4(\',\',ES20.12),7(\',\',I6))'
    new="""     &                      LTRACK,JTRACK,MREG,NEWREG,N100,N101,N103,
     &                      XSCO,YSCO,CXTRCK,CYTRCK
 100           FORMAT(I10,',',I3,4(',',ES20.12),7(',',I6),
     &                4(',',ES20.12))"""
    assert src.count(old)==1;src=src.replace(old,new)
    (out/'audit.inp').write_text(deck); (out/'audit.f').write_text(src)
    env=dict(os.environ,FLUPRO=str(FLUKA),PATH=str(FLUKA/'bin')+os.pathsep+os.environ['PATH'])
    for name,args in [('compile',['fff','audit.f']),('link',['lfluka','-o','scorer','audit.o']),
                      ('run',['rfluka','-e',str(out/'scorer'),'-M','1','audit'])]:
        call([str(FLUKA/'bin'/args[0]),*args[1:]],out,name,env)
    assert len(read(out/'audit001_HISTORY.csv'))==N
    (out/'complete').touch()
    print('FLUKA complete',case,seed,flush=True)


def gpu():
    build=WORK/'gpu-build';build.mkdir(parents=True,exist_ok=True)
    source=build/'source'
    if not source.exists(): shutil.copytree(PARENT/'gpu-build/source',source)
    active=source/'src/bfpm_solver.cu';s=(PARENT/'gpu-build/source/src/bfpm_solver.cu').read_text()
    anchor='            auto spectrum=ledgerMoments(d_F.data()'
    assert s.count(anchor)==1
    addition='''            if (std::getenv("BFPN_DUMP_PRIMARY_PHASE")) {
                static const auto dump_steps = [] {
                    std::istringstream input(std::getenv("BFPN_DUMP_PRIMARY_PHASE"));
                    std::vector<int> steps; int k;
                    while (input >> k) steps.push_back(k);
                    return steps;
                }();
                if (std::find(dump_steps.begin(),dump_steps.end(),step+1)!=dump_steps.end()) {
                    std::vector<double> data(static_cast<size_t>(grid.Ng)*(grid.Ny+1)*(grid.Nz+1)*grid.Nmu*grid.Nom);
                    d_F.copyToHost(data.data(),data.size());
                    std::ofstream dump("primary_phase_step" + std::to_string(step+1) + ".bin",std::ios::binary);
                    dump.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(double));
                    if(!dump) throw std::runtime_error("cannot write primary phase checkpoint");
                }
            }
'''
    active.write_text(s.replace(anchor,addition+anchor))
    call(['cmake','-S',str(ROOT),'-B',str(build/'build'),f'-DSOURCE={source}',
          '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
          '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],build,'configure')
    call(['cmake','--build',str(build/'build'),'--target','bfp_full_metric_solver','-j','6'],build,'build')
    for case,planes in PLANES.items():
        src=PARENT/case/'gpu';out=WORK/case/'gpu';out.mkdir(parents=True,exist_ok=True)
        cfg=json.loads((src/'run_manifest.json').read_text()); cmd=cfg['command']; opts=cfg['environment']
        cmd[0]=str(build/'build/bfp_full_metric_solver');cmd[cmd.index('--output-dir')+1]=str(out)
        cmd[cmd.index('--time')+1]=str(max(planes)); opts['BFPN_DUMP_PRIMARY_PHASE']=' '.join(str(round(x/.02)) for x in planes)
        (out/'run_manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
        env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')};env.update(opts)
        call(['stdbuf','-oL',*cmd],out,'run',env)
        a,b=[np.loadtxt(d/'idd_output.txt') for d in (out,src)];np.testing.assert_array_equal(a,b[:len(a)])
        a,b=[read(d/'primary_crossing_spectrum.csv') for d in (out,src)];np.testing.assert_array_equal(a,b[:len(a)])
        (out/'complete').touch();print('GPU complete',case,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=('fluka','gpu'));a=p.parse_args()
    if a.task=='gpu':gpu()
    else:
        with ThreadPoolExecutor(4) as pool:
            jobs=[pool.submit(fluka,c,s) for c in PLANES for s in SEEDS]
            for job in jobs:job.result()


if __name__=='__main__':main()
