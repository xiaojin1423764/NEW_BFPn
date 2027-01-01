"""Measure original-primary crossings and account for GPU number loss, without changing transport physics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'results/cuboid-primary-crossings-20261227'
MATERIALS = ROOT / 'results/sigma101-material-cases-20261217'
ARCHIVE = dict(water230=ROOT/'results/water230-full-sigma101-20261227/angle11/gpu',
               water100=ROOT/'results/water100-paper-T-20261227/angle11/gpu',
               bone100=MATERIALS/'bone100/angle11/full', bone230=MATERIALS/'bone230/angle11/full')
PLANES = dict(water230=(6,20,28,30,31,32,32.4,32.56,32.7,32.9,33.2,34),
              water100=(1.4,4.64,6.5,6.98,7.2,7.44,7.52,7.56,7.6,7.64,7.7,8.1),
              bone100=(.88,2.9,4.06,4.36,4.5,4.64,4.7,4.74,4.76,4.78,4.84,5.18),
              bone230=(3.76,12.52,17.54,18.8,19.42,20.04,20.3,20.4,20.48,20.62,20.8,21.3))
SEEDS=(1305141,2305141)
N=100000
FLUKA=Path('/home/xiaojin/Downloads/fluka4-5.2')


def call(args, out, name, env=None):
    with (out/f'{name}.log').open('w') as log:
        subprocess.run(args, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def build():
    out=WORK/'gpu-build'; out.mkdir(exist_ok=True)
    source=out/'source'
    if not source.exists():
        shutil.copytree(MATERIALS/'source',source)
    file=source/'src/bfpm_solver.cu'
    s=(MATERIALS/'source/src/bfpm_solver.cu').read_text()
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    replace('} else if (!phys.primary_only) {\n            stepCoupled(',
            '} else if (!phys.primary_only || std::getenv("BFPN_NUMBER_AUDIT")) {\n            stepCoupled(')
    replace('    save_primary_endpoint();\n    primary_energy();\n    secondary_energy();\n    // T and A', '''    if (std::getenv("BFPN_NUMBER_AUDIT")) {
        if (!phys.primary_only || jump_enabled || !centered_q1_source) throw std::runtime_error("Invalid primary audit mode");
        primary_energy();
        transport_angle_transport(d_F.data(), d_f_F.data(), stream_primary[0]);
        primary_energy();
        return;
    }
    save_primary_endpoint();
    primary_energy();
    secondary_energy();
    // T and A''')
    replace('const int capture_steps[] = {300,1000,1400,1500,1550,1600,1620,1628,1635,1645,1660,1700};', '''std::vector<int> capture_steps = {300,1000,1400,1500,1550,1600,1620,1628,1635,1645,1660,1700};
        if (std::getenv("BFPN_NUMBER_AUDIT")) {
            static const auto audit_steps = [] {
                std::istringstream input(std::getenv("BFPN_NUMBER_AUDIT"));
                std::vector<int> values; int k;
                while (input >> k) values.push_back(k);
                return values;
            }();
            capture_steps.insert(capture_steps.end(), audit_steps.begin(), audit_steps.end());
        }''')
    s=s.replace('std::begin(capture_steps)','capture_steps.begin()').replace('std::end(capture_steps)','capture_steps.end()')
    i,j=s.index('__global__ void ledgerMomentKernel('),s.index('__global__ void strictEnergyDepositionLaneKernel(')
    block=s[i:j]
    for a,b in [('sum[7]={0,0,0,0,0,0,0}','sum[10]={}'),('buf[7*256]','buf[10*256]'),('j<7','j<10'),('ng*7','ng*10'),('7*g','10*g'),('out(7,0.)','out(10,0.)')]:
        assert a in block
        block=block.replace(a,b)
    block=block.replace('   if(source)sum[5]', '''   sum[7]-=w*h*op.x;
   sum[8]+=w*h*max(sig[g],0.)*scale*cur.x;
   sum[9]-=w*h*stop.x;
   if(source)sum[5]''')
    s=s[:i]+block+s[j:]
    s=s.replace('spectrum[7*g','spectrum[10*g')
    replace('    double residual=new_m[0]', '''    if (std::getenv("BFPN_NUMBER_AUDIT")) {
        static std::ofstream numbers("cn_number_ledger.csv");
        if (ledger_call==0) numbers<<"call,number_old,number_new,inelastic,stopping,straggling_boundary\\n";
        auto integrated=[&](int k){return dt*.5*(old_m[k]+new_m[k]);};
        numbers<<std::setprecision(17)<<ledger_call<<','<<old_m[6]<<','<<new_m[6]<<','
               <<integrated(8)<<','<<integrated(9)<<','<<integrated(7)-integrated(8)-integrated(9)<<'\\n';
    }
    double residual=new_m[0]''')
    for k in ('before','t1','angle','t2'):
        replace(f'double ledger_{k}=ledger_current();',f'auto ledger_{k}=ledger_current();')
    replace('phys.strict_t_noflux_boundary,false,stream)[0];','phys.strict_t_noflux_boundary,false,stream);')
    replace("<<ledger_before<<','<<ledger_t1<<','<<ledger_angle<<','<<ledger_t2<<'\\n';",'''<<ledger_before[0]<<','<<ledger_t1[0]<<','<<ledger_angle[0]<<','<<ledger_t2[0]<<'\\n';
        if (std::getenv("BFPN_NUMBER_AUDIT")) {
            static std::ofstream numbers("transport_number_ledger.csv");
            if (stage_call==1) numbers<<"step,before,after_transverse1,after_angle,after_transverse2\\n";
            numbers<<std::setprecision(17)<<stage_call<<','<<ledger_before[6]<<','<<ledger_t1[6]
               <<','<<ledger_angle[6]<<','<<ledger_t2[6]<<'\\n';
        }''')
    file.write_text('#include <sstream>\n'+s)
    call(['cmake','-S',str(ROOT),'-B',str(out/'build'),f'-DSOURCE={source}',
          '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
          '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],out,'configure')
    call(['cmake','--build',str(out/'build'),'--target','bfp_full_metric_solver','-j','6'],out,'build')
    return out/'build/bfp_full_metric_solver'


def read(file):
    return np.genfromtxt(file,delimiter=',',names=True)


def gpu(case, binary):
    out=WORK/case/'gpu';out.mkdir(parents=True,exist_ok=True)
    config=json.loads((ARCHIVE[case]/'run_manifest.json').read_text())
    cmd=config['command'].copy();cmd[0]=str(binary)
    assert '--straggling-table' not in cmd and '--eq15-straggling' in cmd
    cmd[cmd.index('--output-dir')+1]=str(out)
    cmd[cmd.index('--time')+1]=str(max(6,max(PLANES[case])))
    cmd=[x for x in cmd if x!='--save-energy-moments']+['--primary-only']
    options=config['environment'].copy()
    assert not options.get('BFPN_PRIMARY_ELASTIC_JUMP')
    options.pop('BFPN_JOINT_BIRTH_SOURCE',None)
    options['BFPN_NUMBER_AUDIT']=' '.join(str(round(x/.02)) for x in PLANES[case])
    env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')};env.update(options)
    (out/'run_manifest.json').write_text(json.dumps(dict(command=cmd,environment=options,archive=str(ARCHIVE[case])),indent=2)+'\n')
    call(['stdbuf','-oL',*cmd],out,'run',env)
    for name in ('stopping_faces_audit.csv','straggling_audit.csv','sigma101_coefficients.csv'):
        # Unused secondary/source entries can differ in a primary-only run. Compare the primary inputs.
        g,r=[read(d/name) for d in (out,ARCHIVE[case])]
        fields=[f for f in g.dtype.names if f in ('location','index','energy_MeV','group','E_mid') or f.startswith('primary')]
        for f in fields:
            np.testing.assert_array_equal(g[f],r[f],err_msg=name+' '+f)
    g,r=[read(d/'primary_crossing_spectrum.csv') for d in (out,ARCHIVE[case])]
    for z in np.unique(r['depth_cm']):
        if z>max(6,max(PLANES[case]))+1e-10: continue
        for f in ('number_current','energy_current'):
            np.testing.assert_allclose(g[f][g['depth_cm']==z],r[f][r['depth_cm']==z],rtol=1e-10,atol=3e-13,err_msg=f'{case} {z} {f}')
    for name in ('idd_output.txt','idd_angle_102a_output.txt'):
        g,r=[np.loadtxt(d/name) for d in (out,ARCHIVE[case])]
        np.testing.assert_allclose(g,r[:len(g)],rtol=2e-11,atol=2e-11,err_msg=f'{case} {name}')
    (out/'validated').touch()
    print(f'GPU validated {case}',flush=True)


def fluka(case, seed):
    out=WORK/case/f'fluka-{seed}';out.mkdir(parents=True,exist_ok=True)
    planes=PLANES[case]
    src=(ROOT/'primary_history_attribution/attribution.f').read_text()
    records=[f'{d:.2f}D0' for d in planes]
    cards='      DATA DEPTH /'+','.join(records[:5])+',\n     & '+','.join(records[5:10])+',\n     & '+','.join(records[10:])+'/'
    src,n=re.subn(r'      DATA DEPTH /[^/]+/',lambda _:cards,src); assert n==1
    (out/'audit.f').write_text(src)
    key=re.sub(r'(\D)(\d)',r'\1_\2',case)
    orig=ROOT.parents[2]/f'BFPn_GPU/fluka_inputs/paper_homogeneous/{key}/paper_{key}.inp'
    s=orig.read_text();edges=(0.,*planes,40.)
    boxes=[f'RPP s{i:03} -4 4 -4 4 {a:.8f} {b:.8f}' for i,(a,b) in enumerate(zip(edges[:-1],edges[1:]),1)]
    regions=[f'r{i:03}      5 +s{i:03}' for i in range(1,14)]
    s=s.replace('RPP target -4 4 -4 4 0.0 40','RPP target -4 4 -4 4 0.0 40\n'+'\n'.join(boxes))
    s=re.sub(r'(?m)^regTarg.+$',lambda _:'\n'.join(regions),s)
    mat='PWATER' if case.startswith('water') else 'PBONE'
    s=re.sub(r'(?m)^ASSIGNMAT +'+mat+r' +regTarg$',f'ASSIGNMAT {mat:>10}      r001      r013       1.0',s)
    s='\n'.join(l for l in s.splitlines() if not l.startswith(('USRBIN','AUXSCORE')))+'\n'
    s=re.sub(r'(?m)^RANDOMIZ.+$',f'RANDOMIZ         1.0{seed:10d}',s)
    s=re.sub(r'(?m)^START.+$',f'USERDUMP       100.0      49.0       0.0       1.0\nSTART     {N:10.1f}',s)
    (out/'audit.inp').write_text(s)
    env=dict(os.environ,FLUPRO=str(FLUKA),PATH=str(FLUKA/'bin')+os.pathsep+os.environ['PATH'])
    for name,a in [('compile',['fff','audit.f']),('link',['lfluka','-o','scorer','audit.o']),('run',['rfluka','-e',str(out/'scorer'),'-M','1','audit'])]:
        call([str(FLUKA/'bin'/a[0]),*a[1:]],out,name,env)
    assert 'Total CPU time used to follow all primary particles' in (out/'audit001.out').read_text()
    assert len(read(out/'audit001_HISTORY.csv'))==N
    (out/'validated').touch()
    print(f'FLUKA validated {case} {seed}',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=('fluka','gpu'));a=ap.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if a.task=='fluka':
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(fluka,c,s) for c in PLANES if c!='water230' for s in SEEDS]
            for job in jobs:job.result()
    else:
        binary=build()
        for c in ('water100','bone100','bone230','water230'):gpu(c,binary)


if __name__=='__main__':main()
