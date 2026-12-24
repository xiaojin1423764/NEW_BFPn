"""Run a read-only-in-physics refinement of the frozen coupled primary operator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/'results/water230-primary-sigma101-20261216'
WORK = ROOT/'results/water230-sigma101-primary-refinement-20261216'
REFERENCE = ARCHIVE/'angle21/full'
PARENT = ROOT/'results/water230-joint-grid-dose-20261216/angle21/full/run_manifest.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def patch(text):
    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(old)
        text = text.replace(old, new)

    replace('} else if (!phys.primary_only) {\n            stepCoupled(',
            '} else if (!phys.primary_only || std::getenv("BFPN_PRIMARY_REFINEMENT")) {\n            stepCoupled(')
    replace(
        '    save_primary_endpoint();\n    primary_energy();\n    secondary_energy();\n    // T and A',
        '''    if (std::getenv("BFPN_PRIMARY_REFINEMENT")) {
        if (!phys.primary_only || joint_path || !jump_enabled || !centered_q1_source ||
            phys.no_transport || phys.no_angle) {
            throw std::runtime_error("Refinement requires isolated, full-angle primary transport with the original jump");
        }
        primary_energy();
        transport_angle_transport(d_F.data(), d_f_F.data(), stream_primary[0]);
        primary_energy();
        return;
    }
    save_primary_endpoint();
    primary_energy();
    secondary_energy();
    // T and A''')
    i, j = text.index('__global__ void ledgerMomentKernel('), text.index('__global__ void strictEnergyDepositionLaneKernel(')
    ledger = text[i:j]
    for a,b in [('sum[7]={0,0,0,0,0,0,0}', 'sum[10]={}'), ('buf[7*256]', 'buf[10*256]'), ('j<7','j<10'), ('ng*7','ng*10'), ('7*g','10*g'), ('out(7,0.)','out(10,0.)')]:
        ledger = ledger.replace(a,b)
    ledger = ledger.replace('   if(source)sum[5]', '''   sum[7]-=w*h*op.x;                      // all CN number loss
   sum[8]+=w*h*max(sig[g],0.)*scale*cur.x; // local sigma_101 loss
   sum[9]-=w*h*stop.x;                   // advective cutoff flux
   if(source)sum[5]''')
    text = text[:i]+ledger+text[j:]
    replace('spectrum[7*g+6]', 'spectrum[10*g+6]')
    replace('spectrum[7*g]', 'spectrum[10*g]')
    replace('        }\n        double proxy = computeScalarDoseProxy();',
            '            sf.flush();\n        }\n        double proxy = computeScalarDoseProxy();')
    replace('    double residual=new_m[0]', '''    if (std::getenv("BFPN_PRIMARY_REFINEMENT")) {
        static std::ofstream numbers("cn_number_ledger.csv");
        if (ledger_call==0) numbers<<"call,number_old,number_new,loss_total,inelastic,stopping_flux,straggling_boundary\\n";
        auto integrated=[&](int k){return dt*.5*(old_m[k]+new_m[k]);};
        numbers<<std::setprecision(17)<<ledger_call<<','<<old_m[6]<<','<<new_m[6]<<','
               <<integrated(7)<<','<<integrated(8)<<','<<integrated(9)<<','
               <<integrated(7)-integrated(8)-integrated(9)<<'\\n';
    }
    double residual=new_m[0]''')
    replace('        auto ledger_current=[&](){','        auto ledger_state=[&](){')
    replace('phys.strict_t_noflux_boundary,false,stream)[0];','phys.strict_t_noflux_boundary,false,stream);')
    for v in ['before','t1','angle','t2']:
        replace(f'double ledger_{v}=ledger_current();',f'auto ledger_{v}=ledger_state();')
    replace("<<ledger_before<<','<<ledger_t1<<','<<ledger_angle<<','<<ledger_t2<<'\\n';", """<<ledger_before[0]<<','<<ledger_t1[0]<<','<<ledger_angle[0]<<','<<ledger_t2[0]<<'\\n';
        if (std::getenv("BFPN_PRIMARY_REFINEMENT")) {
            static std::ofstream numbers("transport_number_ledger.csv");
            if (stage_call==1) numbers<<"step,number_before,after_transverse1,after_angle,after_transverse2\\n";
            numbers<<std::setprecision(17)<<stage_call<<','<<ledger_before[6]<<','<<ledger_t1[6]
                   <<','<<ledger_angle[6]<<','<<ledger_t2[6]<<'\\n';
        }""")
    return text


def build(manifest):
    WORK.mkdir(exist_ok=True)
    source = WORK/'source'
    for name, checksum in manifest['source_sha256'].items():
        assert sha(ARCHIVE/'source/src'/name) == checksum, name
    shutil.copytree(ARCHIVE/'source', source)
    cu = source/'src/bfpm_solver.cu'
    cu.write_text(patch(cu.read_text()))
    with (WORK/'build.log').open('w') as log:
        for command in (['cmake','-S',str(ROOT),'-B',str(WORK/'build'),f'-DSOURCE={source}',
                         '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                         '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                        ['cmake','--build',str(WORK/'build'),'--target','bfp_full_metric_solver','-j','6']):
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def run(manifest, angle, steps):
    out = WORK/f'angle{angle}_steps{steps}'
    out.mkdir()
    cmd = manifest['command'].copy()
    cmd[0] = str(WORK/'build/bfp_full_metric_solver')
    for flag, value in [('--nmu',angle),('--nom',angle),('--time',steps*.02),('--output-dir',out)]:
        cmd[cmd.index(flag)+1] = str(value)
    cmd += ['--primary-only']
    # Keep --secondary-data for the old loss table's metadata. Do not load/use a birth tensor.
    options = dict(manifest['environment'])
    options.pop('BFPN_JOINT_BIRTH_SOURCE')
    options['BFPN_PRIMARY_REFINEMENT'] = '1'
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(options)
    assert sha(PARENT) == manifest['reference_manifest_sha256']
    parent = json.loads(PARENT.read_text())
    inputs = {**manifest['frozen_inputs_sha256'],
              options['BFPN_WATER230_PRIMARY_SIGMA101']: manifest['event_rate_sha256'],
              options['BFPN_PRIMARY_ELASTIC_JUMP']: parent['elastic_table_sha256']}
    for path, expected in inputs.items():
        assert sha(path) == expected, path
    (out/'run_manifest.json').write_text(json.dumps(dict(command=cmd, environment=options,
        inputs_sha256=inputs, steps=steps, angle=angle, binary_sha256=sha(cmd[0]),
        source_sha256=sha(WORK/'source/src/bfpm_solver.cu'),
        reference_manifest_sha256=sha(REFERENCE/'run_manifest.json')),indent=2)+'\n')
    t = time.monotonic()
    with (out/'run.log').open('w') as log:
        p = subprocess.run(['stdbuf','-oL',*cmd],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    status = dict(returncode=p.returncode, seconds=time.monotonic()-t)
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    p.check_returncode()
    if angle == 21:
        regression(out, steps)


def regression(out, steps):
    status = json.loads((out/'status.json').read_text())
    assert status['returncode'] == 0
    for filename in ('stopping_faces_audit.csv','straggling_audit.csv','sigma101_coefficients.csv'):
        assert sha(out/filename) == sha(REFERENCE/filename), filename
    for filename in ('idd_output.txt','idd_angle_102a_output.txt','primary_elastic_energy_ledger.csv',
                     'primary_crossing_spectrum.csv'):
        if filename=='primary_crossing_spectrum.csv' and steps<300:
            continue
        csv = filename.endswith('.csv')
        args = dict(delimiter=',',skiprows=1) if csv else {}
        got, ref = [np.loadtxt(path/filename, **args) for path in (out,REFERENCE)]
        np.testing.assert_allclose(got,ref[:len(got)],rtol=3e-11,atol=2e-13,err_msg=filename)
    status['primary_regression_passed'] = True
    (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    p.add_argument('--run',nargs=2,action='append',metavar=('ANGLE','STEPS'),type=int,default=[])
    args = p.parse_args()
    manifest=json.loads((REFERENCE/'run_manifest.json').read_text())
    if args.build:
        build(manifest)
    for angle, steps in args.run:
        if not (3 <= angle <= 31 and angle%2 and 1 <= steps <= 2000):
            p.error('use odd angle counts <=31 and steps in 1..2000')
        run(manifest,angle,steps)


if __name__ == '__main__':
    main()
