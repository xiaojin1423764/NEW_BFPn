#!/usr/bin/env python3
"""Run locked paper-T cuboid cases at angle 21 with only primary elastic jump enabled."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np

from verify_cuboid_baseline import LOCK, ROOT, read_json, resolve, sha256, verify

OUT = ROOT / 'results/material-baseline-jump-angle21-20261229'
EXTERNAL = ROOT.parents[2] / 'BFPn_GPU'
CASES = ('water100', 'water230', 'bone100', 'bone230')
MATERIAL_OUT = ROOT / 'results/material-baseline-jump-20261228'
WATER230_OUT = ROOT / 'results/water230-locked-baseline-jump-20261228'
BONE_BIN = MATERIAL_OUT / 'build/bfp_full_metric_solver'
WATER_JUMP = ROOT / 'primary_elastic_jump_audit/kernel/elastic_jump_64.txt'
BONE_JUMP = MATERIAL_OUT / 'bone_input/elastic_jump_64_density_normalized.txt'
KEY = 'BFPN_PRIMARY_ELASTIC_JUMP'


def reference(case, angle):
    lock = read_json(LOCK)
    paths = [ROOT / p for p in lock['cases'][case]['reference_sha256']]
    if case == 'water230':
        p = paths[angle == 21]
        a = np.genfromtxt(p, delimiter=',', names=True)
        return a['primary_FLUKA'], a['matched_protons_FLUKA']
    raw = [np.genfromtxt(p, delimiter=',', names=True) for p in paths]
    primary = np.mean([a['beam_primary'].reshape(-1,2).mean(axis=1) for a in raw], axis=0)
    total = np.mean([(a['beam_primary'] + a['chart']).reshape(-1,2).mean(axis=1) for a in raw], axis=0)
    return primary, total


def gpu_curves(folder):
    p = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    s = np.genfromtxt(folder/'secondary_score_partition.csv', delimiter=',', names=True)
    if len(p) != 2000 or len(s) != 2000:
        raise RuntimeError(f'incomplete dose audit in {folder}')
    return p['primary_continuous'], p['primary_continuous'] + s['secondary_continuous']


def run(case):
    lock = read_json(LOCK)
    verify(lock, (case,), (21,), EXTERNAL)
    cfg = lock['cases'][case]['runs']['21']
    out = OUT/case/'gpu'
    out.mkdir(parents=True, exist_ok=False)
    def expand(v):
        if v.startswith('@path:'):
            return str(resolve(v[6:], EXTERNAL))
        return str(out) if v == '@output' else v
    cmd = [expand(v) for v in cfg['command']]
    env_cfg = {k: expand(v) for k,v in cfg['environment'].items()}
    if case.startswith('bone'):
        cmd[0] = str(BONE_BIN)
    jump = BONE_JUMP if case.startswith('bone') else WATER_JUMP
    env_cfg[KEY] = str(jump)
    manifest = {'case':case,'angle_grid':'21x21','baseline':'cuboid_baseline.lock.json runs[21] paper T, plus only BFPN_PRIMARY_ELASTIC_JUMP',
                'command':cmd,'environment':env_cfg,'baseline_lock_sha256':sha256(LOCK),
                'jump_table_sha256':sha256(jump),'solver_sha256':sha256(Path(cmd[0])),
                'angle21_inputs_sha256':cfg['inputs_sha256']}
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    env = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    env.update(env_cfg)
    print(f'START {case} 21x21 jump: {out}',flush=True)
    logpath=out/'run.log'
    with logpath.open('w') as log:
        proc=subprocess.Popen(['stdbuf','-oL',*cmd],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT)
        last=time.monotonic()
        while proc.poll() is None:
            time.sleep(5)
            if time.monotonic()-last>=60:
                log.flush()
                lines=logpath.read_text(errors='replace').splitlines()
                step=next((line for line in reversed(lines) if line.startswith('Step ')), 'starting')
                print(f'PROGRESS {case}: {step}',flush=True)
                last=time.monotonic()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode,cmd)
    text=logpath.read_text(errors='replace')
    if 'Step 2000, t = 40/40' not in text or 'Solver completed.' not in text:
        raise RuntimeError(f'{case}: solver did not reach 40 cm')
    print(f'DONE {case}: Step 2000, t=40/40',flush=True)


def normalize(values):
    return 100*np.maximum(values,0)/np.max(values)


def normalized_figure(case, depth, series):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(14,8.27),sharey=True,layout='constrained')
    fig.suptitle(f'{case} cuboid | paper T(E), jump on | peak-normalized IDD')
    for ax,(kind,curves) in zip(axes,series.items()):
        for val,style,label in zip(curves,('k:','C1--','C0-'),('FLUKA','GPU 11×11 + jump','GPU 21×21 + jump')):
            ax.plot(depth,val,style,label=label)
        ax.set(xlabel='Depth (cm)',xlim=(0,40),title=kind)
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_ylabel('IDD (% of each curve’s own peak)')
    return fig


def plot_saved():
    """Redraw the PDF from unchanged archived curves, without running the solver."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    target=OUT/'baseline_jump_angle11_vs_21_four_case_idd.pdf'
    temp=target.with_suffix('.pdf.tmp')
    with PdfPages(temp) as pdf:
        for case in CASES:
            data=np.genfromtxt(OUT/f'{case}_angle11_vs_21_idd.csv',delimiter=',',names=True)
            series={kind.capitalize():tuple(normalize(data[k]) for k in
                    (f'FLUKA_{kind}',f'GPU_{kind}_11_jump',f'GPU_{kind}_21_jump'))
                    for kind in ('primary','total')}
            fig=normalized_figure(case,data['depth_cm'],series)
            pdf.savefig(fig)
            plt.close(fig)
    temp.replace(target)


def report():
    def error(values, reference):
        delta=values-reference
        return {'MAE':float(np.mean(np.abs(delta))),
                'RMSE':float(np.sqrt(np.mean(delta*delta)))}
    def previous_grid(case):
        folder=(WATER230_OUT/'gpu' if case=='water230' else MATERIAL_OUT/case/'gpu')
        p=np.genfromtxt(folder/'dose_components_audit.csv',delimiter=',',names=True)
        s=np.genfromtxt(folder/'secondary_score_partition.csv',delimiter=',',names=True)
        return p['primary_continuous'],p['primary_continuous']+s['secondary_continuous']

    reports={}
    table=[]
    for case in CASES:
        refp,reft=reference(case,21)
        p11,t11=previous_grid(case)
        p21,t21=gpu_curves(OUT/case/'gpu')
        depth=(np.arange(2000)+.5)*.02
        series={'Primary':(refp,p11,p21),'Total':(reft,t11,t21)}
        case_scores={}
        for kind,(ref,grid11,grid21) in series.items():
            nr=normalize(ref); n11=normalize(grid11); n21=normalize(grid21)
            raw11=error(grid11,ref);raw21=error(grid21,ref)
            norm11=error(n11,nr);norm21=error(n21,nr)
            delta=error(n21,n11)
            scores={'angle11':{'normalized_MAE_pp':norm11['MAE'],'normalized_RMSE_pp':norm11['RMSE'],
                               'raw_MAE':raw11['MAE'],'raw_RMSE':raw11['RMSE'],
                               'peak_bias_percent':float(100*(grid11.max()/ref.max()-1))},
                    'angle21':{'normalized_MAE_pp':norm21['MAE'],'normalized_RMSE_pp':norm21['RMSE'],
                               'raw_MAE':raw21['MAE'],'raw_RMSE':raw21['RMSE'],
                               'peak_bias_percent':float(100*(grid21.max()/ref.max()-1))},
                    'angle21_minus_angle11':{'normalized_MAE_pp':delta['MAE'],'normalized_RMSE_pp':delta['RMSE'],
                                             'raw_MAE':error(grid21,grid11)['MAE'],
                                             'raw_RMSE':error(grid21,grid11)['RMSE']}}
            case_scores[kind]=scores
            table.append((case,kind,norm11['MAE'],norm11['RMSE'],norm21['MAE'],norm21['RMSE'],delta['MAE'],delta['RMSE']))
        reports[case]=case_scores
        np.savetxt(OUT/f'{case}_angle11_vs_21_idd.csv',
                   np.column_stack((depth,refp,p11,p21,reft,t11,t21)),delimiter=',',
                   header='depth_cm,FLUKA_primary,GPU_primary_11_jump,GPU_primary_21_jump,FLUKA_total,GPU_total_11_jump,GPU_total_21_jump',comments='')
    plot_saved()
    (OUT/'baseline_jump_angle11_vs_21_four_case_metrics.json').write_text(json.dumps(reports,indent=2)+'\n')
    np.savetxt(OUT/'baseline_jump_angle11_vs_21_error_table.csv',np.array(table,dtype=object),delimiter=',',fmt='%s',
               header='case,quantity,11_MAE_pp,11_RMSE_pp,21_MAE_pp,21_RMSE_pp,21_vs_11_MAE_pp,21_vs_11_RMSE_pp',comments='')
    for row in table:
        print(f'{row[0]} {row[1]}: 11 {row[2]:.6f}/{row[3]:.6f}; 21 {row[4]:.6f}/{row[5]:.6f}; 21-vs-11 {row[6]:.6f}/{row[7]:.6f} pp',flush=True)

def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--report-only',action='store_true')
    modes.add_argument('--plot-only',action='store_true',help='redraw the PDF from archived IDD CSVs')
    args=parser.parse_args()
    if args.plot_only:
        plot_saved()
        return
    if not args.report_only:
        OUT.mkdir(parents=True,exist_ok=False)
        for case in CASES:
            run(case)
    report()

if __name__=='__main__': main()
