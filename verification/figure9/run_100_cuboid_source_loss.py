#!/usr/bin/env python3
"""Replay both source/loss combinations from the 180 MeV study at 100 MeV."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from compare_sigma101_180_source_loss import SWITCHES, make_pdf, old_run, save_case
from run_sigma101_180_cuboid import CASES, NX, OUT as PARENT, name as parent_name
from run_sigma101_material_cases import ROOT, digest, write
from run_sigma101_secondary_dose_cuboid import read
from run_water230_peak_elastic import check_ledgers

ENERGY = 100
PROTON_MASS = 938.27231
OUT = ROOT/'results/sigma101-cuboid-100mev-source-loss-20261222'


def name(case):
    return f'{case[0]}{ENERGY}-beam{case[1]}'


def beam(case):
    meta = json.loads((PARENT/parent_name(case)/'fluka_beam.json').read_text())
    p_fwhm = meta['momentum_fwhm_MeV_c']
    beta = np.sqrt(ENERGY*(ENERGY+2*PROTON_MASS))/(ENERGY+PROTON_MASS)
    return float(p_fwhm), float(beta*p_fwhm/np.sqrt(8*np.log(2)))


def run_new(case, out):
    key = name(case)
    folder = out/key/'new_gpu'
    folder.mkdir(parents=True,exist_ok=True)
    status = folder/'status.json'
    manifest_file = folder/'run_manifest.json'
    upstream = PARENT/parent_name(case)/'gpu'
    manifest = json.loads((upstream/'run_manifest.json').read_text())
    assert json.loads((upstream/'status.json').read_text())['complete']
    cmd = manifest['command']
    assert cmd[1] == '2000' and digest(cmd[0]) == manifest['binary_sha256']
    for flag,value in {'--energy':'180','--ng':'500','--nmu':'11','--nom':'11','--time':'40.0'}.items():
        assert cmd[cmd.index(flag)+1] == value, flag
    for f,sha in manifest['input_sha256'].items():
        assert digest(f) == sha, f
    p_fwhm, sigma = beam(case)
    for flag,v in {'--energy':str(ENERGY),'--sigma-e':f'{sigma:.12g}','--output-dir':str(folder)}.items():
        cmd[cmd.index(flag)+1] = v
    # The archive is self-contained for this audit through the step ledgers.
    cmd.remove('--save-energy-moments')
    env = manifest['environment']
    assert all(k in env for k in SWITCHES)
    data = Path(cmd[cmd.index('--data')+1])
    source_data = Path(cmd[cmd.index('--secondary-data')+1]) if '--secondary-data' in cmd else data
    files = [p for d in (data,source_data) for p in d.glob('*.txt')]
    if '--straggling-table' in cmd:
        files.append(Path(cmd[cmd.index('--straggling-table')+1]))
    manifest['input_sha256'].update({str(f):digest(f) for f in files})
    manifest.update(reference_180=str(upstream), reference_180_manifest_sha256=digest(upstream/'run_manifest.json'),
                    beam_MeV=ENERGY, beam_sigma_E_MeV=sigma, beam_momentum_fwhm_MeV_c=p_fwhm)
    same_run = manifest_file.exists() and json.loads(manifest_file.read_text()) == manifest
    if same_run and status.exists():
        prev = json.loads(status.read_text())
        if prev.get('complete') and all(digest(folder/f) == h for f,h in prev['sha256'].items()):
            return folder
    log_file = folder/'run.log'
    write(manifest_file,manifest)
    write(status,dict(complete=False))
    if not(same_run and log_file.exists() and 'copy out ' in log_file.read_text()):
        with log_file.open('w') as f:
            subprocess.run(['stdbuf','-oL',*cmd],cwd=ROOT,check=True,stdout=f,stderr=subprocess.STDOUT,
                           env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**env})
    coeff = read(folder/'sigma101_coefficients.csv')
    np.testing.assert_array_equal(coeff['primary_loss'],np.loadtxt(env[SWITCHES[0]]))
    np.testing.assert_array_equal(coeff['secondary_loss'],np.loadtxt(data/'cross_total.txt'))
    np.testing.assert_array_equal(coeff['old_source'],np.loadtxt(source_data/'cross_total.txt'))
    check_ledgers(folder,NX,'BFPN_PRIMARY_ELASTIC_JUMP' in env)
    write(status,dict(complete=True,steps=NX,sha256={f:digest(folder/f) for f in
          ('binned_ledger.csv','cn_energy_ledger.csv','joint_birth_ledger.csv','sigma101_coefficients.csv','dose_components_audit.csv')}))
    return folder


def summary_page(pdf, curves):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager, FontProperties
    fontpath='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    fontManager.addfont(fontpath)
    font=['DejaVu Sans',FontProperties(fname=fontpath).get_name()]
    fig=plt.figure(figsize=(11,8),facecolor='white')
    ax=fig.add_axes([.065,.08,.87,.84]); ax.set_axis_off()
    ink,soft,navy='#183043','#465C6D','#153B5A'
    def text(x,y,s,size=11,color=ink,**kw):
        ax.text(x,y,s,fontsize=size,color=color,transform=ax.transAxes,va='top',fontfamily=font,**kw)
    text(0,.97,'100 MeV 长方体：次级源与初级碰撞损失',22)
    text(0,.882,'0–40 cm 深度积分  |  MeV / 入射质子  |  2000 深度步、500 能群、11×11 角度网格',11.4,soft)
    text(.0,.787,'旧模型：原二次出生源；初级碰撞截面',12,'#0072B2')
    text(.31,.787,r'$\sigma_{c,t}$',12,'#0072B2')
    text(.51,.787,'101 模型：101 出生源；初级碰撞截面',12,'#B94600')
    text(.845,.787,r'$\sigma_{101}$',12,'#B94600')
    text(0,.706,'每格为旧模型 → 101 模型；碰撞损失保留输运方程中的负号。',11,soft)
    rows=[]
    for case,_,before,after in sorted(curves,key=lambda c:(c[0][0] != 'water',c[0][1])):
        label=('水' if case[0]=='water' else '骨')+('，宽束' if case[1]==100 else '，窄束')
        rows.append([label]+[' → '.join(f'{val:.3f}'.replace('-','−') for val in (.02*b.sum(),.02*a.sum()))
                           for b,a in zip(before[:3],after[:3])])
    t=ax.table(cellText=rows,colLabels=['100 MeV 算例','次级出生能量 B','初级碰撞项 Lₚ','两项相加 B + Lₚ'],
              cellLoc='center',colLoc='center',colWidths=[.18,.26,.275,.285],bbox=[0,.378,1,.272])
    t.auto_set_font_size(False)
    for (r,c),cell in t.get_celld().items():
        cell.set_facecolor(navy if r==0 else ('#F1F6F9' if r%2 else '#E8EFF3'))
        cell.set_edgecolor('white'); cell.set_text_props(fontsize=11.5,color='white' if r==0 else ink,fontfamily=font)
    text(0,.328,r'$B=\int E\,\mathcal{J}_{\Omega}\,Q_s\,\mathrm{d}V,\qquad L_p=-\int E\,q^{-1}\sigma(E)\,\psi_p\,\mathrm{d}V$',13)
    text(0,.258,'积分变量：y、z、u、v、E。')
    text(.213,.258,r'$\mathcal{J}_{\Omega}=q^{-3/2},\quad q=1+u^2+v^2$.',11)
    text(.435,.258,'两种模型分别使用各自输运得到的初级通量。',11,soft)
    text(0,.19,f'宽束 σₑ = {beam(("water",100))[1]:.3f} MeV；窄束 σₑ = {beam(("water",230))[1]:.3f} MeV。两项之和是输运能量贡献，不是总剂量。',10.7,soft)
    text(0,.094,'后附逐深度曲线：次级出生源、初级碰撞项、两项之和及次级碰撞项。',10.7,soft)
    if len(curves)<len(CASES):
        text(.825,.094,f'已完成 {len(curves)}/{len(CASES)} 组',10.7,'#B94600')
    pdf.savefig(fig)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    status=out/'queue_status.json'
    completed,curves,rows=[],[],[]
    current='initializing'
    try:
        for case in CASES:
            current=name(case)
            write(status,dict(state='gpu',variant='101',current=current,completed=completed))
            print(f'Start {current}: 101 pair',flush=True)
            new=run_new(case,out)
            old=out/current/'old_gpu'
            write(status,dict(state='gpu',variant='original',current=current,completed=completed))
            print(f'Start {current}: original pair',flush=True)
            old_run(new,old,NX)
            tab,curve=save_case(out,case,old,new,NX,case_name=current)
            rows.extend(tab); curves.append(curve)
            temp=out/'integrals.tmp.csv'
            with temp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            temp.replace(out/'integrals.csv')
            make_pdf(out,curves,beam_mev=ENERGY,summary=lambda pdf:summary_page(pdf,curves))
            completed.append(current)
            print(f'Verified {current}: {tab}',flush=True)
        write(status,dict(state='complete',completed=completed))
    except Exception as exc:
        write(status,dict(state='failed',current=current,completed=completed,error=repr(exc)))
        raise


if __name__=='__main__':
    main()
