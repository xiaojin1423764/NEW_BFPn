#!/usr/bin/env python3
"""Publish the verified new-model sphere Total IDD and refresh on queue completion."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pymupdf as fitz

from run_sigma101_mirror import DEFAULT_WORK, DESKTOP_PDF, FIG_PDF, GRID, ROOT, write

sys.path.insert(0, str(ROOT/'verification/figure9'))
from report_water230_sigma_t_factorial import emit, start, style, table

CASES = {'water100': 'Water100', 'bone230': 'Bone230'}
INCIDENCE = {'radial': '朝球心入射', 'tilted': '偏移入射（5°）'}
FOOTER = '双源球区 Total IDD · 新 σ101 与匹配 101 次级源'


def scores(work):
    curves, rows = {}, []
    for case in CASES:
        folder = work/case
        metrics = folder/'metrics.json'
        if not (metrics.is_file() and (folder/'double_incidence_idd.pdf').is_file()):
            continue
        saved = json.loads(metrics.read_text())
        for direction in INCIDENCE:
            for side in ('C','Cprime'):
                p = folder/'gpu'/direction/side/direction/'run_manifest.json'
                m = json.loads(p.read_text())
                assert m['status']=='complete' and m['verification']['plane_integral_matches_original_idd'], p
                assert {'BFPN_WATER230_PRIMARY_SIGMA101','BFPN_JOINT_BIRTH_SOURCE'} <= m['environment'].keys(), p
            gp, fl = (np.loadtxt(folder/tool/direction/'double_total.csv', delimiter=',', skiprows=1)
                      for tool in ('gpu','fluka'))
            for data in (gp,fl):
                assert data.shape==(GRID['nx'],5) and np.isfinite(data).all()
            depth,gpu,ref = gp[:,0],gp[:,1],fl[:,1]
            np.testing.assert_allclose(depth,(np.arange(GRID['nx'])+.5)*.02,rtol=0,atol=1e-10)
            np.testing.assert_array_equal(depth,fl[:,0])
            np.testing.assert_allclose(gpu,(gp[:,3]+gp[:,4])/2,rtol=0,atol=2e-14)
            g,f = gpu.max(),ref.max()
            assert min(g,f)>0
            absolute = gpu-ref
            normalized = 100*(gpu/g-ref/f)
            metrics = dict(mae=float(np.mean(abs(absolute))),rmse=float(np.sqrt(np.mean(absolute**2))),
                           peak_normalized_mae_percentage_points=float(np.mean(abs(normalized))),
                           peak_normalized_rmse_percentage_points=float(np.sqrt(np.mean(normalized**2))),
                           gpu_peak=float(g),fluka_peak=float(f),gpu_peak_depth_cm=float(depth[gpu.argmax()]),
                           fluka_peak_depth_cm=float(depth[ref.argmax()]))
            for key,value in metrics.items():
                np.testing.assert_allclose(value,saved[direction]['total'][key],atol=2e-12,rtol=0,err_msg=key)
            rows.append(dict(case=case,incidence=direction,bins=len(depth),**metrics,
                             peak_bias_percent=100*(g/f-1),
                             peak_depth_delta_mm=10*(depth[gpu.argmax()]-depth[ref.argmax()])))
            curves.setdefault(case,{})[direction]=(depth,gpu,ref)
    return curves, rows


def render(path,curves,rows,first):
    style()
    with PdfPages(path,metadata={'Title':'双源球区 Total IDD：新模型对 FLUKA'}) as pdf:
        for case,by_incidence in curves.items():
            fig=start(f'双源球区 Total IDD：{CASES[case]}',first,FOOTER)
            first+=1
            fig.text(.075,.838,'双高斯束在 C、C′ 镜像入射并等权合并；横轴是沿 AB 的深度，纵轴按每入射质子计。',fontsize=11)
            axes=fig.subplots(2,2,sharex=True)
            fig.subplots_adjust(left=.10,right=.93,bottom=.13,top=.775,wspace=.26,hspace=.29)
            end=min(40.,np.ceil(max(x[max(g.argmax(),f.argmax())] for x,g,f in by_incidence.values())+4))
            for j,(direction,(depth,gpu,ref)) in enumerate(by_incidence.items()):
                for i,normalized in enumerate((False,True)):
                    ax=axes[i,j]
                    g,f=(100*gpu/gpu.max(),100*ref/ref.max()) if normalized else (gpu,ref)
                    ax.plot(depth,g,color='#087e86',label='GPU: new 101 model',lw=1.55)
                    ax.plot(depth,f,color='#252a2c',label='FLUKA Total',lw=1.15,ls='--')
                    ax.set(xlim=(0,end),ylim=(0,None),ylabel='各自峰归一（%）' if normalized else 'IDD (MeV·cm²/g / proton)')
                    if i==0:
                        ax.set_title(INCIDENCE[direction],color='#193b48')
                        ax.legend(fontsize=8,loc='upper left')
                    else:
                        ax.set_xlabel('AB 深度 (cm)')
                    ax.grid(alpha=.21)
                    ax.tick_params(labelsize=8)
            fig.text(.075,.073,f'图示至 {end:g} cm，误差使用全域 0–40 cm。GPU：初级 + 匹配 101 次级质子；FLUKA：原球区全粒子 Total。',fontsize=9.6)
            emit(pdf,fig)
        fig=start('双源球区 Total IDD：全域误差表',first,FOOTER)
        fig.text(.075,.829,'相对原球区 FLUKA Total；沿 AB 的 0–40 cm，共 2000 个深度箱。',fontsize=11)
        note='Water100 与 Bone230 已完成。' if set(curves)==set(CASES) else 'Water100 已完成；Bone230 仍在计算，完成并验证后补入。'
        fig.text(.075,.778,note,fontsize=11,color='#0b6470')
        data=[[CASES[r['case']]+' · '+INCIDENCE[r['incidence']],f"{r['mae']:.4f} / {r['rmse']:.4f}",
               f"{r['peak_normalized_mae_percentage_points']:.3f} / {r['peak_normalized_rmse_percentage_points']:.3f}",
               f"{r['peak_bias_percent']:+.2f}%"] for r in rows]
        height=.34 if len(data)==4 else .21
        table(fig.add_axes([.075,.72-height,.85,height]),['算例 / 入射','绝对 MAE / RMSE',
                '各自峰归 1（百分点）','当前原峰高偏差'],data,[.27,.24,.27,.22],fs=10.3)
        fig.text(.075,.72-height-.048,
                 '绝对 MAE / RMSE 的单位为 MeV·cm²/g/入射质子。\n'
                 '各自峰归 1 后在同一深度箱算 MAE / RMSE（百分点）；未移动任何峰位。\n'
                 '当前原峰高偏差 = 100 × (新 GPU 峰高 / FLUKA 峰高 − 1)。\n'
                 '网格：2000 深度步、500 能群、13×13 角度点、15×15 横向单元。',
                 fontsize=10.4,va='top',linespacing=1.52)
        emit(pdf,fig)


def publish(target,curves,rows,*,renderer=render):
    previous=target.stat()
    with TemporaryDirectory(prefix='.sphere-total-',dir=target.parent) as directory:
        temp=Path(directory)
        appendix=temp/'appendix.pdf'
        updated=temp/target.name
        with fitz.open(target) as doc:
            matches=[p.number for p in doc if FOOTER in p.get_text()]
            first=matches[0] if matches else len(doc)
            keep=[p.get_pixmap(matrix=fitz.Matrix(.5,.5)).digest for p in list(doc)[:first]]
            if matches:
                assert matches==list(range(first,len(doc))),f'Sphere appendix must be at end: {target}'
                doc.delete_pages(first,len(doc)-1)
            renderer(appendix,curves,rows,first+1)
            with fitz.open(appendix) as source:
                doc.insert_pdf(source)
            if doc.get_page_labels():
                doc.set_page_labels([dict(startpage=0,prefix='',style='D',firstpagenum=1)])
            doc.save(updated,garbage=3,deflate=True)
        with fitz.open(updated) as doc:
            assert len(doc)==first+len(curves)+1
            assert all(doc[i].get_pixmap(matrix=fitz.Matrix(.5,.5)).digest==d for i,d in enumerate(keep))
            assert all(FOOTER in p.get_text() for p in list(doc)[first:])
            text=doc[-1].get_text()
            for row in rows:
                assert f"{row['peak_bias_percent']:+.2f}%" in text
                assert f"{row['mae']:.4f} / {row['rmse']:.4f}" in text
        current=target.stat()
        if (current.st_ino,current.st_size,current.st_mtime_ns)!=(previous.st_ino,previous.st_size,previous.st_mtime_ns):
            raise RuntimeError(f'PDF changed during publishing: {target}')
        updated.chmod(previous.st_mode & 0o777)
        updated.replace(target)
    print(f'{target}: pages {first+1}–{first+len(curves)+1}',flush=True)


def update(work,targets,curves,rows):
    for target in targets:
        publish(target,curves,rows)
    path=work/'sphere_total_current_errors.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    write(work/'sphere_total_report_status.json',dict(published_cases=list(curves),targets=[str(p) for p in targets]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=DEFAULT_WORK)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    work=args.work.resolve()
    pid=int((work/'queue.pid').read_text())
    printed=None
    while True:
        state=json.loads((work/'queue_status.json').read_text())
        curves,rows=scores(work)
        # The queue writes the combined CSVs, metrics and comparison PDF
        # before it marks the final case complete.
        if state['state']!='complete' and 'bone230' in curves:
            curves.pop('bone230')
            rows=[r for r in rows if r['case']!='bone230']
        signature=tuple(curves)
        if rows and signature!=printed:
            update(work,(FIG_PDF,DESKTOP_PDF),curves,rows)
            printed=signature
        if not args.wait or set(curves)==set(CASES):
            if not rows:
                raise RuntimeError('No verified sphere Total result yet')
            return
        proc=Path(f'/proc/{pid}/status')
        if state['state'] in ('failed','complete') or not proc.is_file() or '\nState:\tZ' in proc.read_text():
            raise RuntimeError(f'Sphere queue did not produce both cases: {state}')
        print('Waiting for Bone230 to finish and pass verification',flush=True)
        while json.loads((work/'queue_status.json').read_text())['state']=='gpu':
            if not proc.is_file() or '\nState:\tZ' in proc.read_text():
                break
            time.sleep(15)


if __name__=='__main__':
    main()
