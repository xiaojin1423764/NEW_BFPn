#!/usr/bin/env python3
"""Publish the spherical continuous Primary and Eq. (10.8)+(10.9) Total IDDs."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

from append_sigma101_sphere_results import (CASES, INCIDENCE, FOOTER, PdfPages, emit,
                                            publish, start, style, table)
from rerun_primary_loss_once import DEFAULT_WORK, OUTPUT, PLANE_FILE, SIDES, write
from run_sigma101_mirror import CASES as GEOMETRIES, DESKTOP_PDF, FIG_PDF, GRID
from run_sphere import remap

TOTAL_SCORE = 'Eq. (10.8)+(10.9): P0 + Lp + S0 + Ls'


def numeric(path, **kwargs):
    values = np.loadtxt(path, delimiter=',', skiprows=1, **kwargs)
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite score: {path}')
    return values


def beam_scores(folder):
    dose = np.genfromtxt(folder/'dose_components_audit.csv', delimiter=',', names=True)
    return np.column_stack((dose['depth_cm'], dose['primary_continuous'],
                            dose['primary_material']+dose['secondary_material']))


def material_ab(folder, geometry, previous):
    # Use the replay's two plane files, which were scored from the same state.
    # Keep continuous Primary for the BEAMPART comparison and take Total
    # from the full scorer, with both removal terms and no explicit birth term.
    full = numeric(folder/'sphere_dose_planes.csv')
    mixed = numeric(folder/PLANE_FILE, usecols=(0,1,2,3))
    np.testing.assert_array_equal(full[:,:3], mixed[:,:3])
    full[:,3] = mixed[:,3]
    with TemporaryDirectory(prefix='sphere-material-ab-') as temp:
        report = Path(temp)
        plane = report/'material_planes.csv'
        np.savetxt(plane, full, delimiter=',', header='s_cm,y_cm,z_cm,primary_area_dose,total_area_dose')
        remap(report, geometry, GRID['nx'], GRID['nx'], 8./GRID['ny'], plane_file=plane)
        beam = numeric(report/'idd_beam.csv')
        np.testing.assert_allclose(beam, beam_scores(folder), rtol=2e-10, atol=3e-11)
        np.testing.assert_allclose(beam, beam_scores(previous), rtol=1e-6, atol=2e-7)
        primary, total = [np.loadtxt(report/name) for name in ('idd_output.txt', 'idd_total_output.txt')]
    np.testing.assert_array_equal(primary[:,0], total[:,0])
    np.testing.assert_allclose(total, np.loadtxt(previous/'idd_total_output.txt'), rtol=1e-6, atol=2e-7)
    return np.column_stack((primary[:,0], primary[:,1], total[:,1]))


def average_pair(series):
    first, second = series
    np.testing.assert_allclose(first[:,0], second[:,0], rtol=0, atol=1e-10)
    return np.column_stack((first[:,0], (first[:,1:]+second[:,1:])/2))


def collect(original, output, completed, mirror=False):
    curves, rows = {}, []
    for material in CASES:
        curves[material] = {}
        for incidence in INCIDENCE:
            paths = [Path(material)/'gpu'/incidence/side/incidence for side in SIDES]
            required = SIDES[:1] if mirror else SIDES
            ready = all(f'{material}/{incidence}/{side}' in completed for side in required)
            baseline = original/material
            ref, ref_primary = [numeric(baseline/'fluka'/incidence/f'double_{channel}.csv', usecols=(0,1))
                                for channel in ('total','beam_primary')]
            np.testing.assert_array_equal(ref[:,0], ref_primary[:,0])
            if ready:
                beams = [material_ab(output/path, geometry, original/path)
                         for path, geometry in zip(paths[:len(required)], GEOMETRIES[incidence])]
                if mirror:
                    beams.append(beams[0])
                corrected = average_pair(beams)
                np.testing.assert_allclose(corrected[:,0], ref[:,0], rtol=0, atol=1e-10)
                x, _, total = corrected.T
                difference = total-ref[:,1]
                relative = 100*(total/total.max()-ref[:,1]/ref[:,1].max())
                rows.append(dict(material=material, incidence=incidence,
                                 mae=float(np.mean(abs(difference))), rmse=float(np.sqrt(np.mean(difference**2))),
                                 nmae=float(np.mean(abs(relative))), nrmse=float(np.sqrt(np.mean(relative**2))),
                                 peak_bias_percent=float(100*(total.max()/ref[:,1].max()-1)),
                                 total_score=TOTAL_SCORE))
                folder = output/material/'gpu'/incidence
                mirrored_header = 'Cprime_mirrored_dose_per_proton' if mirror else 'Cprime_dose_per_proton'
                for index, channel in enumerate(('beam_primary','total'), 1):
                    np.savetxt(folder/f'double_{channel}.csv',
                               np.column_stack((x, corrected[:,index], 2*corrected[:,index],
                                                beams[0][:,index], beams[1][:,index])), delimiter=',',
                               header='AB_depth_cm,dose_per_incident_proton,dose_one_proton_per_beam,'
                                      f'C_dose_per_proton,{mirrored_header}', comments='')
            else:
                corrected = average_pair(beam_scores(original/path) for path in paths)
                folder = output/material/'gpu'/incidence
                folder.mkdir(parents=True, exist_ok=True)
                np.savetxt(folder/'double_corrected_beam_axis.csv', corrected, delimiter=',',
                           header='s_cm,primary_idd,total_idd', comments='')
            curves[material][incidence] = corrected, ref, ref_primary, ready
    return curves, rows


def render(path, curves, rows, first, *, mirror=False):
    style()
    with PdfPages(path) as pdf:
        for material, incidences in curves.items():
            fig = start(f'双源球区剂量曲线：{CASES[material]}', first, FOOTER)
            first += 1
            axes = fig.subplots(2,2,sharey='row')
            fig.subplots_adjust(left=.10,right=.94,top=.747,bottom=.13,wspace=.20,hspace=.56)
            peak_depths = [corrected[corrected[:,2].argmax(),0]
                           for corrected, _, _, _ in incidences.values()]
            peak_depths.extend(ref[ref[:,1].argmax(),0] for _, ref, _, ready in incidences.values() if ready)
            stop = min(40, np.ceil(max(peak_depths)+4))
            primary_max = max(max(corrected[:,1].max(), ref_primary[:,1].max() if ready else 0)
                              for corrected, _, ref_primary, ready in incidences.values())
            total_max = max(max(corrected[:,2].max(), ref[:,1].max() if ready else 0)
                            for corrected, ref, _, ready in incidences.values())
            limits = (1.08*primary_max, 1.08*total_max)
            for column, (incidence, (corrected, ref, ref_primary, ready)) in enumerate(incidences.items()):
                for row, (channel, reference, color) in enumerate((('Primary',ref_primary,'#a64627'),
                                                                   ('Total',ref,'#087e86'))):
                    ax = axes[row,column]
                    ax.plot(corrected[:,0],corrected[:,row+1],color=color,lw=1.65,label='GPU')
                    if ready:
                        ax.plot(*reference.T,'k--',lw=1.05,label='FLUKA')
                    ax.set(title=f'{channel} · {INCIDENCE[incidence]}',
                           xlabel='AB 深度 (cm)' if ready else '束轴深度 s (cm) · AB 待更新',
                           xlim=(0,stop),ylim=(0,limits[row]))
                    if column==0:
                        ax.set_ylabel('IDD (MeV·cm²/g / proton)')
                    ax.grid(alpha=.20)
                    ax.legend(fontsize=8,loc='upper left')
            note = 'AB 曲线由 C 镜像得到 C′，两束等权。' if mirror else 'C、C′ 等权。'
            note += ' Primary 为初级连续沉积；GPU Total 按式 (10.8)+(10.9)，含两类质子的移除能量项。'
            if not all(ready for _, _, _, ready in incidences.values()):
                note += ' AB 未完成时暂画束轴 s，不与 FLUKA 的 AB 曲线叠加。'
            fig.text(.075,.064,note,fontsize=9.6)
            emit(pdf,fig)
        fig = start('双源球区 Total IDD：AB 全域误差表',first,FOOTER)
        fig.text(.075,.822,'与 FLUKA 全粒子 Total 比较：AB 深度 0–40 cm、2000 箱。',fontsize=11)
        by_case = {(r['material'],r['incidence']):r for r in rows}
        data = []
        for material in CASES:
            for incidence in INCIDENCE:
                row = by_case.get((material,incidence))
                values = ([f"{row['mae']:.4f} / {row['rmse']:.4f}", f"{row['nmae']:.3f} / {row['nrmse']:.3f}",
                           f"{row['peak_bias_percent']:+.2f}%"] if row else ['AB 待更新','—','—'])
                data.append([f'{CASES[material]} · {INCIDENCE[incidence]}',*values])
        table(fig.add_axes([.075,.38,.85,.36]),['算例 / 入射','绝对 MAE / RMSE','峰归一后（百分点）','GPU 原峰高偏差'],data,
              [.27,.24,.27,.22],fs=10.3)
        fig.text(.075,.297,'绝对误差单位：MeV·cm²/g / 入射质子。峰归一误差不移动峰位。',fontsize=10.4)
        fig.text(.075,.249,'GPU Total 按式 (10.8)+(10.9)：初级移除用 σ₁₀₁ 表，次级移除沿用原 σc,t 表。',fontsize=10.4)
        emit(pdf,fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,default=DEFAULT_WORK)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--refresh',action='store_true')
    args = parser.parse_args()
    backups = args.output/'pdf-before-eq10-material-total'
    backups.mkdir(parents=True, exist_ok=True)
    targets = {'project':FIG_PDF, 'desktop':DESKTOP_PDF}
    for label, target in targets.items():
        saved = backups/f'{label}-{target.name}'
        if not saved.exists():
            shutil.copy2(target,saved)
    status = args.output/'publication_status.json'
    previous = json.loads(status.read_text()) if status.exists() and not args.refresh else None
    while True:
        state = json.loads((args.output/'queue_status.json').read_text())
        completed = set(state['completed'])
        mirror = state.get('mirror', False)
        required = SIDES[:1] if mirror else SIDES
        ready = [f'{case}/{incidence}' for case in CASES for incidence in INCIDENCE
                 if all(f'{case}/{incidence}/{side}' in completed for side in required)]
        current = dict(beam_axis_cases=4, ab_cases=ready, mirror=mirror,
                       total_score=TOTAL_SCORE)
        if current != previous:
            curves, rows = collect(args.original,args.output,completed,mirror=mirror)
            for target in targets.values():
                publish(target,curves,rows,renderer=partial(render,mirror=mirror))
            if rows:
                with (args.output/'ab_total_errors.csv').open('w',newline='') as handle:
                    writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            write(status,current)
            previous = current
        if len(ready)==4 or not args.wait:
            return
        pid = int((args.output/'queue.pid').read_text())
        process = Path(f'/proc/{pid}/status')
        if state['state']=='failed' or not process.exists() or '\nState:\tZ' in process.read_text():
            raise RuntimeError(f'GPU replay stopped: {state}')
        time.sleep(15)


if __name__ == '__main__':
    main()
