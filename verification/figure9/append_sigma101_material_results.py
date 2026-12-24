"""Append the verified material IDD snapshot to each specified PDF."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import time

import pymupdf as fitz
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

from report_sigma101_material_cases import X, draw, gather, plateau, stats
from report_water230_sigma_t_factorial import start, style, table
from run_sigma101_material_cases import ARCHIVE, CASES, WORK, digest, readcsv, write

TITLE='材料算例 IDD 与误差汇总'
SUFFIX='材料算例 · FLUKA σ101 与匹配次级质子源'
CASELABEL={'water100':'Water100','water230':'Water230','bone100':'Bone100','bone230':'Bone230'}
FOUR_CASES=('water100','water230','bone100','bone230')
COLUMNS=['算例 / 网格','全域绝对','入口平台绝对','全域峰归一','入口平台峰归一','原峰高偏差']
WIDTHS=[.21,.165,.165,.165,.165,.13]
PEAK_NOTE='原峰高偏差 = 100 × (GPU 原峰高 / FLUKA 原峰高 − 1)，正值表示 GPU 峰更高；网格自差行不适用。'

BASELINE_NOTE='旧 PCG 峰差使用原存档 FLUKA：Primary 对 BEAMPART，Total 对全粒子总剂量。'
BASELINE_TOTAL_NOTE='新 Total 对匹配 101 次级质子的同口径参考；两列 Total 峰差的评分范围不同。'
BASELINE_PRIMARY_NOTE='旧、新列分别使用各自归档的 BEAMPART 参考及原始峰值；没有按峰归一。'


def original_pcg_peaks():
    figure9=WORK.parents[1]
    repo=figure9.parents[1]
    base=figure9/'eq112_113_weak_reference_secondary'
    refdir=repo/'docs/projected_boltzmann/fluka_reference/paper_homogeneous'
    locked=json.loads((figure9/'results/water230-joint-source-20261215/analysis/idd_original_pcg_baseline_provenance.json').read_text())['original_pcg_files']
    for name,sha in locked.items():
        assert digest(repo/name)==sha,(name,sha)
    peaks={}
    for case in FOUR_CASES:
        name=case[:-3]+'_'+case[-3:]
        ref_p=refdir/f'{name}_idd_primary_output.txt'
        ref_s=refdir/f'{name}_idd_secondary_difference.txt'
        p,s=np.loadtxt(ref_p),np.loadtxt(ref_s)
        np.testing.assert_array_equal(p[:,0],s[:,0])
        # Archived FLUKA IDD is the area integral of dose per mass (GeV);
        # historical GPU audit uses the same convention in MeV. A density
        # conversion would multiply both values and cancel in the ratio.
        ref={'primary':(1000*p[:,1]).max(),'matched_protons':(1000*(p[:,1]+s[:,1])).max()}
        for n in (11,21):
            if case=='water100':
                suffix='_angle21' if n==21 else ''
                run=base/f'full_metric_four_cases{suffix}/{case}/pcg/fluka_S'
            elif case=='water230':
                run=base/f'water230_pcg_psi_order/angle{n}/fluka_S'
            else:
                run=base/f'pcg_galerkin_bone_water230_moments/{case}/pcg/angle{n}/fluka_S'
            manifest=json.loads((run/'run_manifest.json').read_text())
            assert json.loads((run/'status.json').read_text())['complete']
            args=manifest['command']
            for key,value in (('--nmu',n),('--nom',n),('--ng',500),('--energy',int(case[-3:]))):
                assert float(args[args.index(key)+1])==value,(run,key,value)
            audit=run/'dose_components_audit.csv'
            total=run/'idd_total_output.txt'
            d=readcsv(audit)
            t=np.loadtxt(total)
            assert t.shape==(2000,2) and len(d)==2000
            np.testing.assert_array_equal(t[:,1],d['last_total'])
            np.testing.assert_allclose(d['last_total'],d['primary_material']+d['secondary_material'],rtol=0,atol=1e-11)
            gpu={'primary':d['primary_continuous'].max(),'matched_protons':t[:,1].max()}
            for score in ref:
                assert np.isfinite([gpu[score],ref[score]]).all() and min(gpu[score],ref[score])>0
                peaks[case,f'{n}x{n}',score]=dict(
                    peak_bias_percent=float(100*(gpu[score]/ref[score]-1)),
                    gpu_raw_peak=float(gpu[score]),fluka_raw_peak=float(ref[score]),
                    raw_unit='MeV cm^2/g per incident proton',
                    gpu_path=str((audit if score=='primary' else total).relative_to(repo)),
                    fluka_paths=[str(x.relative_to(repo)) for x in ([ref_p] if score=='primary' else [ref_p,ref_s])],
                    fluka_score='BEAMPART' if score=='primary' else 'all-particle total dose')
    return peaks


def fmt(v, a, b):
    return f'{v[a]:.4f} / {v[b]:.4f}'


def rows(case, score, curves, mask, self_compare=False, baseline=None):
    pairs=[('11x11','FLUKA'),('21x21','FLUKA')]
    if self_compare and all(n in curves for n in ('11x11','21x21')):
        pairs.append(('21x21','11x11'))
    for a,b in pairs:
        label=f'{CASELABEL[case]} · {a.replace("x","×")}' if b=='FLUKA' else f'{CASELABEL[case]} · 11→21 自差'
        if a not in curves:
            if self_compare:
                yield [label,'待完成','—','—','—','—'] + (['—'] if baseline else [])
            continue
        y=curves[a][score]; r=curves[b][score]
        g=stats(y,r,np.ones(len(X),dtype=bool)); p=stats(y,r,mask)
        peak=f'{100*(y.max()/r.max()-1):+.2f}%' if b=='FLUKA' else '—'
        old=([f"{baseline[case,a,score]['peak_bias_percent']:+.2f}%" if b=='FLUKA' else '—']
             if baseline else [])
        yield [label,*[fmt(m,'mae_MeV_per_cm','rmse_MeV_per_cm') for m in (g,p)],
               *[fmt(m,'mae_pp','rmse_pp') for m in (g,p)],peak,*old]


def water230_archive():
    """Read the two full matched-proton archives, without the FLUKA complement."""
    curves={}
    provenance={'configuration':'archived primary sigma101 + matched births + primary elastic energy jump',
                'gpu_score_to_MeV_per_cm':1.,'inputs_sha256':{}}
    for n in (11,21):
        base=ARCHIVE/f'angle{n}'
        run=base/'full'
        status=json.loads((run/'status.json').read_text())
        manifest=json.loads((run/'run_manifest.json').read_text())
        assert status['complete'] and status['steps']==2000
        assert 'BFPN_WATER230_PRIMARY_SIGMA101' in manifest['environment']
        assert 'BFPN_JOINT_BIRTH_SOURCE' in manifest['environment']
        assert 'BFPN_PRIMARY_ELASTIC_JUMP' in manifest['environment']
        for name in ('dose_components_audit.csv','secondary_score_partition.csv'):
            assert digest(run/name)==status['hashes'][name]
        path=base/'analysis/idd_curves.csv'
        d=readcsv(path)
        np.testing.assert_allclose(d['depth_cm'],X,atol=1e-11,rtol=0)
        p,s=(readcsv(run/name) for name in ('dose_components_audit.csv','secondary_score_partition.csv'))
        np.testing.assert_array_equal(d['primary_sigma101'],p['primary_continuous'])
        np.testing.assert_array_equal(d['secondary_sigma101'],s['secondary_continuous'])
        for label,key in (('FLUKA','FLUKA'),(f'{n}x{n}','sigma101')):
            primary,sec=d[f'primary_{key}'],d[f'secondary_{key}']
            tot=d[f'matched_protons_{key}']
            np.testing.assert_allclose(tot,primary+sec,atol=5e-15,rtol=0)
            if label in curves:
                np.testing.assert_array_equal(curves[label]['primary'],primary)
                np.testing.assert_array_equal(curves[label]['matched_protons'],tot)
            curves[label]=dict(primary=primary,matched_protons=tot,secondary=sec)
        provenance['inputs_sha256'][str(path)]=digest(path)
    return None,curves,provenance


def report_metrics(checked,masks):
    items=[]
    for case,(_,curves,_) in checked.items():
        pairs=[(n,'FLUKA') for n in ('11x11','21x21') if n in curves]
        if all(n in curves for n in ('11x11','21x21')):
            pairs.append(('21x21','11x11'))
        for score in ('primary','matched_protons'):
            for n,ref in pairs:
                y,r=curves[n][score],curves[ref][score]
                for scope,mask in (('global',np.ones(len(X),dtype=bool)),('entrance_plateau',masks[case][0])):
                    items.append(dict(case=case,score=score,angle=n,reference=ref,scope=scope,
                                      **stats(y,r,mask),peak_MeV_per_cm=float(y.max()),
                                      ref_peak_MeV_per_cm=float(r.max()),peak_depth_cm=float(X[y.argmax()]),
                                      ref_peak_depth_cm=float(X[r.argmax()])))
    return items


def render(out,*,four_cases=False,require_complete=False,baseline=None):
    cases=FOUR_CASES if four_cases else CASES
    checked={case:water230_archive() if case=='water230' else gather(case) for case in cases}
    assert all(v is not None for v in checked.values()), 'Missing FLUKA references'
    masks={case:plateau(v[1]['FLUKA']['matched_protons']) for case,v in checked.items()}
    completed=sum(len(v[1])-1 for v in checked.values())
    if require_complete:
        assert completed==2*len(cases),(completed,cases)
    columns=([*COLUMNS[:-1],'新模型原峰高偏差','旧 PCG 原峰高偏差'] if baseline else COLUMNS)
    widths=[.18,.1425,.1425,.1425,.1425,.125,.125] if baseline else WIDTHS
    style()
    with PdfPages(out, metadata={'Title':TITLE}) as pdf:
        fig=start(TITLE,1,SUFFIX)
        fig.text(.075,.825,f'已验证 GPU 算例：{completed}/{2*len(cases)}。均为 40 cm 均匀模体，2000 深度步、500 能群，两档角网格。',fontsize=11.3)
        fig.text(.075,.769,'Total 是「初级连续剂量＋匹配次级连续剂量」；与 FLUKA 的 BEAMPART 加同类 101 次级质子计分比较。\n'
                 '剂量误差列为 MAE / RMSE。绝对误差单位为 MeV/cm/入射质子，峰归一单位为百分点。',
                 fontsize=10.6,va='top',linespacing=1.5)
        grid=[row for case,v in checked.items() for row in rows(case,'matched_protons',v[1],masks[case][0],True,baseline)]
        table(fig.add_axes([.075,.27,.85,.397]),columns,grid,widths,fs=9.0 if baseline else 9.2 if four_cases else 9.8)
        stops='、'.join(f'{CASELABEL[c]} {masks[c][1]:.2f} cm' for c in cases)
        fig.text(.075,.24 if baseline else .232,'全域使用 0–40 cm 的同一份 2000 箱。入口平台取前沿半峰之前、至多 6 cm，且参考剂量高于峰值 10% 的箱。\n'
                 f'各入口平台上限：{stops}。曲线各用自身峰值归一；峰位置不平移。\n'
                 '严格 GPU 计分原本除以密度；为与 FLUKA 的 MeV/cm 对比，乘回已知材料密度（水 1，骨 1.757）。\n'
                 +('这一步是单位换算，不改输运，也不改峰归一曲线。\n'
                  'Water230 来自既有归档，含初级核弹性能量跳跃；本批其余三例未启用该跳跃。' if four_cases
                  else '这一步是单位换算，不改输运，也不改峰归一曲线。待完成的算例不参与误差计算。')
                 +'\n'+PEAK_NOTE+('\n'+BASELINE_NOTE+'\n'+BASELINE_TOTAL_NOTE if baseline else ''),
                 fontsize=9.2 if baseline else 10.2,va='top',linespacing=1.42 if baseline else 1.55)
        pdf.savefig(fig);plt.close(fig)
        for case,(_, curves, _) in checked.items():
            kw={'subtitle':'Archived control: primary-101 removal, matched births, and primary elastic energy jump'} if case=='water230' else {}
            fig=draw(CASELABEL[case],curves,**kw);pdf.savefig(fig);plt.close(fig)
        fig=start('Primary IDD：误差汇总',len(cases)+2,SUFFIX)
        fig.text(.075,.828,'GPU 初级连续计分只与 FLUKA 的 BEAMPART 对照。剂量误差列为 MAE / RMSE。',fontsize=11)
        grid=[row for case,v in checked.items() for row in rows(case,'primary',v[1],masks[case][0],True,baseline)]
        table(fig.add_axes([.075,.296,.85,.46]),columns,grid,widths,fs=9.1 if baseline else 10)
        fig.text(.075,.205,'绝对误差单位为 MeV/cm/入射质子，峰归一误差单位为百分点。\n'
                 'Primary 和 Total 使用相同的全域深度箱及入口平台箱；两种分量分别以各自峰值归一。\n'
                 +PEAK_NOTE+('\n'+BASELINE_NOTE+'\n'+BASELINE_PRIMARY_NOTE if baseline else ''),
                 fontsize=9.6 if baseline else 10.3,va='top',linespacing=1.5 if baseline else 1.55)
        pdf.savefig(fig);plt.close(fig)
    return completed,report_metrics(checked,masks),{case:v[2] for case,v in checked.items()}


def attach(target, appendix):
    with tempfile.TemporaryDirectory(prefix='.idd-append-',dir=target.parent) as stage:
        updated=Path(stage)/target.name
        with fitz.open(target) as doc, fitz.open(appendix) as source:
            first=next((i for i in range(len(doc)) if TITLE in doc[i].get_text()),len(doc))
            base=[p.get_pixmap(matrix=fitz.Matrix(.5,.5)).digest for p in list(doc)[:first]]
            if first<len(doc):
                assert len(doc)-first in (5,6) and 'Primary IDD：误差汇总' in doc[-1].get_text(), 'Existing appendix not at end or has unexpected length'
                doc.delete_pages(first,len(doc)-1)
            doc.insert_pdf(source)
            doc.save(updated,garbage=3,deflate=True)
        with fitz.open(updated) as result, fitz.open(appendix) as source:
            new_len=len(result)
            assert new_len==first+len(source)
            assert TITLE in result[first].get_text()
            assert all(result[i].get_pixmap(matrix=fitz.Matrix(.5,.5)).digest==d for i,d in enumerate(base))
            for j,p in enumerate(source):
                assert p.get_pixmap(matrix=fitz.Matrix(.5,.5)).digest==result[first+j].get_pixmap(matrix=fitz.Matrix(.5,.5)).digest
        updated.chmod(target.stat().st_mode & 0o777)
        updated.replace(target)
        print(f'{target}: appendix pages {first+1}–{new_len}',flush=True)


def wait_for_material_queue():
    qfile=WORK/'queue_status.json'
    pid=int((WORK/'queue.pid').read_text())
    proc=Path(f'/proc/{pid}/status')
    print(f'Waiting for six material runs to pass verification (queue PID {pid})',flush=True)
    while True:
        states=json.loads(qfile.read_text())
        expected={f'{c}_angle{n}' for c in CASES for n in (11,21)}
        assert states.keys()==expected
        if all(s=='complete' for s in states.values()):
            print('All six material runs verified',flush=True)
            return
        if 'failed' in states.values():
            raise RuntimeError(f'Material run failed: {states}')
        try:
            active='\nState:\tZ' not in proc.read_text()
        except FileNotFoundError:
            active=False
        if not active:
            raise RuntimeError(f'Queue exited before verification: {states}')
        time.sleep(8)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdf',nargs='*',type=Path)
    p.add_argument('--four-cases',action='store_true',help='include both verified Water230 archive grids')
    p.add_argument('--wait',action='store_true',help='wait for all six new material runs before publishing')
    p.add_argument('--preview',type=Path,help='render only to this path, without updating target PDFs or tables')
    a=p.parse_args()
    if a.preview:
        assert not a.pdf and not a.wait
        n,_,_=render(a.preview,four_cases=a.four_cases)
        print(f'Preview: {n}/{8 if a.four_cases else 6} verified GPU results')
        return
    assert a.pdf
    for x in a.pdf:
        assert x.is_file(),x
    if a.wait:
        wait_for_material_queue()
    out=WORK/'analysis'
    appendix=out/('four_case_idd_appendix.pdf' if a.four_cases else 'material_results_appendix.pdf')
    with tempfile.TemporaryDirectory(prefix='.material-snapshot-',dir=appendix.parent) as stage:
        tmp=Path(stage)/appendix.name
        n,metrics,provenance=render(tmp,four_cases=a.four_cases,require_complete=a.wait)
        tmp.replace(appendix)
    if a.four_cases:
        with (out/'four_case_mae_rmse.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
        write(out/'four_case_report.json',dict(verified_gpu_runs=n,requested=8,provenance=provenance,metrics=metrics))
    for x in a.pdf:
        attach(x,appendix)
    print(f'{n}/{8 if a.four_cases else 6} verified GPU results in appendix',flush=True)


if __name__=='__main__':
    main()
