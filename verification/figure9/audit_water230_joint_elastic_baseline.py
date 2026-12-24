#!/usr/bin/env python3
"""Reproduce the measured 101 table and matched-score controls in a new directory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_original_equation_inputs import RAW, csvout
from compare_water230_joint_grid_dose import metrics

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT/'results/water230-primary-sigma101-20261216'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest=json.loads((ARCHIVE/'angle21/full/run_manifest.json').read_text())
    for path in RAW:
        assert sha(path)==manifest['event_rate_meta']['raw_sha256'][str(path)]
    events=[np.genfromtxt(p,delimiter=',',names=True) for p in RAW]
    energy=events[0]['energy_mid_mev']
    np.testing.assert_array_equal(energy,events[1]['energy_mid_mev'])
    command=manifest['command']
    base=Path(command[command.index('--data')+1])/'cross_total.txt'
    assert sha(base)==manifest['frozen_inputs_sha256'][str(base)]
    old=np.loadtxt(base)
    table=old.copy()
    rows=[]
    for i in range(0,len(energy),20):
        sl=slice(i,i+20)
        n=np.array([a['inelastic_101_count'][sl].sum() for a in events])
        l=np.array([a['track_length_cm'][sl].sum() for a in events])
        assert np.all(l>=0) and np.all(n>=0)
        rows.append(dict(energy=float(np.mean(energy[sl])),low_edge_MeV=1+i*.518,
                         events=int(n.sum()),path_cm=float(l.sum()),
                         rate_cm_inv=float(n.sum()/l.sum()) if l.sum() else 0,
                         rate_1_cm_inv=float(n[0]/l[0]) if l[0] else 0,
                         rate_2_cm_inv=float(n[1]/l[1]) if l[1] else 0,
                         poisson_SE_cm_inv=float(np.sqrt(n.sum())/l.sum()) if l.sum() else 0))
    selected=[r for r in rows if r['events']>=200 and r['low_edge_MeV']>=11]
    x=np.array([r['energy'] for r in selected]); y=[r['rate_cm_inv'] for r in selected]
    used=(energy>=x[0])&(energy<=x[-1]);table[used]=np.interp(energy[used],x,y)
    p=output/'primary_sigma101_cm_inverse.txt'
    np.savetxt(p,table,fmt='%.17g')
    assert sha(p)==manifest['event_rate_sha256']
    csvout(output/'primary_sigma101_independent_bins.csv',rows)
    out=dict(input_hashes={str(p):sha(p) for p in RAW}, sigma_sha256=sha(p),
             replaced_centers_MeV=x[[0,-1]].tolist(), affected_groups=int(used.sum()),
             sigma_at_incident_group_cm_inv=dict(energy=float(energy[np.argmin(abs(energy-230))]),
                 old=float(old[np.argmin(abs(energy-230))]), new=float(table[np.argmin(abs(energy-230))])),
             scores={})
    lines=['# Water230：阶段一，同口径对照与实测初级移除率','',
           '重新对两份独立 FLUKA 事件/路径归档做事件数 ÷ 实际路程，未用任何 IDD 或经验倍率。',
           '500 群输出逐字节复现已验证的 σ101 表；箱覆盖外继续使用旧率。101 是初级非弹性终止，100 核弹性不计为终止。','',
           '|角网格|共享的 FLUKA 计分目标|原率峰高 → 实测率|原率全局绝对 MAE → 实测率|',
           '|--:|:--|--:|--:|']
    for n in (11,21):
        directory=ARCHIVE/f'angle{n}/analysis'
        d=np.genfromtxt(directory/'idd_curves.csv',delimiter=',',names=True)
        st=json.loads((directory/'idd_metrics.json').read_text())
        assert len(d)==2000 and np.isfinite(np.column_stack([d[k] for k in d.dtype.names])).all()
        out['scores'][n]={}
        for k,label in [('primary','初级连续代理 / BEAMPART'),('secondary','匹配次级质子'),
                        ('matched_protons','初级 + 匹配次级'),('hybrid_total','混合总量（含 FLUKA 互补计分）')]:
            f=d[k+'_FLUKA']; a,b=[d[k+'_'+v] for v in ('baseline','sigma101')]
            vals={s:metrics(d['depth_cm'],v,f) for s,v in [('baseline',a),('sigma101',b)]}
            out['scores'][n][k]=vals
            if k=='hybrid_total':
                for s in vals:
                    np.testing.assert_allclose(vals[s]['peak_MeV_per_cm'],st[s][k]['peak_MeV_per_cm'],atol=1e-12)
            mae=lambda y: np.mean(abs(y-f))
            lines.append(f'|{n}×{n}|{label}|{a.max():.5f} → {b.max():.5f}|{mae(a):.5f} → {mae(b):.5f}|')
    lines += ['', '剂量单位 MeV/cm/入射质子，按全 40 cm 计算绝对误差。混合总量的互补项来自参考，仅作归因，不算独立总剂量预测。',
              '初级连续计分是 BEAMPART 的可比代理，仍有受到 1 MeV 截断、δ 电子沉积范围等因素的差异。']
    (output/'matched_score_audit.md').write_text('\n'.join(lines)+'\n')
    (output/'matched_score_audit.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    audit(p.parse_args().output)
