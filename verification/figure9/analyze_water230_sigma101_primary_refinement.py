"""Compare matched primary currents and close interval particle number balances."""
import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_water230_joint_peak_attribution import read, spectrum_score
from analyze_water230_joint_fluka_residual import fluka_scores
from run_water230_sigma101_primary_refinement import ARCHIVE, REFERENCE, ROOT, WORK, sha

PLANES = (6.,20.,28.,30.,31.,32.,32.4,32.56,32.7,32.9,33.2,34.)
INTERVALS = ((0.,6.),(6.,20.),(20.,28.),(28.,32.56),(20.,32.56),(32.56,33.2))
SEEDS = (1231307,2231307)
MODEL31 = WORK/'angle31_steps1700'
OUT = WORK/'analysis'
FATES = ('inelastic','stop_no_elastic','stop_after_elastic','escape','other_terminal',
         'forward_below_1_MeV','no_recorded_forward_crossing')


def raw_fluka(seed):
    folder = ROOT/'primary_history_attribution'/f'n200000_s{seed}'
    meta = json.loads((folder/'manifest.json').read_text())
    status = json.loads((folder/'status.json').read_text())
    assert status['complete'] and meta['seed'] == seed
    assert meta['planes_cm'] == list(PLANES) and meta.get('lateral_half_width_cm',4)==4
    deck = folder/'attribution.inp'
    assert sha(deck) == meta['input_sha256'] and 'RPP target -4 4 -4 4 0.0 40' in deck.read_text()
    n = meta['histories']
    paths = [folder/f'attribution001_{suffix}.csv' for suffix in ('HISTORY','PRIMARY_CROSSINGS')]
    hashes = {p.name:sha(p) for p in paths}
    for name,hsh in hashes.items():
        assert hsh == status['csv_sha256'][name]
    # Use loadtxt for the large first-crossing table, preserving file order when deduplicating.
    def load(path):
        with path.open() as f:
            names = f.readline().strip().split(',')
            return np.loadtxt(f, delimiter=',', dtype=[(name,np.float64) for name in names])
    hist,cross = map(load,paths)
    np.testing.assert_array_equal(hist['history'],np.arange(1,n+1))
    assert np.all((cross['history']>=1)&(cross['history']<=n)&(cross['weight']==1))
    assert np.all((cross['particle']==1)&(cross['generation']==1)&(cross['cos_depth']>0)&
                  (cross['prior_inelastic101']==0))
    np.testing.assert_array_equal(cross['depth_cm'], np.array(PLANES)[cross['plane'].astype(int)-1])
    keys = (cross['history'].astype(np.int64)-1)*len(PLANES)+cross['plane'].astype(np.int64)-1
    _,first = np.unique(keys,return_index=True)
    by_depth = {x:cross[first[cross['depth_cm'][first]==x]] for x in PLANES}
    crossing = {}
    for x, data in by_depth.items():
        raw = np.zeros(n,bool)
        live = raw.copy()
        ids = data['history'].astype(int)-1
        raw[ids] = True
        live[ids[data['energy_MeV']>=1]] = True
        crossing[x] = (raw,live)
    crossing[0.] = (np.ones(n,bool),np.ones(n,bool))
    provenance = dict(folder=str(folder), histories=n, raw_sha256=hashes,
                      input_sha256=meta['input_sha256'], repeated_forward_rows=len(cross)-len(first))
    intervals = []
    for a,b in INTERVALS:
        entry = crossing[a][1]
        raw,live = crossing[b]
        missing = entry & ~live
        before = missing & ~raw & (hist['max_z_cm']<b)
        fate = hist['fate']
        stop = before & (fate==12)
        died = dict(inelastic=before&(fate==101), stop_no_elastic=stop&(hist['fate_elastic100']==0),
                    stop_after_elastic=stop&(hist['fate_elastic100']>0), escape=before&np.isin(fate,[14,900]),
                    other_terminal=before&~np.isin(fate,[12,101,14,900]), forward_below_1_MeV=missing&raw,
                    no_recorded_forward_crossing=missing&~raw&~before)
        np.testing.assert_array_equal(np.sum(list(died.values()),axis=0),missing)
        intervals.append(dict(start=float(a),end=float(b),entry=int(entry.sum()),
                              escaped_with_elastic=int((died['escape']&(hist['fate_elastic100']>0)).sum()),
                              end_count=int(live.sum()),survive=int((entry&live).sum()),
                              new_after_start=int((live&~entry).sum()),
                              **{key:int(mask.sum()) for key,mask in died.items()}))
    return n, by_depth, intervals, provenance


def fluka_interval(seed_data, j):
    per_seed = [s[2][j] for s in seed_data]
    row = {key:sum(s[key] for s in per_seed) for key in per_seed[0] if key not in ('start','end')}
    n = sum(s[0] for s in seed_data)
    row.update(start=per_seed[0]['start'],end=per_seed[0]['end'],n=n,
               per_seed={str(k):v for k,v in zip(SEEDS,per_seed)})
    disappear = sum(row[key] for key in FATES)
    assert row['entry']-row['end_count'] == disappear-row['new_after_start']
    row['per_incident'] = {k:row[k]/n for k in (*FATES,'new_after_start','entry','end_count')}
    row['per_incident']['net_loss'] = (row['entry']-row['end_count'])/n
    row['provided_entry'] = {k:row[k]/row['entry'] for k in (*FATES,'survive')}
    return row


def same_primary_inputs(path):
    for name in ('stopping_faces_audit.csv','straggling_audit.csv','sigma101_coefficients.csv'):
        assert sha(path/name) == sha(REFERENCE/name), (path,name)


def number_ledger(path, steps, spectra=None):
    cn,tr,jump = [read(path/f) for f in ('cn_number_ledger.csv','transport_number_ledger.csv',
                                        'primary_elastic_energy_ledger.csv')]
    assert len(cn)==2*steps and len(tr)==steps and len(jump)==4*steps
    np.testing.assert_array_equal(cn['call'],np.arange(2*steps))
    np.testing.assert_array_equal(tr['step'],np.arange(1,steps+1))
    np.testing.assert_array_equal(jump['call'],np.arange(4*steps))
    np.testing.assert_array_equal(jump['dx_cm'],.005)
    a,b,c,d = [jump[phase::4] for phase in range(4)]
    ca,cb = cn[::2],cn[1::2]
    for left,right in ((a['number_after'],ca['number_old']),(ca['number_new'],b['number_before']),
                       (b['number_after'],tr['number_before']),(tr['after_transverse2'],c['number_before']),
                       (c['number_after'],cb['number_old']),(cb['number_new'],d['number_before']),
                       (d['number_after'][:-1],a['number_before'][1:])):
        np.testing.assert_allclose(left,right,rtol=0,atol=3e-13)
    j = np.r_[a['number_before'][0],d['number_after']]
    np.testing.assert_allclose(j[0],1,rtol=0,atol=5e-13)
    np.testing.assert_allclose(cn['number_old']-cn['number_new'],cn['loss_total'],rtol=0,atol=3e-13)
    if spectra is not None:
        for x in np.unique(spectra['depth_cm']):
            np.testing.assert_allclose(spectra['number_current'][spectra['depth_cm']==x].sum(),
                                       j[round(x/.02)],rtol=0,atol=3e-13)
    loss = dict(inelastic=cn['inelastic'].reshape(-1,2).sum(axis=1),
                stopping_flux=cn['stopping_flux'].reshape(-1,2).sum(axis=1),
                straggling_boundary=cn['straggling_boundary'].reshape(-1,2).sum(axis=1),
                elastic_jump=np.sum((jump['number_before']-jump['number_after']).reshape(-1,4),axis=1),
                transverse=tr['number_before']-tr['after_transverse1']+tr['after_angle']-tr['after_transverse2'],
                angle_boundary=tr['after_transverse1']-tr['after_angle'])
    np.testing.assert_allclose(j[:-1]-j[1:],sum(loss.values()),rtol=0,atol=7e-13)
    out={}
    for a,b in (*INTERVALS, (0.,steps*.02)):
        lo,hi=round(a/.02),round(b/.02)
        if hi<=steps:
            values={k:float(v[lo:hi].sum()) for k,v in loss.items()}
            values['total']=float(j[lo]-j[hi])
            values['residual']=values['total']-sum(values[k] for k in loss)
            out[f'{a:g}-{b:g}']=values
    return out


def archived_ledger(path, spectra):
    """Use the two CN half-step brackets already in the elastic jump log."""
    j=read(path/'primary_elastic_energy_ledger.csv')
    c=read(path/'cn_energy_ledger.csv')
    c=c[c['secondary']==0]
    a,b,k,d=[j[phase::4] for phase in range(4)]
    expected=2000
    assert len(c)==2*expected and len(j)==4*expected
    np.testing.assert_array_equal(j['call'],np.arange(4*expected))
    np.testing.assert_array_equal(c['dt'],.01)
    np.testing.assert_allclose(a['number_before'][1:],d['number_after'][:-1],rtol=0,atol=3e-13)
    np.testing.assert_allclose(a['current_after'],c['energy_old'][::2],rtol=0,atol=3e-12)
    np.testing.assert_allclose(k['current_after'],c['energy_old'][1::2],rtol=0,atol=3e-12)
    np.testing.assert_allclose(b['current_before'],c['energy_new'][::2],rtol=0,atol=3e-12)
    np.testing.assert_allclose(d['current_before'],c['energy_new'][1::2],rtol=0,atol=3e-12)
    checkpoints=np.r_[a['number_before'][0],d['number_after']]
    for x in np.unique(spectra['depth_cm']):
        np.testing.assert_allclose(spectra['number_current'][spectra['depth_cm']==x].sum(),
                                   checkpoints[round(x/.02)],rtol=0,atol=3e-13)
    assert np.min(spectra['E_lo'])==1.0  # ledger cutoff column is E_min times its particle flux
    adv=(c['dt']*.5*(c['cutoff_old']+c['cutoff_new'])).reshape(-1,2).sum(axis=1)
    cn=a['number_after']-b['number_before']+k['number_after']-d['number_before']
    split=dict(stopping_flux=adv,cn_inelastic_plus_straggling_boundary=cn-adv,
               transverse_plus_angle_boundary=b['number_after']-k['number_before'],
               elastic_jump=(j['number_before']-j['number_after']).reshape(-1,4).sum(axis=1))
    np.testing.assert_allclose(checkpoints[:-1]-checkpoints[1:],sum(split.values()),rtol=0,atol=7e-13)
    out={}
    for x,y in INTERVALS:
        lo,hi=round(x/.02),round(y/.02)
        row={key:float(value[lo:hi].sum()) for key,value in split.items()}
        row['total']=float(checkpoints[lo]-checkpoints[hi])
        row['residual']=row['total']-sum(row[k] for k in split)
        out[f'{x:g}-{y:g}']=row
    return out


def plot(rows, intervals, models):
    x = [r['depth_cm'] for r in rows]
    fig, (ax,bx,cx) = plt.subplots(3,1,figsize=(9,9.5),layout='constrained')
    ref=np.array([r['FLUKA']['number'] for r in rows]);refseed=np.array([r['FLUKA']['per_seed'] for r in rows])
    ax.fill_between(x,100*(refseed.min(axis=1)-ref),100*(refseed.max(axis=1)-ref),color='0.8',label='FLUKA seed spread')
    for n in models:
        y=np.array([r['model'].get(n,{}).get('number',np.nan) for r in rows])
        c,=ax.plot(x,100*(y-ref),'o-',label=f'{n} × {n}')
        bx.plot(x,[r['model'].get(n,{}).get('number_term',np.nan) for r in rows], 'o-',color=c.get_color(),label=f'{n} × {n}: count')
        bx.plot(x,[r['model'].get(n,{}).get('spectrum_term',np.nan) for r in rows], ':',color=c.get_color(),label=f'{n} × {n}: spectrum')
    for p in (ax,bx):
        p.axhline(0,color='0.5',lw=.7)
        p.axvspan(32.56,33.2,color='0.95',zorder=0)
        p.set_xlim(5.4,34.5)
        p.set_xlabel('Depth (cm)')
        p.legend(loc='best',ncol=2,fontsize=8)
    ax.set_ylabel('Primary crossing excess\n(pp of incident histories)')
    bx.set_ylabel('Common S(E) proxy difference\n(MeV/cm / incident proton)')
    pos=np.arange(len(intervals))
    colors=('tab:red','tab:blue','tab:cyan','tab:orange','0.4','tab:olive','0.7')
    base=np.zeros(len(intervals))
    for key,c in zip(FATES,colors):
        share=np.array([i['per_incident'][key]*100 for i in intervals])
        cx.bar(pos,share,bottom=base,width=.55,color=c,label=key.replace('_',' '))
        base+=share
    cx.set_xticks(pos,[f'{i["start"]:g}–{i["end"]:g}' for i in intervals]);cx.set_xlabel('FLUKA cohort interval (cm)')
    cx.set_ylabel('FLUKA cohort losses\n(pp of incident histories)')
    cx.legend(fontsize=7,ncol=2)
    fig.suptitle('Water230: primary crossing residual and FLUKA terminal fates')
    fig.savefig(OUT/'primary_crossing_refinement.pdf');plt.close(fig)


def write_summary(rows,intervals,ledgers,completed):
    depths=(6.,20.,28.,32.56,33.2)
    detail=['# Water230 初级穿越数核对', '',
            f'31×31 求解状态：{"完成 34 cm，并通过数量账和 PCG 检查" if completed else "尚未完成；只列已写入的穿越平面"}。', '',
            '| 深度 (cm) | FLUKA | 11×11 | 21×21 | 31×31 |', '|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['depth_cm'] in depths:
            line=[f"{row['depth_cm']:g}",f"{row['FLUKA']['number']:.8f}"]
            line.extend(f"{row['model'][n]['number']:.8f}" if n in row['model'] else '—' for n in ('11','21','31'))
            detail.append('| '+' | '.join(line)+' |')
    detail.extend(['','单位：穿越数／入射质子。', '',
                   '| 区间 (cm) | 对照 | 区间净损失／入射 | 条件留存 | 终点相对 FLUKA |',
                   '|---|---|---:|---:|---:|'])
    for i in intervals:
        span=f"{i['start']:g}–{i['end']:g}"
        detail.append(f"| {span} | FLUKA | {i['per_incident']['net_loss']:.8f} | {100*i['provided_entry']['survive']:.4f}% | — |")
        for n,m in i['model'].items():
            detail.append(f"| {span} | {n}×{n} | {m['loss']:.8f} | {100*m['retention']:.4f}% | {100*m['end_excess']/i['per_incident']['end_count']:+.4f}% |")
    if completed:
        detail.extend(['','| 31×31 损失机制 | 6–20 cm | 32.56–33.20 cm |','|---|---:|---:|'])
        for key in ledgers['31']['6-20']:
            detail.append(f"| {key} | {ledgers['31']['6-20'][key]:.9g} | {ledgers['31']['32.56-33.2'][key]:.9g} |")
    detail.extend(['','[对照图](primary_crossing_refinement.pdf) · [逐深度与分步数量账](primary_crossing_refinement.json) · [FLUKA 命运计数](fluka_interval_fates.csv)'])
    (OUT/'summary.md').write_text('\n'.join(detail)+'\n')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--wait-on-pid',type=int,help='Wait for the already running solver wrapper before postprocessing')
    args = cli.parse_args()
    if args.wait_on_pid is not None:
        proc = Path('/proc')/str(args.wait_on_pid)
        while proc.is_dir() and not (MODEL31/'status.json').is_file():
            time.sleep(15)
        assert (MODEL31/'status.json').is_file(), 'Solver wrapper ended without recording status'
        assert json.loads((MODEL31/'status.json').read_text())['returncode']==0, '31x31 solver failed; check run.log'
    OUT.mkdir(exist_ok=True)
    fluka = [raw_fluka(seed) for seed in SEEDS]
    intervals = [fluka_interval(fluka,j) for j in range(len(INTERVALS))]
    n_total = sum(s[0] for s in fluka)
    models = {str(n):ARCHIVE/f'angle{n}/full' for n in (11,21)}
    completed = (MODEL31/'status.json').is_file() and json.loads((MODEL31/'status.json').read_text())['returncode']==0
    if (MODEL31/'primary_crossing_spectrum.csv').exists():
        models['31']=MODEL31
    table = read(REFERENCE/'stopping_faces_audit.csv')
    e,s = table['energy_MeV'],table['primary_stopping_MeV_per_cm']
    spectra = {}
    provenance = dict(fluka={str(k):v[3] for k,v in zip(SEEDS,fluka)}, models={})
    for n,folder in models.items():
        same_primary_inputs(folder)
        path = folder/'primary_crossing_spectrum.csv'
        if n!='31':
            status=json.loads((folder/'status.json').read_text())
            assert status['complete'] and sha(path)==status['hashes']['primary_crossing_spectrum.csv']
        provenance['models'][n]=dict(path=str(path), spectrum_sha256=sha(path),
                                    manifest_sha256=sha(folder/'run_manifest.json'))
        spectra[n]=read(path)
    rows=[]
    for x in PLANES:
        data=[v[1][x][v[1][x]['energy_MeV']>=1] for v in fluka]
        raw=np.concatenate(data)
        f=fluka_scores(raw,n_total,e,s)
        f.update(per_seed=[len(a)/v[0] for a,v in zip(data,fluka)],
                 square_chart_lower=float(np.count_nonzero(raw['cos_depth']>=1/np.sqrt(2))/n_total),
                 square_chart_upper=float(np.count_nonzero(raw['cos_depth']>=1/np.sqrt(3))/n_total))
        row=dict(depth_cm=x,FLUKA=f,model={})
        for n,spec in spectra.items():
            a=spec[abs(spec['depth_cm']-x)<1e-8]
            if n=='31' and not completed and len(a)<500:
                continue
            assert len(a)==500
            np.testing.assert_array_equal(a['E_lo'],e[:-1]); np.testing.assert_array_equal(a['E_hi'],e[1:])
            m,_=spectrum_score(a,s)
            dm=m['number']-f['number']
            ds=m['mean_stopping_no_path']-f['mean_stopping_no_path']
            number=dm*(m['mean_stopping_no_path']+f['mean_stopping_no_path'])/2
            shape=ds*(m['number']+f['number'])/2
            np.testing.assert_allclose(number+shape,m['stopping_no_path']-f['stopping_no_path'],atol=2e-12)
            m.update(number_delta=dm,number_term=number,spectrum_term=shape,common_proxy_delta=number+shape)
            row['model'][n]=m
        rows.append(row)
    counts={x['depth_cm']:{n:v['number'] for n,v in x['model'].items()} for x in rows}
    counts[0.]={n:1. for n in models}
    for i in intervals:
        i['model']={}
        a,b=i['start'],i['end']; ref=i['per_incident']
        for n in models:
            if n not in counts[a] or n not in counts[b]:
                continue
            ja,jb=counts[a][n],counts[b][n]
            i['model'][n]=dict(start=ja,end=jb,loss=ja-jb,retention=jb/ja,
                               start_excess=ja-ref['entry'],end_excess=jb-ref['end_count'],
                               loss_shortfall=ref['net_loss']-(ja-jb),
                               end_excess_at_matched_entry=ref['entry']*(jb/ja-ref['end_count']/ref['entry']))
    ledgers={n:archived_ledger(models[n],spectra[n]) for n in ('11','21')}
    ledgers['21_smoke']=number_ledger(WORK/'angle21_steps12',12)
    pcg=[]
    if completed:
        ledgers['31']=number_ledger(MODEL31,1700,spectra['31'])
        pcg=[dict(v.split('=',1) for v in l.split()[1:]) for l in (MODEL31/'run.log').read_text().splitlines() if l.startswith('PCG_AUDIT ')]
        assert len(pcg)==2
        assert all(float(v['max_true_rel'])<1e-9 and all(int(v[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter')) for v in pcg)
    result=dict(fine_grid_complete=completed,fine_grid_available_planes_cm=[r['depth_cm'] for r in rows if '31' in r['model']],
                provenance=provenance,rows=rows,intervals=intervals,
                model_number_ledgers=ledgers,pcg_audits_31=pcg)
    (OUT/'primary_crossing_refinement.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'fluka_interval_fates.csv').open('w',newline='') as f:
        keys=['start','end','n','entry','end_count','survive','new_after_start',*FATES,'escaped_with_elastic']
        out=csv.DictWriter(f,keys,extrasaction='ignore'); out.writeheader();out.writerows(intervals)
    plot(rows,intervals,models)
    write_summary(rows,intervals,ledgers,completed)
    print(f'{OUT}: 31x31 complete={completed}')


if __name__=='__main__':
    main()
