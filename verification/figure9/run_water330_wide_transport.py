#!/usr/bin/env python3
"""Water230 with the Water330 calibration on a full [-2,2]^2, 21x21 chart."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess

import numpy as np

import run_water230_wide_transport as wide
import run_water330_sigma101_table as cal
from run_water230_full_fine_t import ROOT, digest, write

OUT = ROOT/'results/water330-wide-transport-angle21-20261228'
OLD = cal.OUT/'gpu/water230'
BIRTH = OUT/'input/joint_source_angle21_chart4.bin'
read = wide.control.read


def source_inputs():
    cal.configure_grid()
    manifest = json.loads((cal.OUT/'water330_sigma101_manifest.json').read_text())
    rows = []
    for name, sha in manifest['source_files'].items():
        p = ROOT.parents[1]/name
        assert digest(p/'manifest.json') == sha
        rows.append(cal.lineage.read(p))
    path = np.sum([a[3][:,1] for a in rows],axis=0)
    k,cut,ek,coverage,_ = cal.joint.energy(np.concatenate([a[0] for a in rows]),path)
    BIRTH.parent.mkdir(parents=True,exist_ok=True)
    info = cal.sigma.write_birth_table(BIRTH.parent,21,k,cut,ek,coverage,chart_width=4.,acceptance_half_width=2.)
    old = read(cal.OUT/'input/birth_axial_angle11.csv')
    new = read(BIRTH.parent/'birth_axial_angle21_chart4.csv')
    for key in old.dtype.names:
        np.testing.assert_allclose(old[key],new[key],rtol=1e-14,atol=1e-14)
    write(BIRTH.parent/'birth_manifest.json',{'projection':info,'original_history_manifests':manifest['source_files'],
          'axis_rates_match_previous_330_source':True,'transport_half_width':2,'angles':[21,21]})
    print('330-calibration birth source rebuilt. Rates for an axial parent match the archived source.',flush=True)


def gpu():
    base = OLD/'run_manifest.json'; m = json.loads(base.read_text())
    assert '--eq15-straggling' in m['command'] and not m['primary_elastic_jump']
    assert m['grid']['Ng']==700 and m['beam_energy_MeV']==230
    env = dict(m['environment'])
    assert m['sigma101_sha256']==digest(env['BFPN_WATER230_PRIMARY_SIGMA101'])
    assert m['matched_101_birth_sha256']==digest(env['BFPN_JOINT_BIRTH_SOURCE'])
    new = json.loads((BIRTH.parent/'birth_manifest.json').read_text())
    assert new['projection']['sha256']==digest(BIRTH)
    env['BFPN_JOINT_BIRTH_SOURCE'] = str(BIRTH)
    # Record the original planes as well as the two 230-case peak diagnostics.
    env['BFPN_NUMBER_AUDIT'] = ' '.join(map(str,sorted(set(map(int,env['BFPN_NUMBER_AUDIT'].split())) | {300,1000,1400,1628})))
    opts = {k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
    opts.update(env)
    out=OUT/'gpu'; out.mkdir(exist_ok=True)
    cmd = m['command'].copy(); cmd[0] = str(OUT/'build'/wide.BINARY.name)
    for k,v in [('--nmu','21'),('--nom','21'),('--lu','4'),('--lv','4'),('--output-dir',str(out))]:
        cmd[cmd.index(k)+1] = v
    write(out/'run_manifest.json',{'base_manifest':str(base),'command':cmd,'environment':env,'sigma101_sha256':m['sigma101_sha256'],
          'matched_101_birth_sha256':digest(BIRTH),'solver_sha256':digest(cmd[0]),'T':m['T'],'primary_elastic_jump':False})
    print('START GPU: Water230 with Water330 calibration, 700 groups, full angular domain ±2, 21x21.',flush=True)
    with (out/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd],cwd=out,env=opts,stdout=log,stderr=subprocess.STDOUT,check=True)
    text = (out/'run.log').read_text()
    assert 'Step 2000, t = 40/40' in text and 'Solver completed.' in text


def report():
    import matplotlib.pyplot as plt
    g=OUT/'gpu'; out=OUT/'analysis'; out.mkdir(exist_ok=True)
    for name in ('sigma101_coefficients.csv','stopping_faces_audit.csv','straggling_audit.csv'):
        assert digest(g/name)==digest(OLD/name),name
    ref=read(wide.OUT/'analysis/water230_wide_transport_idd.csv')
    old=read(cal.OUT/'analysis/corrected_sigmaE1/water230_idd.csv')
    p=read(g/'dose_components_audit.csv'); s=read(g/'secondary_score_partition.csv'); x=ref['depth_cm']
    np.testing.assert_allclose(old['depth_cm'],x,rtol=0,atol=2e-11)
    for a in (p,s): np.testing.assert_allclose(a['depth_cm']-.01,x,rtol=0,atol=2e-11)
    f0,f1=ref['FLUKA_primary'],ref['FLUKA_total']; p0=p['primary_continuous']; t0=p0+s['secondary_continuous']
    curves=[('330 table, ±1 domain',old['GPU_primary'],old['GPU_total']),('330 table, ±2 domain',p0,t0),
            ('230 table, ±2 domain',ref['GPU_wide_primary'],ref['GPU_wide_total'])]
    norm=lambda d:100*np.maximum(d,0)/d.max()
    errors=lambda d:{'mae':float(abs(d).mean()),'rmse':float(np.sqrt(np.mean(d*d)))}
    m={'reference':'Same Water230 ±2 FLUKA scoring as the old 230-table wide transport experiment','models':{}}
    for name,a,b in curves:
        m['models'][name]={part:{'normalized_pp':errors(norm(y)-norm(f)),'raw_MeV_per_cm':errors(y-f),
            'peak_bias_percent':float(100*(y.max()/f.max()-1)),'GPU_peak_depth_cm':float(x[y.argmax()]),
            'FLUKA_peak_depth_cm':float(x[f.argmax()])} for part,y,f in [('Primary',a,f0),('Matched Total',b,f1)]}
        m['models'][name]['secondary_integral_MeV_per_incident']=float(.02*(b-a).sum())
    c=read(g/'primary_crossing_spectrum.csv'); c0=read(OLD/'primary_crossing_spectrum.csv')
    def counts(s):
        u={}
        for z in np.unique(s['depth_cm']):
            v=s['number_current'][s['depth_cm']==z]
            assert len(v)==700
            u[f'{z:.2f}']=float(v.sum())
        return u
    m['primary_crossings']={'330 narrow':counts(c0),'330 wide':counts(c)}
    fig,axes=plt.subplots(2,2,figsize=(11.7,8.3),layout='constrained')
    fig.suptitle('Water230 | 330 MeV calibration, narrow vs full wide transport | same FLUKA reference')
    for (ax0,ax1),part,f,i in zip(axes,('Primary','Matched Total'),(f0,f1),(1,2)):
        for ax,conv,unit in [(ax0,lambda v:v,'MeV/cm per incident proton'),(ax1,norm,'% of own peak')]:
            ax.plot(x,conv(f),'k--',label='FLUKA')
            for data,style in zip(curves,('C1:','C0-','C2-.')): ax.plot(x,conv(data[i]),style,label=data[0])
            ax.set(xlim=(0,40),xlabel='Depth (cm)',ylabel=unit,title=part); ax.grid(alpha=.25); ax.legend()
    fig.savefig(out/'water330_calibration_wide_transport_water230_idd.pdf'); plt.close(fig)
    np.savetxt(out/'water330_calibration_wide_transport_water230_idd.csv',np.column_stack([x,f0,f1,*(k for a in curves for k in a[1:])]),
               delimiter=',',comments='',header='depth_cm,FLUKA_primary,FLUKA_total,GPU_330_narrow_primary,GPU_330_narrow_total,'
               'GPU_330_wide_primary,GPU_330_wide_total,GPU_230_wide_primary,GPU_230_wide_total')
    write(out/'water330_calibration_wide_transport_water230_metrics.json',m)
    print(json.dumps(m,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(wide.build,cal.OUT/'source700',OUT),pool.submit(source_inputs)]
        for job in jobs: job.result()
    gpu(); report()
