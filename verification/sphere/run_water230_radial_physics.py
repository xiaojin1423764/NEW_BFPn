#!/usr/bin/env python3
"""Water230 radial matched-dose controls: measured primary T, then paired 100 events."""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

import run_water_radial_energy_sweep as sweep

H = sweep.baseline.helper
BASE = sweep.ARCHIVE / 'water230/gpu_water230_tables/radial/C'
OUT = H.OUT / 'water230-primary-T-elastic-control'
FIG = sweep.baseline.FIGURE9
TABLE = FIG / 'measured_T_repair/fine_water_T/zero_path_absolute_T.csv'
KERNEL = FIG / 'results/water230-joint-elastic-20261217/input/angle11-joint/kernel.bin'
FLAG = 'BFPN_WATER230_ELASTIC_PAIRED'


def manifest(path):
    return json.loads(path.read_text())


def run(name, steps=2000, patched=False, elastic=False, measured=True):
    m = manifest(BASE/'manifest.json')
    for file, sha in m['inputs_sha256'].items():
        assert H.digest(file) == sha, file
    cmd = m['command'].copy()
    assert H.digest(cmd[0]) == m['binary_sha256']
    path = OUT/name
    path.mkdir(parents=True, exist_ok=True)
    cmd[cmd.index('--output-dir')+1] = str(path)
    if measured:
        assert patched
        cmd += ['--primary-straggling-absolute-table', str(TABLE)]
    if patched:
        cmd[0] = str(OUT/'build/bfp_full_metric_solver')
    if steps != 2000:
        cmd[cmd.index('--time')+1] = str(.02*steps)
    env = {**m['environment']}
    inputs = {**m['inputs_sha256']}
    if measured:
        inputs[str(TABLE)] = H.digest(TABLE)
    if elastic:
        assert patched
        meta = manifest(KERNEL.parent/'kernel_manifest.json')
        assert meta['n'] == 11 and meta['mode'] == 'joint'
        assert H.digest(KERNEL) == meta['kernel_sha256']
        assert meta['max_number_adjoint_residual'] < 1e-12 and meta['max_energy_adjoint_residual'] < 1e-10
        env[FLAG] = str(KERNEL)
        inputs[str(KERNEL)] = meta['kernel_sha256']
    record = {**m, 'command':cmd, 'environment':env, 'inputs_sha256':inputs,
              'binary_sha256':H.digest(cmd[0]), 'steps':steps}
    status = path/'status.json'
    if status.is_file() and manifest(status).get('state') == 'complete':
        if manifest(path/'manifest.json') != record:
            raise ValueError(f'Manifest mismatch in saved run: {path}')
        return path
    H.write(path/'manifest.json', record)
    H.write(status, dict(state='running'))
    try:
        H.logged(['stdbuf', '-oL', *cmd],path,'run.log',
                 {**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**env})
        for file in ('stopping_faces_audit.csv','sigma101_coefficients.csv','secondary_kernel_audit.csv'):
            assert H.digest(BASE/file) == H.digest(path/file), file
        t, base_t = (sweep.read(p/'straggling_audit.csv') for p in (path, BASE))
        for k in ('location','index','energy_MeV','secondary_T_MeV2_cm2_g'):
            np.testing.assert_array_equal(t[k], base_t[k])
        if measured:
            values = sweep.read(TABLE)
            expected = np.interp(t['energy_MeV'],values['energy_MeV'],values['straggling_MeV2_per_cm'])
        else:
            expected = base_t['primary_T_MeV2_cm2_g']
        np.testing.assert_allclose(t['primary_T_MeV2_cm2_g'],expected,atol=2e-13,rtol=0)
        log = (path/'run.log').read_text()
        audit = [dict(v.split('=',1) for v in line.split()[1:]) for line in log.splitlines() if line.startswith('PCG_AUDIT ')]
        assert sorted(x['id'] for x in audit) == ['0','1']
        for x in audit:
            assert x['grid']=='11x11' and float(x['max_true_rel']) <= 1e-9
            assert all(int(x[k])==0 for k in ('over_1e-9','significant_breakdown','significant_maxiter'))
        d = np.loadtxt(path/'idd_output.txt', ndmin=2)
        assert d.shape == (steps, 2) and np.isfinite(d).all()
        np.testing.assert_allclose(d[:,0], .02*np.arange(1,steps+1), atol=5e-12, rtol=0)
        checks = dict(pcg=audit)
        if elastic:
            ledger = sweep.read(path/'primary_paired_elastic_ledger.csv')
            assert len(ledger) == 4*steps
            for k,bound in (('number_residual',2e-10),('energy_residual',5e-8)):
                checks[k] = float(abs(ledger[k]).max())
                assert checks[k] <= bound
            for k in ('cut_number','backward_number','angular_boundary_number','recoil_energy'):
                checks[k] = float(ledger[k].sum())
        if steps == 2000:
            H.DENSITY = 1.
            lab, local = H.remap(sweep.RADIAL['C'],H.continuous_planes(path),verify_native=False)
            a = sweep.read(path/'dose_components_audit.csv')['primary_continuous']
            b = sweep.read(path/'secondary_score_partition.csv')['secondary_continuous']
            np.testing.assert_allclose(local,np.column_stack([a,a+b]),atol=2e-9,rtol=0)
            assert np.isfinite(lab).all()
            for series,key in ((lab,'AB_depth_cm'),(local,'beam_depth_cm')):
                np.savetxt(path/('idd_AB.csv' if series is lab else 'idd_beam.csv'),
                           np.column_stack([H.X,series]),delimiter=',',comments='',header=f'{key},primary,total')
        H.write(status, dict(state='complete', **checks))
        return path
    except BaseException:
        H.write(status,dict(state='failed'))
        raise


def patch_source(text):
    # Reuse the isolated paired-event operator, preserving sphere capture and
    # full secondary transport. It acts only on d_F/d_f_F, just like the prior jump.
    sys.path.insert(0,str(FIG))
    from run_water230_joint_elastic import patch
    text = patch(text)
    old = 'old_jump || !phys.primary_only || grid.Nmu!=grid.Nom'
    assert text.count(old) == 1
    text = text.replace(old,'old_jump || grid.Nmu!=grid.Nom')
    return text.replace('Paired events require the isolated uniform Water230 primary path',
                        'Paired events require the uniform Water230 chart')


def build():
    src = OUT/'source'
    if not src.exists():
        shutil.copytree(H.OUT/'source',src)
    original = H.OUT/'source/src/bfpm_solver.cu'
    new = src/'src/bfpm_solver.cu'
    new.write_text(patch_source(original.read_text()))
    shutil.copy2(FIG/'primary_joint_elastic.cuh',src/'src')
    main = (H.OUT/'source/src/main.cu').read_text()
    old = '                         !primary_straggling_absolute_table_path.empty())) {'
    assert main.count(old) == 1
    main = main.replace(old, '''                         (!primary_straggling_absolute_table_path.empty() &&
                          !(std::getenv("BFPN_AB_GEOMETRY_SPHERE") &&
                            eq15_straggling && material_name == "water" && energy_density == 1.0 && density == 1.0)))) {''')
    (src/'src/main.cu').write_text(main)
    with (OUT/'build.log').open('w') as f:
        for command in (['cmake','-S',str(FIG),'-B',str(OUT/'build'),f'-DSOURCE={src}',
                         '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
                         '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],
                        ['cmake','--build',str(OUT/'build'),'--target','bfp_full_metric_solver','-j','4']):
            subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)


def analyze():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    x = H.X
    ref = sweep.fluka_reference(230,sweep.ARCHIVE)
    labels = {'baseline': 'Original T', 'measured-T': 'Measured primary T',
              'measured-T-and-100': 'Measured primary T + ICODE100'}
    data, result, diagnostics = {}, {}, {}
    beam = sweep.read(sweep.OUT/'beam-depth-control/water230/idd_beam_comparison.csv')
    beam_ref = np.column_stack([beam[k] for k in sweep.COLUMNS[3:]])
    np.testing.assert_array_equal(beam['beam_depth_cm'],x)
    entrance = x<18
    for name in labels:
        p = BASE if name == 'baseline' else OUT/name
        if not (p/'status.json').is_file() or manifest(p/'status.json').get('state')!='complete':
            continue
        a = sweep.read(p/'idd_AB.csv')
        np.testing.assert_array_equal(a['AB_depth_cm'],x)
        gpu = np.column_stack([a['primary'],a['total']])
        data[name] = gpu
        result[name] = sweep.metrics(x,gpu,ref)
        s = sweep.read(p/'idd_beam.csv')
        np.testing.assert_allclose(s['beam_depth_cm'],x,atol=1e-12,rtol=0)
        g = np.column_stack([s['primary'],s['total']])
        diagnostics[name] = dict(beam_depth=sweep.metrics(x,g,beam_ref),
            absolute_integral_bias_0_18_percent={k:float(100*(gpu[entrance,j].sum()/ref[entrance,j].sum()-1))
                                                for j,k in enumerate(('primary','total'))})
        f = p/'primary_crossing_spectrum.csv'
        if f.is_file():
            q = sweep.read(f)
            diagnostics[name]['crossing_spectrum'] = {str(d):dict(
                primary_number_per_incident=float(np.sum(q['number_current'][q['depth_cm']==d])),
                primary_energy_MeV_per_incident=float(np.sum(q['energy_current'][q['depth_cm']==d])))
                for d in np.unique(q['depth_cm'])}
        print(name, 'primary/total peak bias:',
              *(f'{result[name][k]["peak_bias_percent"]:+.3f}%' for k in ('primary','total')),flush=True)
    H.write(OUT/'metrics.json',result)
    H.write(OUT/'diagnostics.json',diagnostics)
    columns = ['AB_depth_cm','FLUKA_primary','FLUKA_total']
    for name in data:
        columns.extend([f'{name}_primary',f'{name}_total'])
    np.savetxt(OUT/'idd_comparison.csv',np.column_stack([x,ref,*data.values()]),
               delimiter=',',comments='',header=','.join(columns))
    # Separate provisional and full artifacts, so the first result remains available.
    full = 'measured-T-and-100' in data
    stem = 'water230_radial_T_and_elastic_IDD' if full else 'water230_radial_measured_T_IDD'
    with PdfPages(OUT/f'{stem}.pdf') as pdf:
        for norm in (False,True):
            fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
            for j,part in enumerate(('primary','total')):
                for ax,limits in zip(axes[:,j],[(0,40),(30,34)]):
                    f = ref[:,j]
                    ax.plot(x,100*f/f.max() if norm else f,'k--',lw=1.6,label='FLUKA')
                    for (name,g),color in zip(data.items(),('#1764aa','#138370','#bd5425')):
                        v = g[:,j]
                        ax.plot(x,100*v/v.max() if norm else v,color=color,label=labels[name])
                    ax.set(xlim=limits,title=part.capitalize(),xlabel='AB depth (cm)',
                           ylabel='Percent of own peak' if norm else 'MeV/cm per incident proton')
                    ax.legend(frameon=False); ax.grid(alpha=.2)
            fig.suptitle('Water230 sphere | C/C′ toward center | '+('Peak-normalized IDD' if norm else 'Absolute IDD'))
            pdf.savefig(fig); plt.close(fig)
        fig,ax=plt.subplots(figsize=(12,5),layout='constrained'); ax.axis('off')
        rows=[]
        for name,m in result.items():
            for part,g in m.items():
                def error(k):
                    r=g['regions'][k]; return f'{r["mae_pp"]:.3f} / {r["rmse_pp"]:.3f}'
                rows.append([labels[name],part.capitalize(),f'{g["peak_bias_percent"]:+.2f}%',
                             f'{g["gpu_peak80_width_cm"]:.3f} / {g["fluka_peak80_width_cm"]:.3f}',
                             error('0–18 cm'),error('0–40 cm')])
        tab=ax.table(cellText=rows,colLabels=['Run','Score','Peak bias','80% width\nGPU / FLUKA (cm)',
                        '0–18 cm MAE / RMSE\n(pp)','0–40 cm MAE / RMSE\n(pp)'],cellLoc='center',
                     colWidths=[.26,.1,.1,.17,.18,.18],bbox=[0,.30,1,.61]);tab.auto_set_font_size(False);tab.set_fontsize(10)
        ax.text(0,.21,'Fixed geometry, stopping, sigma101, 101 birth kernel and scoring. No dose fitting.',transform=ax.transAxes)
        ax.text(0,.12,'The paired-event operator acts on the original primary. Out-of-chart, cutoff, and recoil are logged separately.',transform=ax.transAxes)
        pdf.savefig(fig);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('T','build','elastic','report'))
    mode=p.parse_args().mode
    if mode=='T':
        control=run('smoke-12step-original-binary',12,measured=False)
        patched=run('smoke-12step-patched-disabled',12,patched=True,measured=False)
        for f in ('dose_components_audit.csv','secondary_score_partition.csv','joint_birth_ledger.csv'):
            assert (control/f).read_bytes() == (patched/f).read_bytes(), f
        run('measured-T',patched=True); analyze()
    elif mode=='build':
        build()
    elif mode=='elastic':
        run('smoke-12step-patched-enabled',12,patched=True,elastic=True)
        run('measured-T-and-100',patched=True,elastic=True); analyze()
    else:
        analyze()


if __name__=='__main__':
    main()
