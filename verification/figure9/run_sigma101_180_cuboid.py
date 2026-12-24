#!/usr/bin/env python3
"""Compare the four original cuboid beam templates at 180 MeV."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from run_sigma101_material_cases import DENSITY, EXTERNAL, ROOT, digest, write
from run_sigma101_secondary_dose_cuboid import EXTRA, OUT as PREVIOUS, read
from run_water230_chart_deposition import TALLY_NAMES, binary_dose
from run_water230_peak_elastic import check_ledgers
from run_water230_source_lineage import FLUKA

OUT = ROOT/'results/sigma101-cuboid-180mev-20261220'
CASES = [('water', 100), ('bone', 100), ('water', 230), ('bone', 230)]
BEAM_MEV = 180
NX = 2000
LEGEND = {'old_sigma_ct': 'GPU: secondary score uses original cross section',
          'sigma101': 'GPU: secondary score uses sigma101', 'fluka': 'FLUKA: all-particle DOSE'}
HOOK = '''      SUBROUTINE MGDRAW (ICODE, MREG)
      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'iounit.inc'
      INCLUDE 'flkstk.inc'
      LOGICAL OPENED
      SAVE OPENED
      DATA OPENED/.FALSE./
      RETURN
      ENTRY BXDRAW (ICODE, MREG, NEWREG, XSCO, YSCO, ZSCO)
      RETURN
      ENTRY EEDRAW (ICODE)
      RETURN
      ENTRY ENDRAW (ICODE, MREG, RULL, XSCO, YSCO, ZSCO)
      RETURN
      ENTRY USDRAW (ICODE, MREG, XSCO, YSCO, ZSCO)
      RETURN
      ENTRY SODRAW
      IF (.NOT.OPENED) THEN
         OPEN(UNIT=68,FILE='beam_energy.txt',STATUS='NEW')
         OPENED=.TRUE.
      END IF
      WRITE(68,'(ES24.16)') TKEFLK(NPFLKA)*1000D0
      RETURN
      END
'''


def name(case):
    return f'{case[0]}180-beam{case[1]}'


def ref_deck(case, seed, histories):
    m, template = case
    src = EXTERNAL/f'fluka_inputs/paper_homogeneous/{m}_{template}/paper_{m}_{template}.inp'
    s = src.read_text()
    s, n = re.subn(r'(?m)^Paper homogeneous .*$',
                   f'Homogeneous {m}, 180 MeV, beam width from {template} MeV deck', s)
    assert n == 1
    beam, = re.findall(r'(?m)^BEAM .+$', s)
    s = s.replace(beam, beam[:10] + f'{-BEAM_MEV/1000:10g}' + beam[20:])
    s, n = re.subn(r'(?m)^(RANDOMIZ\s+1\.0\s+)\d+$', rf'\g<1>{seed}', s)
    assert n == 1
    s, n = re.subn(r'(?m)^START +[^\n]+$',
                   'USERDUMP       100.0      49.0       0.0       1.0                    ELCONT\n'
                   f'START     {histories:10.1f}', s)
    assert n == 1
    return s, abs(float(beam[20:30]))*1000


def ref_job(case, seed, histories, out, binary):
    folder = out/name(case)/'fluka'/str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    deck, p_fwhm = ref_deck(case, seed, histories)
    inp = folder/'reference.inp'
    inp.write_text(deck)
    env = dict(os.environ, FLUPRO=str(FLUKA), PATH=str(FLUKA/'bin') + os.pathsep + os.environ['PATH'])
    with (folder/'run.log').open('w') as log:
        subprocess.run([str(FLUKA/'bin/rfluka'), '-e', str(binary), '-M', '1', 'reference'],
                       env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = (folder/'reference001.out').read_text()
    assert 'Total CPU time used to follow all primary particles' in report
    assert re.search(r'Average beam kinetic energy:\s+0\.1800000000', report)
    energies = np.loadtxt(folder/'reference001_beam_energy.txt')
    assert energies.shape == (histories,) and np.isfinite(energies).all()
    scores = np.stack([binary_dose(folder/f'reference001_fort.{unit}', TALLY_NAMES[unit])
                       for unit in (51, 52)]) * DENSITY[case[0]]
    assert np.isfinite(scores).all() and (scores >= 0).all() and (scores.max(axis=1) > 0).all()
    assert (scores[0] >= scores[1] - 5.e-6).all()
    write(folder/'manifest.json', dict(seed=seed, histories=histories, deck_sha256=digest(inp),
          reference_binary_sha256=digest(binary), momentum_fwhm_MeV_c=p_fwhm,
          sampled_energy_mean_MeV=float(energies.mean()), sampled_energy_sigma_MeV=float(energies.std())))
    return scores, energies, p_fwhm


def reference(case, jobs, out):
    items = [job.result() for job in jobs]
    scores = np.mean([item[0] for item in items], axis=0)
    energies = np.concatenate([item[1] for item in items])
    p_fwhm = items[0][2]
    p0 = np.sqrt(BEAM_MEV*(BEAM_MEV+2*938.27231))
    beta = p0/(BEAM_MEV+938.27231)
    sigma = beta*p_fwhm/np.sqrt(8*np.log(2))
    assert abs(energies.mean()-BEAM_MEV)<.08 and abs(energies.std()/sigma-1)<.025, (energies.mean(), energies.std(), sigma)
    x = (np.arange(4000)+.5)*.01
    folder = out/name(case)
    np.savetxt(folder/'fluka_reference_MeV_per_cm.csv', np.column_stack([x,*scores]), delimiter=',', comments='',
               header='depth_cm,fluka_all_particle_total,fluka_beam_primary')
    write(folder/'fluka_beam.json', dict(kinetic_energy_MeV=BEAM_MEV, momentum_fwhm_MeV_c=p_fwhm,
          gaussian_kinetic_sigma_MeV=float(sigma), observed_kinetic_sigma_MeV=float(energies.std()),
          observed_kinetic_mean_MeV=float(energies.mean()), histories=len(energies)))
    return x, scores, sigma


def gpu(case, out, sigma):
    folder = out/name(case)/'gpu'
    folder.mkdir(parents=True, exist_ok=True)
    # Use one prior transport setup per material; unlike the Water100 tables,
    # Water230's existing FLUKA calibration covers the incoming 180 MeV beam.
    previous = PREVIOUS/f'{case[0]}230'/'angle11'/'run_manifest.json'
    meta = json.loads(previous.read_text())
    cmd = meta['command'].copy()
    for key, value in {'--energy':str(BEAM_MEV), '--sigma-e':f'{sigma:.12g}', '--output-dir':str(folder)}.items():
        cmd[cmd.index(key)+1] = value
    assert all(cmd[cmd.index(k)+1] == v for k,v in {'--ng':'500','--nmu':'11','--nom':'11','--time':'40.0'}.items())
    env = meta['environment']
    sig = Path(env['BFPN_WATER230_PRIMARY_SIGMA101'])
    data = Path(cmd[cmd.index('--data')+1])
    assert digest(cmd[0]) == meta['binary_sha256']
    files = [Path(item) for item in env.values()] + [data/'cross_total.txt', Path(cmd[cmd.index('--stopping-table')+1])]
    write(folder/'run_manifest.json', dict(command=cmd, environment=env, binary_sha256=digest(cmd[0]),
          inherited_manifest=str(previous), input_sha256={str(p):digest(p) for p in files}))
    with (folder/'run.log').open('w') as log:
        subprocess.run(['stdbuf','-oL',*cmd], cwd=ROOT,
                       env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}, **env},
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    a = read(folder/'dose_components_audit.csv')
    b = read(folder/EXTRA)
    coeff = read(folder/'sigma101_coefficients.csv')
    np.testing.assert_array_equal(coeff['primary_loss'], np.loadtxt(sig))
    np.testing.assert_array_equal(coeff['secondary_loss'], np.loadtxt(data/'cross_total.txt'))
    check_ledgers(folder, NX, 'BFPN_PRIMARY_ELASTIC_JUMP' in env)
    x = a['depth_cm']
    np.testing.assert_allclose(x, .02*np.arange(1,NX+1), rtol=0, atol=2e-11)
    np.testing.assert_array_equal(x, b['depth_cm'])
    np.testing.assert_array_equal(a['primary_material'], b['primary_material'])
    np.testing.assert_allclose(a['last_total'], a['primary_material']+a['secondary_material'], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(b['total_sigma101'], b['primary_material']+b['secondary_sigma101'], rtol=1e-14, atol=1e-14)
    write(folder/'status.json', dict(complete=True, rows=len(x), alternative_score_sha256=digest(folder/EXTRA)))
    return x, np.stack([a['last_total'], b['total_sigma101'], a['primary_material']])*DENSITY[case[0]]


def compare(case, out, gpu_data, ref):
    x, (old, new, primary) = gpu_data
    xf, (full_ref, prim_ref), sigma = ref
    f = np.interp(x, xf, full_ref)
    fp = np.interp(x, xf, prim_ref)
    table = np.column_stack((x, old, new, primary, f, fp))
    np.savetxt(out/name(case)/'idd_comparison_MeV_per_cm.csv', table, delimiter=',', comments='',
               header='depth_cm,gpu_total_secondary_sigma_ct,gpu_total_secondary_sigma101,gpu_primary,fluka_all_particle_total,fluka_beam_primary')
    rows = []
    for label, y in zip(('old_sigma_ct', 'sigma101'), (old, new)):
        d = y-f
        dn = 100*(y/y.max()-f/full_ref.max())
        rows.append(dict(case=name(case), material=case[0], beam_template_MeV=case[1], sigma_E_MeV=sigma,
            secondary_dose_rate=label, gpu_peak_MeV_per_cm=y.max(), fluka_peak_MeV_per_cm=full_ref.max(),
            gpu_peak_cm=x[y.argmax()], fluka_peak_cm=xf[full_ref.argmax()],
            peak_bias_percent=100*(y.max()/full_ref.max()-1), mae_MeV_per_cm=np.abs(d).mean(),
            rmse_MeV_per_cm=np.sqrt(np.mean(d*d)), normalized_mae_pp=np.abs(dn).mean(),
            normalized_rmse_pp=np.sqrt(np.mean(dn*dn))))
    return rows, (table, xf, full_ref, prim_ref)


def plots(out, curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out/'idd_180MeV_gpu_vs_fluka.pdf') as pdf:
        for normalized in (False, True):
            fig, axes = plt.subplots(2, 2, figsize=(11,8), layout='constrained')
            for case, ax, (tab, xf, f, fp) in zip(CASES, axes.flat, curves):
                x, old, new, prim, *_ = tab.T
                norm = lambda y: y/y.max() if normalized else y
                ax.plot(xf, norm(f), color='black', label=LEGEND['fluka'])
                ax.plot(x, norm(old), color='#0072B2', lw=1.5, label=LEGEND['old_sigma_ct'])
                ax.plot(x, norm(new), '--', color='#D55E00', lw=1.4, label=LEGEND['sigma101'])
                if not normalized:
                    ax.plot(xf, fp, ':', color='0.4', label='FLUKA: beam primary')
                    ax.plot(x, prim, ':', color='#009E73', label='GPU: primary, Eq. (10.8)')
                ax.set(title=f'{case[0].title()} | width from {case[1]} MeV template', xlim=(0,40),
                       xlabel='Depth (cm)', ylabel='IDD / own peak' if normalized else 'IDD (MeV/cm per incident proton)')
                ax.grid(alpha=.2)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='outside lower center', ncols=2, fontsize=8)
            fig.suptitle('180 MeV cuboid IDD: GPU versus FLUKA')
            pdf.savefig(fig)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--histories', type=int, default=100_000, help='Per FLUKA seed, two seeds per case')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status = out/'queue_status.json'
    completed = []
    current = 'FLUKA build'
    write(status, dict(state='building', current=current, completed=completed))
    try:
        (out/'beam_audit.f').write_text(HOOK)
        env = dict(os.environ, FLUPRO=str(FLUKA), PATH=str(FLUKA/'bin') + os.pathsep + os.environ['PATH'])
        with (out/'fluka_build.log').open('w') as log:
            for args_ in (('fff','beam_audit.f'), ('lfluka','-o','fluka_beam_audit','beam_audit.o')):
                subprocess.run([str(FLUKA/'bin'/args_[0]), *args_[1:]], cwd=out, env=env, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        refs = []
        gpu_jobs = []
        with ThreadPoolExecutor(max_workers=8) as fluka_pool, ThreadPoolExecutor(max_workers=1) as gpu_pool:
            batch = [[fluka_pool.submit(ref_job, case, 1180301+10*i+1000000*j, args.histories, out, out/'fluka_beam_audit')
                      for j in range(2)] for i,case in enumerate(CASES)]
            for case, jobs in zip(CASES, batch):
                current = name(case)
                write(status, dict(state='fluka', current=current, completed=completed))
                ref = reference(case, jobs, out)
                refs.append(ref)
                gpu_jobs.append(gpu_pool.submit(gpu, case, out, ref[2]))
                print(f'FLUKA complete: {current}; matched GPU sigma_E={ref[2]:.6f} MeV', flush=True)
            rows, curves = [], []
            for case, future, ref in zip(CASES, gpu_jobs, refs):
                current = name(case)
                write(status, dict(state='gpu', current=current, completed=completed))
                new_rows, curve = compare(case, out, future.result(), ref)
                rows.extend(new_rows)
                curves.append(curve)
                with (out/'metrics.csv').open('w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                completed.append(current)
                print(f'GPU verified: {current}', flush=True)
        plots(out, curves)
        write(status, dict(state='complete', completed=completed))
    except Exception as exc:
        write(status, dict(state='failed', current=current, completed=completed, error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
