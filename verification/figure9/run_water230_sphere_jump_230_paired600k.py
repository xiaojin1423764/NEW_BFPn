#!/usr/bin/env python3
"""Keep the reference sphere and enable primary elastic jump with the 600k Water fit."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from run_aligned_sigma101_calibration import WATER_230_600K, WATER_600K
from run_aligned500_cuboid_queue import SIGMA_KEY, check_gate, read_json, sha256, table, write_json
from run_fresh_water_sigma101_queue import OUT as REFERENCE, SphereGeometry, score_rows, sphere

OUT = WATER_230_600K/'sphere_water230_jump'
JUMP = WATER_230_600K.parents[1]/'primary_elastic_jump_audit/kernel/elastic_jump_64.txt'
KEY = 'BFPN_PRIMARY_ELASTIC_JUMP'


def transport_table():
    paths = [root/'water/sigma101_bins.csv' for root in (WATER_230_600K,WATER_600K)]
    for p,emax in zip(paths,(230,260)):
        m = read_json(p.with_name('manifest.json'))
        assert m['histories_per_run'] == 600_000 and m['energy_edges_MeV'] == [1,emax]
        assert m['energy_groups'] == 500 and m['total_histories'] == 6_000_000
        assert sha256(p.with_name('primary_sigma101_gpu500_cm_inverse.txt')) == m['table_sha256']
    assert read_json(paths[0].with_name('manifest.json'))['runs'].keys() == read_json(paths[1].with_name('manifest.json'))['runs'].keys()
    faces = np.linspace(1.,260.,501)
    events = np.zeros(500)
    length = np.zeros(500)
    fractions = []
    for p,low,high in zip(paths,(1.,230.),(230.,260.)):
        a = table(p)
        lo,hi = a['E_low_MeV'],a['E_high_MeV']
        overlap = np.maximum(0,np.minimum(faces[1:,None],np.minimum(hi,high))-
                             np.maximum(faces[:-1,None],np.maximum(lo,low)))
        fractions.append(overlap.sum(axis=1)/np.diff(faces))
        fraction = overlap/(hi-lo)
        events += fraction @ a['weighted_101']
        length += fraction @ a['weighted_path_cm']
    np.testing.assert_allclose(np.sum(fractions,axis=0),1,rtol=0,atol=2e-12)
    assert np.all(length>0)
    sigma = events/length
    assert np.isfinite(sigma).all() and np.all((sigma>=0)&(sigma<1))
    result = OUT/'primary_sigma101_gpu500_Emax260_cm_inverse.txt'
    np.savetxt(result,sigma,fmt='%.17g')
    write_json(OUT/'sigma101_projection.json',dict(calibration_MeV=[1,230],transport_MeV=[1,260],
        histories_per_seed=600_000,transport_sha256=sha256(result),
        input_sha256={str(p):sha256(p) for p in paths},
        method='Sum overlap-weighted event count and path separately, then divide. Use 1–230 MeV retally below 230 MeV and the same-seed 1–260 MeV measurement only above 230 MeV. At the straddling bin, mix the two disjoint energy portions by overlap.'))
    return result


def solve(name, tilt, sigma):
    old = REFERENCE/'sphere_water230'/name
    m = read_json(old/'gpu/C/complete.json')
    assert m['T'] == 'paper Eq. (27)' and not m['primary_elastic_jump']
    assert all(sha256(Path(p)) == h for p,h in m['input_sha256'].items())
    reference = old/'analysis/idd.csv'
    out = OUT/name/'gpu/C'
    cmd = m['command'].copy()
    cmd[cmd.index('--output-dir')+1] = str(out)
    env = {**m['environment'],SIGMA_KEY:str(sigma),KEY:str(JUMP)}
    run = {**m,'command':cmd,'environment':env,'primary_elastic_jump':True,'calibration_MeV':[1,230],
           'calibration_histories_per_seed':600_000,'FLUKA_reference':str(reference),
           'input_sha256':{**m['input_sha256'],**{str(p):sha256(p) for p in (sigma,JUMP,reference)}}}
    marker = out/'complete.json'
    if marker.is_file():
        assert read_json(marker) == run
    else:
        out.mkdir(parents=True)
        write_json(out/'run_manifest.json',run)
        write_json(OUT/'status.json',dict(state='running',case=name,log=str(out/'run.log')))
        print(f'START GPU {name}',flush=True)
        with (out/'run.log').open('x') as f:
            subprocess.run(['stdbuf','-oL',*cmd],cwd=out,stdout=f,stderr=subprocess.STDOUT,check=True,
                           env={**{k:v for k,v in os.environ.items() if not k.startswith('BFPN_')},**env})
        log = (out/'run.log').read_text()
        assert 'Step 2000, t =' in log and 'Solver completed.' in log, out
        np.testing.assert_allclose(table(out/'sigma101_coefficients.csv')['primary_loss'],np.loadtxt(sigma),rtol=2e-14,atol=0)
        audit = table(out/'primary_elastic_energy_ledger.csv')
        assert len(audit) == 8000 and np.isfinite(audit['current_after']).all()
        assert (audit['current_before']-audit['current_after']).sum() > 0
        write_json(marker,run)
    sphere.DENSITY = 1.
    g,_ = sphere.remap(SphereGeometry(20,10,tilt),sphere.continuous_planes(out),verify_native=False)
    a = table(reference)
    x = a['depth_cm']
    np.testing.assert_allclose(x,(np.arange(2000)+.5)*.02,rtol=0,atol=2e-11)
    f = np.column_stack((a['FLUKA_primary'],a['FLUKA_total']))
    label = f'Water230 dual source, {name}, AB depth'
    rows = list(score_rows(230,label,x,g,f))
    print(f'SCORED {name}: {rows}',flush=True)
    return label,x,g,f,rows


def draw_idd(label, x, g, f, rows):
    from matplotlib import pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(14,7),sharey=True,layout='constrained')
    fig.suptitle(f'{label} | paper T(E), jump on | 600k per seed')
    for i,(ax,row) in enumerate(zip(axes,rows)):
        for y,line,name in ((g[:,i],'-','GPU'),(f[:,i],'--','FLUKA')):
            ax.plot(x,100*np.maximum(y,0)/y.max(),line,label=name)
        ax.set(xlim=(0,40),xlabel='AB depth (cm)',title=row['score'])
        ax.text(.035,.955,f"MAE / RMSE vs FLUKA\n{row['MAE_pp']:.3f} / {row['RMSE_pp']:.3f} pp",
                transform=ax.transAxes,ha='left',va='top',fontsize=10,
                bbox=dict(boxstyle='round,pad=0.35',facecolor='white',edgecolor='0.7',alpha=.94))
        ax.grid(alpha=.25)
        ax.legend(loc='upper right')
    axes[0].set_ylabel('IDD (% of own peak)')
    return fig


def report(pdf, result, name):
    from matplotlib import pyplot as plt
    label,x,g,f,rows = result
    target = OUT/name/'analysis'
    target.mkdir(parents=True,exist_ok=True)
    np.savetxt(target/'idd.csv',np.column_stack((x,g[:,0],f[:,0],g[:,1],f[:,1])),delimiter=',',comments='',
               header='depth_cm,GPU_primary,FLUKA_primary,GPU_total,FLUKA_total')
    write_json(target/'metrics.json',rows)
    fig = draw_idd(label,x,g,f,rows)
    fig.savefig(target/'idd.pdf')
    pdf.savefig(fig)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait-for-pid',type=int)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    try:
        check_gate()
        assert JUMP.is_file()
        fit = WATER_230_600K/'water/manifest.json'
        if not fit.is_file():
            write_json(OUT/'status.json',dict(state='waiting_for_sigma101',calibration=str(fit)))
            print(f'WAIT for {fit}',flush=True)
        while not fit.is_file():
            if args.wait_for_pid is None or not Path(f'/proc/{args.wait_for_pid}/cmdline').read_bytes():
                raise RuntimeError(f'Calibration unavailable: {fit}')
            time.sleep(5)
        sigma = transport_table()
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.backends.backend_pdf import PdfPages
        rows = []
        with PdfPages(OUT/'water230_dual_source_AB_idd_jump.pdf') as pdf:
            for name,tilt in (('radial',0),('tilted5',-5)):
                result = solve(name,tilt,sigma)
                report(pdf,result,name)
                rows.extend(result[-1])
        with (OUT/'metrics.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(OUT/'status.json',dict(state='complete',cases=['radial','tilted5']))
    except Exception as exc:
        write_json(OUT/'status.json',dict(state='failed',error=str(exc)))
        raise


if __name__ == '__main__':
    main()
