#!/usr/bin/env python3
"""Rebuild desktop report page 10 with the Fippel fit and directly estimated FLUKA tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, MultipleLocator

ROOT = Path(__file__).resolve().parent
PDF = Path('/home/xiaojin/桌面/water230_sigma101_T_idd.pdf')
WATER = ROOT/'results/water230-joint-elastic-20261217/analysis'
BONE = ROOT/'results/sigma101-material-cases-20261217/inputs/bone'
ALIGNED = ROOT/'results/sigma101-water-bone-aligned500-20261230'
WATER_OLD = Path('/home/xiaojin/projects/github/BFPn_GPU/BFPn_CPU_Solver/water/cross_total.txt')
BONE_OLD = Path('/home/xiaojin/projects/github/BFPn_GPU/BFPn_CPU_Solver/bone/cross_total.txt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-page', type=Path, help='render page 10 alone without editing the report')
    args = parser.parse_args()
    we = np.genfromtxt(WATER/'primary_sigma101_independent_bins.csv', delimiter=',', names=True)
    be = np.genfromtxt(BONE/'sigma101_bins.csv', delimiter=',', names=True)
    we = we[we['events'] >= 200]
    be = be[be['events101'] >= 200]
    centers = 1.0 + (np.arange(500)+.5)*.518
    curves = {
        'Water original $\\sigma_{c,t}$': np.loadtxt(WATER_OLD),
        'Water FLUKA $\\sigma_{101}$ (230 MeV calibration)': np.loadtxt(WATER/'primary_sigma101_cm_inverse.txt'),
        'Bone original $\\sigma_{c,t}$': np.loadtxt(BONE_OLD),
        'Bone FLUKA $\\sigma_{101}$ (240 MeV calibration)': np.loadtxt(BONE/'primary_sigma101_cm_inverse.txt'),
    }
    direct = {}
    for material in ('water', 'bone'):
        source = ALIGNED/material
        calibration = json.loads((source/'manifest.json').read_text())
        assert calibration['energy_edges_MeV'] == [1.0, 260.0] and calibration['energy_groups'] == 500
        assert calibration['histories_per_run'] == 300_000 and calibration['total_histories'] == 3_000_000
        table = source/'primary_sigma101_gpu500_cm_inverse.txt'
        assert hashlib.sha256(table.read_bytes()).hexdigest() == calibration['table_sha256']
        bins = np.genfromtxt(source/'sigma101_bins.csv', delimiter=',', names=True)
        np.testing.assert_allclose(bins['energy_MeV'], centers, atol=3e-12, rtol=0)
        direct[material] = np.loadtxt(table)
        np.testing.assert_array_equal(direct[material], bins['sigma101_cm_inverse'])
    fig = plt.figure(figsize=(11.69, 8.27), facecolor='white')
    fig.text(.5,.955,'Primary nuclear inelastic removal rate',ha='center',fontsize=19,weight='bold')
    fig.text(.5,.913,'Water and bone · direct 500-group estimates, earlier pooled fits, and a literature comparison',ha='center',fontsize=11)
    ax=fig.add_axes([.105,.38,.85,.46])
    styles=[('#888888','--',1.6),('#176b9b','-',2.2),('#a7a7a7',':',1.7),('#bd4b2e','-',2.2)]
    for (label,y),(color,ls,lw) in zip(curves.items(),styles):
        ax.plot(centers,y,color=color,ls=ls,lw=lw,label=label)
    e = np.linspace(7, 250, 1500)
    rho = 1.0  # water, g/cm^3; Eq. (27) is a mass cross section
    sigma = rho*1e-3*(1.64*(e-7.9)*np.exp(-.064*e+7.85/e) + 9.86)
    ax.plot(e, sigma, color='#176747', ls='-.', lw=2.3, zorder=4,
            label=r'Water Fippel & Soukup [12], $\Sigma_{\mathrm{in}}$ Eq. (27)')
    for material, color, marker in [('water','#694197','o'), ('bone','#a73358','D')]:
        ax.stairs(direct[material], 1.0+np.arange(501)*.518, baseline=None, lw=1.25,
                  color=color, zorder=3, label=f'{material.capitalize()} FLUKA direct (1–260 MeV, 500 groups)')
        ax.plot(centers, direct[material], ls='none', marker=marker, markevery=16,
                ms=2.7, color=color, zorder=3)
    ax.set_xlim(0,260); ax.set_ylim(bottom=0)
    ax.set_xlabel('Kinetic energy (MeV)',fontsize=11)
    ax.set_ylabel(r'Primary removal rate (cm$^{-1}$)',fontsize=11)
    ax.xaxis.set_major_locator(FixedLocator([0,25,50,75,100,125,150,175,200,225,260]))
    ax.yaxis.set_major_locator(MultipleLocator(.005))
    ax.grid(True,alpha=.22); ax.legend(loc='upper right',fontsize=9,framealpha=.95,ncol=2)
    shared_lo=max(we['energy'].min(),be['center_MeV'].min())
    shared_hi=min(we['energy'].max(),be['center_MeV'].max())
    ax.axvspan(shared_lo,shared_hi,color='#7f9a70',alpha=.07,lw=0)
    ax.axvline(shared_hi,color='#7f9a70',lw=1,ls='--',alpha=.75)
    fig.text(.105,.308,
      'Water: FLUKA 230 MeV; measured support 16.54–234.10 MeV '
      f"({int(we['events'].sum()):,} reliable-bin ICODE 101 events).",fontsize=9.5)
    fig.text(.105,.270,
      'Bone: FLUKA 240 MeV; measured support 16.54–244.46 MeV '
      f"({int(be['events101'].sum()):,} reliable-bin ICODE 101 events).",fontsize=9.5)
    fig.text(.105,.232,
      'Older pooled fits: outside the stated support, the curves revert to the original cross_total tables.',fontsize=9.5)
    fig.text(.105,.194,
      'New direct tables: 0.518 MeV/group; 3 million incident protons per material; no merging of energy groups or interpolation.',fontsize=9.5)
    fig.text(.105,.156,
      r'Eq. (27): ICRU 63 water fit, plotted only over 7–250 MeV; mass cross section × water density (1.0 g/cm$^3$).',
      fontsize=9.5)
    fig.text(.105,.073,'Water230 · Primary nuclear inelastic removal · desktop revision',fontsize=9,weight='bold')
    fig.text(.91,.073,'10',fontsize=9,ha='right')
    if args.export_page:
        fig.savefig(args.export_page, format='pdf')
        return
    with tempfile.TemporaryDirectory(prefix='.sigma101-page10-', dir=PDF.parent) as td:
        td = Path(td)
        original = td/'original.pdf'
        original.write_bytes(PDF.read_bytes())
        def page_count(path):
            info = subprocess.check_output(['pdfinfo', str(path)], text=True)
            return int(re.search(r'^Pages:\s+(\d+)', info, re.M)[1])
        count = page_count(original)
        assert count >= 10
        newpage = td/'new10.pdf'
        fig.savefig(newpage, format='pdf')
        assert page_count(newpage) == 1
        subprocess.run(['pdfseparate', str(original), str(td/'page-%d.pdf')], check=True)
        pages = [newpage if i == 10 else td/f'page-{i}.pdf' for i in range(1, count+1)]
        assembled = td/'assembled.pdf'
        subprocess.run(['pdfunite', *map(str,pages), str(assembled)], check=True)
        assert page_count(assembled) == count
        for first, last in ((1,9), (11,count)):
            if first > last:
                continue
            args = ['pdftotext','-f',str(first),'-l',str(last),'-layout']
            assert subprocess.check_output([*args, str(original),'-']) == subprocess.check_output([*args,str(assembled),'-'])
        content = subprocess.check_output(['pdftotext','-f','10','-l','10',str(assembled),'-'])
        assert all(label in content for label in (b'Fippel', b'Water FLUKA direct', b'Bone FLUKA direct'))
        assert PDF.read_bytes() == original.read_bytes(), 'The desktop report changed while assembling it'
        assembled.chmod(PDF.stat().st_mode & 0o777)
        os.replace(assembled, PDF)
    print(PDF)

if __name__=='__main__': main()
