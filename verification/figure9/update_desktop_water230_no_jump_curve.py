#!/usr/bin/env python3
"""Replace only desktop PDF page 15 with Water230 cuboid 11x11 no-jump curves."""
from pathlib import Path
import tempfile
import pymupdf as fitz
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from report_sigma101_material_cases import draw
from compare_water230_joint_grid_dose import fluka

ROOT = Path(__file__).resolve().parent
DESKTOP = Path('/home/xiaojin/桌面/water230_sigma101_T_idd.pdf')
RUN = ROOT/'results/water230-paper-T-no-jump-20261227/angle11/gpu'


def main():
    log=(RUN/'run.log').read_text()
    assert 'Step 2000, t = 40/40' in log and 'Solver completed.' in log
    dose=np.genfromtxt(RUN/'dose_components_audit.csv',names=True,delimiter=',')
    sec=np.genfromtxt(RUN/'secondary_score_partition.csv',names=True,delimiter=',')
    assert len(dose)==len(sec)==2000
    x=dose['depth_cm']-.01
    np.testing.assert_allclose(dose['depth_cm'],sec['depth_cm'],rtol=0,atol=1e-12)
    seeds,_=fluka()
    np.testing.assert_allclose(seeds['depth_cm'].mean(axis=0),x,rtol=0,atol=1e-12)
    fluka_curves={'primary':seeds['beam_primary'].mean(axis=0),
                  'matched_protons':seeds['matched'].mean(axis=0)}
    nojump={'primary':dose['primary_continuous'],
            'matched_protons':dose['primary_continuous']+sec['secondary_continuous']}
    curves={'FLUKA':fluka_curves,'11x11':nojump}

    with tempfile.TemporaryDirectory(prefix='water230-page15-') as td:
        page_pdf=Path(td)/'page.pdf'
        with PdfPages(page_pdf) as pdf:
            fig=draw('Water230',curves,subtitle='Primary-101 removal + matched births; paper Eq. (27) T(E), no elastic jump')
            pdf.savefig(fig)
        fig.clf()
        target=Path(td)/DESKTOP.name
        with fitz.open(DESKTOP) as original, fitz.open(page_pdf) as replacement:
            assert len(original)==20 and len(replacement)==1
            before={i:original[i].get_pixmap(matrix=fitz.Matrix(.5,.5)).digest
                    for i in range(len(original)) if i!=14}
            original.delete_page(14)
            original.insert_pdf(replacement,start_at=14)
            assert len(original)==20
            assert 'no elastic jump' in original[14].get_text() and 'Eq. (27) T(E)' in original[14].get_text()
            for i,digest in before.items():
                assert original[i].get_pixmap(matrix=fitz.Matrix(.5,.5)).digest==digest,(i+1,'changed')
            original.save(target,garbage=3,deflate=True)
        with fitz.open(target) as check:
            assert len(check)==20 and 'GPU 11 × 11' in check[14].get_text()
        target.replace(DESKTOP)
    print(f'Updated page 15 only: {DESKTOP}')

if __name__=='__main__':main()
