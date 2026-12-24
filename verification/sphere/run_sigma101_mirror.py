#!/usr/bin/env python3
"""Recompute the two Gaussian mirror sphere cases with the material 101 model."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from run_mirror_pair import CASES, GRID, SIDES, compare, gpu
from run_sphere import HERE, ROOT

sys.path.insert(0, str(ROOT/'verification/figure9'))
from run_sigma101_material_cases import (CALIBRATION, WORK, digest, energy, inputs,
                                         read, readcsv, write, write_birth_table)

DEFAULT_WORK = HERE/'results/sigma101-mirror-dual-20261217'
FIG_PDF = ROOT/'verification/figure9/results/water230-sigma-t-factorial-20261217/analysis/water230_sigma101_T_idd.pdf'
DESKTOP_PDF = Path.home()/'桌面'/FIG_PDF.name
MATERIALS = {'water': 100, 'bone': 230}
ANGLE = GRID['angles']


def wait_for_pdfs():
    import pymupdf as fitz

    report = WORK/'analysis/four_case_report.json'
    appendix = WORK/'analysis/four_case_idd_appendix.pdf'
    pid = int((WORK/'four_case_pdf_update.pid').read_text())
    print(f'Waiting for the four-case appendix in both PDFs (PID {pid})', flush=True)
    while True:
        if report.is_file() and appendix.is_file() and json.loads(report.read_text())['verified_gpu_runs'] == 8:
            with fitz.open(appendix) as doc:
                pages = [p.get_pixmap(matrix=fitz.Matrix(.5,.5)).digest for p in doc]
            def has_appendix(path):
                with fitz.open(path) as doc:
                    return len(doc) >= len(pages) and all(
                        doc[len(doc)-len(pages)+i].get_pixmap(matrix=fitz.Matrix(.5,.5)).digest == expected
                        for i,expected in enumerate(pages))
            if all(has_appendix(path) for path in (FIG_PDF, DESKTOP_PDF)):
                print('Verified all eight material results and both updated PDFs', flush=True)
                return
        proc = Path(f'/proc/{pid}/status')
        if not proc.exists() or '\nState:\tZ' in proc.read_text():
            raise RuntimeError(f'Four-case PDF publishing incomplete; see {WORK}/four_case_pdf_update.log')
        time.sleep(5)


def tables(output, material):
    out = output/'inputs'/material
    out.mkdir(parents=True, exist_ok=True)
    original = WORK/'inputs'/material
    manifest = json.loads((original/'manifest.json').read_text())
    sigma = original/'primary_sigma101_cm_inverse.txt'
    if digest(sigma) != manifest['rate_sha256'] or digest(inputs(material)/'cross_total.txt') != manifest['unmodified_sigma_sha256']:
        raise ValueError(f'Changed {material} material inputs')
    ledgers = [WORK/'fluka/calibration'/material/str(seed) for seed in CALIBRATION[material][1:]]
    for ledger in ledgers:
        meta = ledger/'manifest.json'
        if digest(meta) != manifest['calibration'][str(ledger)]:
            raise ValueError(f'Changed calibration manifest: {meta}')
        for name, checksum in json.loads(meta.read_text())['files'].items():
            if digest(ledger/name) != checksum:
                raise ValueError(f'Changed calibration ledger: {ledger/name}')
    rows = [read(p) for p in ledgers]
    k, cut, ek, coverage, records = energy(np.concatenate([v[0] for v in rows]), sum(v[3][:,1] for v in rows))
    if len(records) != manifest['source_proton_samples']:
        raise ValueError(f'Birth cohort changed for {material}')
    birth = out/f'joint_source_angle{ANGLE}.bin'
    meta = write_birth_table(out,ANGLE,k,cut,ek,coverage)
    shutil.copy2(sigma,out/sigma.name)
    write(out/'manifest.json', dict(material=material, projection_angle=ANGLE, source_proton_samples=len(records),
          sigma_sha256=digest(sigma), calibration=manifest['calibration'], rate_override_MeV=manifest['rate_override_MeV'],
          birth_construction=manifest['birth_construction'], material_input_manifest_sha256=digest(original/'manifest.json'),
          **meta))
    print(f'{material}: verified {ANGLE}x{ANGLE} joint birth table from {len(records)} records', flush=True)
    return out/sigma.name,birth


def validated(folder, sigma, birth, binary, material):
    manifest = json.loads((folder/'run_manifest.json').read_text())
    assert manifest['status'] == 'complete' and manifest['binary_sha256'] == digest(binary)
    assert manifest['verification']['plane_integral_matches_original_idd']
    assert manifest['environment']['BFPN_WATER230_PRIMARY_SIGMA101'] == str(sigma)
    assert manifest['environment']['BFPN_JOINT_BIRTH_SOURCE'] == str(birth)
    for path in (sigma,birth):
        assert manifest['inputs_sha256'][str(path)] == digest(path)
    coeff = readcsv(folder/'sigma101_coefficients.csv')
    np.testing.assert_array_equal(coeff['primary_loss'],np.loadtxt(sigma))
    np.testing.assert_array_equal(coeff['secondary_loss'],np.loadtxt(inputs(material)/'cross_total.txt'))
    joint = readcsv(folder/'joint_birth_ledger.csv')
    cn = readcsv(folder/'cn_energy_ledger.csv')
    assert len(cn)==4*GRID['nx'] and np.abs(cn['cn_residual']).max()<1e-9
    cn = cn[cn['secondary']==1]
    assert len(joint)==len(cn)==2*GRID['nx'] and np.sum(joint['gpu_E'])>0
    assert all(np.isfinite(joint[k]).all() for k in joint.dtype.names)
    np.testing.assert_array_equal(joint['dx_cm'],cn['dt'])
    np.testing.assert_allclose(joint['gpu_E'],cn['source_energy'],rtol=8e-14,atol=1e-14)
    for unit in ('E','N'):
        wanted=sum(joint[f'{p}_{unit}'] for p in ('cutoff','backward','outside_chart','transported'))
        np.testing.assert_allclose(joint[f'all_{unit}'],wanted,atol=1e-14,rtol=1e-12)
        np.testing.assert_allclose(joint[f'gpu_{unit}'],joint[f'transported_{unit}'],atol=1e-13,rtol=1e-6)
    print(f'Verified sigma101, joint births, and AB scoring: {folder.relative_to(HERE)}', flush=True)


def same_inputs(folder, old, material):
    def config(path):
        m=json.loads((path/'run_manifest.json').read_text())
        cmd=m['command'][1:].copy()
        i=cmd.index('--output-dir')
        cmd[i+1]='(output)'
        keep={p:h for p,h in m['inputs_sha256'].items()
              if p not in (m['environment'].get('BFPN_JOINT_BIRTH_SOURCE'),
                           m['environment'].get('BFPN_WATER230_PRIMARY_SIGMA101'))}
        return cmd,m['geometry'],m['source'],keep,m['material']
    assert config(folder)==config(old) and config(folder)[-1]==material, (folder, old)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT_WORK)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    status = out/'queue_status.json'
    try:
        write(status,dict(state='preparing',grid=GRID))
        build = out/'cuda'
        binary = build/'build/bfp_full_metric_solver'
        if not binary.is_file():
            with (out/'build.log').open('w') as log:
                subprocess.run([sys.executable,str(HERE/'build_sphere.py'),'--source',str(WORK/'source'),
                                '--output',str(build),'--joint-angle',str(ANGLE),'--optimize-source'],
                               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        tables_by_material = {m:tables(out,m) for m in MATERIALS}
        write(status,dict(state='waiting_for_pdfs',grid=GRID))
        wait_for_pdfs()
        for mat, energy_mev in MATERIALS.items():
            key = f'{mat}{energy_mev}'
            case_out = out/key
            old = HERE/'results'/f'{key}-mirror-dual-20261217'
            for incidence in CASES:
                for side in SIDES:
                    src=old/'fluka'/incidence/side
                    dst=case_out/'fluka'/incidence/side
                    shutil.copytree(src,dst,dirs_exist_ok=True)
            sigma,birth = tables_by_material[mat]
            write(status,dict(state='gpu',case=key,grid=GRID))
            def verify(folder):
                same_inputs(folder,old/folder.relative_to(case_out),mat)
                validated(folder,sigma,birth,binary,mat)
            gpu(case_out,binary,mat,energy_mev,physics_flags=('--sigma101',str(sigma),'--joint-birth',str(birth)),validate=verify)
            compare(case_out, baseline=old)
            print(f'Finished {key}: {case_out/"double_incidence_idd.pdf"}',flush=True)
        write(status,dict(state='complete',grid=GRID))
    except Exception as exc:
        write(status,dict(state='failed',grid=GRID,error=repr(exc)))
        raise


if __name__=='__main__':
    main()
