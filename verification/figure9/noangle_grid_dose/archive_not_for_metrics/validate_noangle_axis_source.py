"""Regress the exact-zero shortcut against the original complete/prefix runs."""
import os
import subprocess

import numpy as np

from run_dose_formula_matrix import command
from run_low_energy_stopping_audit import digest, write
from prepare_noangle_axis_source import OUT


def main():
    binary = OUT/'axis_build/bfp_full_metric_solver'
    results=[]
    for angle in [11,21]:
        folder=OUT/f'axis_validation_tile8_angle{angle}'
        folder.mkdir(exist_ok=True)
        cmd=command(binary,'water230',angle,'old',folder,200,noangle=True)
        env={k:v for k,v in os.environ.items() if not k.startswith('BFPN_')}
        env['OPENBLAS_NUM_THREADS']='1'
        validation_manifest=dict(command=cmd,binary_sha256=digest(binary))
        manifest_path=folder/'run_manifest.json'
        if (folder/'energy_moments.txt').exists():
            import json
            assert json.loads(manifest_path.read_text())==validation_manifest
        else:
            write(manifest_path,validation_manifest)
            with (folder/'run.log').open('w') as f:
                subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        reference=OUT/f'water230_angle{angle}_T_old_noangle'
        if angle==21:
            reference=OUT/'water230_angle21_T_old_noangle_incomplete_20261208'
        differences={}
        for name in ['dose_components_audit.csv','small_angle_dose.csv']:
            # The interrupted reference may end in an unflushed partial line.
            import io
            lines=(reference/name).read_text().splitlines()
            b=np.genfromtxt(io.StringIO('\n'.join(lines[:201])),delimiter=',',names=True)
            a=np.genfromtxt(folder/name,delimiter=',',names=True)
            assert len(a)==len(b)==200
            delta=max(float(np.max(np.abs(a[k]-b[k]))) for k in a.dtype.names)
            differences[name]=delta
            assert delta<1e-11,(angle,name,delta)
        results.append(dict(angle=angle,steps=200,maximum_absolute_differences=differences,
            reference_manifest_sha256=digest(reference/'run_manifest.json')))
        print(results[-1],flush=True)
    write(OUT/'axis_source_validation.json',dict(passed=True,runs=results,
        binary_sha256=digest(binary),patch_sha256=digest(OUT/'axis_source.patch')))


if __name__=='__main__':main()
