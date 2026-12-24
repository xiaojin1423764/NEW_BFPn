"""Compare 0/60 degree FLUKA stopping over equal nominal water paths."""
import csv
import json
import math
import os
import subprocess

import numpy as np

from analyze_eq2_thin_foil import batch_sums, describe, load_run
from run_local_coefficient_audit import FLUKA, OUT, SCORER, digest, input_text, write


DEST = OUT.parent / 'eq2_truncation' / 'results' / 'oblique'
HISTORIES = 100_000
CASES = [(0, 1., (4231219, 5231219)), (60, .5, (6231219, 7231219))]


def measure(batches, thickness):
    all_sums = batches.sum(axis=0)
    s = describe(all_sums, thickness)
    jk = describe(all_sums - batches, thickness)
    # Each batch contains the same number of original (pre-selection) histories.
    return dict(n=int(all_sums[0]),
                path_cm=thickness*(1+s['path_excess_frac']),
                loss_MeV=all_sums[1]/all_sums[0],
                stopping_path=s['S'], stopping_depth=s['S']*(1+s['path_excess_frac']),
                stopping_path_se=np.std(jk['S'])*math.sqrt(len(batches)-1),
                stopping_depth_se=np.std(jk['S']*(1+jk['path_excess_frac']))*math.sqrt(len(batches)-1))


def main():
    binary = OUT / 'fluka_local'
    source = OUT / 'local.f'
    if source.read_text() != SCORER:
        raise ValueError('Existing exact-mass FLUKA scorer does not match the audit source')
    binary_hash, scorer_hash = digest(binary), digest(source)
    cmd = [str(FLUKA/'bin/rfluka'), '-e', str(binary), '-M', '1', 'local']
    rows, per_seed = [], []
    for angle, mu, seeds in CASES:
        thickness = .02*mu
        ux = math.sqrt(1-mu**2)
        groups = []
        for seed in seeds:
            folder = DEST / f'deg{angle}_n{HISTORIES}_s{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            text = input_text(230, thickness, HISTORIES, seed)
            if angle:
                # FREE beam card preserves direction cosine precision. Other cards
                # retain their original fixed format, including the geometry deck.
                lines = text.splitlines()
                i = next(i for i, line in enumerate(lines) if line.startswith('BEAMPOS'))
                lines[i:i+1] = ['FREE', f'BEAMPOS,0,0,0,{ux:.16g},0,0', 'FIXED']
                text = '\n'.join(lines)+'\n'
            inp, status = folder/'local.inp', folder/'status.json'
            raw = folder/'local001_LOCAL.csv'
            manifest = dict(energy_MeV=230, material='water', thickness_cm=thickness,
                            direction=[ux, 0, mu], angle_deg=angle, histories=HISTORIES,
                            seed=seed, command=cmd, binary_sha256=binary_hash, scorer_sha256=scorer_hash)
            if status.exists():
                saved = json.loads((folder/'manifest.json').read_text())
                if inp.read_text() != text or any(saved[k] != v for k, v in manifest.items()):
                    raise ValueError(f'Input, manifest or executable changed: {folder}')
                finished = json.loads(status.read_text())
            else:
                if raw.exists():
                    raise ValueError(f'Unverified prior output: {raw}')
                inp.write_text(text)
                write(folder/'manifest.json', dict(**manifest, input_sha256=digest(inp)))
                print(f'Start {folder.name}', flush=True)
                with (folder/'run.log').open('w') as log:
                    subprocess.run(cmd, cwd=folder, env=dict(os.environ, FLUPRO=str(FLUKA)),
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                finished = dict(complete=True, csv_sha256=digest(raw))
            a = load_run(folder, manifest, finished)
            label, batches, _ = next(batch_sums(a, thickness))
            assert label == 'no_nuclear'
            if not status.exists():
                write(status, finished)
            groups.append(batches)
            per_seed.append(dict(angle_deg=angle, thickness_cm=thickness, seed=seed,
                                 histories=HISTORIES, **measure(batches, thickness)))
        rows.append(dict(angle_deg=angle, thickness_cm=thickness,
                         histories=HISTORIES*len(seeds), **measure(np.concatenate(groups), thickness)))
    for file, data in [('pooled.csv', rows), ('per_seed.csv', per_seed)]:
        with (DEST/file).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    ratios = {}
    for k in ('stopping_path', 'stopping_depth'):
        a, b = rows
        val = b[k]/a[k]
        se = val*math.hypot(a[k+'_se']/a[k], b[k+'_se']/b[k])
        ratios[k] = dict(ratio_60_over_0=val, se=se)
    write(DEST/'ratios.json', ratios)
    print(json.dumps(dict(pooled=rows, ratios=ratios), indent=2))


if __name__ == '__main__':
    main()
