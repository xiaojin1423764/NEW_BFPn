#!/usr/bin/env python3
"""Generate the aligned Bone sigma101 sample-size comparison inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from shutil import copy2

from run_aligned_sigma101_calibration import BEAMS, HERE, OUT as ALIGNED, collect, digest, run


OUT = HERE/'results/sigma101-bone-1-260-statistics-comparison-20261230'
PAIRS = (2, 2, 2, 3, 3)
BATCHES = {'300k_24pairs': (300_000, 2, 8270000),
           '600k_12pairs': (600_000, 1, 8470000),
           '1200k_12pairs': (1_200_000, 1, 8480000)}


def reuse_aligned_runs():
    manifest = json.loads((ALIGNED/'bone/manifest.json').read_text())
    assert manifest['energy_edges_MeV'] == [1, 260] and manifest['energy_groups'] == 500
    assert manifest['histories_per_run'] == 300_000 and len(manifest['runs']) == 10
    for rel, sha in manifest['runs'].items():
        source = ALIGNED/rel
        assert digest(source/'manifest.json') == sha
        target = OUT/'300k_24pairs'/rel
        target.mkdir(parents=True, exist_ok=True)
        for file in ('lineage.inp', 'lineage.f', 'lineage001_PRIMARY_REMOVAL.csv', 'manifest.json'):
            if not (target/file).exists():
                copy2(source/file, target/file)
            assert digest(target/file) == digest(source/file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=14)
    args = p.parse_args()
    reuse_aligned_runs()
    jobs = []
    for tag, (histories, factor, base) in BATCHES.items():
        for i, (beam, pairs) in enumerate(zip(BEAMS, PAIRS)):
            for n in range(1, 2*factor*pairs+1):
                jobs.append((tag, beam, base+100*i+n, n, histories))
    assert len(jobs) == len({j[2] for j in jobs}) == 96
    print('Bone 1–260 MeV: 500 groups, 10 verified seed runs reused, 86 new seed runs', flush=True)
    completed = {tag: [] for tag in BATCHES}
    ref = []
    (OUT/'300k_12pairs').mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Schedule the slowest jobs early to reduce the long tail.
        pending = {pool.submit(run, OUT/tag, 'bone', beam, seed, h): (tag, beam, n)
                   for tag, beam, seed, n, h in sorted(jobs, key=lambda j: j[1]**.55*j[-1], reverse=True)}
        for future in as_completed(pending):
            tag, beam, n = pending[future]
            path = future.result()
            completed[tag].append(path)
            if tag == '300k_24pairs' and n <= 2*PAIRS[BEAMS.index(beam)]:
                ref.append(path)
                if len(ref) == 24:
                    collect(OUT/'300k_12pairs', 'bone', ref, 300_000, source_root=OUT/tag)
            histories, factor, _ = BATCHES[tag]
            if len(completed[tag]) == 24*factor:
                collect(OUT/tag, 'bone', completed[tag], histories)


if __name__ == '__main__':
    main()
