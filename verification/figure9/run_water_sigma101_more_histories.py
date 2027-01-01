#!/usr/bin/env python3
"""Calibrate both Water sigma101 batches directly on a common scoring grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from shutil import copy2

from run_aligned_sigma101_calibration import BEAMS, HERE, WATER_600K, collect, inputs, run


WATER_600K_12 = HERE/'results/sigma101-water-1-260-600k-12pairs-20261230'


def extend_600k():
    jobs = []
    for i,(beam,pairs) in enumerate(zip(BEAMS,(2,2,2,3,3))):
        for j in range(1,2*pairs+1):
            seed = 8260000 + 100*i + j
            rel = f'fluka/water/{beam}/{seed}'
            dest = WATER_600K_12/rel
            if j<=2:
                dest.mkdir(parents=True,exist_ok=True)
                for file in ('lineage.inp','lineage.f','lineage001_PRIMARY_REMOVAL.csv','manifest.json'):
                    copy2(WATER_600K/rel/file,dest/file)
            jobs.append((beam,seed))
    assert len(jobs)==len({seed for _,seed in jobs})==24
    print('Water 1–260 MeV, 500 groups: reuse 10 verified seed runs and add 14; 600,000 primaries per seed',flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        tasks = [pool.submit(run,WATER_600K_12,'water',beam,seed,600_000) for beam,seed in reversed(jobs)]
        paths = [task.result() for task in tasks]
    collect(WATER_600K_12,'water',paths,600_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy-max', type=int, choices=(230,260), default=230)
    parser.add_argument('--extend-600k',action='store_true',help='extend the Water 1–260 MeV 600k batch to 12 seed pairs')
    args = parser.parse_args()
    if args.extend_600k:
        extend_600k()
        return
    cap = args.energy_max
    for histories, factor, seed_base in ((1_200_000,1,8360000),(300_000,2,8370000)):
        pairs = tuple(factor*n for n in (2,2,2,3,3))
        tag = f'{histories//1000}k-{sum(pairs)}pairs-20261230'
        root = HERE/'results'/f'sigma101-water-1-{cap}-{tag}'
        jobs = [(beam,seed_base+100*i+j+1) for i,(beam,count) in enumerate(zip(BEAMS,pairs))
                for j in range(2*count)]
        assert len(set(seed for _,seed in jobs)) == 2*sum(pairs)
        if cap == 260:
            archived = HERE/'results'/f'sigma101-water-1-230-{tag}'/'fluka/water'
            for beam,seed in jobs:
                source = archived/str(beam)/str(seed)
                deck, hook = inputs('water',beam,seed,histories,energy_max=cap)
                assert deck == (source/'lineage.inp').read_text(), source
                assert hook == (source/'lineage.f').read_text().replace('EMAX=230.0D0','EMAX=260.0D0'), source
        print(f'STAGE {root.name}: {len(jobs)} seeds x {histories:,}; seed pairs by beam {dict(zip(BEAMS,pairs))}',flush=True)
        with ThreadPoolExecutor(max_workers=10) as pool:
            tasks = [pool.submit(run,root,'water',beam,seed,histories,energy_max=cap)
                     for beam,seed in reversed(jobs)]
            paths = [task.result() for task in tasks]
        collect(root,'water',paths,histories,energy_max=cap)


if __name__ == '__main__':
    main()
