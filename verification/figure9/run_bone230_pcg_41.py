"""Validate optimized PCG on bone230, reuse 11/21, run 41, then analyze."""
import json
import math
import time
from pathlib import Path

import run_water230_pcg_41 as runner
from run_full_metric_case import digest

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'eq112_113_weak_reference_secondary/bone230_pcg_psi_order'
OLD = runner.OLD / 'bone230/pcg'


def analyze():
    import analyze_water230_eq25_angular as analysis
    import matplotlib.pyplot as plt
    analysis.BASE = BASE
    analysis.OUT = BASE / 'eq25_angular_convergence'
    # Reuse validated norm and checks while labelling the material correctly.
    original_title = plt.Figure.suptitle
    def title(fig, text, *args, **kwargs):
        return original_title(fig, text.replace('Water 230', 'Bone 230'), *args, **kwargs)
    plt.Figure.suptitle = title
    try:
        analysis.main()
    finally:
        plt.Figure.suptitle = original_title
    out = analysis.OUT
    summary = json.loads((out / 'summary.json').read_text())
    summary['case'] = 'bone230'
    summary['method'] = 'Q1 full metric + CN + Jacobi PCG, tolerance 1e-10'
    summary['limitations'] = [s.replace('Galerkin spectral error need not follow a fixed power law.',
        'Other fixed discretizations can mask angular asymptotics.') for s in summary['limitations']]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for ax, r in zip(axes, summary['full_depth_results']):
        h = [2 / 12, 2 / 22]
        errors = [r['error_11_21'], r['error_21_41']]
        p = math.log(errors[0] / errors[1]) / math.log(h[0] / h[1])
        r['loglog_slope_coarse_spacing'] = p
        ax.loglog(h, errors, 'o-', label=f'PCG: slope = {p:.4f}')
        ax.loglog(h, [errors[1] * (v / h[1]) ** 2 for v in h], '--', label='slope 2 guide')
        ax.set(title=r['component'], xlabel='Coarse angular step h', ylabel='Eq. (25) Cauchy error')
        ax.grid(alpha=.25); ax.legend()
    fig.suptitle('Bone 230 MeV: angular convergence, full depth 0-40 cm')
    fig.savefig(out / 'eq25_loglog.pdf'); fig.savefig(out / 'eq25_loglog.png', dpi=150)
    plt.close(fig)
    runner.write(out / 'summary.json', summary)
    readme = out / 'README.md'
    readme.write_text(readme.read_text().replace('Water230', 'Bone230 PCG') +
        '\nPaper-style log-log slopes are also recorded; these differ from Richardson orders for unequal refinement ratios.\n')
    runner.write(out / 'analysis_status.json', {'complete': True,
        'summary_sha256': digest(out / 'summary.json'), 'runner_sha256': digest(Path(__file__)),
        'analysis_core_sha256': digest(Path(analysis.__file__))})


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    runner.BASE = BASE
    runner.REF21 = OLD / 'angle21/fluka_S'
    runner.CASE = 'bone230'
    runner.STATUS = BASE / 'status.json'
    # Source and binary are exactly those already validated for water230.
    (BASE / 'source').symlink_to(runner.PARENT / 'water230_pcg_psi_order/source', target_is_directory=True) if not (BASE / 'source').exists() else None
    state = dict(complete=False, phase='validation', started_unix=time.time())
    runner.write(runner.STATUS, state)
    try:
        assert json.loads((runner.PARENT / 'water230_pcg_psi_order/kernel_validation/validation.json').read_text())['complete']
        for n in (11, 21):
            ref = OLD / f'angle{n}/fluka_S'
            st = json.loads((ref / 'status.json').read_text())
            assert st['complete'] and digest(ref / 'energy_moments.txt') == st['moments_sha256']
            (BASE / f'angle{n}').mkdir(exist_ok=True)
            target = BASE / f'angle{n}/fluka_S'
            if not target.exists(): target.symlink_to(ref, target_is_directory=True)
        checks = {}
        for n in (11, 21):
            state['current'] = f'validation/optimized{n}_100'; runner.write(runner.STATUS, state)
            actual, st = runner.run(n, 100, state['current'])
            checks[str(n)] = dict(comparison=runner.compare(OLD / f'angle{n}/fluka_S', actual, 100), status=st)
            runner.write(BASE / 'validation.json', checks)
        state['current'] = 'validation/angle41_smoke10'; runner.write(runner.STATUS, state)
        _, st = runner.run(41, 10, state['current'])
        checks['41_smoke'] = st; runner.write(BASE / 'validation.json', checks)
        state.update(phase='production', current='angle41/fluka_S'); runner.write(runner.STATUS, state)
        runner.run(41, 2000, state['current'])
        state.update(phase='analysis', current='eq25'); runner.write(runner.STATUS, state)
        analyze()
        state.update(complete=True, phase='complete', current=None, seconds=time.time() - state['started_unix'])
    except BaseException as exc:
        state.update(phase='failed', error=repr(exc))
        raise
    finally:
        runner.write(runner.STATUS, state)


if __name__ == '__main__':
    main()
