"""Read-only transport audit: absolute units, normalization, and energy accounting."""
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from analyze_water_dst import normalized
from run_low_energy_stopping_audit import digest, ROOT
from run_water230_depth_energy_order import DEFAULT_OUTPUT


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def error_metrics(delta):
    return float(np.mean(abs(delta))), float(np.sqrt(np.mean(delta**2)))


def cumulative(y, x):
    return np.r_[0., np.cumsum(.5 * (y[1:] + y[:-1]) * np.diff(x))]


def main():
    out = DEFAULT_OUTPUT / 'normalization_energy_audit'
    out.mkdir(exist_ok=True)
    repo = ROOT.parents[2] / 'BFPn_GPU'
    refdir = repo / 'fluka_inputs/paper_homogeneous/water_230'
    p = np.loadtxt(refdir / 'idd_primary_output.txt')
    s = np.loadtxt(refdir / 'idd_secondary_difference.txt')
    np.testing.assert_array_equal(p[:, 0], s[:, 0])
    # Verify the physical conversion against the original USRBIN exports.
    spec = importlib.util.spec_from_file_location('fluka_outputs', repo / 'scripts/process_fluka_paper_outputs.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    fx, total_gev, _ = module.parse_usrbin_lis(refdir / 'paper_water_230_fort51_sum.lis')
    px, primary_gev, _ = module.parse_usrbin_lis(refdir / 'paper_water_230_fort52_sum.lis')
    np.testing.assert_array_equal(fx, p[:, 0]); np.testing.assert_array_equal(px, fx)
    np.testing.assert_allclose(primary_gev, p[:, 1], rtol=0, atol=1e-17)
    np.testing.assert_allclose(total_gev, p[:, 1] + s[:, 1], rtol=0, atol=1e-17)
    np.testing.assert_allclose(normalized(total_gev), s[:, 3], rtol=0, atol=1e-15)
    # USRBIN GeV/g per primary integrated over cm2 -> MeV/cm per primary,
    # multiply by 1000*rho, rho=1 g/cm3. No amplitude fit.
    density = 1.
    refs = {'primary_beampart': primary_gev * 1000 * density,
            'rest_total_minus_primary': s[:, 1] * 1000 * density,
            'total': total_gev * 1000 * density}
    ref = refs['total']; reference_peak = float(max(ref))
    xx = np.arange(1, 501) * .08
    rr = np.interp(xx, fx, ref)
    plateau = (xx >= .5) & (xx <= 6)
    reference_rows = []
    for name, y in refs.items():
        reference_rows.append({'component': name, 'deposited_energy_MeV': float(sum(y) * .01),
            'raw_peak_MeV_per_cm': float(max(y)),
            'plateau_mean_0p5_6_MeV_per_cm': float(np.mean(np.interp(xx[plateau], fx, y)))})
    angle_root = ROOT / 'eq112_113_weak_reference_secondary/water230_pcg_psi_order'
    groups = {
        'depth': [(1000, 500, 11), (2000, 500, 11), (4000, 500, 11)],
        'energy': [(500, 500, 11), (500, 1000, 11), (500, 2000, 11)],
        'angle': [(2000, 500, 11), (2000, 500, 21), (2000, 500, 41)]}
    data = {}; hashes = {}
    for nx, ng, angle in set(sum(groups.values(), [])):
        folder = (DEFAULT_OUTPUT / f'nx{nx}_ng{ng}' if angle == 11
                  else angle_root / f'angle{angle}/fluka_S')
        assert json.loads((folder / 'status.json').read_text())['complete']
        manifest = json.loads((folder / 'run_manifest.json').read_text())
        cmd = manifest['command']
        assert '--normalize-initial-mass' in cmd
        assert cmd[cmd.index('--material') + 1] == 'water'
        path = folder / 'dose_components_audit.csv'
        d = np.genfromtxt(path, delimiter=',', names=True)
        assert len(d) == nx and all(np.isfinite(d[k]).all() for k in d.dtype.names)
        x = d['depth_cm']; total = d['primary_material'] + d['secondary_material']
        np.testing.assert_allclose(total, d['last_total'], rtol=0, atol=1e-10)
        np.testing.assert_allclose(total, np.loadtxt(folder / 'idd_total_output.txt')[:, 1], rtol=0, atol=1e-10)
        data[nx, ng, angle] = (x, d, total)
        hashes[str(path)] = digest(path)
    metric_rows = []; ledger_rows = []; decomposition = []
    for group, cases in groups.items():
        initial_peak = float(max(data[cases[0]][2]))
        for case in cases:
            nx, ng, angle = case
            x, d, raw = data[case]
            y = np.interp(xx, x, raw)
            peak = float(max(raw)); own = np.interp(xx, x, normalized(raw))
            raw_mae, raw_rmse = error_metrics(y - rr)
            modes = {
                'own_peaks': (own, rr / reference_peak),
                'fixed_coarse_solver_peak': (np.maximum(y, 0) / initial_peak, rr / reference_peak),
                'common_FLUKA_peak_absolute': (y / reference_peak, rr / reference_peak)}
            for mode, (ys, yr) in modes.items():
                mae, rmse = error_metrics(100 * (ys - yr))
                pm, pr = error_metrics(100 * (ys - yr)[plateau])
                metric_rows.append({'direction': group, 'nx': nx, 'ng': ng, 'angle': angle, 'normalization': mode,
                    'mae_pp': mae, 'rmse_pp': rmse, 'plateau_mae_pp': pm, 'plateau_rmse_pp': pr,
                    'raw_mae_MeV_per_cm': raw_mae, 'raw_rmse_MeV_per_cm': raw_rmse,
                    'raw_peak_MeV_per_cm': peak, 'peak_excess_percent': 100 * (peak / reference_peak - 1),
                    'plateau_mean_MeV_per_cm': float(np.mean(y[plateau]))})
            integ = lambda z: float(np.trapezoid(z, x))
            ledger_rows.append({'direction': group, 'nx': nx, 'ng': ng, 'angle': angle,
                'integration_start_cm': float(x[0]), 'integration_end_cm': float(x[-1]),
                'primary_material_MeV': integ(d['primary_material']),
                'primary_continuous_MeV': integ(d['primary_continuous']),
                'primary_catastrophic_loss_MeV': integ(d['primary_material'] - d['primary_continuous']),
                'primary_T_residual_MeV': integ(d['primary_continuous'] - d['primary_stopping']),
                'secondary_material_MeV': integ(d['secondary_material']),
                'source_energy_audit_MeV': integ(d['source_energy']),
                'total_material_MeV': integ(raw),
                'total_minus_source_DIAGNOSTIC_MeV': integ(raw - d['source_energy']),
                'primary_continuous_plus_secondary_DIAGNOSTIC_MeV': integ(d['primary_continuous'] + d['secondary_material']),
                'negative_total_area_MeV': integ(np.minimum(raw, 0)),
                'negative_total_nodes': int(sum(raw < 0)), 'minimum_total_MeV_per_cm': float(min(raw))})
        for a, b in zip(cases[:-1], cases[1:]):
            xa, _, da = data[a]; xb, _, db = data[b]
            pa, pb = float(max(da)), float(max(db))
            ca = np.maximum(np.interp(xx, xa, da), 0)
            cb = np.maximum(np.interp(xx, xb, db), 0)
            physical = 100 * (cb - ca) / pa
            peak_term = 100 * cb * (1 / pb - 1 / pa)
            observed = 100 * (cb / pb - ca / pa)
            np.testing.assert_allclose(physical + peak_term, observed, atol=1e-12, rtol=0)
            decomposition.append({'direction': group, 'coarse': str(a), 'fine': str(b),
                'peak_change_percent': 100 * (pb / pa - 1),
                'plateau_raw_curve_term_pp': float(np.mean(physical[plateau])),
                'plateau_peak_denominator_term_pp': float(np.mean(peak_term[plateau])),
                'plateau_observed_normalized_change_pp': float(np.mean(observed[plateau])),
                'identity_max_residual_pp': float(max(abs(physical + peak_term - observed)))})
    save_csv(out / 'reference_absolute.csv', reference_rows)
    save_csv(out / 'normalization_metrics.csv', metric_rows)
    save_csv(out / 'energy_ledger.csv', ledger_rows)
    save_csv(out / 'normalization_change_decomposition.csv', decomposition)
    baseline = (2000, 500, 11)
    x, d, total = data[baseline]
    diagnostic_scores = {
        'Eq108_plus_109': total,
        'total_minus_source_DIAGNOSTIC': total - d['source_energy'],
        'primary_continuous_plus_secondary_DIAGNOSTIC': d['primary_continuous'] + d['secondary_material']}
    diagnostic_rows = []
    for name, raw in diagnostic_scores.items():
        y = np.interp(xx, x, raw)
        am, ar = error_metrics(y - rr)
        sm, sr = error_metrics(100 * (np.interp(xx, x, normalized(raw)) - rr / reference_peak))
        diagnostic_rows.append({'score': name, 'raw_mae_MeV_per_cm': am,
            'raw_rmse_MeV_per_cm': ar, 'shape_mae_pp': sm, 'shape_rmse_pp': sr,
            'integrated_energy_MeV': float(np.trapezoid(raw, x))})
    save_csv(out / 'same_psi_score_diagnostics.csv', diagnostic_rows)
    with PdfPages(out / 'audit.pdf') as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
        fig.suptitle('Water230 | absolute IDD, per incident proton | unit conversion only')
        for col, group in enumerate(('depth', 'energy')):
            for row in (0, 1):
                ax = axes[row, col]; ax.plot(fx, ref, 'k--', label='FLUKA total')
                for case in groups[group]:
                    xx0, _, yy0 = data[case]
                    ax.plot(xx0, yy0, label=f'Nx={case[0]}, Ng={case[1]}', lw=1.3)
                ax.set(xlim=(0, 40) if row == 0 else (0, 6), xlabel='Depth (cm)',
                       ylabel='MeV / cm / incident proton', title=group)
                ax.grid(alpha=.25); ax.legend(fontsize=8)
        pdf.savefig(fig); fig.savefig(out / 'absolute_idd.png', dpi=160); plt.close(fig)
        fig, axes = plt.subplots(3, 2, figsize=(12, 11), layout='constrained')
        fig.suptitle('Total dose: effect of updating each solver peak | same 500 depth nodes')
        for row, (group, cases) in enumerate(groups.items()):
            variable = 'nx' if group == 'depth' else ('ng' if group == 'energy' else 'angle')
            for col, mode in enumerate(('own_peaks', 'fixed_coarse_solver_peak')):
                ax = axes[row, col]
                selected = [r for r in metric_rows if r['direction'] == group and r['normalization'] == mode]
                for metric in ('mae_pp', 'rmse_pp'):
                    ax.plot([r[variable] for r in selected], [r[metric] for r in selected], 'o-', label=metric)
                ax.set(xlabel=variable, ylabel='Error (pp)', title=f'{group}: {mode}')
                ax.grid(alpha=.25); ax.legend(fontsize=8)
        pdf.savefig(fig); fig.savefig(out / 'normalization_effect.png', dpi=140); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
        fig.suptitle('Water230 Nx2000 Ng500 angle11 | energy accounting, no fitted scale')
        ax = axes[0]
        for name, yy in [('Primary continuous', d['primary_continuous']),
                         ('Primary catastrophic removal', d['primary_material'] - d['primary_continuous']),
                         ('Secondary material', d['secondary_material']), ('Source-energy audit', d['source_energy'])]:
            ax.plot(x, yy, label=name)
        ax.set(xlim=(0, 40), xlabel='Depth (cm)', ylabel='MeV / cm / incident proton'); ax.legend(fontsize=8); ax.grid(alpha=.25)
        ax = axes[1]
        ax.plot(fx, np.cumsum(ref) * .01, 'k--', label='FLUKA deposited')
        ax.plot(x, cumulative(total, x), label='Eq.10.8+10.9')
        ax.plot(x, cumulative(total - d['source_energy'], x), label='Total minus source (diagnostic)')
        ax.plot(x, cumulative(d['primary_continuous'] + d['secondary_material'], x), label='Continuous primary + secondary (diagnostic)')
        ax.axhline(230, color='grey', ls=':', label='Nominal incident kinetic energy')
        ax.set(xlim=(0, 40), xlabel='Depth (cm)', ylabel='Cumulative energy (MeV / incident proton)'); ax.legend(fontsize=8); ax.grid(alpha=.25)
        pdf.savefig(fig); fig.savefig(out / 'energy_accounting.png', dpi=160); plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
        fig.suptitle('Same psi: bookkeeping diagnostics only, not replacements for Eq.10.8/10.9')
        axes[0].plot(fx, ref, 'k--', label='FLUKA')
        axes[1].plot(fx, ref / reference_peak, 'k--', label='FLUKA')
        for name, raw in diagnostic_scores.items():
            axes[0].plot(x, raw, label=name)
            axes[1].plot(x, normalized(raw), label=name)
        for ax in axes:
            ax.set(xlim=(0, 40), xlabel='Depth (cm)'); ax.grid(alpha=.25); ax.legend(fontsize=7)
        axes[0].set_ylabel('MeV / cm / incident proton'); axes[1].set_ylabel('Own-peak normalized IDD')
        pdf.savefig(fig); plt.close(fig)
    notes = [
        'FLUKA DOSE is GeV/g per unit incident weight. Its XY-integrated output is multiplied by 1000*rho (rho=1) for MeV/cm per incident proton. No amplitude fit is performed.',
        'FLUKA raw primary and reconstructed total match original fort52/fort51 USRBIN exports; total normalized column is independently verified.',
        'FLUKA deposited energy uses the exact sum of 4000 bin averages times 0.01 cm. Solver energy integrals use signed trapezoidal integration from its first depth node to 40 cm; the missing entrance interval is explicitly retained as a limitation.',
        'The fixed-coarse-solver-peak mode freezes only the solver denominator within a refinement sequence. It isolates the changing-peak effect and is not an absolute-dose match or a fitted calibration.',
        'All error comparisons use 500 coincident depth nodes. Raw absolute errors retain negatives. Shape modes clip negatives before normalization, matching previous reports.',
        'The source_energy column is an endpoint-centered source scoring diagnostic, not an independently measured material dose. Subtracting it is shown only as a bookkeeping diagnostic, not a proposed correction.',
        'Eq.10.8+10.9 count catastrophic removal as a material energy-removal score and then add secondary material score. FLUKA scores locally deposited energy from transported species. These definitions require an explicit transfer/escape/recoil ledger before equating them.',
        'No full energy conservation residual is claimed: saved integrated moments lack angular weights needed to reconstruct angular/transverse boundary energy fluxes; escaping, nuclear, higher-generation and cutoff terms are not independently available.',
        'FLUKA BEAMPART primary and total-minus-primary do not equal the two transport populations by definition. Comparing their partitions is diagnostic.',
        'All original solver runs and physical inputs are unchanged.']
    summary = {'reference': reference_rows, 'metrics': metric_rows, 'ledger': ledger_rows,
               'same_psi_score_diagnostics': diagnostic_rows,
               'normalization_decomposition': decomposition, 'notes': notes,
               'inputs_sha256': hashes,
               'reference_inputs_sha256': {str(q): digest(q) for q in [refdir / 'idd_primary_output.txt', refdir / 'idd_secondary_difference.txt', refdir / 'paper_water_230.inp', refdir / 'paper_water_230_fort51_sum.lis', refdir / 'paper_water_230_fort52_sum.lis']},
               'analyzer_sha256': digest(__file__)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = ['# Water230: absolute dose, normalization and energy accounting', '',
        'Unit conversion only; no physical inputs, solver output or dose formula changed.', '',
        '## Absolute reference', '', '| Component | Deposited energy (MeV/incident proton) | Peak (MeV/cm/incident proton) |', '|---|---:|---:|']
    for r in reference_rows: lines.append(f"| {r['component']} | {r['deposited_energy_MeV']:.6f} | {r['raw_peak_MeV_per_cm']:.6f} |")
    lines += ['', '## Solver energy ledger', '', '| Direction | Nx | Ng | Angle | Primary continuous | Primary catastrophic removal | Secondary | Total | Source-energy audit |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in ledger_rows:
        lines.append(f"| {r['direction']} | {r['nx']} | {r['ng']} | {r['angle']} | {r['primary_continuous_MeV']:.6f} | {r['primary_catastrophic_loss_MeV']:.6f} | {r['secondary_material_MeV']:.6f} | {r['total_material_MeV']:.6f} | {r['source_energy_audit_MeV']:.6f} |")
    lines += ['', '## Normalization comparison', '', '| Direction | Nx | Ng | Angle | Mode | MAE (pp) | RMSE (pp) |', '|---|---:|---:|---:|---|---:|---:|']
    for r in metric_rows:
        lines.append(f"| {r['direction']} | {r['nx']} | {r['ng']} | {r['angle']} | {r['normalization']} | {r['mae_pp']:.6f} | {r['rmse_pp']:.6f} |")
    lines += ['', '## Same-psi bookkeeping diagnostics (Nx2000 Ng500 angle11)', '',
        '| Score | Integrated energy (MeV) | Absolute MAE (MeV/cm) | Shape MAE (pp) | Shape RMSE (pp) |',
        '|---|---:|---:|---:|---:|']
    for r in diagnostic_rows:
        lines.append(f"| {r['score']} | {r['integrated_energy_MeV']:.6f} | {r['raw_mae_MeV_per_cm']:.6f} | {r['shape_mae_pp']:.6f} | {r['shape_rmse_pp']:.6f} |")
    lines += ['', '## Transfer-energy identity', '',
        'Let A_p and A_s contain stopping, straggling and catastrophic removal. The two-population equations have energy terms A_p and A_s+Q_s.', '',
        'The Eq.10.8+10.9 material score is -<E,A_p+A_s>. The negative energy moment of the complete two-population energy RHS is -<E,A_p+A_s+Q_s>. Their difference is +<E,Q_s>.', '',
        'Thus, when catastrophic removal is interpreted as full local deposition, energy returned to the transported system by Q_s also requires accounting. This identity motivates checking the scoring definition against FLUKA local deposition. It does not authorize changing Eq.10.8/10.9 or establish a complete discrete energy closure.', '',
        'The saved source-energy audit is endpoint-centered; all boundary fluxes and endpoint source averaging must be measured consistently in a full closure. The diagnostic subtraction above reduces the absolute discrepancy but worsens peak-normalized shape agreement, so it is not a validated correction.', '',
        '## Interpretation and limits', ''] + ['- ' + note for note in notes]
    lines += ['', '## Artifacts', '', '- audit.pdf: absolute curves, normalization comparison, energy components and cumulative ledger.',
              '- normalization_metrics.csv: raw-unit errors and shape errors under three denominator conventions.',
              '- normalization_change_decomposition.csv: exact separation of curve changes and changing-peak terms.',
              '- energy_ledger.csv / reference_absolute.csv / summary.json: numerical results and provenance.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    print(out)
    for row in decomposition: print(json.dumps(row))


if __name__ == '__main__':
    main()
