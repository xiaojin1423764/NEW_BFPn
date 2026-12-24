"""Compare archived joint-source primary crossing spectra against tagged FLUKA."""
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_water230_joint_peak_attribution import FOLDERS, OUT, ROOT, read, spectrum_score


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fluka_scores(cross, n, energies, stopping):
    e, w, mu = (cross[key] for key in ('energy_MeV', 'weight', 'cos_depth'))
    s = np.interp(e, energies, stopping)
    mean = np.average(e, weights=w)
    return dict(number=float(w.sum()/n), mean_E_MeV=float(mean),
                energy_std_MeV=float(np.sqrt(np.average((e-mean)**2, weights=w))),
                mean_stopping_no_path=float(np.average(s, weights=w)),
                stopping_no_path=float(np.dot(s, w)/n),
                stopping_no_path_below_15=float(np.dot(s[e < 15], w[e < 15])/n),
                path_increment=float(np.dot(s*(1/mu-1), w)/n),
                prior_elastic_fraction=float(np.average(cross['prior_elastic100'] > 0, weights=w)))


def compare(model, ref):
    number = (model['number']-ref['number'])*(model['mean_stopping_no_path']+ref['mean_stopping_no_path'])/2
    shape = (model['mean_stopping_no_path']-ref['mean_stopping_no_path'])*(model['number']+ref['number'])/2
    np.testing.assert_allclose(number+shape, model['stopping_no_path']-ref['stopping_no_path'], atol=3e-13)
    return dict(number_term=number, spectrum_term=shape, common_proxy_delta=number+shape,
                below_15_proxy_delta=model['stopping_no_path_below_15']-ref['stopping_no_path_below_15'],
                number_delta=model['number']-ref['number'], model_minus_FLUKA_path_proxy=model['path_increment']-ref['path_increment'])


def main():
    model_spectra, model_dose, provenance = {}, {}, {}
    energies, stopping = None, None
    for n, folder in zip((11, 21), FOLDERS):
        status = json.loads((folder/'status.json').read_text())
        assert status['complete'] and status['steps'] == 2000
        files = ['run_manifest.json', 'primary_crossing_spectrum.csv', 'stopping_faces_audit.csv', 'dose_components_audit.csv']
        hashes = {key: sha(folder/key) for key in files}
        for key in files[2:]:
            assert hashes[key] == status['output_sha256'][key]
        provenance[str(n)] = dict(folder=str(folder.relative_to(ROOT)), sha256=hashes)
        table = read(folder/'stopping_faces_audit.csv')
        faces = table['primary_stopping_MeV_per_cm']
        if energies is not None:
            np.testing.assert_array_equal(energies, table['energy_MeV'])
            np.testing.assert_array_equal(stopping, faces)
        energies, stopping = table['energy_MeV'], faces
        model_spectra[n] = read(folder/'primary_crossing_spectrum.csv')
        model_dose[n] = read(folder/'dose_components_audit.csv')
    curves = read(OUT/'dose_curves.csv')
    provenance['dose_curves_sha256'] = sha(OUT/'dose_curves.csv')
    depths = np.unique(model_spectra[21]['depth_cm'])
    np.testing.assert_array_equal(depths, np.unique(model_spectra[11]['depth_cm']))
    raw, histories = {}, {}
    fname = 'attribution001_PRIMARY_CROSSINGS.csv'
    for seed in (1231307, 2231307):
        folder = ROOT/'primary_history_attribution'/f'n200000_s{seed}'
        meta = json.loads((folder/'manifest.json').read_text())
        status = json.loads((folder/'status.json').read_text())
        assert status['complete'] and meta['seed'] == seed
        np.testing.assert_array_equal(depths, meta['planes_cm'])
        assert sha(folder/fname) == status['csv_sha256'][fname] and sha(folder/'attribution.inp') == meta['input_sha256']
        deck = (folder/'attribution.inp').read_text()
        assert 'RPP target -4 4 -4 4 0.0 40' in deck
        count = meta['histories']
        with (folder/fname).open() as f:
            names = f.readline().strip().split(',')
            c = np.loadtxt(f, delimiter=',', dtype=[(k, np.float64) for k in names])
        assert np.all((c['history'] >= 1) & (c['history'] <= count) & (c['weight'] == 1))
        valid = (c['particle'] == 1) & (c['generation'] == 1) & (c['prior_inelastic101'] == 0) & (c['cos_depth'] > 0)
        assert valid.all()
        key = (c['history'].astype(np.int64)-1)*len(depths)+c['plane'].astype(np.int64)-1
        _, first = np.unique(key, return_index=True)
        unique = c[first]
        raw[seed] = unique[unique['energy_MeV'] >= energies[0]], count
        history_name = 'attribution001_HISTORY.csv'
        assert sha(folder/history_name) == status['csv_sha256'][history_name]
        histories[seed] = read(folder/history_name)
        np.testing.assert_array_equal(histories[seed]['history'], np.arange(1, count+1))
        provenance[str(seed)] = dict(folder=str(folder.relative_to(ROOT)), histories=count,
                                     history_sha256=status['csv_sha256'][history_name],
                                     crossing_sha256=status['csv_sha256'][fname], input_sha256=meta['input_sha256'],
                                     repeated_forward_rows_removed=len(c)-len(unique))
    rows = []
    pooled_n = sum(n for _, n in raw.values())
    for x in depths:
        selected = {seed: a[np.abs(a['depth_cm']-x) <= 1e-7] for seed, (a, _) in raw.items()}
        pooled = np.concatenate(tuple(selected.values()))
        mu = pooled['cos_depth']
        ref = fluka_scores(pooled, pooled_n, energies, stopping)
        ref['per_seed'] = {str(seed): fluka_scores(a, raw[seed][1], energies, stopping) for seed, a in selected.items()}
        ref['square_chart_lower'] = fluka_scores(pooled[mu >= 1/np.sqrt(2)], pooled_n, energies, stopping)
        ref['square_chart_upper'] = fluka_scores(pooled[mu >= 1/np.sqrt(3)], pooled_n, energies, stopping)
        i = int(np.argmin(abs(curves['depth_center_cm']+.01-x)))
        assert abs(curves['depth_center_cm'][i]+.01-x) < 1e-10
        row = dict(depth_cm=float(x), dose_bin_center_cm=float(curves['depth_center_cm'][i]), FLUKA=ref,
                   FLUKA_beam_primary_dose=float(curves['FLUKA_beam_primary'][i]), model={})
        for n, spectra in model_spectra.items():
            data = spectra[spectra['depth_cm'] == x]
            np.testing.assert_array_equal(data['group'], np.arange(len(stopping)-1))
            np.testing.assert_array_equal(data['E_lo'], energies[:-1])
            np.testing.assert_array_equal(data['E_hi'], energies[1:])
            m, _ = spectrum_score(data, stopping)
            d = model_dose[n][i]
            assert abs(d['depth_cm']-x) < 1e-10
            np.testing.assert_allclose(d['primary_continuous'], curves[f'angle{n}_primary_continuous'][i], atol=2e-12)
            m['path_increment'] = float(d['primary_stopping'])-m['stopping_no_path']-m['cutoff_no_path']
            m['straggling_direct_score'] = float(d['primary_continuous']-d['primary_stopping'])
            m['beam_primary_dose_delta'] = float(d['primary_continuous']-row['FLUKA_beam_primary_dose'])
            m['matched_secondary_dose_delta'] = float(curves[f'angle{n}_secondary_continuous'][i] -
                (curves['FLUKA_matched'][i]-curves['FLUKA_beam_primary'][i]))
            np.testing.assert_allclose(m['beam_primary_dose_delta']+m['matched_secondary_dose_delta'],
                                       curves[f'angle{n}_hybrid_total'][i]-curves['FLUKA_total'][i], atol=2e-12)
            m['difference_from_FLUKA'] = compare(m, ref)
            m['difference_per_seed'] = {k: compare(m, v) for k, v in ref['per_seed'].items()}
            row['model'][str(n)] = m
        rows.append(row)
    r0 = rows[0]
    fates = {}
    for seed, (a, n) in raw.items():
        h = histories[seed]
        absent = np.ones(n, dtype=bool)
        absent[a['history'][a['depth_cm'] == r0['depth_cm']].astype(int)-1] = False
        terminated = absent & (h['max_z_cm'] < r0['depth_cm'])
        fates[str(seed)] = {str(k): int(np.count_nonzero(terminated & (h['fate'] == k)))
                           for k in np.unique(h['fate'][terminated])}
        fates[str(seed)]['other_absent'] = int(np.count_nonzero(absent & ~terminated))
    anchor = next(r for r in rows if r['depth_cm'] == 20.)
    peak = next(r for r in rows if r['depth_cm'] == 32.56)
    later = dict(FLUKA=peak['FLUKA']['number']/anchor['FLUKA']['number'])
    for n in peak['model']:
        later[n] = peak['model'][n]['number']/anchor['model'][n]['number']
    (OUT/'joint_fluka_primary_residual.json').write_text(json.dumps(dict(
        inputs=provenance, FLUKA_fates_before_6cm=fates, crossing_ratio_32p56_over_20cm=later,
        rows=rows), indent=2)+'\n')
    plot(rows)


def plot(rows):
    x = [r['depth_cm'] for r in rows]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8.6), layout='constrained')
    ax, bx, cx = axes
    for n, color in (('11', 'tab:orange'), ('21', 'tab:blue')):
        ds = [r['model'][n]['difference_from_FLUKA'] for r in rows]
        ax.plot(x, [100*d['number_delta'] for d in ds], 'o-', color=color, label=f'{n}×{n} − FLUKA')
        bx.plot(x, [d['common_proxy_delta'] for d in ds], 'o-', color=color, label=f'{n}×{n} common stopping proxy')
    lo = [100*(r['FLUKA']['square_chart_lower']['number']-r['FLUKA']['number']) for r in rows]
    hi = [100*(r['FLUKA']['square_chart_upper']['number']-r['FLUKA']['number']) for r in rows]
    ax.fill_between(x, lo, hi, alpha=.25, color='gray', label='FLUKA: chart cut shift from all forward')
    for key, label in [('number_term', 'Crossing number'), ('spectrum_term', 'Conditional spectrum')]:
        bx.plot(x, [r['model']['21']['difference_from_FLUKA'][key] for r in rows], '.--', label=f'21×21: {label}')
    for key, label in [('beam_primary_dose_delta', 'Primary vs BEAMPART'), ('matched_secondary_dose_delta', 'Matched secondary')]:
        cx.plot(x, [r['model']['21'][key] for r in rows], 'o-', label=f'21×21: {label}')
    for axis in axes:
        axis.axhline(0, color='.45', lw=.8)
        axis.axvline(32.56, ls=':', color='.4', lw=.9)
        axis.legend(fontsize=8)
    ax.set_ylabel('Crossing fraction\ndifference (pp)')
    bx.set_ylabel('Stopping proxy difference\n(MeV/cm/incident proton)')
    cx.set_ylabel('Dose score difference\n(MeV/cm/incident proton)')
    cx.set_xlabel('Crossing depth (dose-bin center is 0.01 cm upstream)')
    ax.set_title('Water230: primary transport residual after angular refinement')
    fig.savefig(OUT/'joint_fluka_primary_residual.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
