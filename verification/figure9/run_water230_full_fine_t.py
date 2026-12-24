#!/usr/bin/env python3
"""Replay the Water230 cuboid baseline with measured T for both proton populations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
AUDITED = ROOT / 'build-cuboid-audit-complete-20261210'
BASE = ROOT / 'eq112_113_weak_reference_secondary/water230_pcg_psi_order/angle11/fluka_S'
TABLE = ROOT / 'measured_T_repair/fine_water_T/zero_path_absolute_T.csv'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def patch(source):
    def edit(file, edits):
        path = source / 'src' / file
        text = path.read_text()
        for old, new in edits:
            if text.count(old) != 1:
                raise RuntimeError(f'{file}: expected one match for {old!r}')
            text = text.replace(old, new, 1)
        path.write_text(text)

    edit('main.cu', [
        ('    std::string primary_straggling_absolute_table_path;',
         '    std::string primary_straggling_absolute_table_path;\n'
         '    std::string straggling_table_path;'),
        ('        } else if (arg == "--primary-straggling-absolute-table" && i + 1 < argc) {',
         '        } else if (arg == "--straggling-table" && i + 1 < argc) {\n'
         '            straggling_table_path = argv[++i];\n'
         '        } else if (arg == "--primary-straggling-absolute-table" && i + 1 < argc) {'),
        ('                      << "  --primary-straggling-absolute-table',
         '                      << "  --straggling-table <csv> Water rho*T in MeV^2/cm for both proton populations with Eq. (15)\\n"\n'
         '                      << "  --primary-straggling-absolute-table'),
        ('        if (!output_dir.empty()) {',
         '        if (!straggling_table_path.empty()) {\n'
         '            straggling_table_path = absolutePath(straggling_table_path);\n'
         '        }\n'
         '        if (!output_dir.empty()) {'),
        ('    phys.primary_straggling_absolute_faces = primary_straggling_absolute_faces;',
         '''    phys.primary_straggling_absolute_faces = primary_straggling_absolute_faces;
    if (!straggling_table_path.empty()) {
        if (!eq15_straggling || material_name != "water" || energy_density != 1.0 ||
            density != 1.0 || (!secondary_material_name.empty() &&
                               secondary_material_name != material_name)) {
            throw std::runtime_error("--straggling-table requires Eq. (15) and homogeneous water at 1 g/cm^3");
        }
        if (straggling_scale != 1.0 || bone_low_energy_straggling_scale != 1.0 ||
            !primary_straggling_scale_table_path.empty() ||
            !primary_straggling_absolute_table_path.empty()) {
            throw std::runtime_error("--straggling-table cannot be combined with other T overrides");
        }
        const auto rows = parseEnergyValueTable(straggling_table_path, "water straggling");
        for (size_t j = 0; j < rows.size(); ++j) {
            const auto [energy, value] = rows[j];
            if (!std::isfinite(energy) || !std::isfinite(value) || value <= 0.0 ||
                (j > 0 && energy <= rows[j - 1].first)) {
                throw std::runtime_error("Straggling table needs finite increasing energies and positive values");
            }
        }
        if (rows.size() < 2 || rows.front().first > grid.energy_min ||
            rows.back().first < grid.energy_min + grid.Lg) {
            throw std::runtime_error("Straggling table must cover all energy faces");
        }
        const double dg = grid.Lg / grid.Ng;
        std::vector<double> energies(2 * static_cast<size_t>(grid.Ng) + 1);
        for (int j = 0; j < grid.Ng; ++j) energies[j] = grid.energy_min + (j + 0.5) * dg;
        for (int j = 0; j <= grid.Ng; ++j) energies[grid.Ng + j] = grid.energy_min + j * dg;
        phys.straggling_absolute_mass = resampleEnergyValueTableAt(rows, energies);
        for (double& value : phys.straggling_absolute_mass) value /= energy_density;
        std::cout << "Shared primary and secondary T: " << straggling_table_path
                  << " (input rho*T in MeV^2/cm, divided by energy density "
                  << energy_density << ")" << std::endl;
    }'''),
    ])
    edit('bfpm_solver.cuh', [
        ('    std::vector<double> stopping_absolute_mass_faces;',
         '    std::vector<double> stopping_absolute_mass_faces;\n'
         '    std::vector<double> straggling_absolute_mass; // Ng centers followed by Ng+1 faces'),
    ])
    edit('bfpm_solver.cu', [
        ('    d_T_c.copyFromHost(h_T_c.data(), h_T_c.size());',
         '''    if (!phys.straggling_absolute_mass.empty()) {
        if (phys.straggling_absolute_mass.size() != h_T_c.size()) {
            throw std::runtime_error("Shared straggling table does not match energy grid");
        }
        h_T_c = phys.straggling_absolute_mass;
        h_primary_T_c = phys.straggling_absolute_mass;
    }
    std::ofstream audit("straggling_audit.csv");
    if (!audit) throw std::runtime_error("Cannot open straggling_audit.csv");
    audit << "location,index,energy_MeV,primary_T_MeV2_cm2_g,secondary_T_MeV2_cm2_g\\n"
          << std::setprecision(17);
    for (size_t j = 0; j < h_T_c.size(); ++j) {
        const bool face = j >= static_cast<size_t>(grid.Ng);
        const size_t i = face ? j - grid.Ng : j;
        const double E = grid.energy_min + (face ? i : i + 0.5) * grid.dg;
        audit << (face ? "face" : "center") << ',' << i << ',' << E << ','
              << h_primary_T_c[j] << ',' << h_T_c[j] << '\\n';
    }
    d_T_c.copyFromHost(h_T_c.data(), h_T_c.size());'''),
    ])


def checked_input():
    base = json.loads((BASE / 'run_manifest.json').read_text())
    hashes = {**base['inputs_sha256'], base['stopping_table']: base['stopping_table_sha256']}
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise RuntimeError(f'Baseline input changed: {path}')
    return base, hashes


def run(build, out, kind, nx, base, hashes):
    out.mkdir()
    cmd = base['command'].copy()
    cmd[0] = str(build / 'bfp_full_metric_solver')  # Keep Nx=2000 to preserve dx in the smoke run.
    cmd[cmd.index('--time') + 1] = str(nx * 0.02)
    cmd[cmd.index('--output-dir') + 1] = str(out)
    if kind == 'new':
        cmd.extend(['--straggling-table', str(TABLE)])
        hashes = {**hashes, str(TABLE): digest(TABLE)}
    start = time.monotonic()
    write(out / 'run_manifest.json', dict(
        case='water230', t_variant=kind, command=cmd, cwd=str(ROOT),
        grid=base['grid'], requested_steps=nx, dx_cm=0.02, density_g_cm3=1.0,
        domain_cm=[40, 8, 8], full_primary_secondary=True,
        small_angle_approximation=False, inputs_sha256=hashes,
        baseline_manifest_sha256=digest(BASE / 'run_manifest.json'),
        binary_sha256=digest(cmd[0]), source_sha256={
            str(path.relative_to(build.parent / 'source')): digest(path)
            for path in sorted((build.parent / 'source').rglob('*')) if path.is_file()
        }))
    with (out / 'run.log').open('w') as log:
        subprocess.run(['stdbuf', '-oL', *cmd], cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - start


def verify(out, kind, nx, base, elapsed):
    import numpy as np

    text = (out / 'run.log').read_text()
    final_step = re.search(rf'^Step {nx}, t = ([\d.]+)/([\d.]+)', text, re.M)
    if nx % 100 == 0 and (not final_step or
                          any(abs(float(x) - nx * 0.02) > 1e-12 for x in final_step.groups())):
        raise RuntimeError('Missing final depth in log')
    audit = np.genfromtxt(out / 'straggling_audit.csv', delimiter=',', names=True,
                          dtype=None, encoding='ascii')
    ng = base['grid']['ng']
    assert len(audit) == 2 * ng + 1
    np.testing.assert_array_equal(audit['location'][:ng], 'center')
    np.testing.assert_array_equal(audit['location'][ng:], 'face')
    np.testing.assert_array_equal(audit['index'][:ng], np.arange(ng))
    np.testing.assert_array_equal(audit['index'][ng:], np.arange(ng + 1))
    energy = 1.0 + 259.0 / ng * np.r_[np.arange(ng) + .5, np.arange(ng + 1)]
    np.testing.assert_allclose(audit['energy_MeV'], energy, rtol=0, atol=6e-14)
    primary, secondary = audit['primary_T_MeV2_cm2_g'], audit['secondary_T_MeV2_cm2_g']
    assert np.isfinite(primary).all() and np.all(primary > 0)
    np.testing.assert_array_equal(primary, secondary)
    if kind == 'new':
        table = np.loadtxt(TABLE, delimiter=',', skiprows=1)
        assert table.shape[1] == 2 and np.isfinite(table).all() and np.all(np.diff(table[:, 0]) > 0)
        np.testing.assert_allclose(primary, np.interp(energy, table[:, 0], table[:, 1]), rtol=1e-12)
    faces = np.loadtxt(out / 'stopping_faces_audit.csv', delimiter=',', skiprows=1)
    assert faces.shape == (ng + 1, 3)
    stopping = np.loadtxt(base['stopping_table'], delimiter=',', skiprows=1)
    np.testing.assert_allclose(faces[:, 1], np.interp(faces[:, 0], stopping[:, 0], stopping[:, 1]), rtol=1e-12)
    np.testing.assert_array_equal(faces[:, 1], faces[:, 2])
    dose = np.genfromtxt(out / 'dose_components_audit.csv', delimiter=',', names=True)
    total = np.loadtxt(out / 'idd_total_output.txt', ndmin=2)
    x = np.arange(1, nx + 1) * .02
    assert len(dose) == len(total) == nx and all(np.isfinite(dose[k]).all() for k in dose.dtype.names)
    np.testing.assert_allclose(dose['depth_cm'], x, rtol=0, atol=2e-11)
    np.testing.assert_allclose(total[:, 0], x, rtol=0, atol=2e-11)
    np.testing.assert_allclose(dose['primary_material'] + dose['secondary_material'], total[:, 1], rtol=0, atol=1e-10)
    assert np.max(dose['secondary_material']) > 0
    moments = np.loadtxt(out / 'energy_moments.txt').reshape(nx, ng, 5)
    assert np.isfinite(moments).all()
    np.testing.assert_array_equal(moments[:, :, 0], np.broadcast_to(np.arange(1, nx + 1)[:, None], (nx, ng)))
    np.testing.assert_array_equal(moments[:, :, 2], np.broadcast_to(np.arange(ng), (nx, ng)))
    np.testing.assert_allclose(moments[:, :, 1], np.broadcast_to(x[:, None], (nx, ng)), rtol=0, atol=2e-11)
    audits = [dict(item.split('=', 1) for item in line.split() if '=' in item)
              for line in text.splitlines() if line.startswith('PCG_AUDIT ')]
    assert len(audits) == 2
    for entry in audits:
        assert all(int(entry[k]) == 0 for k in ('over_1e-9', 'significant_breakdown', 'significant_maxiter'))
        assert float(entry['max_true_rel']) < 1e-9
    write(out / 'status.json', dict(complete=True, steps=nx, elapsed_seconds=elapsed, pcg_audits=audits,
                                   output_sha256={name: digest(out / name) for name in (
                                       'dose_components_audit.csv', 'idd_total_output.txt', 'straggling_audit.csv',
                                       'energy_moments.txt', 'stopping_faces_audit.csv')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path, help='new directory for isolated build and results')
    parser.add_argument('--control', action='store_true', help='also run the Eq. (27) control after the new T run')
    args = parser.parse_args()
    work = args.workspace.resolve()
    base, hashes = checked_input()
    original = json.loads((AUDITED / 'build_manifest.json').read_text())['generated_sha256']
    for name, expected in original.items():
        if digest(AUDITED / 'source' / name) != expected:
            raise RuntimeError(f'Audited source changed: {name}')
    work.mkdir(parents=True)
    source, build = work / 'source', work / 'build'
    shutil.copytree(AUDITED / 'source', source)
    patch(source)
    print(f'Building isolated solver in {work}', flush=True)
    with (work / 'build.log').open('w') as log:
        subprocess.run(['cmake', '-S', str(ROOT), '-B', str(build), f'-DSOURCE={source}',
                        '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc', '-DCMAKE_BUILD_TYPE=Release',
                        '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'], stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run(['cmake', '--build', str(build), '--target', 'bfp_full_metric_solver', '-j', '6'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    for name, kind, nx in [('smoke', 'new', 12), ('new_T', 'new', 2000)] + (
            [('old_T_control', 'old', 2000)] if args.control else []):
        print(f'Starting {name}: {nx} steps', flush=True)
        elapsed = run(build, work / name, kind, nx, base, hashes)
        verify(work / name, kind, nx, base, elapsed)
        print(f'Completed and verified {name} in {elapsed:.2f} s', flush=True)


if __name__ == '__main__':
    main()
