#!/usr/bin/env python3
"""Focused numerical tests for the full projected reference solver."""

from __future__ import annotations

import unittest

import numpy as np

from full_metric_solver import (
    FullMetricSolver,
    Grid,
    energy_matrix,
    material_coefficients,
    metric_divergence,
    metric_matrix,
    metric_stiffness_matrix,
)


class FullMetricTests(unittest.TestCase):
    def test_metric_operator_is_symmetric_negative_definite(self) -> None:
        grid = Grid(nx=2, ny=1, nz=1, ng=8, nu=7, nv=7, lx=0.1, emax=20.0)
        stiffness = metric_stiffness_matrix(grid)
        operator = metric_matrix(grid)
        self.assertLess(np.linalg.norm(stiffness - stiffness.T, ord=np.inf), 1.0e-11)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(stiffness))), 1.0e-8)
        self.assertLess(np.linalg.norm(operator - operator.T, ord=np.inf), 1.0e-11)
        self.assertLess(float(np.max(np.linalg.eigvalsh(operator))), -1.0e-8)
        nonzeros_per_row = np.count_nonzero(np.abs(stiffness) > 1.0e-13, axis=1)
        self.assertLessEqual(int(np.max(nonzeros_per_row)), 9)

    def test_metric_manufactured_solution_is_second_order(self) -> None:
        errors = []
        for nangle in (7, 15, 31):
            grid = Grid(
                nx=1,
                ny=1,
                nz=1,
                ng=2,
                nu=nangle,
                nv=nangle,
                lx=0.1,
                lu=2.0,
                lv=1.6,
                emax=3.0,
            )
            uu, vv = np.meshgrid(grid.u, grid.v)
            au = np.pi / grid.lu
            av = np.pi / grid.lv
            chi = np.cos(au * uu) * np.cos(av * vv)
            chi_u = -au * np.sin(au * uu) * np.cos(av * vv)
            chi_v = -av * np.cos(au * uu) * np.sin(av * vv)
            chi_uu = -(au * au) * chi
            chi_vv = -(av * av) * chi
            chi_uv = au * av * np.sin(au * uu) * np.sin(av * vv)
            q = 1.0 + uu * uu + vv * vv
            exact = (
                (1.0 + uu * uu) * chi_uu
                + 2.0 * uu * vv * chi_uv
                + (1.0 + vv * vv) * chi_vv
                + 2.0 * uu * chi_u
                + 2.0 * vv * chi_v
            ) / np.sqrt(q)
            discrete = metric_divergence(chi, grid)
            errors.append(
                float(np.sqrt(np.sum((discrete - exact) ** 2) * grid.du * grid.dv))
            )
        rates = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
        self.assertTrue(np.all(rates > 1.8), msg=f"errors={errors}, rates={rates}")

    def test_weighted_cn_matrix_is_spd(self) -> None:
        grid = Grid(nx=2, ny=1, nz=1, ng=8, nu=7, nv=7, lx=0.1, emax=20.0)
        operator = metric_matrix(grid)
        uu, vv = np.meshgrid(grid.u, grid.v)
        w = np.diag((1.0 + uu * uu + vv * vv).ravel() ** -2)
        left = w - 0.2 * operator
        self.assertGreater(float(np.min(np.linalg.eigvalsh(left))), 0.0)

    def test_energy_operator_moves_mean_energy_down(self) -> None:
        grid = Grid(nx=2, ny=1, nz=1, ng=30, nu=3, nv=3, lx=0.1, emax=80.0)
        rho, stopping, straggling, _, sigma = material_coefficients("water", grid.energy)
        operator = energy_matrix(grid, rho, stopping, 0.0 * straggling, 0.0 * sigma)
        state = np.exp(-0.5 * ((grid.energy - 60.0) / 2.0) ** 2)
        updated = state + 1.0e-3 * (operator @ state)
        old_mean = float(np.sum(grid.energy * state) / np.sum(state))
        new_mean = float(np.sum(grid.energy * updated) / np.sum(updated))
        self.assertLess(new_mean, old_mean)

    def test_complete_step_remains_finite(self) -> None:
        grid = Grid(nx=2, ny=3, nz=3, ng=16, nu=5, nv=5, lx=0.04, emax=80.0)
        solver = FullMetricSolver(grid, "water", 60.0, sigma_table_root=None)
        solver.advance()
        self.assertTrue(np.all(np.isfinite(solver.primary)))
        primary, total = solver.score_idd()
        self.assertTrue(np.isfinite(primary))
        self.assertAlmostEqual(primary, total, places=12)


if __name__ == "__main__":
    unittest.main()
