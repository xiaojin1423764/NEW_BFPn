"""Analytic geometry, vacuum escape and conservative AB scoring checks."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from full_metric_solver import FullMetricSolver, Grid
from spherical_geometry import SphereGeometry
from spherical_solver import SphericalSolver
from spherical_scoring import ab_bin_fractions


def small_sphere(**kwargs):
    kwargs.setdefault('radius',2)
    return SphereGeometry(**kwargs)


class SphereTests(unittest.TestCase):
    def test_default_domain_retains_40cm_depth(self):
        geometry=SphereGeometry()
        self.assertEqual(geometry.radius,20)
        self.assertAlmostEqual(geometry.chord_length,40)
        upper=SphereGeometry(tilt_deg=-5)
        np.testing.assert_allclose(upper.to_world([upper.chord_length,0,0]),[20,0,0],atol=1e-14)

    def test_geometry_and_both_signs(self):
        for tilt in (0,5,-5):
            g=small_sphere(tilt_deg=tilt)
            np.testing.assert_allclose(g.rotation.T@g.rotation,np.eye(3),atol=3e-16)
            self.assertAlmostEqual(np.linalg.det(g.rotation),1)
            self.assertAlmostEqual(np.linalg.norm(g.source),2)
            self.assertAlmostEqual(np.dot(g.source,[-1,0,0])/2,np.cos(np.deg2rad(10)))
            self.assertAlmostEqual(np.dot(-g.source/2,g.direction),np.cos(np.deg2rad(tilt)))
            local=np.random.default_rng(10).normal(size=(20,3))
            np.testing.assert_allclose(g.to_local(g.to_world(local)),local,atol=1e-15)
            entry,exit=g.ray_interval(g.source,g.direction)
            self.assertAlmostEqual(entry,0)
            self.assertAlmostEqual(exit,4*np.cos(np.deg2rad(tilt)))
            self.assertAlmostEqual(np.linalg.norm(g.to_world([exit,0,0])),2)
        np.testing.assert_allclose(small_sphere().to_world([2,0,0]),0,atol=1e-15)
        upper=small_sphere(tilt_deg=-5)
        np.testing.assert_allclose(upper.to_world([upper.chord_length,0,0]),[2,0,0],atol=1e-15)
        self.assertAlmostEqual(small_sphere().ab_depth([0,0,0]),2*(1-np.cos(np.deg2rad(10))))

    def test_angular_coordinates_round_trip(self):
        slopes=np.random.default_rng(12).normal(size=(20,2))
        for tilt in (0,5,-5):
            geometry=small_sphere(tilt_deg=tilt)
            world=geometry.direction_to_world(slopes)
            np.testing.assert_allclose(np.linalg.norm(world,axis=1),1,atol=3e-16)
            np.testing.assert_allclose(geometry.direction_to_slopes(world),slopes,atol=1e-15)
            np.testing.assert_allclose(geometry.direction_to_world([0,0]),geometry.direction)
            with self.assertRaises(ValueError):geometry.direction_to_slopes(-geometry.direction)

    def test_invalid_geometry_and_ray(self):
        for kwargs in ({'radius':0},{'radius':float('nan')},{'tilt_deg':90}):
            with self.assertRaises(ValueError):small_sphere(**kwargs)
        with self.assertRaises(ValueError):small_sphere().ray_interval([0,0,0],[0,0,0])
        entry,exit=small_sphere().ray_interval([0,3,0],[1,0,0])
        self.assertTrue(np.isnan(entry) and np.isnan(exit))

    def solver(self,tilt=0,nx=20):
        geometry=small_sphere(tilt_deg=tilt)
        grid=Grid(nx=nx,ny=3,nz=3,ng=8,nu=3,nv=3,lx=geometry.march_length,
                  ly=2*(2+abs(geometry.center_local[1])),lz=4,emax=80)
        return SphericalSolver(grid,'water',60,geometry=geometry,sigma_table_root=None,point_source=True)

    def test_point_source_normalization_and_boundary(self):
        solver=self.solver(5)
        g=solver.grid
        mass=np.sum(solver.primary*solver.q[None,:,:,None,None]**-1.5)*g.de*g.du*g.dv*g.dy*g.dz
        self.assertAlmostEqual(mass,1)
        self.assertEqual(np.count_nonzero(np.sum(solver.primary,axis=0)),1)
        solver.energy_base[:]=0
        solver.sigma_tr[:]=0
        # Central angular node has zero transverse velocity, so exact free flight.
        for i in range(g.nx):
            solver.advance()
            if solver.depth<solver.geometry.chord_length:
                self.assertAlmostEqual(float(solver.primary.sum()),1/(g.de*g.du*g.dv*g.dy*g.dz))
            mask=solver.geometry.contains(solver.local_plane(solver.depth))
            self.assertTrue(np.all(solver.primary[...,~mask]==0))
        self.assertAlmostEqual(float(solver.primary.sum()),0)
        self.assertAlmostEqual(solver.escaped[0],1)

    def test_opposite_tilts_are_mirror_symmetric(self):
        positive=self.solver(5,8)
        negative=self.solver(-5,8)
        for _ in range(4):
            positive.advance()
            negative.advance()
        np.testing.assert_allclose(positive.primary,negative.primary[:,:,::-1,::-1,:],
                                   rtol=1e-12,atol=1e-12)

    def test_radial_rotation_preserves_local_transport(self):
        first=self.solver(0,8)
        second=self.solver(0,8)
        second.geometry=small_sphere(source_angle_deg=60)
        for _ in range(4):
            first.advance()
            second.advance()
        np.testing.assert_allclose(first.primary,second.primary,rtol=1e-12,atol=1e-12)

    def test_projected_cell_overlap_is_analytic_and_conservative(self):
        axial=small_sphere(source_angle_deg=0)
        fractions=ab_bin_fractions(axial,1,2,[0],1,[0,1,1.5,2,4])
        np.testing.assert_allclose(fractions,[[0,.5,.5,0]],atol=1e-14)
        diagonal=small_sphere(source_angle_deg=45)
        width=1/np.sqrt(2)
        center=diagonal.ab_depth([1.5,0,0])
        edges=center+width*np.linspace(-1,1,5)
        fractions=ab_bin_fractions(diagonal,1,2,[0],1,edges)
        np.testing.assert_allclose(fractions,[[.125,.375,.375,.125]],atol=1e-14)
        # Even a cell intersecting A is normalized within physical AB bins.
        fractions=ab_bin_fractions(diagonal,0,.1,[0],1,np.linspace(0,4,81))
        self.assertAlmostEqual(float(fractions.sum()),1)

    def test_output_remap_preserves_integral(self):
        solver=self.solver(5,6)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            solver.run(path)
            beam=np.loadtxt(path/'idd_beam.csv',delimiter=',')
            ab=np.loadtxt(path/'idd_output.txt')
            integral=np.trapezoid(beam[:,1],beam[:,0])
            self.assertAlmostEqual(integral,ab[:,1].sum()*4/solver.grid.nx,places=9)
            self.assertEqual(json.loads((path/'geometry.json').read_text())['tilt_deg'],5)
            with self.assertRaises(FileExistsError):solver.run(path)

    def test_cropped_window_preserves_free_flight_and_scoring(self):
        for tilt in (0,-5):
            geometry=SphereGeometry(tilt_deg=tilt)
            grid=Grid(nx=8,ny=3,nz=3,ng=8,nu=3,nv=3,
                      lx=geometry.march_length,ly=8,lz=8,emax=80)
            solver=SphericalSolver(grid,'water',60,geometry=geometry,sigma_table_root=None,point_source=True)
            solver.energy_base[:]=0
            solver.sigma_tr[:]=0
            initial=solver.primary.sum()
            solver.advance()
            self.assertAlmostEqual(solver.primary.sum()/initial,1)
            with tempfile.TemporaryDirectory() as tmp:
                # Use a fresh solver so scoring covers the full depth history.
                scored=SphericalSolver(grid,'water',60,geometry=geometry,sigma_table_root=None)
                scored.run(tmp)
                beam=np.loadtxt(Path(tmp)/'idd_beam.csv',delimiter=',')
                ab=np.loadtxt(Path(tmp)/'idd_output.txt')
                self.assertAlmostEqual(np.trapezoid(beam[:,1],beam[:,0]),
                                       ab[:,1].sum()*40/grid.nx,places=9)

    def test_gaussian_matches_cuboid_and_survives_curved_entrance(self):
        for tilt in (0,-5,5):
            geometry=SphereGeometry(tilt_deg=tilt)
            grid=Grid(nx=400,ny=31,nz=31,ng=8,nu=3,nv=3,
                      lx=geometry.march_length,ly=8,lz=8,emax=80)
            solver=SphericalSolver(grid,'water',60,geometry=geometry,sigma_table_root=None)
            cuboid=FullMetricSolver(grid,'water',60,sigma_table_root=None)
            np.testing.assert_array_equal(solver.incident,cuboid.primary)
            # Vacuum flight: no energy or angular evolution. Advance far enough
            # that every ray in the window has entered, but none has exited.
            state=solver.primary
            for previous,end in zip(np.arange(0,2,.05),np.arange(.05,2.05,.05)):
                state=solver._sphere_transport(state,previous,end-previous,0)
                mask=geometry.contains(solver.local_plane(end))
                self.assertTrue(np.all(state[...,~mask]==0))
            np.testing.assert_allclose(state,cuboid.primary,rtol=1e-13,atol=1e-15)
            weight=grid.de*grid.du*grid.dv*grid.dy*grid.dz
            self.assertAlmostEqual(np.sum(state*solver.q[None,:,:,None,None]**-1.5)*weight,1)
            state=solver._sphere_transport(state,2,.05,0)
            np.testing.assert_allclose(state,cuboid.primary,rtol=1e-13,atol=1e-15)

if __name__=='__main__':unittest.main()
