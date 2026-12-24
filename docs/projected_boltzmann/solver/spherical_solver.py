#!/usr/bin/env python3
"""Full-metric CPU sphere reference with the cuboid's Gaussian incident beam."""
import argparse
import json
from pathlib import Path
import numpy as np
from full_metric_solver import FullMetricSolver, Grid, MATERIALS
from spherical_geometry import SphereGeometry
from spherical_scoring import ab_bin_fractions


class SphericalSolver(FullMetricSolver):
    def __init__(self, grid, material, beam_energy, geometry=None, point_source=False, **kwargs):
        self.geometry = geometry or SphereGeometry()
        if not np.isclose(grid.lx, self.geometry.march_length):
            raise ValueError("grid.lx must equal sphere.march_length")
        if grid.ny % 2 != 1 or grid.nz % 2 != 1 or grid.nu % 2 != 1 or grid.nv % 2 != 1:
            raise ValueError("centered incident beam needs odd spatial and angular cell counts")
        if not np.all(np.isfinite([grid.ly,grid.lz])) or min(grid.ly,grid.lz)<=0:
            raise ValueError("transverse widths must be finite and positive")
        self.depth = 0.0
        self.escaped = np.zeros(2)
        if point_source:
            kwargs['sigma_yz']=1e-6
        super().__init__(grid, material, beam_energy, **kwargs)

    def _initial_distribution(self, sigma_e, sigma_yz):
        if not np.all(np.isfinite([sigma_e,sigma_yz])) or min(sigma_e,sigma_yz)<=0:
            raise ValueError("source sigmas must be finite and positive")
        self.sigma_yz=sigma_yz
        self.incident=super()._initial_distribution(sigma_e,sigma_yz)
        if not np.isfinite(self.incident).all():
            raise ValueError("beam energy is unresolved by the energy grid")
        self.entry_depth,self.exit_depth=self.geometry.ray_interval(
            self.geometry.to_world(self.local_plane(0)),self.geometry.direction)
        return self._absorb(self.incident,0,0,audit=False)

    def _inject(self,state,previous,depth):
        tolerance=1e-12*max(1,self.geometry.radius)
        entering=(self.entry_depth>previous+tolerance)&(self.entry_depth<=depth+tolerance)
        entering &= self.geometry.contains(self.local_plane(depth))
        return state+np.where(entering,self.incident,0)

    def local_plane(self, depth):
        yy, zz = np.meshgrid(self.grid.y, self.grid.z, indexing="ij")
        return np.stack([np.full_like(yy, depth), yy, zz], axis=-1)

    def _absorb(self, state, depth, species, audit=True):
        mask = self.geometry.contains(self.local_plane(depth))
        removed = np.where(mask, 0.0, state)
        weight = self.q**-1.5
        if audit:
            self.escaped[species] += np.sum(removed*weight[None,:,:,None,None]) * (
                self.grid.de*self.grid.du*self.grid.dv*self.grid.dy*self.grid.dz)
        return np.where(mask, state, 0.0)

    def _sphere_transport(self, state, start, step, species):
        g = self.grid
        rate = max(abs(g.u))/g.dy + max(abs(g.v))/g.dz
        count = max(1, int(np.ceil(step*rate/0.45)))
        dt = step/count
        for i in range(count):
            previous=start+i*dt
            end = start+(i+1)*dt
            predictor = self._absorb(state+dt*self._transport_rhs(state), end, species, audit=False)
            # Predictor is auxiliary: count only losses from the accepted update.
            # The absorbing domain also applies to all intermediate RHS values.
            state = self._absorb(state+0.5*dt*(self._transport_rhs(state)+
                                self._transport_rhs(predictor)), end, species)
            if species==0:
                state=self._inject(state,previous,end)
        return state

    def advance(self):
        half = 0.5*self.grid.dx
        self._energy_half_pair(half)
        for name, species in (("primary", 0), ("secondary", 1)):
            setattr(self, name, self._sphere_transport(getattr(self, name), self.depth, half, species))
        self.primary = self._angle(self.primary, self.grid.dx)
        self.secondary = self._angle(self.secondary, self.grid.dx)
        for name, species in (("primary", 0), ("secondary", 1)):
            setattr(self, name, self._sphere_transport(getattr(self, name), self.depth+half, half, species))
        self._energy_half_pair(half)
        self.depth += self.grid.dx

    def run(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        if (output/'geometry.json').exists():
            raise FileExistsError(f"use a new output directory: {output}")
        (output/'geometry.json').write_text(json.dumps(self.geometry.metadata(), indent=2)+'\n')
        edges = np.linspace(0, 2*self.geometry.radius, self.grid.nx+1)
        ab = np.zeros((2, self.grid.nx))
        beam_rows = []
        # Save spatial dose, not just a beam-axis IDD: oblique planes mix AB depths.
        with (output/'dose_world.csv').open('w') as table:
            table.write('s_cm,X_cm,Y_cm,Z_cm,ab_depth_cm,primary_dose,total_dose\n')
            for index in range(self.grid.nx+1):
                primary, total = self.score_dose_planes()
                local = self.local_plane(self.depth)
                world = self.geometry.to_world(local)
                inside = self.geometry.contains(local)
                primary = np.where(inside, primary, 0.0)
                total = np.where(inside, total, 0.0)
                area = self.grid.dy*self.grid.dz
                beam_rows.append((self.depth, primary.sum()*area, total.sum()*area))
                slab = self.grid.dx * (0.5 if index in (0, self.grid.nx) else 1.0)
                fractions=ab_bin_fractions(self.geometry,max(0,self.depth-self.grid.dx/2),
                    min(self.grid.lx,self.depth+self.grid.dx/2),local[...,1],self.grid.dy,edges)
                for channel, plane in enumerate((primary, total)):
                    ab[channel] += fractions.T@(plane.ravel()*area*slab)/np.diff(edges)
                rows = np.column_stack((np.full(inside.sum(), self.depth), world[inside],
                                        world[...,0][inside]+self.geometry.radius,
                                        primary[inside], total[inside]))
                np.savetxt(table, rows, delimiter=',', fmt='%.12g')
                if index < self.grid.nx:
                    self.advance()
        depths = 0.5*(edges[:-1]+edges[1:])
        np.savetxt(output/'idd_output.txt', np.column_stack((depths,ab[0])), header='AB_depth_cm primary_idd')
        np.savetxt(output/'idd_total_output.txt', np.column_stack((depths,ab[1])), header='AB_depth_cm total_idd')
        np.savetxt(output/'idd_beam.csv', beam_rows, delimiter=',', header='s_cm,primary_idd,total_idd')
        (output/'run.json').write_text(json.dumps(dict(material=self.material, energy_MeV=self.beam_energy,
            grid=self.grid.__dict__, escaped_projected_mass=self.escaped.tolist(),
            source=dict(sigma_yz_cm=self.sigma_yz,entrance='Gaussian at C reference plane with deferred surface inflow'),
            boundary='absorbing sphere, node mask and primary inflow at each transverse Heun substep',
            ab_scoring='analytic projected-cell overlap with trapezoidal beam slabs',
            secondary_fraction=self.secondary_fraction), indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--incidence', choices=['radial','tilted','both'], default='both')
    p.add_argument('--tilt-deg', type=float, default=-5.0)
    p.add_argument('--radius', type=float, default=20.0)
    p.add_argument('--source-angle-deg', type=float, default=10.0)
    p.add_argument('--material', choices=sorted(MATERIALS), default='water')
    p.add_argument('--energy', type=float, default=100)
    p.add_argument('--sigma-yz', type=float, default=0.3)
    p.add_argument('--point-source', action='store_true')
    p.add_argument('--nx', type=int, default=2000)
    p.add_argument('--ny', type=int, default=31)
    p.add_argument('--nz', type=int, default=31)
    p.add_argument('--ly', type=float, default=8, help='Full local y width in cm')
    p.add_argument('--lz', type=float, default=8, help='Full local z width in cm')
    p.add_argument('--ng', type=int, default=48)
    p.add_argument('--nu', type=int, default=9)
    p.add_argument('--nv', type=int, default=9)
    p.add_argument('--output', type=Path, default=Path('verification/sphere/results/cpu'))
    args = p.parse_args()
    cases = ['radial','tilted'] if args.incidence=='both' else [args.incidence]
    for case in cases:
        geometry = SphereGeometry(args.radius,args.source_angle_deg,0 if case=='radial' else args.tilt_deg)
        grid = Grid(nx=args.nx,ny=args.ny,nz=args.nz,ng=args.ng,nu=args.nu,nv=args.nv,
                    lx=geometry.march_length, ly=args.ly,
                    lz=args.lz, emax=max(110,args.energy+10))
        solver = SphericalSolver(grid,args.material,args.energy,geometry=geometry,sigma_table_root=None,
                                 sigma_yz=args.sigma_yz,point_source=args.point_source)
        solver.run(args.output/case)
        print(args.output/case)

if __name__=='__main__':
    main()
