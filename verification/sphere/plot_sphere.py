#!/usr/bin/env python3
"""Geometry and AB-depth dose comparison for the two spherical incidences."""
import argparse
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/projected_boltzmann/solver'))
from spherical_geometry import SphereGeometry


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    fig,(geo,dose)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for case,color in [('radial','C0'),('tilted','C1')]:
        folder=args.directory/case
        data=json.loads((folder/'geometry.json').read_text())
        g=SphereGeometry(data['radius_cm'],data['source_angle_deg'],data['tilt_deg'])
        line=g.to_world(np.column_stack((np.linspace(0,g.chord_length,100),np.zeros((100,2)))))
        geo.plot(line[:,0],line[:,1],color=color,label=f'{case}: tilt {g.tilt_deg:g}°')
        geo.scatter(*g.source[:2],color='black',s=25)
        values=np.loadtxt(folder/'idd_total_output.txt')
        dose.plot(values[:,0],values[:,1],color=color,label=case)
    angle=np.linspace(0,2*np.pi,500)
    geo.plot(g.radius*np.cos(angle),g.radius*np.sin(angle),'k',lw=1)
    geo.plot([-g.radius,g.radius],[0,0],'k--',lw=.8)
    for label,point in [('A',(-g.radius,0)),('B',(g.radius,0)),('O',(0,0)),('C',g.source[:2])]:
        geo.annotate(label,point,xytext=(4,6),textcoords='offset points')
    geo.set(xlabel='X (cm)',ylabel='Y (cm)',title='Great circle Z=0',aspect='equal')
    dose.set(xlabel='Depth along A → B (cm)',ylabel='Integrated dose (original solver units)',
             title='Sphere: total primary + secondary')
    for ax in (geo,dose):ax.grid(alpha=.2);ax.legend()
    fig.savefig(args.directory/'sphere_comparison.png',dpi=180)
    fig.savefig(args.directory/'sphere_comparison.pdf')
    plt.close(fig)
    print(args.directory/'sphere_comparison.pdf')

if __name__=='__main__':main()
