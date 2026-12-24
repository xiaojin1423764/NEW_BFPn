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
    p.add_argument('--fluka',type=Path,help='Optional independent FLUKA reference directory')
    args=p.parse_args()
    fig,(geo,dose)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for case,color in [('radial','C0'),('tilted','C1')]:
        folder=args.directory/case
        data=json.loads((folder/'geometry.json').read_text())
        g=SphereGeometry(data['radius_cm'],data['source_angle_deg'],data['tilt_deg'])
        line=g.to_world(np.column_stack((np.linspace(0,g.chord_length,100),np.zeros((100,2)))))
        side='above radial' if g.tilt_deg<0 else 'below radial'
        label='radial: 0°' if g.tilt_deg==0 else f'tilted: {abs(g.tilt_deg):g}° ({side})'
        geo.plot(line[:,0],line[:,1],color=color,label=label)
        geo.annotate('',xy=line[55,:2],xytext=line[40,:2],
                     arrowprops=dict(arrowstyle='->',color=color,lw=1.8))
        geo.scatter(*g.source[:2],color='black',s=25)
        values=np.loadtxt(folder/'idd_total_output.txt')
        dose.plot(values[:,0],values[:,1],color=color,label=('BFP '+case) if args.fluka else case)
        if args.fluka:
            reference=np.loadtxt(args.fluka/case/'idd_total.csv',delimiter=',')
            dose.plot(reference[:,0],reference[:,1],color=color,ls='--',label='FLUKA '+case)
    manifest_path=args.directory/'tilted/run_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        command=manifest['command']
        value=lambda flag: command[command.index(flag)+1]
        reference_sigma=(json.loads((args.fluka/'tilted/run_manifest.json').read_text())['beam'].get('sigma_yz_cm',0)
                         if args.fluka else None)
        label='PREVIEW — ' if manifest.get('preview') else ''
        fig.suptitle(f"{label}R = {g.radius:g} cm | {value('--material')} {value('--energy')} MeV | "
                     f"Nx={command[1]}, Ny={value('--ny')}, Ng={value('--ng')}, angles={value('--nmu')}²\n"
                     f"BFP sigma_yz={value('--sigma-yz')} cm"+
                     (f'; FLUKA sigma_yz={reference_sigma:g} cm'+
                      (' (different sources)' if abs(float(value('--sigma-yz'))-reference_sigma)>1e-5 else '')
                      if args.fluka else ''),fontsize=11)
    angle=np.linspace(0,2*np.pi,500)
    geo.plot(g.radius*np.cos(angle),g.radius*np.sin(angle),'k',lw=1)
    geo.plot([-g.radius,g.radius],[0,0],'k--',lw=.8)
    for label,point in [('A',(-g.radius,0)),('B',(g.radius,0)),('O',(0,0)),('C',g.source[:2])]:
        offset=(-15,-18) if label=='O' else (4,6)
        geo.annotate(label,point,xytext=offset,textcoords='offset points')
    geo.scatter(0,0,color='black',s=12,zorder=5)
    geo.set(xlabel='X (cm)',ylabel='Y (cm)',title='Great circle Z=0',aspect='equal')
    dose.set(xlabel='Depth along A → B (cm)',ylabel='Integrated dose (original solver units)',
             title='Sphere: total primary + secondary')
    if args.fluka:
        dose.set_title('BFP preview / FLUKA all-particle dose')
        dose.set_ylabel('IDD (MeV cm²/g per incident proton)')
    dose.set_xlim(0,2*g.radius)
    for ax in (geo,dose):ax.grid(alpha=.2);ax.legend()
    fig.savefig(args.directory/'sphere_comparison.png',dpi=180)
    fig.savefig(args.directory/'sphere_comparison.pdf')
    plt.close(fig)
    print(args.directory/'sphere_comparison.pdf')

if __name__=='__main__':main()
