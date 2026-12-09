"""Independent probability projection, moments, sparse budgets and grid checks."""
import csv
import json
import subprocess

import numpy as np

from run_low_energy_stopping_audit import ROOT, write
from build_consistent_angle_source import OUT, radial

PROBE = r'''
#include "conditional_angle_probability.hpp"
#include <iostream>
#include <iomanip>
int main(int argc,char**argv){
 int n=std::atoi(argv[1]),g=std::atoi(argv[2]),naz=std::atoi(argv[3]);
 double u=std::atof(argv[4]),v=std::atof(argv[5]);
 auto rays=conditional_angle::load(argv[6],500);
 std::vector<double> x(n+2);
 for(int i=0;i<n+2;++i)x[i]=std::sinh(3*(-1.+2.*i/(n+1.)))/std::sinh(3.);
 auto row=conditional_angle::project(x,x,u,v,rays[g],naz);
 std::cout<<std::setprecision(17)<<row.retained<<' '<<row.dropped_mass<<' '
 <<row.dropped_m2<<' '<<row.dropped_m4<<' '<<row.m2<<' '<<row.m4<<'\n';
 for(double p:row.p)std::cout<<p<<'\n';
}
'''


def independent(n, u, v, theta, weights, naz):
    nodes=np.sinh(3*np.linspace(-1,1,n+2))/np.sinh(3)
    d=np.array([u,v,1.]);d/=np.linalg.norm(d)
    e=np.array([1.,0.,-u]);e/=np.linalg.norm(e)
    t=np.cross(d,e)
    phi=2*np.pi*(np.arange(naz)+.5)/naz
    tangent=np.cos(phi)[:,None]*e+np.sin(phi)[:,None]*t
    directions=np.cos(theta)[None,:,None]*d+np.sin(theta)[None,:,None]*tangent[:,None,:]
    x=directions[:,:,0]/directions[:,:,2];y=directions[:,:,1]/directions[:,:,2]
    w=np.broadcast_to(weights/naz,x.shape)
    keep=(directions[:,:,2]>0)&(x>-1)&(x<1)&(y>-1)&(y<1)
    x=x[keep];y=y[keep];w=w[keep]
    ix=np.searchsorted(nodes,x,side='right')-1;iy=np.searchsorted(nodes,y,side='right')-1
    a=(x-nodes[ix])/(nodes[ix+1]-nodes[ix]);b=(y-nodes[iy])/(nodes[iy+1]-nodes[iy])
    p=np.zeros((n,n))
    for ky in (0,1):
        for kx in (0,1):
            i=ix+kx-1;j=iy+ky-1
            keep=(i>=0)&(i<n)&(j>=0)&(j<n)
            np.add.at(p,(j[keep],i[keep]),(w*(a if kx else 1-a)*(b if ky else 1-b))[keep])
    retained=p.sum();p/=retained
    return p.ravel(),retained


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'probability_probe.cpp').write_text(PROBE)
    subprocess.run(['g++','-O3','-std=c++17','-I'+str(ROOT),str(OUT/'probability_probe.cpp'),'-o',str(OUT/'probability_probe')],check=True)
    source=np.loadtxt('/home/xiaojin/projects/github/BFPn_GPU/results/fluka_sigma_refit/water_230_a4_protons_eventid_fit_20260903/secondary_source/data_cross.txt')
    E=1+(np.arange(500)+.5)*259/500
    rows=[];checks=[]
    # Multiple incoming directions include domain truncation. C++ vs independent
    # Python checks the actual interpolation, rotation, normalization and sparse
    # perturbation bounds, not only an analytic formula for a smooth PDE.
    for n in (41,61,81,161,321,641):
        for energy in (50,100,150,200,230):
            g=int(np.argmin(abs(E-energy)));k,b=source[g,:2]
            for u,v in ((0.,0.),(.25,-.15)):
                data=subprocess.check_output([str(OUT/'probability_probe'),str(n),str(g),'256',str(u),str(v),str(OUT/'radial_gamma_n128.txt')],text=True)
                lines=data.splitlines();audit=np.fromstring(lines[0],sep=' ');p=np.array([float(s) for s in lines[1:]])
                theta,w=radial(k,b,128)
                q,retained=independent(n,u,v,theta,w,256)
                np.testing.assert_allclose(audit[0],retained,atol=2e-13,rtol=0)
                assert np.min(p)>=0 and abs(p.sum()-1)<2e-13
                assert np.sum(abs(p-q))<=2e-7/(1-1e-7)+2e-12
                nodes=np.sinh(3*np.linspace(-1,1,n+2))/np.sinh(3)
                x,y=np.meshgrid(nodes[1:-1],nodes[1:-1]);norm=np.sqrt(1+u*u+v*v)
                cosine=(1+u*x+v*y)/(norm*np.sqrt(1+x*x+y*y))
                ang=np.rad2deg(np.arccos(np.clip(cosine,-1,1))).ravel()
                m2=float(p@(ang**2));m4=float(p@(ang**4))
                target2=k*(k+1)*b*b;target4=k*(k+1)*(k+2)*(k+3)*b**4
                assert abs(m2-audit[4])<=1e-7/(1-1e-7)*audit[4]+2e-10
                assert abs(m4-audit[5])<=1e-7/(1-1e-7)*audit[5]+2e-9
                rows.append({'n':n,'energy_MeV':float(E[g]),'u':u,'v':v,'retained':float(retained),
                             'm2':m2,'m4':m4,'target_m2':float(target2),'target_m4':float(target4),
                             'relative_m2_error':float(m2/target2-1),'relative_m4_error':float(m4/target4-1),
                             'sparse_removed_mass':float(audit[1]),'L1_sparse_change':float(np.sum(abs(p-q)))})
    # Independent radial/azimuth quadrature refinement at fixed mesh.
    for n in (41,81,321):
        for energy in (50,200):
            g=int(np.argmin(abs(E-energy)));k,b=source[g,:2]
            curves=[]
            for order,naz in ((32,64),(64,128),(128,256),(256,512)):
                theta,w=radial(k,b,order)
                p,_=independent(n,0,0,theta,w,naz)
                nodes=np.sinh(3*np.linspace(-1,1,n+2))/np.sinh(3)
                x,y=np.meshgrid(nodes[1:-1],nodes[1:-1]);angle=np.rad2deg(np.arctan(np.hypot(x,y))).ravel()
                curves.append({'radial_order':order,'azimuths':naz,'m2':float(p@(angle**2)), 'm4':float(p@(angle**4))})
            checks.append({'n':n,'energy':energy,'quadratures':curves})
    with (OUT/'angle_probability_grid_checks.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(OUT/'angle_probability_verification.json',{'complete':True,'grid_checks':rows,'quadrature_checks':checks,
          'scope':'Selected positive radial Gamma laws, central and off-axis incoming directions, sinh alpha3. Q1 positive projection has finite-grid moment errors, not exact two/fourth moment preservation; conditional domain, not full-sphere conservation.'})
    print(json.dumps({'finest': [r for r in rows if r['n']==641 and r['u']==0], 'quadrature':checks},indent=2))


if __name__=='__main__':main()
