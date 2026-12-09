"""Isolated tensor Q1 mesh with sinh center clustering and consistent lumped mass."""
import json,os,shutil,subprocess
import numpy as np
import run_angle_peak_mechanism as mechanism
from run_angle_peak_resolution import OUT as REFERENCE
from run_low_energy_stopping_audit import ROOT,digest,write
OUT=ROOT/'water230_angle_peak_nonuniform'


def prepare():
    OUT.mkdir(exist_ok=True);source=OUT/'source'
    if not source.exists():
        shutil.copytree(REFERENCE/'source',source)
        p=source/'src/projected_weights.cuh';s=p.read_text().replace('#include <cmath>','#include <cmath>\n#include <cstdlib>')
        anchor='struct ProjectedAngularDeviceGeometry {'
        extra=r'''
// Includes boundary nodes k=0,n+1. alpha=0 reproduces uniform mesh.
inline double angleMeshAlpha(){const char* s=std::getenv("BFPN_ANGLE_MESH_ALPHA");return s?std::atof(s):0.;}
__host__ __device__ inline double angleMeshNode(int k,int n,double h,double alpha){
 double t=-1.+2.*k/(n+1.);
 return .5*(n+1)*h*(alpha==0.?t:sinh(alpha*t)/sinh(alpha));
}
inline double angleMeshNode(int k,int n,double h){return angleMeshNode(k,n,h,angleMeshAlpha());}
__host__ __device__ inline double angleMeshWidth(int k,int n,double h,double alpha){
 return .5*(angleMeshNode(k+1,n,h,alpha)-angleMeshNode(k-1,n,h,alpha));
}
inline double angleMeshAreaRatio(int a,int nom,int nmu,double du,double dv){
 double alpha=angleMeshAlpha();
 return angleMeshWidth(a%nom+1,nom,du,alpha)*angleMeshWidth(a/nom+1,nmu,dv,alpha)/(du*dv);
}
__device__ double angleMeshAreaRatioDevice(int a);
'''
        s=s.replace(anchor,extra+'\n'+anchor).replace('    double dv;','    double dv;\n    double alpha;')
        s=s.replace('    return 1.0 / (q * sqrt(q));','    return angleMeshAreaRatioDevice(angle) / (q * sqrt(q));')
        p.write_text(s)
        p=source/'src/angle_diffusion.cu';s=p.read_text()
        a=s.index('__device__ double projectedQDevice(');b=s.index('\nvoid uploadProjectedAngularGeometry',a)
        s=s[:a]+r'''
__device__ double projectedQDevice(int a){
 auto g=projected_angular_geometry;
 double u=angleMeshNode(a%g.nom+1,g.nom,g.du,g.alpha);
 double v=angleMeshNode(a/g.nom+1,g.nmu,g.dv,g.alpha);
 return 1.+u*u+v*v;
}
__device__ double angleMeshAreaRatioDevice(int a){
 auto g=projected_angular_geometry;
 return angleMeshWidth(a%g.nom+1,g.nom,g.du,g.alpha)*angleMeshWidth(a/g.nom+1,g.nmu,g.dv,g.alpha)/(g.du*g.dv);
}
'''+s[b:]
        s=s.replace('geometry{nom, nmu, du, dv}', 'geometry{nom, nmu, du, dv, angleMeshAlpha()}')
        s=s.replace('v_min + (j + 1) * dv','angleMeshNode(j+1,nmu,dv)').replace('u_min + (i + 1) * du','angleMeshNode(i+1,nom,du)')
        s=s.replace('1.0 / (q * q);','angleMeshAreaRatio(j*nom+i,nom,nmu,du,dv) / (q * q);')
        anchor='            double element[4][4] = {};'
        s=s.replace(anchor,'''            const double cell_du=angleMeshNode(cell_i+1,nom,du)-angleMeshNode(cell_i,nom,du);
            const double cell_dv=angleMeshNode(cell_j+1,nmu,dv)-angleMeshNode(cell_j,nmu,dv);
'''+anchor)
        s=s.replace('q1GradientV(xi, dv)','q1GradientV(xi, cell_dv)').replace('q1GradientU(eta, du)','q1GradientU(eta, cell_du)')
        s=s.replace('u_min + (cell_i + 0.5 * (xi + 1.0)) * du','angleMeshNode(cell_i,nom,du) + 0.5*(xi+1.)*cell_du')
        s=s.replace('v_min + (cell_j + 0.5 * (eta + 1.0)) * dv','angleMeshNode(cell_j,nmu,dv) + 0.5*(eta+1.)*cell_dv')
        s=s.replace('0.25 * du * dv','0.25 * cell_du * cell_dv')
        p.write_text(s)
        p=source/'src/bfpm_solver.cu';s=p.read_text()
        for old,new in [('-0.5 * grid.Lu + (i + 1) * grid.du','angleMeshNode(i+1,grid.Nom,grid.du)'),('-0.5 * grid.Lv + (j + 1) * grid.dv','angleMeshNode(j+1,grid.Nmu,grid.dv)')]:s=s.replace(old,new)
        s=s.replace('std::pow(q0, -1.5) * grid.du * grid.dv','std::pow(q0, -1.5) * grid.du * grid.dv * angleMeshAreaRatio(j*grid.Nom+i,grid.Nom,grid.Nmu,grid.du,grid.dv)')
        s=s.replace('double w=du*dv*dy*dz/(q*sqrt(q));','double w=du*dv*dy*dz*angleMeshAreaRatioDevice(a)/(q*sqrt(q));')
        # Runner fixes primary-only/no-transport/full-memory; other paths are unsupported.
        p.write_text(s)
        for name in ('projected_weights.cuh','angle_diffusion.cu','bfpm_solver.cu'):
            r=subprocess.run(['diff','-u',str(REFERENCE/'source/src'/name),str(source/'src'/name)],capture_output=True,text=True)
            assert r.returncode==1;(OUT/(name+'.patch')).write_text(r.stdout)
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}','-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


def main():
    binary=prepare()
    cases=[(41,0.,False),(21,2.,False),(41,2.,False),(61,2.,False),(41,3.,False),(61,3.,False),(21,2.,True),(61,2.,True)]
    for n,alpha,noangle in cases:
        base=OUT/f'alpha{alpha:g}';base.mkdir(exist_ok=True);mechanism.OUT=base
        os.environ['BFPN_ANGLE_MESH_ALPHA']=str(alpha)
        write(OUT/'status.json',{'complete':False,'current':[n,alpha,noangle]})
        mechanism.run(binary,n,noangle=noangle)
        folder=base/(f'n{n}_full'+('_no_angle' if noangle else ''))
        p=folder/'run_manifest.json';m=json.loads(p.read_text());m['diagnostic']['angle_mesh']={'kind':'sinh','alpha':alpha,'length':2.,'mass':'dual cell area times q^-2','stiffness':'Q1 rectangular elements, 2x2 Gauss'}
        m['environment']={'BFPN_ANGLE_MESH_ALPHA':str(alpha),'BFPN_ANGLE_AUDIT_SUBSTEPS':'1'}
        m['source_files_sha256']={str(f.relative_to(OUT/'source')):digest(f) for f in (OUT/'source/src').glob('*') if f.is_file()}
        write(p,m)
    a=np.loadtxt(REFERENCE/'n41_full/idd_output.txt');b=np.loadtxt(OUT/'alpha0/n41_full/idd_output.txt')
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
    write(OUT/'status.json',{'complete':True,'uniform_max_difference':float(np.max(abs(a-b)))})

if __name__=='__main__':main()
