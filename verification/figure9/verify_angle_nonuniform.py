"""Independent physical rectangular Q1 assembly and sparse-direct GPU comparison."""
import os,json,subprocess
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from run_angle_peak_nonuniform import OUT
from run_low_energy_stopping_audit import ROOT,write,digest
from verify_angle_resolution_kernel import HARNESS


def geometry(n,alpha,length=2.):
    t=np.linspace(-1,1,n+2);nodes=length/2*(t if alpha==0 else np.sinh(alpha*t)/np.sinh(alpha))
    width=(nodes[2:]-nodes[:-2])/2
    u,v=np.meshgrid(nodes[1:-1],nodes[1:-1]);q=(1+u*u+v*v).ravel();area=np.outer(width,width).ravel()
    row=[];col=[];values=[];gauss=[-1/np.sqrt(3),1/np.sqrt(3)]
    signs=np.array([[-1,-1],[1,-1],[-1,1],[1,1]])
    for j in range(n+1):
        for i in range(n+1):
            dx=nodes[i+1]-nodes[i];dy=nodes[j+1]-nodes[j];K=np.zeros((4,4))
            for xi in gauss:
                for eta in gauss:
                    x=nodes[i]+(xi+1)*dx/2;y=nodes[j]+(eta+1)*dy/2
                    grad=np.column_stack((signs[:,0]*(1+signs[:,1]*eta)/(2*dx),signs[:,1]*(1+signs[:,0]*xi)/(2*dy)))
                    G=np.array([[1+x*x,x*y],[x*y,1+y*y]])/np.sqrt(1+x*x+y*y)
                    K+=dx*dy/4*(grad@G@grad.T)
            ids=[(j+dj-1)*n+i+di-1 if 1<=j+dj<=n and 1<=i+di<=n else None for di,dj in ((0,0),(1,0),(0,1),(1,1))]
            for a,r in enumerate(ids):
                if r is None:continue
                for b,c in enumerate(ids):
                    if c is not None:row.append(r);col.append(c);values.append(-K[a,b])
    D=coo_matrix((values,(row,col)),shape=(n*n,n*n)).tocsc()
    return nodes,area,q,D


def main():
    checks=[]
    for n,alpha in ((21,2.),(41,2.),(61,3.)):
        folder=OUT/f'kernel_validation/n{n}_alpha{alpha:g}';folder.mkdir(parents=True,exist_ok=True)
        harness=folder/'verify_kernel.cu'
        harness.write_text(HARNESS.replace('#include "source/src/angle_diffusion.cu"','#include "../../source/src/angle_diffusion.cu"').replace('const int n=61,',f'const int n={n},'))
        env=os.environ.copy();env['BFPN_ANGLE_MESH_ALPHA']=str(alpha)
        include=ROOT/'venv/lib/python3.12/site-packages/nvidia/cublas/include'
        with (folder/'build.log').open('w') as log:
            subprocess.run(['/usr/local/cuda/bin/nvcc','-O2','-std=c++17','-arch=sm_120',f'-I{include}',str(harness),'-o',str(folder/'verify_kernel')],stdout=log,stderr=subprocess.STDOUT,check=True)
        with (folder/'run.log').open('w') as log:subprocess.run([str(folder/'verify_kernel')],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        nodes,area,q,D=geometry(n,alpha);m=n*n;h=2/(n+1)
        w=np.fromfile(folder/'weight.bin');sqrtq=np.fromfile(folder/'sqrtq.bin');stencil=np.fromfile(folder/'stencil.bin').reshape(m,9)
        np.testing.assert_allclose(w,area/(h*h*q*q),rtol=3e-14,atol=1e-14)
        np.testing.assert_allclose(sqrtq,np.sqrt(q),rtol=3e-15)
        expected=np.zeros_like(stencil)
        for a in range(m):
            j,i=divmod(a,n)
            for dj in (-1,0,1):
                for di in (-1,0,1):
                    if 0<=j+dj<n and 0<=i+di<n:expected[a,(dj+1)*3+di+1]=D[a,a+dj*n+di]/h**2
        np.testing.assert_allclose(stencil,expected,rtol=2e-11,atol=2e-11)
        asym=D-D.T;assert max(abs(asym.data),default=0)<1e-13
        old=np.fromfile(folder/'input.bin').reshape(5,3,m);new=np.fromfile(folder/'output.bin').reshape(5,3,m);sig=np.fromfile(folder/'sigma.bin')
        per=[]
        for g,s in enumerate(sig):
            W=diags(area/q**2);A=W-.005*s*D;B=W+.005*s*D
            rhs=B@(old[g]*sqrtq).T;ref=spsolve(A,rhs);actual=(new[g]*sqrtq).T
            err=float(np.linalg.norm(actual-ref)/np.linalg.norm(ref));res=float(np.linalg.norm(A@actual-rhs)/np.linalg.norm(rhs))
            assert err<1e-8 and res<1e-9
            per.append({'sigma':float(s),'relative_error':err,'relative_residual':res})
        checks.append({'n':n,'alpha':alpha,'stencil_max_difference':float(abs(stencil-expected).max()),'checks':per})
    write(OUT/'kernel_validation/validation.json',{'complete':True,'independent_rectangular_Q1':True,'cases':checks,'angle_source_sha256':digest(OUT/'source/src/angle_diffusion.cu')})
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
