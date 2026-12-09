"""Exact-time angle-only path moments on uniform and clustered physical meshes."""
import numpy as np
from scipy.sparse import diags,bmat
from scipy.sparse.linalg import expm_multiply
from verify_angle_nonuniform import geometry
from diagnose_delta_angle_diffusion import water_sigma_tr
from run_angle_peak_nonuniform import OUT
from run_low_energy_stopping_audit import write
from analyze_water230_peak_refinement import write_csv


def main():
    rows=[]
    for n,alpha in ((21,0.),(41,0.),(61,0.),(21,2.),(41,2.),(61,2.),(41,3.),(61,3.),(121,0.)):
        nodes,area,q,D=geometry(n,alpha);mass=area/q**2;m=n*n
        L=.5*water_sigma_tr(230.)*(diags(1/mass)@D)
        initial=np.zeros(m);initial[m//2]=1/mass[m//2]
        A=diags(np.sqrt(q)-1)
        generator=bmat([[L,None,None],[A,L,None],[None,2*A,L]],format='csc')
        result=expm_multiply(32*generator,np.r_[initial,np.zeros(2*m)]).reshape(3,m)
        norm=mass@result[0];r2=mass@((q-1)*result[0])/norm;r4=mass@((q-1)**2*result[0])/norm
        path=mass@result[1]/norm;var=mass@result[2]/norm-path**2
        row={'n':n,'alpha':alpha,'mass':float(norm),'mean_r2':float(r2),'radial_kurtosis':float(r4/r2**2),
            'excess_path_mean_cm':float(path),'excess_path_std_cm':float(np.sqrt(max(var,0)))}
        rows.append(row);print(row,flush=True)
    write_csv(OUT/'exact_time_path_moments.csv',rows);write(OUT/'exact_time_path_moments.json',{'complete':True,'energy_MeV':230,'depth_cm':32,'rows':rows,'scope':'Fixed energy, not actual slowing trajectory'})

if __name__=='__main__':main()
