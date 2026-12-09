"""Isolated probability-measure-consistent secondary P2 experiment."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from scipy.special import gammaincc, roots_genlaguerre

from run_low_energy_stopping_audit import ROOT, digest, write

OUT = ROOT/'consistent_source_primary_audit'
BASE = ROOT/'water230_nonuniform_primary_verified/source'


def radial(shape, scale, order):
    x, w = roots_genlaguerre(order, shape-1)
    w /= w.sum()
    theta = np.deg2rad(scale*x)
    w[theta>np.pi] = 0
    theta = np.minimum(theta, np.pi)
    w /= w.sum()
    return theta, w


def tables(order=64):
    audit = np.genfromtxt(ROOT/'water230_nonuniform_full_verified/n41_alpha3/secondary_kernel_audit.csv', delimiter=',', names=True)
    data = np.loadtxt('/home/xiaojin/projects/github/BFPn_GPU/results/fluka_sigma_refit/water_230_a4_protons_eventid_fit_20260903/secondary_source/data_cross.txt')
    path = OUT/f'radial_gamma_n{order}.txt'
    tails=[]
    with path.open('w') as f:
        f.write(f'500 {order}\n')
        for g in range(500):
            k,b = data[g,:2] if g<499 else (0,0)
            if k>0 and b>0:
                theta,w = radial(k,b,order)
                tails.append(float(gammaincc(k,180/b)))
            else:
                theta,w = np.zeros(order),np.zeros(order)
            np.savetxt(f,np.column_stack((theta,w)),fmt='%.17g')
    write(OUT/f'radial_gamma_n{order}.json', {'order':order,'sha256':digest(path),
          'max_radial_probability_above_pi':max(tails),
          'definition':'theta in degrees Gamma(shape,scale), conditioned on theta<=180 deg; uniform azimuth. Generalized Gauss-Laguerre nodes; exact mass/second/fourth radial moments when no upper truncation.'})
    return path


def prepare():
    OUT.mkdir(exist_ok=True)
    source = OUT/'source'
    if source.exists():
        assert (OUT/'source.patch').exists(), 'Incomplete source preparation'
        assert digest(source/'src/conditional_angle_probability.hpp')==digest(ROOT/'conditional_angle_probability.hpp')
        return source
    shutil.copytree(BASE,source)
    shutil.copyfile(ROOT/'conditional_angle_probability.hpp',source/'src/conditional_angle_probability.hpp')
    path=source/'src/bfpm_solver.cu';text=path.read_text()
    text='#include "conditional_angle_probability.hpp"\n'+text
    anchor='    std::vector<double> angle_area(n_angle);'
    setup=r'''
    const char* radial_file=std::getenv("BFPN_RADIAL_GAMMA_TABLE");
    std::vector<std::vector<conditional_angle::Ray>> probability_rays;
    std::vector<double> probability_u(grid.Nom+2),probability_v(grid.Nmu+2);
    if(radial_file){
        probability_rays=conditional_angle::load(radial_file,grid.Ng);
        for(int i=0;i<grid.Nom+2;++i)probability_u[i]=angleMeshNode(i,grid.Nom,grid.du);
        for(int i=0;i<grid.Nmu+2;++i)probability_v[i]=angleMeshNode(i,grid.Nmu,grid.dv);
    }
    std::ofstream probability_audit;
    if(radial_file){
        probability_audit.open("conditional_probability_audit.csv");
        probability_audit<<"group,incoming,retained_before_domain_conditioning,dropped_mass,dropped_m2,dropped_m4,m2_before_sparse,m4_before_sparse\n";
        probability_audit<<std::setprecision(17);
    }
'''
    assert text.count(anchor)==1;text=text.replace(anchor,setup+anchor)
    anchor='        } else for (int in = 0; in < n_angle; ++in) {'
    branch=r'''        } else if(radial_file) {
            const int naz=std::getenv("BFPN_RADIAL_AZIMUTHS")?std::atoi(std::getenv("BFPN_RADIAL_AZIMUTHS")):128;
            double group_m2=0;
            #pragma omp parallel for num_threads(8) reduction(min:kernel_min) reduction(max:kernel_max,max_angular_closure_error) reduction(+:group_m2)
            for(int in=0;in<n_angle;++in){
                auto row=conditional_angle::project(probability_u,probability_v,
                    h_omega[2*in],h_omega[2*in+1],probability_rays[ek],naz);
                #pragma omp critical(probability_audit_write)
                probability_audit<<ek<<','<<in<<','<<row.retained<<','<<row.dropped_mass<<','
                    <<row.dropped_m2<<','<<row.dropped_m4<<','<<row.m2<<','<<row.m4<<'\n';
                double sum=0,m2=0;
                for(int out=0;out<n_angle;++out){
                    h_ker_v_matrix[static_cast<size_t>(in)*n_angle+out]=row.p[out];
                    sum+=row.p[out];
                    const double theta=angles[static_cast<size_t>(in)*n_angle+out];
                    m2+=row.p[out]*theta*theta;
                }
                group_m2+=m2/n_angle;

                kernel_min=std::min(kernel_min,sum);kernel_max=std::max(kernel_max,sum);
                max_angular_closure_error=std::max(max_angular_closure_error,std::abs(sum-1));
            }
            angular_discrete_m2_deg2[ek]=group_m2;
            angular_target_m2_deg2[ek]=h_mu[ek*3]*(h_mu[ek*3]+1)*h_mu[ek*3+1]*h_mu[ek*3+1];
'''
    assert text.count(anchor)==1
    text=text.replace(anchor,branch+anchor)
    path.write_text(text)
    diff=subprocess.run(['diff','-u',str(BASE/'src/bfpm_solver.cu'),str(path)],text=True,capture_output=True)
    assert diff.returncode==1;(OUT/'source.patch').write_text(diff.stdout)
    write(OUT/'source_manifest.json',{'base':str(BASE),'base_sha256':digest(BASE/'src/bfpm_solver.cu'),
          'patched_sha256':digest(path),'header_sha256':digest(source/'src/conditional_angle_probability.hpp'),
          'switch':'BFPN_RADIAL_GAMMA_TABLE opt in; unset uses unchanged legacy branch',
          'angular_domain':'Condition on represented interior, matching old unit row mass. Preconditioning retained probability separately audited; not a physical escape correction.'})
    return source


def build(source):
    build=OUT/'build'
    with (OUT/'build.log').open('w') as log:
        subprocess.run(['cmake','-S',str(ROOT),'-B',str(build),f'-DSOURCE={source}',
            '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc','-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_FLAGS=-Xcompiler=-fopenmp'],stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(['cmake','--build',str(build),'--target','bfp_full_metric_solver','-j','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    return build/'bfp_full_metric_solver'


if __name__=='__main__':
    source=prepare()
    tables(64);tables(128)
    print(build(source),flush=True)
