#pragma once

#include "projected_weights.cuh"
#include "utils.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cublas_v2.h>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace eq4_split {
constexpr double pi = 3.1415926535897932384626433832795;
// A * (1-c+b)^-2 is the mass differential cross section of one constituent.
struct Element { double A, b; };
using Vec = std::array<double, 3>;
using Moment = std::array<double, 4>;

inline double transportPrimitive(double t, double b) {
    return std::log1p(t/b)-t/(t+b);
}
inline std::vector<double> multiply(const std::vector<double>& a, const std::vector<double>& b, int n) {
    std::vector<double> out(static_cast<size_t>(n)*n);
    for (int i=0;i<n;++i) for (int k=0;k<n;++k) {
        const double factor=a[i*n+k];
        if (factor==0) continue;
        for (int j=0;j<n;++j) out[i*n+j]+=factor*b[k*n+j];
    }
    return out;
}

// Row = destination, column = origin. Absorbing angular exits are explicit
// rows with zero generator columns. Uniformization gives a nonnegative step.
inline std::vector<double> transition(const std::vector<double>& generator, int n, double dt) {
    double lambda=0;
    for (int j=0;j<n;++j) lambda=std::max(lambda,-generator[j*n+j]);
    std::vector<double> p(n*n), power(n*n);
    for (int j=0;j<n;++j) p[j*n+j]=power[j*n+j]=1;
    if (lambda<=0) return p;
    auto stochastic=p;
    for (int k=0;k<n*n;++k) stochastic[k]+=generator[k]/lambda;
    double x=lambda*dt;
    int halvings=0;
    while (x>0.25) {x*=.5; ++halvings;}
    double weight=std::exp(-x);
    for (auto& v:p) v*=weight;
    for (int k=1;k<=16;++k) {
        power=multiply(stochastic,power,n);
        weight*=x/k;
        for (int i=0;i<n*n;++i) p[i]+=weight*power[i];
        if (weight*x/(k+1)<1e-17) break;
    }
    for (int k=0;k<halvings;++k) p=multiply(p,p,n);
    return p;
}

inline std::vector<Moment> angularMoments(int nu,int nv,double du,double dv,double t0,int nt,int nphi) {
    const int na=nu*nv, full=na+2;
    const double umax=.5*(nu+1)*du, vmax=.5*(nv+1)*dv;
    const double span=1/t0-.5;
    std::vector<Moment> moments(static_cast<size_t>(na)*full);
    std::vector<double> cs(nphi),sn(nphi);
    for (int j=0;j<nphi;++j) {
        const double phi=2*pi*(j+.5)/nphi;
        cs[j]=std::cos(phi); sn[j]=std::sin(phi);
    }
    // The midpoint quadrature is uniform in 1/t and azimuth, so each sample
    // carries equal dOmega/t^2. Transform the target direction back to u,v.
    #pragma omp parallel for schedule(static)
    for (int j=0;j<na;++j) {
        const double u=(j%nu+1)*du-umax, v=(j/nu+1)*dv-vmax;
        const double mu=1/std::sqrt(1+u*u+v*v), s=std::sqrt(1+u*u);
        const Vec a{mu,mu*u,mu*v}, b{-u/s,1/s,0}, d{-mu*v/s,-mu*u*v/s,mu*s};
        auto* dest=moments.data()+static_cast<size_t>(j)*full;
        for (int k=0;k<nt;++k) {
            const double t=1/(.5+span*(k+.5)/nt), c=1-t, sin_theta=std::sqrt(t*(2-t));
            const double r=t0/t;
            for (int l=0;l<nphi;++l) {
                const double cp=sin_theta*cs[l], sp=sin_theta*sn[l];
                const double x=c*a[0]+cp*b[0]+sp*d[0];
                const double y=c*a[1]+cp*b[1]+sp*d[1];
                const double z=c*a[2]+sp*d[2];
                int i=na+1;
                if (x>0) {
                    i=na;
                    if (std::abs(y)<=umax*x && std::abs(z)<=vmax*x) {
                        const int ui=std::clamp(static_cast<int>(std::floor((y/x+umax)/du-.5)),0,nu-1);
                        const int vi=std::clamp(static_cast<int>(std::floor((z/x+vmax)/dv-.5)),0,nv-1);
                        i=vi*nu+ui;
                    }
                }
                auto& m=dest[i]; m[0]+=1; m[1]+=r; m[2]+=r*r; m[3]+=r*r*r;
            }
        }
        const double weight=2*pi*span/(static_cast<double>(nt)*nphi);
        for (int i=0;i<full;++i) for(auto& v:dest[i]) v*=weight;
    }
    return moments;
}

// Independent predicted leakage for each energy group: number fractions per
// unit dy dz du dv dE using the same nodal current weights as the solver.
__global__ void leakage(const double* state,const double* exits,double* totals,
                        int na,int ny,int nz) {
    const int g=blockIdx.x, tid=threadIdx.x, lanes=(ny+1)*(nz+1)*na;
    double f=0,b=0;
    for (int i=tid;i<lanes;i+=blockDim.x) {
        const int a=i%na,iy=(i/na)%(ny+1),iz=(i/na)/(ny+1);
        const double w=(iy==0||iy==ny?.5:1)*(iz==0||iz==nz?.5:1);
        const double value=w*state[static_cast<size_t>(g)*lanes+i];
        f+=value*exits[(2*g)*na+a]; b+=value*exits[(2*g+1)*na+a];
    }
    __shared__ double sf[256],sb[256]; sf[tid]=f; sb[tid]=b; __syncthreads();
    for (int s=blockDim.x/2;s;s/=2) {
        if(tid<s){sf[tid]+=sf[tid+s];sb[tid]+=sb[tid+s];} __syncthreads();
    }
    if(!tid){totals[2*g]=sf[0];totals[2*g+1]=sb[0];}
}

class Operator {
    int na, ng, ny, nz, spatial;
    cublasHandle_t handle{};
    DeviceArray<double> matrix, exits, totals, work;
    std::vector<double> host_totals;
public:
    Operator(int nu,int nv,int ng_,int ny_,int nz_,double du,double dv,double rho,double dt,
             double theta,int nt,int nphi,const std::vector<std::vector<Element>>& elements)
        : na(nu*nv),ng(ng_),ny(ny_),nz(nz_),spatial((ny+1)*(nz+1)),host_totals(2*ng) {
        const int full=na+2;
        const double t0=2*std::pow(std::sin(theta*pi/360),2);
        const auto moments=angularMoments(nu,nv,du,dv,t0,nt,nphi);
        std::vector<double> mu(na), weight(na), p(static_cast<size_t>(ng)*na*na), exit_probabilities(2*ng*na);
        std::vector<double> diagnostics(7*ng);
        for(int a=0;a<na;++a) {
            mu[a]=1/std::sqrt(projectedQ(a,nu,nv,du,dv)); weight[a]=mu[a]*mu[a]*mu[a];
        }
        for (const auto& group:elements) for(const auto& e:group)
            if(e.b/t0>4e-4) throw std::runtime_error("Eq. (4) cutoff too small for screened quadrature approximation");
        #pragma omp parallel for schedule(dynamic)
        for(int g=0;g<ng;++g) {
            std::vector<double> L(full*full), raw(full);
            double total=0,small=0,large=0,maxq=0;
            for(auto e:elements[g]) {
                total+=rho*2*pi*e.A*(2-t0)/((t0+e.b)*(2+e.b));
                small+=2*pi*e.A*transportPrimitive(t0,e.b);
                large+=2*pi*e.A*(transportPrimitive(2,e.b)-transportPrimitive(t0,e.b));
            }
            for(int j=0;j<na;++j) {
                double sum=0;
                for(int i=0;i<full;++i) {
                    const auto& m=moments[j*full+i];
                    double rate=0;
                    for(auto e:elements[g]) {
                        const double r=e.b/t0;
                        // (1+b/t)^-2, through cubic. The guarded omitted
                        // relative term is at most 5*(4e-4)^4 to this order.
                        rate+=rho*e.A*(m[0]+r*(-2*m[1]+r*(3*m[2]-4*r*m[3])));
                    }
                    raw[i]=rate; sum+=rate;
                }
                maxq=std::max(maxq,std::abs(sum/total-1));
                const double scale=total/(sum*mu[j]); // global sphere, before separating exits
                for(int i=0;i<full;++i) if(i!=j) {
                    L[i*full+j]=scale*raw[i]; L[j*full+j]-=L[i*full+j];
                }
            }
            const auto P=transition(L,full,dt*.5);
            double minp=1,maxclosure=0,maxdepth=0;
            for(int j=0;j<na;++j) {
                double column=0;
                for(int i=0;i<full;++i) {const auto v=P[i*full+j]; minp=std::min(minp,v); column+=v;}
                maxclosure=std::max(maxclosure,std::abs(column-1));
                maxdepth=std::max(maxdepth,-L[j*full+j]);
                for(int i=0;i<na;++i) p[(static_cast<size_t>(g)*na+j)*na+i]=P[i*full+j]*weight[j]/weight[i];
                for(int k=0;k<2;++k) exit_probabilities[(2*g+k)*na+j]=P[(na+k)*full+j]*weight[j];
            }
            auto* d=diagnostics.data()+7*g;
            d[0]=small;d[1]=large;d[2]=total;d[3]=maxclosure;d[4]=minp;d[5]=maxq;d[6]=maxdepth;
        }
        std::ofstream audit("eq4_split_matrix.csv");
        audit<<"group,sigma_tr_small_mass,sigma_tr_large_mass,sigma_large_cm_inverse,max_column_error,min_probability,quadrature_total_rel_error,max_depth_rate\n"<<std::setprecision(17);
        for(int g=0;g<ng;++g) {
            const auto* d=diagnostics.data()+7*g;
            if(d[3]>5e-13 || d[4]<0 || d[5]>5e-7) throw std::runtime_error("Eq. (4) angular matrix audit failed");
            audit<<g; for(int k=0;k<7;++k) audit<<','<<d[k]; audit<<'\n';
        }
        matrix.allocate(p.size());matrix.copyFromHost(p.data(),p.size());
        exits.allocate(exit_probabilities.size());exits.copyFromHost(exit_probabilities.data(),exit_probabilities.size());
        totals.allocate(2*ng);work.allocate(static_cast<size_t>(ng)*spatial*na);
        CUBLAS_CHECK(cublasCreate(&handle));
    }
    ~Operator(){if(handle)cublasDestroy(handle);}
    Operator(const Operator&)=delete;
    Operator& operator=(const Operator&)=delete;

    std::array<double,2> step(double* F,double* slope,cudaStream_t stream,double quadrature) {
        leakage<<<ng,256,0,stream>>>(F,exits.data(),totals.data(),na,ny,nz);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(host_totals.data(),totals.data(),host_totals.size()*sizeof(double),cudaMemcpyDeviceToHost,stream));
        CUBLAS_CHECK(cublasSetStream(handle,stream));
        const auto stride=static_cast<long long>(na)*spatial;
        const double one=1,zero=0;
        for (auto* field:{F,slope}) {
            CUBLAS_CHECK(cublasDgemmStridedBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,na,spatial,na,&one,
                matrix.data(),na,static_cast<long long>(na)*na,field,na,stride,&zero,work.data(),na,stride,ng));
            CUDA_CHECK(cudaMemcpyAsync(field,work.data(),sizeof(double)*stride*ng,cudaMemcpyDeviceToDevice,stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::array<double,2> loss{};
        for(int g=0;g<ng;++g){loss[0]+=host_totals[2*g]*quadrature;loss[1]+=host_totals[2*g+1]*quadrature;}
        return loss;
    }
};
} // namespace eq4_split
