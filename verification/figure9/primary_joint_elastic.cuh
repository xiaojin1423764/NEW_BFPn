#pragma once
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

// Included after the project's device angle weights and CUDA error macro.
namespace primary_joint_elastic {
constexpr int tallies=7;

__global__ void rates_only(const double* F,const double* f,double* dF,double* df,
                            const double* rate,int lanes,int na,int ng) {
    int lane=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(lane>=lanes || g>=ng)return;
    size_t k=static_cast<size_t>(g)*lanes+lane;
    double r=-rate[g]*projectedSqrtQ(lane%na);
    dF[k]=r*F[k]; df[k]=r*f[k];
}

__global__ void angular_gain(const double* F,const double* f,double* aF,double* af,
    const int* ptr,const int* in,const double* w,int lanes,int na,int ng,int sb,int bins) {
    int lane=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(lane>=lanes || g>=ng)return;
    int row=(sb*bins+g/(ng/bins))*na+lane%na;
    size_t base=static_cast<size_t>(g)*lanes,k=base+lane;
    base+=lane-lane%na;
    double x=0.,y=0.;
    for (int j=ptr[row];j<ptr[row+1];++j) {
        x+=w[j]*F[base+in[j]]; y+=w[j]*f[base+in[j]];
    }
    aF[k]=x; af[k]=y;
}

__global__ void energy_gain(const double* aF,const double* af,double* dF,double* df,
    const int* ptr,const int* in,const double* w,int lanes,int ng,int sb) {
    int lane=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(lane>=lanes || g>=ng)return;
    int row=sb*ng+g;
    double x=0.,y=0.;
    for (int j=ptr[row];j<ptr[row+1];++j) {
        size_t src=static_cast<size_t>(in[j])*lanes+lane;
        double u=aF[src],v=af[src];
        x+=w[4*j]*u+w[4*j+1]*v; y+=w[4*j+2]*u+w[4*j+3]*v;
    }
    size_t k=static_cast<size_t>(g)*lanes+lane;
    dF[k]+=x; df[k]+=y;
}

__global__ void advance(double* F,double* f,double* midF,double* midf,
    const double* dF,const double* df,size_t size,double dt,bool finish) {
    size_t k=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(k>=size)return;
    if(finish) {
        F[k]=.5*(F[k]+midF[k]+dt*dF[k]);
        f[k]=.5*(f[k]+midf[k]+dt*df[k]);
    } else {
        midF[k]=F[k]+dt*dF[k]; midf[k]=f[k]+dt*df[k];
    }
}

__global__ void tally_rates(const double* F,const double* f,const double* coeff,double* partial,
    int nx_y,int nx_z,int na,double area_angle) {
    int g=blockIdx.x,tid=threadIdx.x;
    int lanes=(nx_y+1)*(nx_z+1)*na;
    double sum[tallies]={};
    for(int lane=tid;lane<lanes;lane+=blockDim.x) {
        int a=lane%na, iy=(lane/na)%(nx_y+1),iz=(lane/na)/(nx_y+1);
        double w=area_angle*projectedQMinusThreeHalves(a)*projectedSqrtQ(a);
        if(iy==0 || iy==nx_y)w*=.5;
        if(iz==0 || iz==nx_z)w*=.5;
        size_t k=static_cast<size_t>(g)*lanes+lane;
        const double* c=coeff+(static_cast<size_t>(g)*na+a)*2*tallies;
        for(int j=0;j<tallies;++j)sum[j]+=w*(c[2*j]*F[k]+c[2*j+1]*f[k]);
    }
    __shared__ double shared[tallies][128];
    for(int j=0;j<tallies;++j)shared[j][tid]=sum[j];
    __syncthreads();
    for(int off=64;off;off/=2) {
        if(tid<off)for(int j=0;j<tallies;++j)shared[j][tid]+=shared[j][tid+off];
        __syncthreads();
    }
    if(!tid)for(int j=0;j<tallies;++j)partial[g*tallies+j]=shared[j][0];
}

struct Buffers {
    const int ng,n,lanes,na;
    const size_t size;
    int strata=0,bins=0;
    DeviceArray<int> ap,ai,ep,ei;
    DeviceArray<double> rate,av,ev,coeff,midF,midf,dF,df,aF,af,tally;
    template<class T> static std::vector<T> read(std::ifstream& f,size_t count) {
        std::vector<T> result(count);
        if(!f.read(reinterpret_cast<char*>(result.data()),count*sizeof(T)))
            throw std::runtime_error("Truncated primary joint elastic kernel");
        return result;
    }
    template<class T> static void upload(DeviceArray<T>& d,const std::vector<T>& v) {
        d.allocate(v.size()); d.copyFromHost(v.data(),v.size());
    }
    static void check_csr(const std::vector<int>& p,const std::vector<int>& ids,int max_id) {
        if(p.front()!=0 || p.back()!=static_cast<int>(ids.size()) || !std::is_sorted(p.begin(),p.end()) ||
           std::any_of(ids.begin(),ids.end(),[&](int k){return k<0 || k>=max_id;}))
            throw std::runtime_error("Bad primary joint elastic CSR");
    }
    Buffers(const char* file,int ng_,int n_,int lanes_):ng(ng_),n(n_),lanes(lanes_),na(n*n),size(static_cast<size_t>(ng)*lanes) {
        std::ifstream f(file,std::ios::binary);
        const auto header=read<int>(f,7);
        const int ap_n=header[5],ep_n=header[6];
        strata=header[3]; bins=header[4];
        if(header[0]!=713302 || header[1]!=ng || header[2]!=n ||
           strata<1 || strata>32 || bins!=25 || ng%bins || ap_n<1 || ep_n<1)
            throw std::runtime_error("Incompatible primary joint elastic table");
        auto r=read<double>(f,ng);
        auto p=read<int>(f,static_cast<size_t>(strata)*bins*na+1);
        auto i=read<int>(f,ap_n); auto v=read<double>(f,ap_n);
        auto pg=read<int>(f,static_cast<size_t>(strata)*ng+1);
        auto ig=read<int>(f,ep_n); auto vg=read<double>(f,4*static_cast<size_t>(ep_n));
        auto l=read<double>(f,static_cast<size_t>(ng)*na*2*tallies);
        if(f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("Extra data in primary joint elastic table");
        check_csr(p,i,na); check_csr(pg,ig,ng);
        upload(rate,r); upload(ap,p); upload(ai,i); upload(av,v);
        upload(ep,pg); upload(ei,ig); upload(ev,vg); upload(coeff,l);
        for(auto *d:{&midF,&midf,&dF,&df,&aF,&af})d->allocate(size);
        tally.allocate(ng*tallies);
        std::cout<<"Measured elastic transport table: "<<file<<", angle "<<n<<" squared, strata "<<strata<<std::endl;
    }
    std::vector<double> apply(double* F,double* f,double dt,int ny,int nz,double cell,cudaStream_t stream) {
        std::vector<double> values(tallies,0.), host(ng*tallies);
        const dim3 blocks((lanes+127)/128,ng);
        for(int stage=0;stage<2;++stage) {
            const double* inputF=stage?midF.data():F;
            const double* inputf=stage?midf.data():f;
            tally_rates<<<ng,128,0,stream>>>(inputF,inputf,coeff.data(),tally.data(),ny,nz,na,cell);
            rates_only<<<blocks,128,0,stream>>>(inputF,inputf,dF.data(),df.data(),rate.data(),lanes,na,ng);
            for(int s=0;s<strata;++s) {
                angular_gain<<<blocks,128,0,stream>>>(inputF,inputf,aF.data(),af.data(),ap.data(),ai.data(),av.data(),lanes,na,ng,s,bins);
                energy_gain<<<blocks,128,0,stream>>>(aF.data(),af.data(),dF.data(),df.data(),ep.data(),ei.data(),ev.data(),lanes,ng,s);
            }
            advance<<<(size+255)/256,256,0,stream>>>(F,f,midF.data(),midf.data(),dF.data(),df.data(),size,dt,stage!=0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(host.data(),tally.data(),host.size()*sizeof(double),cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for(int g=0;g<ng;++g)for(int j=0;j<tallies;++j)values[j]+=.5*dt*host[g*tallies+j];
        }
        return values;
    }
};
}
