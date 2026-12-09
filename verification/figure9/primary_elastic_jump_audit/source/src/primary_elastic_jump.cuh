#pragma once
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cstdlib>

namespace elastic_jump {
__global__ void stage(const double* F,const double* f,const double* oldF,const double* oldf,
 double* outF,double* outf,const int* ptr,const int* input,const double* coeff,const double* rate,
 int ng,int lanes,int na,double dt,double density,bool finish) {
    const int lane=blockIdx.x*blockDim.x+threadIdx.x,g=blockIdx.y;
    if(lane>=lanes||g>=ng)return;
    const size_t k=static_cast<size_t>(g)*lanes+lane;
    double a=-rate[g]*F[k],b=-rate[g]*f[k];
    for(int j=ptr[g];j<ptr[g+1];++j){
        const size_t src=static_cast<size_t>(input[j])*lanes+lane;
        a+=coeff[4*j]*F[src]+coeff[4*j+1]*f[src];
        b+=coeff[4*j+2]*F[src]+coeff[4*j+3]*f[src];
    }
    const double factor=dt*density*projectedSqrtQ(lane%na);
    const double nextF=F[k]+factor*a,nextf=f[k]+factor*b;
    outF[k]=finish?.5*(oldF[k]+nextF):nextF;
    outf[k]=finish?.5*(oldf[k]+nextf):nextf;
}
struct Buffers {
    int* ptr=nullptr;int* input=nullptr;double* coeff=nullptr;double* rate=nullptr;
    double *a=nullptr,*b=nullptr,*c=nullptr,*d=nullptr;
    size_t size=0;int groups=0;
    explicit Buffers(const char* file,int ng,size_t total):size(total),groups(ng){
        std::ifstream f(file);int n,nnz;
        if(!(f>>n>>nnz)||n!=ng||nnz<0)throw std::runtime_error("Bad elastic table header");
        std::vector<double> r(ng),values(4*nnz);std::vector<int> p(ng+1),idx(nnz);
        for(double& v:r)f>>v;for(int& v:p)f>>v;
        for(int j=0;j<nnz;++j){f>>idx[j];for(int k=0;k<4;++k)f>>values[4*j+k];}
        if(!f||p.front()!=0||p.back()!=nnz)throw std::runtime_error("Incomplete elastic table");
        CUDA_CHECK(cudaMalloc(&ptr,p.size()*sizeof(int)));CUDA_CHECK(cudaMalloc(&input,idx.size()*sizeof(int)));
        CUDA_CHECK(cudaMalloc(&coeff,values.size()*sizeof(double)));CUDA_CHECK(cudaMalloc(&rate,r.size()*sizeof(double)));
        CUDA_CHECK(cudaMemcpy(ptr,p.data(),p.size()*sizeof(int),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(input,idx.data(),idx.size()*sizeof(int),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(coeff,values.data(),values.size()*sizeof(double),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(rate,r.data(),r.size()*sizeof(double),cudaMemcpyHostToDevice));
        for(double** v:{&a,&b,&c,&d})CUDA_CHECK(cudaMalloc(v,total*sizeof(double)));
    }
};
inline void apply(double* F,double* f,int ng,int lanes,int na,double dt,double density,cudaStream_t stream){
    const char* file=std::getenv("BFPN_PRIMARY_ELASTIC_JUMP");if(!file)return;
    static Buffers* buffers=nullptr;
    if(!buffers)buffers=new Buffers(file,ng,static_cast<size_t>(ng)*lanes);
    auto& q=*buffers;
    if(q.size!=static_cast<size_t>(ng)*lanes||q.groups!=ng)throw std::runtime_error("Elastic state changed size");
    const dim3 blocks((lanes+127)/128,ng);
    stage<<<blocks,128,0,stream>>>(F,f,F,f,q.a,q.b,q.ptr,q.input,q.coeff,q.rate,ng,lanes,na,dt,density,false);
    CUDA_CHECK(cudaGetLastError());
    stage<<<blocks,128,0,stream>>>(q.a,q.b,F,f,q.c,q.d,q.ptr,q.input,q.coeff,q.rate,ng,lanes,na,dt,density,true);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(F,q.c,q.size*sizeof(double),cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaMemcpyAsync(f,q.d,q.size*sizeof(double),cudaMemcpyDeviceToDevice,stream));
}
}
