
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#define CUDA_CHECK(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
__device__ double projectedSqrtQ(int a){return sqrt(1.+.01*a);}
#include "primary_elastic_jump.cuh"
int main(int argc,char**argv){
 const int ng=500,lanes=5,N=ng*lanes;
 double* F;double* f;CUDA_CHECK(cudaMalloc(&F,N*8));CUDA_CHECK(cudaMalloc(&f,N*8));
 std::vector<double>a(N),b(N);
 for(int g=0;g<ng;++g)for(int l=0;l<lanes;++l){
    a[g*lanes+l]=exp(-.5*pow((g-150.-35*l)/20.,2));
    b[g*lanes+l]=.12*a[g*lanes+l]*sin(.03*g+l);
 }
 const int steps=std::atoi(argv[1]);const double dt=1./steps;
 CUDA_CHECK(cudaMemcpy(F,a.data(),N*8,cudaMemcpyHostToDevice));
 CUDA_CHECK(cudaMemcpy(f,b.data(),N*8,cudaMemcpyHostToDevice));
 for(int j=0;j<steps;++j)elastic_jump::apply(F,f,ng,lanes,lanes,dt,1.,0);
 CUDA_CHECK(cudaDeviceSynchronize());
 CUDA_CHECK(cudaMemcpy(a.data(),F,N*8,cudaMemcpyDeviceToHost));
 CUDA_CHECK(cudaMemcpy(b.data(),f,N*8,cudaMemcpyDeviceToHost));
 FILE*fp=fopen(argv[2],"wb");fwrite(a.data(),8,N,fp);fwrite(b.data(),8,N,fp);fclose(fp);
 CUDA_CHECK(cudaFree(F));CUDA_CHECK(cudaFree(f));
}
