// nvcc -O3 -arch=sm_120 -I<generated>/src test_source_kernels.cu -o <build>/test_source_kernels
#include "projected_source.cuh"
#include "source_kernels.cuh"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

// Match the reference header's angular device dependency (not optimized here).
__constant__ ProjectedAngularDeviceGeometry projected_angular_geometry;
__device__ double projectedQDevice(int angle) {
    return projectedQ(angle, projected_angular_geometry.nom, projected_angular_geometry.nmu,
                      projected_angular_geometry.du, projected_angular_geometry.dv);
}
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<class T> struct Device {
    T* p;
    Device(size_t count) { check(cudaMalloc(&p,count*sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& host) {
        check(cudaMemcpy(p,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
};
__global__ void checkDivision(unsigned long long* mismatches) {
    for (uint64_t i=static_cast<uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i<50000000; i+=static_cast<uint64_t>(gridDim.x)*blockDim.x) {
        uint64_t bits=i+0x9e3779b97f4a7c15ULL;
        bits=(bits^(bits>>30))*0xbf58476d1ce4e5b9ULL;
        bits=(bits^(bits>>27))*0x94d049bb133111ebULL;
        bits^=bits>>31;
        if (i<4096) bits=i;
        if (i>=4096 && i<8192) bits=0x7fefffffffffffffULL-i+4096;
        // Exercise exponent boundaries, both signs, infinities and NaNs.
        if (i>=8192 && i<16384) {
            const uint64_t j=i-8192;
            bits=((j/4)<<52) | ((j%4==1 || j%4==3) ? 0xfffffffffffffULL : 0ULL);
            if (j%4>=2) bits|=0x8000000000000000ULL;
        }
        const double x=__longlong_as_double(bits);
        const double reference=__ddiv_rn(x,3.), candidate=sourceDivideByThree(x);
        if (!isnan(reference) && __double_as_longlong(reference)!=__double_as_longlong(candidate))
            atomicAdd(mismatches,1ULL);
    }
}
__global__ void fillInputs(double* a,double* b,size_t size) {
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size) return;
    const unsigned int h=static_cast<unsigned int>(i)*747796405u+2891336453u;
    a[i]=(static_cast<int>(h%2001)-1000)/997.;
    b[i]=(static_cast<int>((h>>8)%2001)-1000)/983.;
    if (i%17==0) a[i]=b[i]=0.;
}
int main() {
    try {
        Device<unsigned long long> error(1);
        check(cudaMemset(error.p,0,8));
        checkDivision<<<1024,256>>>(error.p);
        unsigned long long mismatches=0;
        check(cudaMemcpy(&mismatches,error.p,8,cudaMemcpyDeviceToHost));
        std::cout << "{\"division_inputs\":50000000,\"bitwise_unequal\":" << mismatches << "}" << std::endl;
        if (mismatches) return 1;
        for (int ng : {31,1000}) for (int side : {5,13,21}) {
            const int lanes=9*side*side;
            const size_t size=static_cast<size_t>(ng)*lanes;
            std::vector<double> k1(ng*ng),k2(ng*ng);
            std::vector<int> ptr(ng+1),idx,uptr((ng+63)/64+1),uidx;
            for (int e=0;e<ng;++e) {
                ptr[e]=idx.size();
                for (int in=0;in<ng;++in) {
                    if (e%13==0 || in<e || (in+e)%7==0) continue;
                    const size_t k=static_cast<size_t>(e)*ng+in;
                    k1[k]=(in+e)%3 ? .17+(in%5)*.001 : 0.;
                    k2[k]=(in-e)%11 ? -.11+(in%7)*.0007 : 0.;
                    if (k1[k]!=0. || k2[k]!=0.) idx.push_back(in);
                }
            }
            ptr[ng]=idx.size();
            for (int tile=0;tile<(ng+63)/64;++tile) {
                uptr[tile]=uidx.size();
                std::vector<bool> present(ng);
                for (int e=tile*64;e<std::min(ng,(tile+1)*64);++e)
                    for (int p=ptr[e];p<ptr[e+1];++p) present[idx[p]]=true;
                for (int in=0;in<ng;++in) if (present[in]) uidx.push_back(in);
            }
            uptr.back()=uidx.size();
            Device<double> dk1(k1.size()),dk2(k2.size()),a(size),b(size),ref(size),opt(size);
            Device<int> dp(ptr.size()),di(idx.size()),dup(uptr.size()),dui(uidx.size());
            dk1.put(k1); dk2.put(k2); dp.put(ptr); di.put(idx); dup.put(uptr); dui.put(uidx);
            fillInputs<<<(size+255)/256,256>>>(a.p,b.p,size);
            std::vector<double> expected(size),actual(size);
            for (bool legacy : {false,true}) for (bool tiled : {false,true}) {
                separatedSourceEnergyKernel<<<(size+255)/256,256>>>(a.p,b.p,ref.p,
                    dk1.p,dk2.p,dp.p,di.p,ng,lanes,.259,legacy);
                if (tiled)
                    tiledSourceEnergyKernel<16><<<dim3((lanes+127)/128,(ng+15)/16),128>>>(
                        a.p,b.p,opt.p,dk1.p,dk2.p,dup.p,dui.p,ng,lanes,.259,legacy);
                else
                    fastSourceEnergyKernel<<<(size+255)/256,256>>>(a.p,b.p,opt.p,
                        dk1.p,dk2.p,dp.p,di.p,ng,lanes,.259,legacy);
                check(cudaGetLastError()); check(cudaDeviceSynchronize());
                check(cudaMemcpy(expected.data(),ref.p,size*sizeof(double),cudaMemcpyDeviceToHost));
                check(cudaMemcpy(actual.data(),opt.p,size*sizeof(double),cudaMemcpyDeviceToHost));
                size_t unequal=0;
                for (size_t i=0;i<size;++i) {
                    if (!std::isfinite(actual[i])) throw std::runtime_error("nonfinite source");
                    unequal+=std::memcmp(&expected[i],&actual[i],sizeof(double))!=0;
                }
                std::cout << "{\"ng\":" << ng << ",\"angles\":" << side
                          << ",\"legacy_dg\":" << legacy << ",\"tiled\":" << tiled
                          << ",\"compared\":" << size << ",\"bitwise_unequal\":" << unequal << "}" << std::endl;
                if (unequal) return 1;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
