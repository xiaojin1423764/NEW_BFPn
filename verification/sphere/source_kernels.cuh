#pragma once
#include "projected_weights.cuh"

// Division by the fixed odd integer 3 has no halfway cases for normal
// binary64 results. Correct the rounded reciprocal product using its exact
// FMA residual. Preserve the hardware/library handling of tiny and special
// values, and preserve the sign of zero.
__device__ __forceinline__ double sourceDivideByThree(double x) {
    if (x==0.) return x;
    if (!isfinite(x) || fabs(x)<0x1p-1020) return __ddiv_rn(x,3.);
    constexpr double reciprocal=0x1.5555555555555p-2;
    const double quotient=__dmul_rn(x,reciprocal);
    return __fma_rn(__fma_rn(-3.,quotient,x),reciprocal,quotient);
}

__global__ void fastSourceEnergyKernel(
    const double* angular_F, const double* angular_f, double* source,
    const double* k1, const double* k2, const int* ptr, const int* in_idx,
    int ng, int lanes, double dg, bool legacy_dg) {
    const size_t idx=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (idx>=static_cast<size_t>(ng)*lanes) return;
    const int lane=idx%lanes, energy=idx/lanes;
    double sum=0.;
    for (int p=ptr[energy];p<ptr[energy+1];++p) {
        const int input=in_idx[p];
        const size_t src=static_cast<size_t>(input)*lanes+lane;
        const size_t k=static_cast<size_t>(energy)*ng+input;
        const double third=sourceDivideByThree(__dmul_rn(angular_f[src],k2[k]));
        sum=__dadd_rn(sum,__fma_rn(angular_F[src],k1[k],third));
    }
    source[idx]=(legacy_dg?dg:1.)*sum;
}

// The union list belongs to 64 output groups in the unchanged baseline.
// Each thread accumulates a smaller consecutive tile, reusing each input DG
// pair. Zero coefficients are skipped exactly as in the original row CSR.
template<int TILE>
__global__ void tiledSourceEnergyKernel(
    const double* __restrict__ angular_F, const double* __restrict__ angular_f,
    double* __restrict__ source, const double* __restrict__ k1,
    const double* __restrict__ k2, const int* __restrict__ union_ptr,
    const int* __restrict__ union_idx, int ng, int lanes, double dg, bool legacy_dg) {
    static_assert(64 % TILE == 0, "tile must divide the baseline union tile");
    const int lane=blockIdx.x*blockDim.x+threadIdx.x;
    if (lane>=lanes) return;
    const int first=blockIdx.y*TILE, group=first/64;
    double sum[TILE]={};
    for (int p=union_ptr[group];p<union_ptr[group+1];++p) {
        const int input=union_idx[p];
        const size_t src=static_cast<size_t>(input)*lanes+lane;
        const double a=angular_F[src], b=angular_f[src];
        #pragma unroll
        for (int t=0;t<TILE;++t) {
            if (first+t<ng) {
                const size_t k=static_cast<size_t>(first+t)*ng+input;
                const double x=k1[k], y=k2[k];
                if (x!=0. || y!=0.) {
                    const double third=sourceDivideByThree(__dmul_rn(b,y));
                    sum[t]=__dadd_rn(sum[t],__fma_rn(a,x,third));
                }
            }
        }
    }
    #pragma unroll
    for (int t=0;t<TILE;++t) {
        if (first+t<ng)
            source[static_cast<size_t>(first+t)*lanes+lane]=(legacy_dg?dg:1.)*sum[t];
    }
}
