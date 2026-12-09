#pragma once

#include "projected_weights.cuh"

// Algorithm (61)-(64): Q2=0 is an OUTPUT projection.  The input DG slope
// still contributes K_E2*f/3 to Q1.  Average clipped means and signed slopes
// at the two energy-half-step endpoints before applying the linear kernel.
template<int OUT_TILE>
__global__ void projectedSecondarySourceCenteredQ1Kernel(
    const double* primary_F, const double* primary_old_F,
    const double* primary_f, const double* primary_old_f,
    double* source_F, const double* ker_e1, const double* ker_e2,
    const int* ker_v_col_ptr, const int* ker_v_in_idx,
    const double* ker_v_values, const int* ker_e_tile_ptr,
    const int* ker_e_tile_in_idx, int Ng, int active_Ng, int lanes,
    size_t lane0, int NmuNom, double dg, bool legacy_secondary_source_dg) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    const int out0 = blockIdx.y * OUT_TILE;
    const int out_count = min(OUT_TILE, active_Ng - out0);
    if (out_count <= 0) return;
    const int out_ang = static_cast<int>((lane0 + lane) % NmuNom);
    const int lane_base = lane - out_ang;
    double q1[OUT_TILE] = {};
    for (int entry = ker_e_tile_ptr[blockIdx.y];
         entry < ker_e_tile_ptr[blockIdx.y + 1]; ++entry) {
        const int src_e = ker_e_tile_in_idx[entry];
        if (src_e >= active_Ng) continue;
        const int angle_base = src_e * (NmuNom + 1) + out_ang;
        double angular_F = 0.0, angular_f = 0.0;
        for (int p = ker_v_col_ptr[angle_base]; p < ker_v_col_ptr[angle_base+1]; ++p) {
            const int src_lane = lane_base + ker_v_in_idx[p];
            if (src_lane < 0 || src_lane >= lanes) continue;
            const long long src = static_cast<long long>(src_e) * lanes + src_lane;
            const double w = ker_v_values[p] * projectedQInv(
                static_cast<int>((lane0 + src_lane) % NmuNom));
            angular_F += 0.5 * (max(primary_F[src], 0.0)
                             + max(primary_old_F[src], 0.0)) * w;
            angular_f += 0.5 * (primary_f[src] + primary_old_f[src]) * w;
        }
        #pragma unroll
        for (int t = 0; t < OUT_TILE; ++t) {
            if (t >= out_count) continue;
            const long long index = static_cast<long long>(out0+t) * Ng + src_e;
            // ker_e1/e2 already contain their cell-integral normalization.
            q1[t] += angular_F * ker_e1[index] + angular_f * ker_e2[index] / 3.0;
        }
    }
    #pragma unroll
    for (int t = 0; t < OUT_TILE; ++t) {
        if (t < out_count)
            source_F[static_cast<long long>(out0+t) * lanes + lane] =
                (legacy_secondary_source_dg ? dg : 1.0) * q1[t];
    }
}

// Evaluate each input-energy angular convolution once. The strict-update
// scratch arrays are dead at this point and can hold these intermediates.
__global__ void separatedSourceAngularKernel(
    const double* primary_F,const double* old_F,const double* primary_f,const double* old_f,
    double* angular_F,double* angular_f,const int* ptr,const int* in_idx,
    const double* values,int ng,int lanes,int nangle) {
    size_t idx=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(idx>=static_cast<size_t>(ng)*lanes)return;
    const int lane=idx%lanes,energy=idx/lanes,angle=lane%nangle,base=lane-angle;
    const int col=energy*(nangle+1)+angle;
    double a=0.,b=0.;
    // Diagnostic build: the caller rejects every non-axial-primary setup.
    // Incoming CSR indices are sorted; every other primary input is exactly 0.
    const int center=nangle/2;
    int lo=ptr[col],hi=ptr[col+1];
    while(lo<hi){const int mid=lo+(hi-lo)/2;
        if(in_idx[mid]<center)lo=mid+1;else hi=mid;}
    const int stop=(lo<ptr[col+1] && in_idx[lo]==center)?lo+1:lo;
    for(int p=lo;p<stop;++p){
        const int src_lane=base+in_idx[p];
        const size_t src=static_cast<size_t>(energy)*lanes+src_lane;
        const double w=values[p]*projectedQInv(in_idx[p]);
        a+=.5*(max(primary_F[src],0.)+max(old_F[src],0.))*w;
        b+=.5*(primary_f[src]+old_f[src])*w;
    }
    angular_F[idx]=a;angular_f[idx]=b;
}
__global__ void separatedSourceEnergyKernel(
    const double* angular_F,const double* angular_f,double* source,
    const double* k1,const double* k2,const int* ptr,const int* in_idx,
    int ng,int lanes,double dg,bool legacy_dg) {
    size_t idx=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(idx>=static_cast<size_t>(ng)*lanes)return;
    const int lane=idx%lanes,energy=idx/lanes;
    double sum=0.;
    for(int p=ptr[energy];p<ptr[energy+1];++p){
        const int input=in_idx[p];const size_t src=static_cast<size_t>(input)*lanes+lane;
        const size_t kernel=static_cast<size_t>(energy)*ng+input;
        sum+=angular_F[src]*k1[kernel]+angular_f[src]*k2[kernel]/3.;
    }
    source[idx]=(legacy_dg?dg:1.)*sum;
}


template<int TILE>
__global__ void diagnosticTiledSourceEnergyKernel(
    const double* angular_F,const double* angular_f,double* source,
    const double* k1,const double* k2,const int* tile_ptr,const int* tile_in,
    int ng,int lanes,double dg,bool legacy_dg) {
    const int lane=blockIdx.x*blockDim.x+threadIdx.x;
    if(lane>=lanes)return;
    const int out0=blockIdx.y*TILE;
    double sums[TILE]={};
    const int union_tile=blockIdx.y/(64/TILE);
    for(int p=tile_ptr[union_tile];p<tile_ptr[union_tile+1];++p){
        const int input=tile_in[p];
        const size_t src=static_cast<size_t>(input)*lanes+lane;
        const double a=angular_F[src],b=angular_f[src];
        #pragma unroll
        for(int t=0;t<TILE;++t){
            if(out0+t<ng){
                const size_t kernel=static_cast<size_t>(out0+t)*ng+input;
                const double c=k1[kernel],d=k2[kernel];
                if(c!=0. || d!=0.)sums[t]+=a*c+b*d/3.;
            }
        }
    }
    #pragma unroll
    for(int t=0;t<TILE;++t)
        if(out0+t<ng)source[static_cast<size_t>(out0+t)*lanes+lane]=(legacy_dg?dg:1.)*sums[t];
}
