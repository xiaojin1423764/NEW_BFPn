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
