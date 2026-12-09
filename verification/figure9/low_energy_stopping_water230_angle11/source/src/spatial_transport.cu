// src/spatial_transport.cu
#include "spatial_transport.cuh"
#include "../include/config.hpp"
#include <stdexcept>

SpatialTransportSolver::SpatialTransportSolver(int ny, int nz, double dy_, double dz_) 
    : Ny(ny), Nz(nz), nyz((ny+1)*(nz+1)), dy(dy_), dz(dz_) {}

__device__ __forceinline__ double transport_slope(
    double left,
    double center,
    double right,
    int limiter,
    double limiter_beta);

namespace {
constexpr int MAX_PAPER_CN_YZ_CELLS = 256;
constexpr int PAPER_CN_PICARD_ITERS = 8;

__device__ __forceinline__ int yz_index(int i, int j, int Ny) {
    return j * (Ny + 1) + i;
}

__device__ double local_transport_slope(
    const double* q,
    int i,
    int j,
    int Ny,
    int Nz,
    bool y_dir,
    int limiter,
    double limiter_beta) {
    if (y_dir) {
        const int im1 = max(0, i - 1);
        const int ip1 = min(Ny, i + 1);
        return transport_slope(q[yz_index(im1, j, Ny)],
                               q[yz_index(i, j, Ny)],
                               q[yz_index(ip1, j, Ny)],
                               limiter, limiter_beta);
    }
    const int jm1 = max(0, j - 1);
    const int jp1 = min(Nz, j + 1);
    return transport_slope(q[yz_index(i, jm1, Ny)],
                           q[yz_index(i, j, Ny)],
                           q[yz_index(i, jp1, Ny)],
                           limiter, limiter_beta);
}

__device__ double cn_transport_divergence(
    const double* q,
    const double* slope_y_old,
    const double* slope_z_old,
    int i,
    int j,
    int Ny,
    int Nz,
    double omega_y,
    double omega_z,
    double dy,
    double dz,
    bool zero_yz_inflow) {
    const int c = yz_index(i, j, Ny);

    double left_flux_y;
    double right_flux_y;
    if (omega_y >= 0.0) {
        if (zero_yz_inflow && i == 0) {
            left_flux_y = 0.0;
        } else {
            const int im1 = yz_index(max(0, i - 1), j, Ny);
            left_flux_y = omega_y * (q[im1] + 0.5 * slope_y_old[im1]);
        }
        right_flux_y = omega_y * (q[c] + 0.5 * slope_y_old[c]);
    } else {
        left_flux_y = omega_y * (q[c] - 0.5 * slope_y_old[c]);
        if (zero_yz_inflow && i == Ny) {
            right_flux_y = 0.0;
        } else {
            const int ip1 = yz_index(min(Ny, i + 1), j, Ny);
            right_flux_y = omega_y * (q[ip1] - 0.5 * slope_y_old[ip1]);
        }
    }

    double left_flux_z;
    double right_flux_z;
    if (omega_z >= 0.0) {
        if (zero_yz_inflow && j == 0) {
            left_flux_z = 0.0;
        } else {
            const int jm1 = yz_index(i, max(0, j - 1), Ny);
            left_flux_z = omega_z * (q[jm1] + 0.5 * slope_z_old[jm1]);
        }
        right_flux_z = omega_z * (q[c] + 0.5 * slope_z_old[c]);
    } else {
        left_flux_z = omega_z * (q[c] - 0.5 * slope_z_old[c]);
        if (zero_yz_inflow && j == Nz) {
            right_flux_z = 0.0;
        } else {
            const int jp1 = yz_index(i, min(Nz, j + 1), Ny);
            right_flux_z = omega_z * (q[jp1] - 0.5 * slope_z_old[jp1]);
        }
    }

    return (right_flux_y - left_flux_y) / dy +
           (right_flux_z - left_flux_z) / dz;
}
}

__device__ __forceinline__ double muscl_paper_slope(double left, double center, double right) {
    double forward = right - center;
    if (fabs(forward) < Numerics::EPSILON) return 0.0;
    double theta = (center - left) / forward;
    double eta = max(0.0, max(min(2.0 * theta, 1.0), min(theta, 2.0)));
    return forward * eta;
}

__device__ __forceinline__ double minmod2(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return copysign(min(fabs(a), fabs(b)), a);
}

__device__ __forceinline__ double minmod3(double a, double b, double c) {
    return minmod2(a, minmod2(b, c));
}

__device__ __forceinline__ double vanleer_slope(double backward, double forward) {
    if (backward * forward <= 0.0) return 0.0;
    double denom = backward + forward;
    if (fabs(denom) < Numerics::EPSILON) return 0.0;
    return 2.0 * backward * forward / denom;
}

__device__ __forceinline__ double vanalbada_slope(double backward, double forward) {
    if (backward * forward <= 0.0) return 0.0;
    double denom = backward * backward + forward * forward;
    if (denom < Numerics::EPSILON) return 0.0;
    return backward * forward * (backward + forward) / denom;
}

__device__ __forceinline__ double transport_slope(
    double left,
    double center,
    double right,
    int limiter,
    double limiter_beta
) {
    const double backward = center - left;
    const double forward = right - center;
    const double centered = 0.5 * (right - left);
    if (limiter == 1) {
        return 0.0;
    }
    if (limiter == 2) {
        return minmod2(backward, forward);
    }
    if (limiter == 3) {
        return minmod3(2.0 * backward, centered, 2.0 * forward);
    }
    if (limiter == 4) {
        double beta = min(max(limiter_beta, 1.0), 2.0);
        return minmod3(beta * backward, centered, beta * forward);
    }
    if (limiter == 5) {
        return vanleer_slope(backward, forward);
    }
    if (limiter == 6) {
        return vanalbada_slope(backward, forward);
    }
    return muscl_paper_slope(left, center, right);
}

__device__ __forceinline__ double spatial_flux_divergence_value(
    const double* F_in,
    const double* Omend,
    int ek,
    int ang,
    int i,
    int j,
    int Ny,
    int Nz,
    int NmuNom,
    double dy,
    double dz,
    bool zero_yz_inflow,
    int transport_limiter,
    double limiter_beta
) {
    int Ny1 = Ny + 1;
    long long nyz = static_cast<long long>(Ny1) * (Nz + 1);
    long long s = static_cast<long long>(j) * Ny1 + i;
    long long base = (static_cast<long long>(ek) * nyz + s) * NmuNom + ang;

    double omega_y = Omend[2 * ang + 0];
    double omega_z = Omend[2 * ang + 1];

    double c = F_in[base];

    const int im2 = max(0, i - 2);
    const int im1 = max(0, i - 1);
    const int ip1 = min(Ny, i + 1);
    const int ip2 = min(Ny, i + 2);
    const long long plane_base = static_cast<long long>(ek) * nyz * NmuNom + ang;
    const long long y_row = static_cast<long long>(j) * Ny1;
    double ym2 = F_in[plane_base + (y_row + im2) * NmuNom];
    double ym1 = F_in[plane_base + (y_row + im1) * NmuNom];
    double yp1 = F_in[plane_base + (y_row + ip1) * NmuNom];
    double yp2 = F_in[plane_base + (y_row + ip2) * NmuNom];
    double slope_y_m1 = transport_slope(ym2, ym1, c, transport_limiter, limiter_beta);
    double slope_y_0 = transport_slope(ym1, c, yp1, transport_limiter, limiter_beta);
    double slope_y_p1 = transport_slope(c, yp1, yp2, transport_limiter, limiter_beta);

    double left_flux_y;
    double right_flux_y;
    if (omega_y >= 0.0) {
        // The paper injects only at x=0.  Thus the physical y/z inflow
        // traces are zero, while outgoing traces use the interior MUSCL
        // reconstruction.
        left_flux_y = (zero_yz_inflow && i == 0) ? 0.0
            : omega_y * (ym1 + 0.5 * slope_y_m1);
        right_flux_y = omega_y * (c + 0.5 * slope_y_0);
    } else {
        left_flux_y = omega_y * (c - 0.5 * slope_y_0);
        right_flux_y = (zero_yz_inflow && i == Ny) ? 0.0
            : omega_y * (yp1 - 0.5 * slope_y_p1);
    }

    const int jm2 = max(0, j - 2);
    const int jm1 = max(0, j - 1);
    const int jp1 = min(Nz, j + 1);
    const int jp2 = min(Nz, j + 2);
    double zm2 = F_in[plane_base + (static_cast<long long>(jm2) * Ny1 + i) * NmuNom];
    double zm1 = F_in[plane_base + (static_cast<long long>(jm1) * Ny1 + i) * NmuNom];
    double zp1 = F_in[plane_base + (static_cast<long long>(jp1) * Ny1 + i) * NmuNom];
    double zp2 = F_in[plane_base + (static_cast<long long>(jp2) * Ny1 + i) * NmuNom];
    double slope_z_m1 = transport_slope(zm2, zm1, c, transport_limiter, limiter_beta);
    double slope_z_0 = transport_slope(zm1, c, zp1, transport_limiter, limiter_beta);
    double slope_z_p1 = transport_slope(c, zp1, zp2, transport_limiter, limiter_beta);

    double left_flux_z;
    double right_flux_z;
    if (omega_z >= 0.0) {
        left_flux_z = (zero_yz_inflow && j == 0) ? 0.0
            : omega_z * (zm1 + 0.5 * slope_z_m1);
        right_flux_z = omega_z * (c + 0.5 * slope_z_0);
    } else {
        left_flux_z = omega_z * (c - 0.5 * slope_z_0);
        right_flux_z = (zero_yz_inflow && j == Nz) ? 0.0
            : omega_z * (zp1 - 0.5 * slope_z_p1);
    }

    return (right_flux_y - left_flux_y) / dy +
           (right_flux_z - left_flux_z) / dz;
}

__global__ void spatialFluxDivergencePlaneKernel(
    const double* F_in,
    double* flux_div,
    const double* Omend,
    int Ny, int Nz,
    int Ng, int NmuNom,
    double dy, double dz,
    bool zero_yz_inflow,
    int transport_limiter,
    double limiter_beta
) {
    int Ny1 = Ny + 1;
    int Nz1 = Nz + 1;
    long long nyz = static_cast<long long>(Ny1) * Nz1;
    long long yz_blocks = (nyz + blockDim.x - 1) / blockDim.x;

    long long flat_block = static_cast<long long>(blockIdx.x);
    long long plane = flat_block / yz_blocks;
    long long yz_block = flat_block - plane * yz_blocks;
    if (plane >= static_cast<long long>(Ng) * NmuNom) return;
    int ek = static_cast<int>(plane / NmuNom);
    int ang = static_cast<int>(plane - static_cast<long long>(ek) * NmuNom);
    long long s = yz_block * blockDim.x + threadIdx.x;
    if (s >= nyz) return;

    int j = static_cast<int>(s / Ny1);
    int i = static_cast<int>(s - static_cast<long long>(j) * Ny1);
    long long base = (static_cast<long long>(ek) * nyz + s) * NmuNom + ang;
    flux_div[base] = spatial_flux_divergence_value(
        F_in, Omend, ek, ang, i, j, Ny, Nz, NmuNom, dy, dz,
        zero_yz_inflow, transport_limiter, limiter_beta
    );
}

__global__ void spatialPredictorKernel(
    const double* F,
    const double* flux_div,
    double* pred,
    double dt,
    bool preserve_sign,
    long long total
) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    double value = F[idx] - dt * flux_div[idx];
    pred[idx] = preserve_sign ? value : max(value, 0.0);
}

__global__ void spatialCorrectorKernel(
    const double* F,
    const double* flux_old,
    const double* flux_pred,
    double* out,
    double dt,
    bool preserve_sign,
    long long total
) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    double value = F[idx] - 0.5 * dt * (flux_old[idx] + flux_pred[idx]);
    out[idx] = preserve_sign ? value : max(value, 0.0);
}

// Linear indexing makes adjacent CUDA lanes access adjacent angles.
__global__ void coalescedSpatialPredictKernel(
    const double* state, double* flux, double* pred, const double* omega,
    int Ny,int Nz,int nangle,double dy,double dz,double dt,
    bool zero_inflow,int limiter,double beta,bool preserve,size_t count) {
    size_t idx=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(idx>=count)return;
    int angle=idx%nangle;size_t cell=idx/nangle;
    int nyz=(Ny+1)*(Nz+1),energy=cell/nyz,spatial=cell%nyz;
    int j=spatial/(Ny+1),i=spatial%(Ny+1);
    double div=spatial_flux_divergence_value(state,omega,energy,angle,i,j,Ny,Nz,nangle,dy,dz,zero_inflow,limiter,beta);
    flux[idx]=div;
    double value=state[idx]-dt*div;
    pred[idx]=preserve?value:max(value,0.);
}
__global__ void coalescedSpatialCorrectKernel(
    double* state,const double* old_flux,const double* pred,const double* omega,
    int Ny,int Nz,int nangle,double dy,double dz,double dt,
    bool zero_inflow,int limiter,double beta,bool preserve,size_t count) {
    size_t idx=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(idx>=count)return;
    int angle=idx%nangle;size_t cell=idx/nangle;
    int nyz=(Ny+1)*(Nz+1),energy=cell/nyz,spatial=cell%nyz;
    int j=spatial/(Ny+1),i=spatial%(Ny+1);
    double div=spatial_flux_divergence_value(pred,omega,energy,angle,i,j,Ny,Nz,nangle,dy,dz,zero_inflow,limiter,beta);
    double value=state[idx]-.5*dt*(old_flux[idx]+div);
    state[idx]=preserve?value:max(value,0.);
}

void SpatialTransportSolver::solve(double* F, const double* Omend,
                                    int Ng, int NmuNom, double dt,
                                    cudaStream_t stream,
                                    bool preserve_sign) {
    solveEq18(F, Omend, Ng, NmuNom, dt, stream, preserve_sign);
}

void SpatialTransportSolver::solveEq18(double* F, const double* Omend,
                                        int Ng, int NmuNom, double dt,
                                        cudaStream_t stream,
                                        bool preserve_sign) {
    // Energy planes are independent; bound persistent predictor/flux buffers.
    if (Ng > 8) {
        const size_t plane=static_cast<size_t>(Ny+1)*(Nz+1)*NmuNom;
        for(int g=0;g<Ng;g+=8)
            solveEq18(F+g*plane, Omend, std::min(8,Ng-g), NmuNom, dt, stream, preserve_sign);
        return;
    }
    if (transport_scheme == 1) {
        solveEq18PaperCn(F, Omend, Ng, NmuNom, dt, stream, preserve_sign);
        return;
    }
    const size_t total=static_cast<size_t>(Ng)*(Ny+1)*(Nz+1)*NmuNom;
    if(d_F_pred.getSize()<total) {
        d_F_pred.allocate(total);d_flux_old.allocate(total);
    }
    const int threads=256,blocks=(total+threads-1)/threads;
    coalescedSpatialPredictKernel<<<blocks,threads,0,stream>>>(F,d_flux_old.data(),d_F_pred.data(),Omend,
        Ny,Nz,NmuNom,dy,dz,dt,zero_yz_inflow,transport_limiter,limiter_beta,preserve_sign,total);
    CUDA_CHECK(cudaGetLastError());
    coalescedSpatialCorrectKernel<<<blocks,threads,0,stream>>>(F,d_flux_old.data(),d_F_pred.data(),Omend,
        Ny,Nz,NmuNom,dy,dz,dt,zero_yz_inflow,transport_limiter,limiter_beta,preserve_sign,total);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void spatialPaperCnPlaneKernel(
    double* F,
    const double* Omend,
    int Ny,
    int Nz,
    int Ng,
    int NmuNom,
    double dy,
    double dz,
    double dt,
    bool zero_yz_inflow,
    int transport_limiter,
    double limiter_beta,
    bool preserve_sign) {
    const int Ny1 = Ny + 1;
    const int Nz1 = Nz + 1;
    const int nyz = Ny1 * Nz1;
    if (nyz > MAX_PAPER_CN_YZ_CELLS) return;

    const long long plane = static_cast<long long>(blockIdx.x);
    if (plane >= static_cast<long long>(Ng) * NmuNom) return;
    const int ek = static_cast<int>(plane / NmuNom);
    const int ang = static_cast<int>(plane - static_cast<long long>(ek) * NmuNom);
    const long long plane_base =
        static_cast<long long>(ek) * nyz * NmuNom + ang;

    double q_old[MAX_PAPER_CN_YZ_CELLS];
    double q_cur[MAX_PAPER_CN_YZ_CELLS];
    double q_next[MAX_PAPER_CN_YZ_CELLS];
    double slope_y_old[MAX_PAPER_CN_YZ_CELLS];
    double slope_z_old[MAX_PAPER_CN_YZ_CELLS];
    double div_old[MAX_PAPER_CN_YZ_CELLS];

    for (int s = 0; s < nyz; ++s) {
        q_old[s] = F[plane_base + static_cast<long long>(s) * NmuNom];
        q_cur[s] = q_old[s];
    }

    const double omega_y = Omend[2 * ang + 0];
    const double omega_z = Omend[2 * ang + 1];
    for (int j = 0; j <= Nz; ++j) {
        for (int i = 0; i <= Ny; ++i) {
            const int s = yz_index(i, j, Ny);
            slope_y_old[s] = local_transport_slope(
                q_old, i, j, Ny, Nz, true, transport_limiter, limiter_beta);
            slope_z_old[s] = local_transport_slope(
                q_old, i, j, Ny, Nz, false, transport_limiter, limiter_beta);
        }
    }
    for (int j = 0; j <= Nz; ++j) {
        for (int i = 0; i <= Ny; ++i) {
            const int s = yz_index(i, j, Ny);
            div_old[s] = cn_transport_divergence(
                q_old, slope_y_old, slope_z_old, i, j, Ny, Nz,
                omega_y, omega_z, dy, dz, zero_yz_inflow);
        }
    }

    for (int iter = 0; iter < PAPER_CN_PICARD_ITERS; ++iter) {
        for (int j = 0; j <= Nz; ++j) {
            for (int i = 0; i <= Ny; ++i) {
                const int s = yz_index(i, j, Ny);
                const double div_new = cn_transport_divergence(
                    q_cur, slope_y_old, slope_z_old, i, j, Ny, Nz,
                    omega_y, omega_z, dy, dz, zero_yz_inflow);
                double value = q_old[s] - 0.5 * dt * (div_old[s] + div_new);
                q_next[s] = preserve_sign ? value : max(value, 0.0);
            }
        }
        for (int s = 0; s < nyz; ++s) {
            q_cur[s] = q_next[s];
        }
    }

    for (int s = 0; s < nyz; ++s) {
        F[plane_base + static_cast<long long>(s) * NmuNom] = q_cur[s];
    }
}

void SpatialTransportSolver::solveEq18PaperCn(double* F, const double* Omend,
                                               int Ng, int NmuNom, double dt,
                                               cudaStream_t stream,
                                               bool preserve_sign) {
    const int cells = (Ny + 1) * (Nz + 1);
    if (cells > MAX_PAPER_CN_YZ_CELLS) {
        throw std::runtime_error(
            "paper-CN transport prototype supports at most 256 YZ cells");
    }
    const long long planes = static_cast<long long>(Ng) * NmuNom;
    spatialPaperCnPlaneKernel<<<static_cast<int>(planes), 1, 0, stream>>>(
        F, Omend, Ny, Nz, Ng, NmuNom, dy, dz, dt, zero_yz_inflow,
        transport_limiter, limiter_beta, preserve_sign);
    CUDA_CHECK(cudaGetLastError());
}
