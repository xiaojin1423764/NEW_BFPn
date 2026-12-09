#include "angle_diffusion.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void cudaCheck(cudaError_t error, const char* expression, const char* file, int line) {
    if (error == cudaSuccess) return;
    throw std::runtime_error(
        std::string("CUDA error at ") + file + ":" + std::to_string(line) +
        " for " + expression + ": " + cudaGetErrorString(error));
}

#define FM_CUDA_CHECK(call) cudaCheck((call), #call, __FILE__, __LINE__)

constexpr int kStencilWidth = 3;
constexpr int kStencilEntries = 9;
constexpr double kBreakdownTolerance = 0.0;
int next_audit_id = 0;

int nextPowerOfTwo(int value) {
    int result = 32;
    while (result < value) result <<= 1;
    return result;
}

std::array<double, 4> q1GradientU(double eta, double du) {
    return {
        -(1.0 - eta) / (2.0 * du),
        +(1.0 - eta) / (2.0 * du),
        -(1.0 + eta) / (2.0 * du),
        +(1.0 + eta) / (2.0 * du),
    };
}

std::array<double, 4> q1GradientV(double xi, double dv) {
    return {
        -(1.0 - xi) / (2.0 * dv),
        -(1.0 + xi) / (2.0 * dv),
        +(1.0 - xi) / (2.0 * dv),
        +(1.0 + xi) / (2.0 * dv),
    };
}

__device__ double warpSum(double value) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ double blockSum(double value, double* warp_sums) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int warp = threadIdx.x / warpSize;
    value = warpSum(value);
    if (lane == 0) warp_sums[warp] = value;
    __syncthreads();

    double total = 0.0;
    if (warp == 0) {
        const int warp_count = (blockDim.x + warpSize - 1) / warpSize;
        total = lane < warp_count ? warp_sums[lane] : 0.0;
        total = warpSum(total);
        if (lane == 0) warp_sums[0] = total;
    }
    __syncthreads();
    double result=warp_sums[0];
    __syncthreads();
    return result;
}

__device__ double applyDg(
    const double* values,
    const double* stencil,
    int angle,
    int nom,
    int nmu) {
    const int i = angle % nom;
    const int j = angle / nom;
    double result = 0.0;
    for (int dj = -1; dj <= 1; ++dj) {
        const int other_j = j + dj;
        if (other_j < 0 || other_j >= nmu) continue;
        for (int di = -1; di <= 1; ++di) {
            const int other_i = i + di;
            if (other_i < 0 || other_i >= nom) continue;
            const int slot = (dj + 1) * kStencilWidth + (di + 1);
            result += stencil[angle * kStencilEntries + slot] *
                      values[other_j * nom + other_i];
        }
    }
    return result;
}

__global__ void fullMetricCnPcgKernel(
    double* state,
    const double* sigma_tr,
    const double* dg_stencil,
    const double* sqrt_q,
    const double* weight,
    int nom,
    int nmu,
    int nyz,
    int plane_count,
    double dt,
    double density,
    int max_iterations,
    double relative_tolerance,
    int* failure_flag,
    unsigned int* audit_max_relative_bits,
    unsigned int* audit_max_iterations,
    unsigned int* audit_counters) {
    const int plane = blockIdx.x;
    if (plane >= plane_count) return;

    const int angle = threadIdx.x;
    const int n_angle = nom * nmu;
    const int energy = plane / nyz;
    const long long base = static_cast<long long>(plane) * n_angle;
    const double kappa = 0.25 * dt * density * sigma_tr[energy];

    extern __shared__ double storage[];
    double* x = storage;
    double* residual = x + blockDim.x;
    double* preconditioned = residual + blockDim.x;
    double* direction = preconditioned + blockDim.x;
    double* matrix_direction = direction + blockDim.x;
    __shared__ double warp_sums[32];
    __shared__ double rho;
    __shared__ double rhs_norm2;
    __shared__ double alpha;
    __shared__ double beta;
    __shared__ int done;
    __shared__ int solve_status;
    __shared__ int iteration_count;

    if (angle < n_angle) {
        x[angle] = sqrt_q[angle] * state[base + angle];
    } else {
        x[angle] = 0.0;
    }
    residual[angle] = 0.0;
    preconditioned[angle] = 0.0;
    direction[angle] = 0.0;
    matrix_direction[angle] = 0.0;
    __syncthreads();

    double rhs = 0.0;
    if (angle < n_angle) {
        const double dg_x = applyDg(x, dg_stencil, angle, nom, nmu);
        rhs = weight[angle] * x[angle] + kappa * dg_x;
        residual[angle] = 2.0 * kappa * dg_x;
        const double diagonal = weight[angle] -
                                kappa * dg_stencil[angle * kStencilEntries + 4];
        preconditioned[angle] = residual[angle] / diagonal;
        direction[angle] = preconditioned[angle];
    }

    const double initial_rho = blockSum(
        angle < n_angle ? residual[angle] * preconditioned[angle] : 0.0,
        warp_sums);
    const double initial_residual_norm2 = blockSum(
        angle < n_angle ? residual[angle] * residual[angle] : 0.0,
        warp_sums);
    const double initial_rhs_norm2 = blockSum(
        angle < n_angle ? rhs * rhs : 0.0,
        warp_sums);
    if (threadIdx.x == 0) {
        rho = initial_rho;
        rhs_norm2 = initial_rhs_norm2;
        solve_status = 0;
        iteration_count = 0;
        done = sqrt(fmax(initial_residual_norm2, 0.0)) <=
               relative_tolerance * fmax(sqrt(initial_rhs_norm2), 1.0e-30);
    }
    __syncthreads();

    for (int iteration = 0; iteration < max_iterations && !done; ++iteration) {
        if (angle < n_angle) {
            const double dg_p = applyDg(direction, dg_stencil, angle, nom, nmu);
            matrix_direction[angle] = weight[angle] * direction[angle] - kappa * dg_p;
        }
        __syncthreads();

        const double denominator = blockSum(
            angle < n_angle ? direction[angle] * matrix_direction[angle] : 0.0,
            warp_sums);
        if (threadIdx.x == 0) {
            if (!(denominator > kBreakdownTolerance) || !isfinite(denominator)) {
                atomicExch(failure_flag, 1);
                solve_status = 1;
                done = 1;
                alpha = 0.0;
            } else {
                alpha = rho / denominator;
            }
        }
        __syncthreads();
        if (done) break;

        if (angle < n_angle) {
            x[angle] += alpha * direction[angle];
            residual[angle] -= alpha * matrix_direction[angle];
        }
        const double residual_norm2 = blockSum(
            angle < n_angle ? residual[angle] * residual[angle] : 0.0,
            warp_sums);
        if (threadIdx.x == 0) {
            iteration_count = iteration + 1;
            done = sqrt(fmax(residual_norm2, 0.0)) <=
                   relative_tolerance * fmax(sqrt(rhs_norm2), 1.0e-30);
        }
        __syncthreads();
        if (done) break;

        if (angle < n_angle) {
            const double diagonal = weight[angle] -
                                    kappa * dg_stencil[angle * kStencilEntries + 4];
            preconditioned[angle] = residual[angle] / diagonal;
        }
        const double new_rho = blockSum(
            angle < n_angle ? residual[angle] * preconditioned[angle] : 0.0,
            warp_sums);
        if (threadIdx.x == 0) {
            beta = new_rho / rho;
            rho = new_rho;
        }
        __syncthreads();
        if (angle < n_angle) {
            direction[angle] = preconditioned[angle] + beta * direction[angle];
        }
        __syncthreads();

        if (iteration + 1 == max_iterations && threadIdx.x == 0) {
            atomicExch(failure_flag, 2);
            solve_status = 2;
        }
    }

    // Recompute b-Ax from the final iterate, independently of the PCG
    // recurrence residual used by the stopping test.
    __syncthreads();
    double true_residual = 0.0;
    if (angle < n_angle) {
        const double dg_x = applyDg(x, dg_stencil, angle, nom, nmu);
        true_residual = rhs - (weight[angle] * x[angle] - kappa * dg_x);
    }
    const double true_norm2 = blockSum(
        angle < n_angle ? true_residual * true_residual : 0.0,
        warp_sums);
    if (threadIdx.x == 0) {
        atomicMax(&audit_max_iterations[plane],
                  static_cast<unsigned int>(iteration_count));
        if (solve_status == 1) atomicAdd(&audit_counters[plane * 6 + 1], 1u);
        if (solve_status == 2) atomicAdd(&audit_counters[plane * 6 + 2], 1u);
        // The norm floor excludes tiny tails whose relative error can be
        // large while their absolute contribution is negligible.
        if (rhs_norm2 > 1.0e-14) {
            atomicAdd(&audit_counters[plane * 6], 1u);
            if (solve_status == 1) atomicAdd(&audit_counters[plane * 6 + 4], 1u);
            if (solve_status == 2) atomicAdd(&audit_counters[plane * 6 + 5], 1u);
            const double relative = sqrt(fmax(true_norm2, 0.0)) / sqrt(rhs_norm2);
            if (isfinite(relative)) {
                atomicMax(&audit_max_relative_bits[plane],
                          __float_as_uint(static_cast<float>(relative)));
                if (relative > 1.0e-9) {
                    atomicAdd(&audit_counters[plane * 6 + 3], 1u);
                }
            } else {
                atomicAdd(&audit_counters[plane * 6 + 3], 1u);
            }
        }
    }

    if (angle < n_angle) {
        state[base + angle] = x[angle] / sqrt_q[angle];
    }
}

// Two reductions at once, sharing barriers and warp traffic.
__device__ double2 pairSum(double2 v,double* scratch) {
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    for(int d=16;d;d>>=1){v.x+=__shfl_down_sync(0xffffffff,v.x,d);v.y+=__shfl_down_sync(0xffffffff,v.y,d);}
    if(lane==0){scratch[2*warp]=v.x;scratch[2*warp+1]=v.y;}
    __syncthreads();
    if(warp==0){
        v=lane<(blockDim.x+31)/32?make_double2(scratch[2*lane],scratch[2*lane+1]):make_double2(0.,0.);
        for(int d=16;d;d>>=1){v.x+=__shfl_down_sync(0xffffffff,v.x,d);v.y+=__shfl_down_sync(0xffffffff,v.y,d);}
        if(lane==0){scratch[0]=v.x;scratch[1]=v.y;}
    }
    __syncthreads();double2 result=make_double2(scratch[0],scratch[1]);__syncthreads();return result;
}
__device__ __forceinline__ double applySoa(const double* v,const double* stencil,int a,int nom,int nmu){
    int i=a%nom,j=a/nom,m=nom*nmu;double value=0.;
    #pragma unroll
    for(int dj=-1;dj<=1;++dj){
        if(j+dj<0||j+dj>=nmu)continue;
        #pragma unroll
        for(int di=-1;di<=1;++di){
            if(i+di<0||i+di>=nom)continue;
            value+=stencil[((dj+1)*3+di+1)*m+a]*v[a+dj*nom+di];
        }
    }
    return value;
}
__global__ __launch_bounds__(512,1) void optimizedPcgKernel(
    double* state,const double* sigma,const double* stencil,const double* sqrt_q,const double* weight,
    int nom,int nmu,int nyz,int plane_count,double dt,double density,int maxiter,double tolerance,
    int* failure,unsigned int* audit_rel,unsigned int* audit_iter,unsigned int* audit_counts){
    int plane=blockIdx.x,tid=threadIdx.x,m=nom*nmu;
    if(plane>=plane_count)return;
    const size_t base=static_cast<size_t>(plane)*m;
    double kappa=.25*dt*density*sigma[plane/nyz];
    extern __shared__ double shared[];double* x=shared;double* p=x+m;
    __shared__ double sums[64];
    __shared__ double rho,rhsnorm,alpha,beta,threshold;
    __shared__ int done,status,iters;
    double r[8]={},rhs[8]={},invdiag[8]={},ap[8]={};
    #pragma unroll
    for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m)x[a]=sqrt_q[a]*state[base+a];}
    __syncthreads();
    double rr=0.,rz=0.,bb=0.;
    #pragma unroll
    for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m){
        double dg=applySoa(x,stencil,a,nom,nmu);
        rhs[t]=weight[a]*x[a]+kappa*dg;r[t]=2.*kappa*dg;
        invdiag[t]=1./(weight[a]-kappa*stencil[4*m+a]);
        p[a]=r[t]*invdiag[t];rr+=r[t]*r[t];rz+=r[t]*p[a];bb+=rhs[t]*rhs[t];
    }}
    double2 initial=pairSum(make_double2(rr,rz),sums);
    double bnorm=blockSum(bb,sums);
    if(tid==0){rho=initial.y;rhsnorm=bnorm;threshold=tolerance*fmax(sqrt(bnorm),1e-30);
        threshold*=threshold;done=initial.x<=threshold;status=0;iters=0;}
    __syncthreads();
    for(int iteration=0;iteration<maxiter&&!done;++iteration){
        double pap=0.;
        #pragma unroll
        for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m){
            ap[t]=weight[a]*p[a]-kappa*applySoa(p,stencil,a,nom,nmu);pap+=p[a]*ap[t];
        }}
        double denominator=blockSum(pap,sums);
        if(tid==0){if(!(denominator>0.)||!isfinite(denominator)){
            atomicExch(failure,1);status=1;done=1;alpha=0.;
        }else alpha=rho/denominator;}
        __syncthreads();if(done)break;
        rr=0.;rz=0.;
        #pragma unroll
        for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m){
            x[a]+=alpha*p[a];r[t]-=alpha*ap[t];rr+=r[t]*r[t];rz+=r[t]*(r[t]*invdiag[t]);
        }}
        double2 norms=pairSum(make_double2(rr,rz),sums);
        if(tid==0){iters=iteration+1;done=norms.x<=threshold;beta=norms.y/rho;rho=norms.y;
            if(!done&&iteration+1==maxiter){atomicExch(failure,2);status=2;}}
        __syncthreads();if(done)break;
        #pragma unroll
        for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m)p[a]=r[t]*invdiag[t]+beta*p[a];}
        __syncthreads();
    }
    __syncthreads();double true2=0.;
    #pragma unroll
    for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m){
        double value=rhs[t]-(weight[a]*x[a]-kappa*applySoa(x,stencil,a,nom,nmu));true2+=value*value;
    }}
    double norm=blockSum(true2,sums);
    if(tid==0){
        atomicMax(audit_iter+plane,static_cast<unsigned int>(iters));
        if(status==1)atomicAdd(audit_counts+plane*6+1,1u);
        if(status==2)atomicAdd(audit_counts+plane*6+2,1u);
        if(rhsnorm>1e-14){
            atomicAdd(audit_counts+plane*6,1u);
            if(status==1)atomicAdd(audit_counts+plane*6+4,1u);
            if(status==2)atomicAdd(audit_counts+plane*6+5,1u);
            double relative=sqrt(fmax(norm,0.))/sqrt(rhsnorm);
            if(isfinite(relative)){
                atomicMax(audit_rel+plane,__float_as_uint(static_cast<float>(relative)));
                if(relative>1e-9)atomicAdd(audit_counts+plane*6+3,1u);
            }else atomicAdd(audit_counts+plane*6+3,1u);
        }
    }
    #pragma unroll
    for(int t=0;t<8;++t){int a=tid+t*blockDim.x;if(a<m)state[base+a]=x[a]/sqrt_q[a];}
}

__global__ void integratedAngularEnergyMomentKernel(
    const double* F,
    const double* f_F,
    const double* sigma_tr,
    const double* energy_faces,
    const double* dg_stencil,
    const double* sqrt_q,
    double* result,
    int nom,
    int nmu,
    int nyz,
    int Ny,
    int Nz,
    double dg,
    double du,
    double dv,
    double dy,
    double dz,
    double density,
    bool trapezoidal_yz) {
    const int plane = blockIdx.x;
    const int angle = threadIdx.x;
    const int n_angle = nom * nmu;
    const int energy = plane / nyz;
    const int spatial = plane % nyz;
    const long long base = static_cast<long long>(plane) * n_angle;

    extern __shared__ double storage[];
    double* chi1 = storage;
    double* chi2 = chi1 + n_angle;
    __shared__ double warp_sums[32];

    for (int j=angle;j<n_angle;j+=blockDim.x) {
        chi1[j] = sqrt_q[j]*F[base+j];
        chi2[j] = sqrt_q[j]*f_F[base+j];
    }
    __syncthreads();

    double angular_rate = 0.0;
    for (int j=angle;j<n_angle;j+=blockDim.x) {
        const double diffusion1 = applyDg(chi1, dg_stencil, j, nom, nmu);
        const double diffusion2 = applyDg(chi2, dg_stencil, j, nom, nmu);
        const double coefficient = 0.5 * density * sigma_tr[energy];
        const double energy_mid = 0.5 * (energy_faces[energy] + energy_faces[energy + 1]);
        angular_rate += coefficient *
            (energy_mid * dg * diffusion1 + dg * dg * diffusion2 / 6.0);
    }
    const double plane_rate = blockSum(angular_rate, warp_sums);
    if (threadIdx.x == 0) {
        const int iy = spatial % (Ny + 1);
        const int iz = spatial / (Ny + 1);
        double yz_weight = 1.0;
        if (trapezoidal_yz) {
            if (iy == 0 || iy == Ny) yz_weight *= 0.5;
            if (iz == 0 || iz == Nz) yz_weight *= 0.5;
        }
        const double quadrature = du * dv * dy * dz;
        atomicAdd(result, -yz_weight * quadrature * plane_rate / density);
    }
}

}  // namespace

__constant__ ProjectedAngularDeviceGeometry
    projected_angular_geometry;


__device__ double nonuniform_q_cache[4096];
__device__ double nonuniform_area_cache[4096];
__device__ double projectedQDevice(int a){return nonuniform_q_cache[a];}
__device__ double angleMeshAreaRatioDevice(int a){return nonuniform_area_cache[a];}

void uploadProjectedAngularGeometry(int nom, int nmu, double du, double dv) {
    if (nom <= 0 || nmu <= 0 || du <= 0.0 || dv <= 0.0) {
        throw std::invalid_argument("invalid projected angular geometry");
    }
    const ProjectedAngularDeviceGeometry geometry{nom, nmu, du, dv, angleMeshAlpha()};
    std::vector<double> q(nom*nmu),area(nom*nmu);
    for(int a=0;a<nom*nmu;++a){
        double u=angleMeshNode(a%nom+1,nom,du),v=angleMeshNode(a/nom+1,nmu,dv);
        q[a]=1.+u*u+v*v;area[a]=angleMeshAreaRatio(a,nom,nmu,du,dv);
    }
    FM_CUDA_CHECK(cudaMemcpyToSymbol(nonuniform_q_cache,q.data(),q.size()*sizeof(double)));
    FM_CUDA_CHECK(cudaMemcpyToSymbol(nonuniform_area_cache,area.data(),area.size()*sizeof(double)));

    FM_CUDA_CHECK(cudaMemcpyToSymbol(
        projected_angular_geometry, &geometry, sizeof(geometry)));
}

FullMetricAngularGeometry assembleFullMetricAngularGeometry(
    int nmu, int nom, double du, double dv) {
    if (nmu <= 0 || nom <= 0 || du <= 0.0 || dv <= 0.0) {
        throw std::invalid_argument("invalid angular grid");
    }
    const int n_angle = nmu * nom;
    if (n_angle > 4096) throw std::invalid_argument("optimized PCG supports at most 4096 angle nodes");

    FullMetricAngularGeometry geometry;
    geometry.nmu = nmu;
    geometry.nom = nom;
    geometry.du = du;
    geometry.dv = dv;
    geometry.dg_stencil.assign(static_cast<size_t>(n_angle) * kStencilEntries, 0.0);
    geometry.sqrt_q.resize(n_angle);
    geometry.weight.resize(n_angle);

    const double u_min = -0.5 * (nom + 1) * du;
    const double v_min = -0.5 * (nmu + 1) * dv;
    const double gauss[2] = {-1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)};
    const int local_i[4] = {0, 1, 0, 1};
    const int local_j[4] = {0, 0, 1, 1};

    for (int j = 0; j < nmu; ++j) {
        const double v = angleMeshNode(j+1,nmu,dv);
        for (int i = 0; i < nom; ++i) {
            const double u = angleMeshNode(i+1,nom,du);
            const double q = 1.0 + u * u + v * v;
            geometry.sqrt_q[j * nom + i] = std::sqrt(q);
            geometry.weight[j * nom + i] = angleMeshAreaRatio(j*nom+i,nom,nmu,du,dv) / (q * q);
        }
    }

    for (int cell_j = 0; cell_j <= nmu; ++cell_j) {
        for (int cell_i = 0; cell_i <= nom; ++cell_i) {
            const double cell_du=angleMeshNode(cell_i+1,nom,du)-angleMeshNode(cell_i,nom,du);
            const double cell_dv=angleMeshNode(cell_j+1,nmu,dv)-angleMeshNode(cell_j,nmu,dv);
            double element[4][4] = {};
            for (double xi : gauss) {
                const auto grad_v = q1GradientV(xi, cell_dv);
                for (double eta : gauss) {
                    const auto grad_u = q1GradientU(eta, cell_du);
                    const double u = angleMeshNode(cell_i,nom,du) + 0.5*(xi+1.)*cell_du;
                    const double v = angleMeshNode(cell_j,nmu,dv) + 0.5*(eta+1.)*cell_dv;
                    const double q = 1.0 + u * u + v * v;
                    const double inv_sqrt_q = 1.0 / std::sqrt(q);
                    const double g11 = (1.0 + u * u) * inv_sqrt_q;
                    const double g12 = u * v * inv_sqrt_q;
                    const double g22 = (1.0 + v * v) * inv_sqrt_q;
                    const double det_jacobian = 0.25 * cell_du * cell_dv;
                    for (int a = 0; a < 4; ++a) {
                        for (int b = 0; b < 4; ++b) {
                            element[a][b] += det_jacobian * (
                                grad_u[a] * g11 * grad_u[b] +
                                grad_u[a] * g12 * grad_v[b] +
                                grad_v[a] * g12 * grad_u[b] +
                                grad_v[a] * g22 * grad_v[b]);
                        }
                    }
                }
            }

            for (int a = 0; a < 4; ++a) {
                const int node_i = cell_i + local_i[a];
                const int node_j = cell_j + local_j[a];
                if (node_i < 1 || node_i > nom || node_j < 1 || node_j > nmu) continue;
                const int row_i = node_i - 1;
                const int row_j = node_j - 1;
                const int row = row_j * nom + row_i;
                for (int b = 0; b < 4; ++b) {
                    const int other_i = cell_i + local_i[b];
                    const int other_j = cell_j + local_j[b];
                    if (other_i < 1 || other_i > nom ||
                        other_j < 1 || other_j > nmu) continue;
                    const int di = (other_i - 1) - row_i;
                    const int dj = (other_j - 1) - row_j;
                    const int slot = (dj + 1) * kStencilWidth + (di + 1);
                    geometry.dg_stencil[row * kStencilEntries + slot] +=
                        -element[a][b] / (du * dv);
                }
            }
        }
    }
    return geometry;
}

AngleDiffusionSolver::AngleDiffusionSolver(int nmu, int nom, cublasHandle_t)
    : Nmu(nmu),
      Nom(nom),
      n_angle(nmu * nom),
      threads_per_plane(n_angle<=256 ? 128 : (n_angle<=1024 ? 256 : 512)),
      max_iterations(200),
      relative_tolerance(1.0e-10),
      cached_du(0.0),
      cached_dv(0.0),
      cached_density(1.0),
      geometry_ready(false),
      d_dg_stencil(nullptr),
      d_sqrt_q(nullptr),
      d_weight(nullptr),
      d_failure(nullptr),
      d_energy_moment(nullptr),
      d_audit_max_relative_bits(nullptr),
      d_audit_max_iterations(nullptr),
      d_audit_counters(nullptr),
      audit_plane_count(0),
      audit_nyz(0),
      audit_id(next_audit_id++) {
    if (n_angle > 4096) throw std::invalid_argument("optimized PCG supports at most 4096 angle nodes");
}

AngleDiffusionSolver::~AngleDiffusionSolver() {
    if (audit_plane_count > 0) {
        std::vector<unsigned int> max_bits(audit_plane_count);
        std::vector<unsigned int> iterations(audit_plane_count);
        std::vector<unsigned int> counts(static_cast<size_t>(audit_plane_count) * 6);
        FM_CUDA_CHECK(cudaMemcpy(max_bits.data(), d_audit_max_relative_bits,
                    max_bits.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        FM_CUDA_CHECK(cudaMemcpy(iterations.data(), d_audit_max_iterations,
                    iterations.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        FM_CUDA_CHECK(cudaMemcpy(counts.data(), d_audit_counters,
                    counts.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
        unsigned long long active = 0, breakdown = 0, maxiter = 0, over_tolerance = 0;
        unsigned long long significant_breakdown = 0, significant_maxiter = 0;
        unsigned int worst_bits = 0, worst_iter = 0;
        int worst_plane = -1;
        unsigned long long bin_active[6] = {}, bin_breakdown[6] = {}, bin_over[6] = {};
        unsigned int bin_worst_bits[6] = {};
        const int edges[7] = {0, 20, 100, 300, 400, 470, 500};
        for (int plane = 0; plane < audit_plane_count; ++plane) {
            const int energy = plane / audit_nyz;
            int bin = 0;
            while (bin < 5 && energy >= edges[bin + 1]) ++bin;
            active += counts[plane * 6];
            breakdown += counts[plane * 6 + 1];
            maxiter += counts[plane * 6 + 2];
            over_tolerance += counts[plane * 6 + 3];
            significant_breakdown += counts[plane * 6 + 4];
            significant_maxiter += counts[plane * 6 + 5];
            bin_active[bin] += counts[plane * 6];
            bin_breakdown[bin] += counts[plane * 6 + 4];
            bin_over[bin] += counts[plane * 6 + 3];
            bin_worst_bits[bin] = std::max(bin_worst_bits[bin], max_bits[plane]);
            if (max_bits[plane] > worst_bits) {
                worst_bits = max_bits[plane];
                worst_plane = plane;
            }
            worst_iter = std::max(worst_iter, iterations[plane]);
        }
        float worst_relative = 0.0f;
        std::memcpy(&worst_relative, &worst_bits, sizeof(float));
        std::fprintf(stderr,
            "PCG_AUDIT id=%d grid=%dx%d significant_rhs_calls=%llu "
            "max_true_rel=%.9g worst_energy=%d worst_spatial=%d "
            "over_1e-9=%llu breakdown=%llu maxiter_failure=%llu "
            "significant_breakdown=%llu significant_maxiter=%llu max_iterations_used=%u\n",
            audit_id, Nom, Nmu, active, worst_relative,
            worst_plane < 0 ? -1 : worst_plane / audit_nyz,
            worst_plane < 0 ? -1 : worst_plane % audit_nyz,
            over_tolerance, breakdown, maxiter,
            significant_breakdown, significant_maxiter, worst_iter);
        for (int bin = 0; bin < 6; ++bin) {
            float bin_max = 0.0f;
            std::memcpy(&bin_max, &bin_worst_bits[bin], sizeof(float));
            std::fprintf(stderr,
                "PCG_AUDIT_BIN id=%d energy_groups=%d-%d active=%llu "
                "significant_breakdown=%llu over_1e-9=%llu max_true_rel=%.9g\n",
                audit_id, edges[bin], edges[bin + 1] - 1,
                bin_active[bin], bin_breakdown[bin], bin_over[bin], bin_max);
        }
    }
    release();
}

void AngleDiffusionSolver::release() {
    if (d_stencil_soa) cudaFree(d_stencil_soa);
    d_stencil_soa=nullptr;
    if (d_dg_stencil) cudaFree(d_dg_stencil);
    if (d_sqrt_q) cudaFree(d_sqrt_q);
    if (d_weight) cudaFree(d_weight);
    if (d_failure) cudaFree(d_failure);
    if (d_energy_moment) cudaFree(d_energy_moment);
    if (d_audit_max_relative_bits) cudaFree(d_audit_max_relative_bits);
    if (d_audit_max_iterations) cudaFree(d_audit_max_iterations);
    if (d_audit_counters) cudaFree(d_audit_counters);
    d_dg_stencil = nullptr;
    d_sqrt_q = nullptr;
    d_weight = nullptr;
    d_failure = nullptr;
    d_energy_moment = nullptr;
    d_audit_max_relative_bits = nullptr;
    d_audit_max_iterations = nullptr;
    d_audit_counters = nullptr;
    audit_plane_count = 0;
    audit_nyz = 0;
    geometry_ready = false;
}

void AngleDiffusionSolver::setPcgParameters(
    int requested_max_iterations, double requested_relative_tolerance) {
    if (requested_max_iterations <= 0 || requested_relative_tolerance <= 0.0) {
        throw std::invalid_argument("invalid PCG parameters");
    }
    max_iterations = requested_max_iterations;
    relative_tolerance = requested_relative_tolerance;
}

int AngleDiffusionSolver::convergenceStatus(cudaStream_t stream) const {
    if (!d_failure) return 1;
    int status = 0;
    FM_CUDA_CHECK(cudaStreamSynchronize(stream));
    FM_CUDA_CHECK(cudaMemcpy(&status, d_failure, sizeof(int), cudaMemcpyDeviceToHost));
    return status;
}

void AngleDiffusionSolver::initializeDiffusionFactor(
    const double*, double du, double dv, double, double density) {
    release();
    uploadProjectedAngularGeometry(Nom, Nmu, du, dv);
    const auto geometry = assembleFullMetricAngularGeometry(Nmu, Nom, du, dv);
    std::vector<double> soa(n_angle*9);
    for(int a=0;a<n_angle;++a)for(int slot=0;slot<9;++slot)
        soa[slot*n_angle+a]=geometry.dg_stencil[a*9+slot];
    FM_CUDA_CHECK(cudaMalloc(&d_stencil_soa,soa.size()*sizeof(double)));
    FM_CUDA_CHECK(cudaMemcpy(d_stencil_soa,soa.data(),soa.size()*sizeof(double),cudaMemcpyHostToDevice));
    cached_du = du;
    cached_dv = dv;
    cached_density = density;

    FM_CUDA_CHECK(cudaMalloc(&d_dg_stencil,
                             geometry.dg_stencil.size() * sizeof(double)));
    FM_CUDA_CHECK(cudaMalloc(&d_sqrt_q, geometry.sqrt_q.size() * sizeof(double)));
    FM_CUDA_CHECK(cudaMalloc(&d_weight, geometry.weight.size() * sizeof(double)));
    FM_CUDA_CHECK(cudaMalloc(&d_failure, sizeof(int)));
    FM_CUDA_CHECK(cudaMalloc(&d_energy_moment, sizeof(double)));
    FM_CUDA_CHECK(cudaMemcpy(d_dg_stencil, geometry.dg_stencil.data(),
                             geometry.dg_stencil.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
    FM_CUDA_CHECK(cudaMemcpy(d_sqrt_q, geometry.sqrt_q.data(),
                             geometry.sqrt_q.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
    FM_CUDA_CHECK(cudaMemcpy(d_weight, geometry.weight.data(),
                             geometry.weight.size() * sizeof(double),
                             cudaMemcpyHostToDevice));
    geometry_ready = true;
}

double AngleDiffusionSolver::computeIntegratedAngularEnergyMoment(
    const double* F,
    const double* f_F,
    const double* sigma_tr,
    const double* energy_faces,
    int nyz,
    int Ng,
    int Ny,
    int Nz,
    double dg,
    double dy,
    double dz,
    double density,
    bool trapezoidal_yz,
    cudaStream_t stream) {
    if (!geometry_ready) {
        throw std::runtime_error("initializeDiffusionFactor must be called first");
    }
    if (!F || !f_F || !sigma_tr || !energy_faces || !d_energy_moment ||
        nyz <= 0 || Ng <= 0 || Ny < 0 || Nz < 0 || dg <= 0.0 ||
        dy <= 0.0 || dz <= 0.0 || density <= 0.0) {
        throw std::invalid_argument("invalid angular energy-moment arguments");
    }
    FM_CUDA_CHECK(cudaMemsetAsync(d_energy_moment, 0, sizeof(double), stream));
    const int plane_count = Ng * nyz;
    const size_t shared_bytes =
        static_cast<size_t>(2) * n_angle * sizeof(double);
    if(shared_bytes>48000){
        FM_CUDA_CHECK(cudaFuncSetAttribute(integratedAngularEnergyMomentKernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    }
    integratedAngularEnergyMomentKernel<<<
        plane_count, threads_per_plane, shared_bytes, stream>>>(
        F, f_F, sigma_tr, energy_faces, d_dg_stencil, d_sqrt_q,
        d_energy_moment, Nom, Nmu, nyz, Ny, Nz, dg, cached_du, cached_dv,
        dy, dz, density, trapezoidal_yz);
    FM_CUDA_CHECK(cudaGetLastError());
    double value = 0.0;
    FM_CUDA_CHECK(cudaMemcpyAsync(
        &value, d_energy_moment, sizeof(double), cudaMemcpyDeviceToHost, stream));
    FM_CUDA_CHECK(cudaStreamSynchronize(stream));
    return value;
}

void AngleDiffusionSolver::solve(
    double* F, const double* sig_trg, int nyz, int Ng,
    double dt, double density, cudaStream_t stream) {
    solveEq19(F, sig_trg, nyz, Ng, dt, density, stream);
}

void AngleDiffusionSolver::solveEq19(
    double* F, const double* sig_trg, int nyz, int Ng,
    double dt, double density, cudaStream_t stream) {
    static thread_local bool inside=false;
    if(!inside){
        const char* value=std::getenv("BFPN_ANGLE_AUDIT_SUBSTEPS");
        const int count=value?std::atoi(value):1;
        if(count>1){inside=true;for(int i=0;i<count;++i)solveEq19(F,sig_trg,nyz,Ng,dt/count,density,stream);inside=false;return;}
    }

    if (!geometry_ready) {
        throw std::runtime_error("initializeDiffusionFactor must be called first");
    }
    if (!F || !sig_trg || nyz <= 0 || Ng <= 0 || dt <= 0.0 || density <= 0.0) {
        throw std::invalid_argument("invalid full-metric angle solve arguments");
    }
    const int plane_count = Ng * nyz;
    if (audit_plane_count == 0) {
        audit_plane_count = plane_count;
        audit_nyz = nyz;
        FM_CUDA_CHECK(cudaMalloc(&d_audit_max_relative_bits,
                                 plane_count * sizeof(unsigned int)));
        FM_CUDA_CHECK(cudaMalloc(&d_audit_max_iterations,
                                 plane_count * sizeof(unsigned int)));
        FM_CUDA_CHECK(cudaMalloc(&d_audit_counters,
                                 static_cast<size_t>(plane_count) * 6 * sizeof(unsigned int)));
        FM_CUDA_CHECK(cudaMemsetAsync(d_audit_max_relative_bits, 0,
                                     plane_count * sizeof(unsigned int), stream));
        FM_CUDA_CHECK(cudaMemsetAsync(d_audit_max_iterations, 0,
                                     plane_count * sizeof(unsigned int), stream));
        FM_CUDA_CHECK(cudaMemsetAsync(d_audit_counters, 0,
                                     static_cast<size_t>(plane_count) * 6 * sizeof(unsigned int),
                                     stream));
    } else if (audit_plane_count != plane_count) {
        throw std::runtime_error("PCG audit plane count changed");
    }
    FM_CUDA_CHECK(cudaMemsetAsync(d_failure, 0, sizeof(int), stream));
    const bool reference=std::getenv("BFPN_PCG_REFERENCE")!=nullptr;
    if(reference) {
        if(n_angle>1024) throw std::runtime_error("reference PCG limited to 1024 nodes");
        const int threads=nextPowerOfTwo(n_angle);
        fullMetricCnPcgKernel<<<plane_count,threads,5*threads*sizeof(double),stream>>>(
            F,sig_trg,d_dg_stencil,d_sqrt_q,d_weight,Nom,Nmu,nyz,plane_count,dt,density,
            max_iterations,relative_tolerance,d_failure,
            d_audit_max_relative_bits,d_audit_max_iterations,d_audit_counters);
    } else {
        if(2*n_angle*sizeof(double)>48000){
            FM_CUDA_CHECK(cudaFuncSetAttribute(optimizedPcgKernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,2*n_angle*sizeof(double)));
        }
        optimizedPcgKernel<<<plane_count,threads_per_plane,2*n_angle*sizeof(double),stream>>>(
            F,sig_trg,d_stencil_soa,d_sqrt_q,d_weight,Nom,Nmu,nyz,plane_count,dt,density,
            max_iterations,relative_tolerance,d_failure,
            d_audit_max_relative_bits,d_audit_max_iterations,d_audit_counters);
    }
    FM_CUDA_CHECK(cudaGetLastError());
}

void AngleDiffusionSolver::solveBatch(
    double* F, const double* sig_trg, int nyz, int Ng,
    double dt, int, cudaStream_t stream) {
    solveEq19(F, sig_trg, nyz, Ng, dt, cached_density, stream);
}
