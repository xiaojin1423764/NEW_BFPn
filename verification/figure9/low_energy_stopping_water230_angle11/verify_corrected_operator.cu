
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "projected_weights.cuh"
namespace Numerics { constexpr double EPSILON=1e-30; }
struct EnergyVec2 { double x,y; };
__device__ double projectedQDevice(int angle) {
    return projectedQ(angle,11,11,2./12,2./12);
}
#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err)); } while(0)
__device__ __managed__ double auditStoppingDelta[1000];
__host__ __device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(
    int g, int Ng,
    const EnergyVec2& lo, const EnergyVec2& cur, const EnergyVec2& hi,
    const double* S_s, const double* sigma_c, const double* T_c,
    double dg, double density, bool t_weighted_penalty, bool include_t_terms,
    bool include_loss_terms, bool t_noflux_boundary,
    double projected_scale = 1.0) {
    density *= projected_scale;
    const double inv_h = 1.0 / max(dg, Numerics::EPSILON);
    const double inv_h2 = inv_h * inv_h;
    const double S_lo = max(S_s[g], 0.0);
    const double S_hi = max(S_s[g + 1], 0.0);
    const double sig = include_loss_terms
        ? max(sigma_c[g], 0.0) * projected_scale : 0.0;
    const double T_g = include_t_terms ? max(T_c[g], 0.0) : 0.0;
    const double T_lo = (include_t_terms && g > 0)
        ? max(T_c[g - 1], 0.0)
        : ((include_t_terms && t_noflux_boundary) ? T_g : 0.0);
    const double T_hi = (include_t_terms && g + 1 < Ng)
        ? max(T_c[g + 1], 0.0)
        : ((include_t_terms && t_noflux_boundary) ? T_g : 0.0);

    const double up = hi.x - hi.y;
    const double here = cur.x - cur.y;
    EnergyVec2 out;
    out.x = density * S_hi * inv_h * up
          - density * S_lo * inv_h * here - sig * cur.x;
    // At the low-energy face phi_g^2=-1, so the weak form gives plus signs
    // below. The printed second row of Eq. (15) shows minus signs instead.
    out.y = 3.0 * density * S_hi * inv_h * up
          + 3.0 * density * S_lo * inv_h * here
          - 3.0 * density * (S_hi + S_lo) * inv_h * cur.x
          - density * (S_hi - S_lo) * inv_h * cur.y - sig * cur.y;

    out.y -= 6.0*density*inv_h2*(auditStoppingDelta[2*g]*cur.x + auditStoppingDelta[2*g+1]*cur.y);

    // The second term in Eq. (17): d_E((d_E T) psi).
    const double dT_hi = 0.5 * density * (T_hi - T_g) * inv_h2;
    const double dT_lo = 0.5 * density * (T_g - T_lo) * inv_h2;
    out.x += dT_hi * up - dT_lo * here;
    out.y += 3.0 * dT_hi * up + 3.0 * dT_lo * here
           - 1.5 * density * (T_hi - T_lo) * inv_h2 * cur.x;

    if (!include_t_terms) return out; // audit-only: suppress residual unweighted SIPG penalty

    // SIPG Q1/Q2 for d_E(T d_E psi), alpha=2 for the linear DG basis.
    // T_c stores group centres followed by exact group-face values; the
    // volume integral uses the average of the linear cell representation.
    constexpr double alpha = 2.0;
    const double T_face_lo = include_t_terms ? max(T_c[Ng + g], 0.0) : 0.0;
    const double T_face_hi = include_t_terms ? max(T_c[Ng + g + 1], 0.0) : 0.0;
    const double T_cell_avg = 0.5 * (T_face_lo + T_face_hi);
    const bool t_noflux_lo = include_t_terms && t_noflux_boundary && g == 0;
    const bool t_noflux_hi = include_t_terms && t_noflux_boundary && g + 1 == Ng;
    const double jump_lo = t_noflux_lo ? 0.0 : lo.x + lo.y - cur.x + cur.y;
    const double jump_hi = t_noflux_hi ? 0.0 : cur.x + cur.y - hi.x + hi.y;
    const double avg_grad_lo = t_noflux_lo ? 0.0 : T_face_lo * (lo.y + cur.y) * inv_h;
    const double avg_grad_hi = t_noflux_hi ? 0.0 : T_face_hi * (cur.y + hi.y) * inv_h;

    const double penalty_q1 = t_weighted_penalty
        ? alpha * (T_face_hi * jump_hi - T_face_lo * jump_lo) * inv_h2
        : alpha * (jump_hi - jump_lo) * inv_h;
    const double penalty_q2 = t_weighted_penalty
        ? 3.0 * alpha * (T_face_hi * jump_hi + T_face_lo * jump_lo) * inv_h2
        : 3.0 * alpha * (jump_hi + jump_lo) * inv_h;

    const double Q1 = (avg_grad_hi - avg_grad_lo) * inv_h - penalty_q1;
    const double Q2 = 3.0 * (avg_grad_hi + avg_grad_lo) * inv_h
                    // The test basis exists only in cell g, so its face
                    // derivative enters the average with a factor one half.
                    + 3.0 * (T_face_hi * jump_hi
                           + T_face_lo * jump_lo) * inv_h2
                    - 12.0 * T_cell_avg * cur.y * inv_h2
                    - penalty_q2;
    out.x += 0.5 * density * Q1;
    out.y += 0.5 * density * Q2;
    return out;
}
__global__ void strictEnergyDepositionLaneKernel(
    const double* F,
    const double* f_F,
    const double* source_term,
    const double* primary_F_for_loss,
    const double* primary_f_F_for_loss,
    const double* primary_sigma_c_for_loss,
    const double* S_s,
    const double* sigma_c,
    const double* T_c,
    const double* en,
    double* block_sums,
    int Ng,
    int lanes,
    int lane_start,
    int nyz,
    int NmuNom,
    int Ny,
    int Nz,
    double dg,
    double density,
    double quadrature_weight,
    bool trapezoidal_yz,
    bool subtract_source_energy,
    bool add_source_energy,
    bool reverse_source_energy,
    bool slope_only,
    bool t_weighted_penalty,
    bool include_t_terms,
    bool include_loss_terms,
    bool t_noflux_boundary,
    const double* loss_dose_fraction,
    const double* loss_deposit_energy,
    size_t total
) {
    extern __shared__ double shared[];
    unsigned int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x * 2;
    const EnergyVec2 zero{0.0, 0.0};

    double sum = 0.0;
    while (idx < total) {
        for (int pass = 0; pass < 2; ++pass) {
            size_t cur_idx = idx + static_cast<size_t>(pass) * blockDim.x;
            if (cur_idx >= total) continue;

            int g = static_cast<int>(cur_idx / lanes);
            int lane = static_cast<int>(cur_idx % lanes);
            auto state = [&](int group) -> EnergyVec2 {
                if (group < 0 || group >= Ng) return zero;
                size_t state_idx = static_cast<size_t>(group) * lanes + lane;
                return {F[state_idx], f_F[state_idx]};
            };
            EnergyVec2 op = applyStrictEnergyOperator(
                g, Ng, state(g - 1), state(g), state(g + 1),
                S_s, sigma_c, T_c, dg, density, t_weighted_penalty,
                include_t_terms, include_loss_terms, t_noflux_boundary,
                projectedSqrtQ((lane_start + lane) % NmuNom));
            EnergyVec2 dose_op = op;
            const double f_loss = loss_dose_fraction[g];
            EnergyVec2 op_no_loss{};
            bool split_loss = include_loss_terms &&
                              (f_loss != 1.0 || loss_deposit_energy);
            if (split_loss) {
                op_no_loss = applyStrictEnergyOperator(
                    g, Ng, state(g - 1), state(g), state(g + 1),
                    S_s, sigma_c, T_c, dg, density, t_weighted_penalty,
                    include_t_terms, false, t_noflux_boundary,
                    projectedSqrtQ((lane_start + lane) % NmuNom));
            }
            if (include_loss_terms && f_loss != 1.0) {
                dose_op.x = op_no_loss.x + f_loss * (op.x - op_no_loss.x);
                dose_op.y = op_no_loss.y + f_loss * (op.y - op_no_loss.y);
            }
            if (slope_only) {
                op.x = 0.0;
                dose_op.x = 0.0;
                op_no_loss.x = 0.0;
            }

            double E_mid = 0.5 * (en[g] + en[g + 1]);
            double energy_rate = 0.0;
            if (include_loss_terms && loss_deposit_energy) {
                const double E_loss = loss_deposit_energy[g];
                const EnergyVec2 loss_op{
                    f_loss * (op.x - op_no_loss.x),
                    f_loss * (op.y - op_no_loss.y)
                };
                energy_rate = E_mid * op_no_loss.x * dg
                            + op_no_loss.y * dg * dg / 6.0
                            + E_loss * loss_op.x * dg
                            + loss_op.y * dg * dg / 6.0;
            } else {
                energy_rate = E_mid * dose_op.x * dg
                            + dose_op.y * dg * dg / 6.0;
            }
            if (source_term && subtract_source_energy) {
                energy_rate += E_mid * source_term[cur_idx] * dg;
            }
            // The revised third-part functional uses a positive source-energy
            // integral in the secondary IDD functional.
            if (source_term && add_source_energy) {
                const double source_rate = E_mid * source_term[cur_idx] * dg;
                energy_rate += reverse_source_energy ? -source_rate : source_rate;
            }
            if (primary_F_for_loss) {
                const double sig = max(primary_sigma_c_for_loss[g], 0.0)
                    * projectedSqrtQ((lane_start + lane) % NmuNom);
                const double primary_loss_rate =
                    E_mid * sig * primary_F_for_loss[cur_idx] * dg
                    + sig * primary_f_F_for_loss[cur_idx] * dg * dg / 6.0;
                // All report formulas add back the primary catastrophic-loss
                // integral omitted from primary IDD.  Eq.13 changes only the
                // sign of the secondary source-energy term above.
                energy_rate -= primary_loss_rate;
            }

            int global_lane = lane_start + lane;
            int spatial = (global_lane / NmuNom) % nyz;
            int iy = spatial % (Ny + 1);
            int iz = spatial / (Ny + 1);
            double yz_weight = 1.0;
            if (trapezoidal_yz) {
                if (iy == 0 || iy == Ny) yz_weight *= 0.5;
                if (iz == 0 || iz == Nz) yz_weight *= 0.5;
            }
            const int angle_weight_index = global_lane % NmuNom;
            sum -= yz_weight * projectedQMinusThreeHalves(angle_weight_index) * energy_rate / density;
        }
        idx += stride;
    }

    shared[tid] = sum;
    __syncthreads();
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    if (tid == 0) {
        block_sums[blockIdx.x] = shared[0] * quadrature_weight;
    }
}
template<class T> T* device(const std::vector<T>& a) {
    T* p; CHECK(cudaMalloc(&p,a.size()*sizeof(T)));
    CHECK(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice)); return p;
}
int main(int argc,char**argv) {
    const int n=500,na=121,ny=2,nz=2,lanes=9*na;
    const double h=259./n,emin=1.,rho=1.37,du=2./12,dv=du,dy=.3,dz=.4;
    std::vector<double>S(n+1),sigma(n,0.),T(2*n+1,0.),en(n+1),ones(n,1.);
    std::ifstream in(argv[1],std::ios::binary); in.read((char*)S.data(),S.size()*sizeof(double));
    if(!in)throw std::runtime_error("Cannot read stopping faces");
    std::ifstream din(argv[2],std::ios::binary);din.read((char*)auditStoppingDelta,1000*sizeof(double));if(!din)throw std::runtime_error("Cannot read delta");
    for(int g=0;g<=n;++g)en[g]=emin+g*h;
    auto ds=device(S),dsig=device(sigma),dt=device(T),de=device(en),dones=device(ones);
    const int total=n*lanes,blocks=(total+511)/512;
    std::vector<double>parts(blocks); auto dp=device(parts);
    std::cout << "case,local_weak_scaled_error,gpu_moment,independent_volume,independent_cutoff,global_scaled_error\n";
    for(int test=0;test<4;++test){
        std::vector<double>F(total),f(total);
        long double volume=0,cutoff=0,weak_error=0;
        for(int lane=0;lane<lanes;++lane){
            int a=lane%na,sp=lane/na,iy=sp%3,iz=sp/3;
            double q=projectedQ(a,11,11,du,dv),scale=std::sqrt(q);
            double weight=(iy==0||iy==2?.5:1.)*(iz==0||iz==2?.5:1.)*du*dv*dy*dz/(q*std::sqrt(q));
            for(int g=0;g<n;++g){
                double E=emin+(g+.5)*h;
                double amp=test==0?std::exp(-std::pow((E-2.)/1.5,2)):
                           test==1?std::exp(-std::pow((E-100.)/12.,2)):
                           test==2?1.:std::pow(10.,-10.*((lane+g)%7));
                double v=amp*(test>=2?std::sin(1.31*g+.27*lane):1.+.2*std::cos(.27*lane));
                double slope=amp*(test>=2?.8*std::cos(.87*g+.13*lane):.15*std::sin(.5*g+.13*lane));
                F[g*lanes+lane]=v; f[g*lanes+lane]=slope;
                // Independent two-point Gauss integral, exact for S_h*psi_h.
                const long double z=1.L/std::sqrt(3.L);
                long double cell=0;
                for(long double xi:{-z,z}){
                    long double sv=((1-xi)*S[g]+(1+xi)*S[g+1])/2;
                    cell+=h/2*sv*(v+slope*xi);
                }
                cell+=auditStoppingDelta[2*g]*v+auditStoppingDelta[2*g+1]*slope;
                volume+=weight*scale*cell;
                if(g==0)cutoff+=weight*scale*emin*S[0]*(v-slope);
            }
            for(int g=0;g<n;++g){
                auto state=[&](int j)->EnergyVec2{
                    return j<0||j>=n?EnergyVec2{0,0}:EnergyVec2{F[j*lanes+lane],f[j*lanes+lane]};};
                auto lo=state(g-1),cur=state(g),hi=state(g+1);
                auto op=applyStrictEnergyOperator(g,n,lo,cur,hi,S.data(),sigma.data(),T.data(),h,rho,true,false,false,false,scale);
                long double cell=0,z=1.L/std::sqrt(3.L);
                for(long double xi:{-z,z})
                    cell+=h/2*((1-xi)*S[g]+(1+xi)*S[g+1])/2*(cur.x+cur.y*xi);
                long double left=S[g]*(cur.x-cur.y),right=S[g+1]*(hi.x-hi.y);
                long double expected0=rho*scale*(right-left)/h;
                cell+=auditStoppingDelta[2*g]*cur.x+auditStoppingDelta[2*g+1]*cur.y;
                long double expected1=3*rho*scale/h*(right+left-2*cell/h);
                weak_error=std::max(weak_error,std::abs(op.x-expected0)/(1+std::abs(expected0)));
                weak_error=std::max(weak_error,std::abs(op.y-expected1)/(1+std::abs(expected1)));
            }
        }
        auto df=device(F),df2=device(f);
        strictEnergyDepositionLaneKernel<<<blocks,256,256*sizeof(double)>>>(
            df,df2,nullptr,nullptr,nullptr,nullptr,ds,dsig,dt,de,dp,n,lanes,0,9,na,ny,nz,
            h,rho,du*dv*dy*dz,true,false,false,false,false,true,false,false,false,dones,nullptr,total);
        CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(parts.data(),dp,parts.size()*sizeof(double),cudaMemcpyDeviceToHost));
        long double score=0;for(double p:parts)score+=p;
        long double error=std::abs(score-volume-cutoff)/(1+std::abs(volume+cutoff));
        std::cout<<test<<","<<std::setprecision(17)<<(double)weak_error<<","<<(double)score<<","<<(double)volume<<","<<(double)cutoff<<","<<(double)error<<"\n";
        if(weak_error>1e-10||error>1e-10)return 2;
        CHECK(cudaFree(df));CHECK(cudaFree(df2));
    }
    CHECK(cudaFree(ds));CHECK(cudaFree(dsig));CHECK(cudaFree(dt));CHECK(cudaFree(de));CHECK(cudaFree(dones));CHECK(cudaFree(dp));
}
