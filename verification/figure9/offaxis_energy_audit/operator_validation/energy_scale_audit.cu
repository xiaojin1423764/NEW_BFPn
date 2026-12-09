
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "projected_weights.cuh"
namespace Numerics { constexpr double EPSILON=1e-30; }
struct EnergyVec2 {double x,y;};
struct EnergyMat2 {double a00,a01,a10,a11;};
__constant__ int audit_nom,audit_nmu;
__constant__ double audit_du,audit_dv;
__device__ double projectedQDevice(int a){return projectedQ(a,audit_nom,audit_nmu,audit_du,audit_dv);}
__host__ __device__ __forceinline__ EnergyVec2 energyMatVec(const EnergyMat2& a,
                                                    const EnergyVec2& x) {
    return {a.a00 * x.x + a.a01 * x.y,
            a.a10 * x.x + a.a11 * x.y};
}

__host__ __device__ __forceinline__ EnergyMat2 energyMatMul(const EnergyMat2& a,
                                                    const EnergyMat2& b) {
    return {
        a.a00 * b.a00 + a.a01 * b.a10,
        a.a00 * b.a01 + a.a01 * b.a11,
        a.a10 * b.a00 + a.a11 * b.a10,
        a.a10 * b.a01 + a.a11 * b.a11
    };
}

__host__ __device__ __forceinline__ EnergyMat2 energyMatInv(const EnergyMat2& a) {
    double det = a.a00 * a.a11 - a.a01 * a.a10;
    if (fabs(det) < Numerics::EPSILON) {
        det = copysign(Numerics::EPSILON, det == 0.0 ? 1.0 : det);
    }
    const double inv_det = 1.0 / det;
    return {a.a11 * inv_det, -a.a01 * inv_det,
            -a.a10 * inv_det, a.a00 * inv_det};
}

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

__host__ __device__ __forceinline__ EnergyMat2 loadEnergyBlock(const double* factors,
                                                       int block, int g, int Ng) {
    const double* p = factors + static_cast<size_t>(block) * 4 * Ng;
    return {p[g], p[Ng + g], p[2 * Ng + g], p[3 * Ng + g]};
}

__host__ __device__ __forceinline__ void storeEnergyBlock(double* factors,
                                                  int block, int g, int Ng,
                                                  const EnergyMat2& a) {
    double* p = factors + static_cast<size_t>(block) * 4 * Ng;
    p[g] = a.a00;
    p[Ng + g] = a.a01;
    p[2 * Ng + g] = a.a10;
    p[3 * Ng + g] = a.a11;
}

__global__ void factorStrictStreamingEnergyKernel(
    double* factors,
    const double* S_s, const double* sigma_c, const double* T_c,
    int Ng, double dt, double dg, double density, bool t_weighted_penalty,
    bool t_noflux_boundary, int n_angle) {
    const int angle = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (angle >= n_angle) return;
    double* angle_factors = factors + static_cast<size_t>(angle) * 20 * Ng;
    const double projected_scale = projectedSqrtQ(angle);
    const EnergyVec2 zero{0.0, 0.0};
    const double half = 0.5;

    for (int g = 0; g < Ng; ++g) {
        EnergyMat2 blocks[3]{};
        for (int side = 0; side < 3; ++side) {
            EnergyVec2 v0{1.0, 0.0};
            EnergyVec2 v1{0.0, 1.0};
            EnergyVec2 lo0 = side == 0 ? v0 : zero;
            EnergyVec2 cu0 = side == 1 ? v0 : zero;
            EnergyVec2 hi0 = side == 2 ? v0 : zero;
            EnergyVec2 lo1 = side == 0 ? v1 : zero;
            EnergyVec2 cu1 = side == 1 ? v1 : zero;
            EnergyVec2 hi1 = side == 2 ? v1 : zero;
            EnergyVec2 col0 = applyStrictEnergyOperator(
                g, Ng, lo0, cu0, hi0, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            EnergyVec2 col1 = applyStrictEnergyOperator(
                g, Ng, lo1, cu1, hi1, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            blocks[side] = {col0.x, col1.x, col0.y, col1.y};
        }
        if (g == 0) blocks[0] = {};
        if (g + 1 == Ng) blocks[2] = {};
        storeEnergyBlock(angle_factors, 0, g, Ng, blocks[0]);
        storeEnergyBlock(angle_factors, 1, g, Ng, blocks[1]);
        storeEnergyBlock(angle_factors, 2, g, Ng, blocks[2]);

        EnergyMat2 a{-half * blocks[0].a00, -half * blocks[0].a01,
                     -half * blocks[0].a10, -half * blocks[0].a11};
        EnergyMat2 b{-half * blocks[1].a00, -half * blocks[1].a01,
                     -half * blocks[1].a10, -half * blocks[1].a11};
        b.a00 += 1.0 / dt;
        b.a11 += 1.0 / dt;
        EnergyMat2 c{-half * blocks[2].a00, -half * blocks[2].a01,
                     -half * blocks[2].a10, -half * blocks[2].a11};
        if (g > 0) {
            EnergyMat2 cp_prev = loadEnergyBlock(angle_factors, 4, g - 1, Ng);
            EnergyMat2 correction = energyMatMul(a, cp_prev);
            b.a00 -= correction.a00; b.a01 -= correction.a01;
            b.a10 -= correction.a10; b.a11 -= correction.a11;
        }
        EnergyMat2 inv_b = energyMatInv(b);
        EnergyMat2 cp = energyMatMul(inv_b, c);
        storeEnergyBlock(angle_factors, 3, g, Ng, inv_b);
        storeEnergyBlock(angle_factors, 4, g, Ng, cp);
    }
}

__global__ void strictStreamingEnergyDgCnKernel(
    const double* F_old, const double* f_old,
    double* F_new, double* f_new,
    const double* source_term, const double* source_slope, const double* factors,
    int Ng, int lanes, double dt, bool is_secondary, int n_angle) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    factors += static_cast<size_t>(lane % n_angle) * 20 * Ng;
    const EnergyVec2 zero{0.0, 0.0};
    const double inv_dt = 1.0 / dt;

    for (int g = 0; g < Ng; ++g) {
        auto old_at = [&](int group) -> EnergyVec2 {
            if (group < 0 || group >= Ng) return zero;
            long long idx = static_cast<long long>(group) * lanes + lane;
            return {F_old[idx], f_old[idx]};
        };
        EnergyVec2 lo = old_at(g - 1);
        EnergyVec2 cur = old_at(g);
        EnergyVec2 hi = old_at(g + 1);
        EnergyMat2 la = loadEnergyBlock(factors, 0, g, Ng);
        EnergyMat2 lb = loadEnergyBlock(factors, 1, g, Ng);
        EnergyMat2 lc = loadEnergyBlock(factors, 2, g, Ng);
        EnergyVec2 alo = energyMatVec(la, lo);
        EnergyVec2 bcur = energyMatVec(lb, cur);
        EnergyVec2 chi = energyMatVec(lc, hi);
        EnergyVec2 rhs{inv_dt * cur.x + 0.5 * (alo.x + bcur.x + chi.x),
                       inv_dt * cur.y + 0.5 * (alo.y + bcur.y + chi.y)};
        long long idx = static_cast<long long>(g) * lanes + lane;
        if (is_secondary && source_term) rhs.x += source_term[idx];
        if (is_secondary && source_slope) rhs.y += source_slope[idx];
        if (g > 0) {
            EnergyVec2 prev{F_new[idx - lanes], f_new[idx - lanes]};
            EnergyMat2 am{-0.5 * la.a00, -0.5 * la.a01,
                          -0.5 * la.a10, -0.5 * la.a11};
            EnergyVec2 corr = energyMatVec(am, prev);
            rhs.x -= corr.x;
            rhs.y -= corr.y;
        }
        EnergyVec2 dprime = energyMatVec(loadEnergyBlock(factors, 3, g, Ng), rhs);
        F_new[idx] = dprime.x;
        f_new[idx] = dprime.y;
    }

    EnergyVec2 next{F_new[static_cast<long long>(Ng - 1) * lanes + lane],
                    f_new[static_cast<long long>(Ng - 1) * lanes + lane]};
    for (int g = Ng - 2; g >= 0; --g) {
        long long idx = static_cast<long long>(g) * lanes + lane;
        EnergyVec2 dprime{F_new[idx], f_new[idx]};
        EnergyVec2 corr = energyMatVec(loadEnergyBlock(factors, 4, g, Ng), next);
        next = {dprime.x - corr.x, dprime.y - corr.y};
        F_new[idx] = next.x;
        f_new[idx] = next.y;
    }
}

__global__ void factorCoalescedEnergyKernel(
    double* factors,
    const double* S_s, const double* sigma_c, const double* T_c,
    int Ng, double dt, double dg, double density, bool t_weighted_penalty,
    bool t_noflux_boundary, int n_angle) {
    const int angle = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (angle >= n_angle) return;
    double* angle_factors = factors + angle;
    const double projected_scale = projectedSqrtQ(angle);
    const EnergyVec2 zero{0.0, 0.0};
    const double half = 0.5;

    for (int g = 0; g < Ng; ++g) {
        EnergyMat2 blocks[3]{};
        for (int side = 0; side < 3; ++side) {
            EnergyVec2 v0{1.0, 0.0};
            EnergyVec2 v1{0.0, 1.0};
            EnergyVec2 lo0 = side == 0 ? v0 : zero;
            EnergyVec2 cu0 = side == 1 ? v0 : zero;
            EnergyVec2 hi0 = side == 2 ? v0 : zero;
            EnergyVec2 lo1 = side == 0 ? v1 : zero;
            EnergyVec2 cu1 = side == 1 ? v1 : zero;
            EnergyVec2 hi1 = side == 2 ? v1 : zero;
            EnergyVec2 col0 = applyStrictEnergyOperator(
                g, Ng, lo0, cu0, hi0, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            EnergyVec2 col1 = applyStrictEnergyOperator(
                g, Ng, lo1, cu1, hi1, S_s, sigma_c, T_c, dg, density,
                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);
            blocks[side] = {col0.x, col1.x, col0.y, col1.y};
        }
        if (g == 0) blocks[0] = {};
        if (g + 1 == Ng) blocks[2] = {};
        storeEnergyBlock(angle_factors, 0, g*n_angle, Ng*n_angle, blocks[0]);
        storeEnergyBlock(angle_factors, 1, g*n_angle, Ng*n_angle, blocks[1]);
        storeEnergyBlock(angle_factors, 2, g*n_angle, Ng*n_angle, blocks[2]);

        EnergyMat2 a{-half * blocks[0].a00, -half * blocks[0].a01,
                     -half * blocks[0].a10, -half * blocks[0].a11};
        EnergyMat2 b{-half * blocks[1].a00, -half * blocks[1].a01,
                     -half * blocks[1].a10, -half * blocks[1].a11};
        b.a00 += 1.0 / dt;
        b.a11 += 1.0 / dt;
        EnergyMat2 c{-half * blocks[2].a00, -half * blocks[2].a01,
                     -half * blocks[2].a10, -half * blocks[2].a11};
        if (g > 0) {
            EnergyMat2 cp_prev = loadEnergyBlock(angle_factors, 4, (g-1)*n_angle, Ng*n_angle);
            EnergyMat2 correction = energyMatMul(a, cp_prev);
            b.a00 -= correction.a00; b.a01 -= correction.a01;
            b.a10 -= correction.a10; b.a11 -= correction.a11;
        }
        EnergyMat2 inv_b = energyMatInv(b);
        EnergyMat2 cp = energyMatMul(inv_b, c);
        storeEnergyBlock(angle_factors, 3, g*n_angle, Ng*n_angle, inv_b);
        storeEnergyBlock(angle_factors, 4, g*n_angle, Ng*n_angle, cp);
    }
}

__global__ void coalescedEnergyDgCnKernel(
    const double* F_old, const double* f_old,
    double* F_new, double* f_new,
    const double* source_term, const double* source_slope, const double* factors,
    int Ng, int lanes, double dt, bool is_secondary, int n_angle) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    factors += lane % n_angle;
    const EnergyVec2 zero{0.0, 0.0};
    const double inv_dt = 1.0 / dt;

    EnergyVec2 forward_previous{0.,0.};
    EnergyVec2 lo{0.,0.},cur{F_old[lane],f_old[lane]};
    for (int g = 0; g < Ng; ++g) {
        auto old_at = [&](int group) -> EnergyVec2 {
            if (group < 0 || group >= Ng) return zero;
            long long idx = static_cast<long long>(group) * lanes + lane;
            return {F_old[idx], f_old[idx]};
        };
        EnergyVec2 hi = old_at(g + 1);
        EnergyMat2 la = loadEnergyBlock(factors, 0, g*n_angle, Ng*n_angle);
        EnergyMat2 lb = loadEnergyBlock(factors, 1, g*n_angle, Ng*n_angle);
        EnergyMat2 lc = loadEnergyBlock(factors, 2, g*n_angle, Ng*n_angle);
        EnergyVec2 alo = energyMatVec(la, lo);
        EnergyVec2 bcur = energyMatVec(lb, cur);
        EnergyVec2 chi = energyMatVec(lc, hi);
        EnergyVec2 rhs{inv_dt * cur.x + 0.5 * (alo.x + bcur.x + chi.x),
                       inv_dt * cur.y + 0.5 * (alo.y + bcur.y + chi.y)};
        long long idx = static_cast<long long>(g) * lanes + lane;
        if (is_secondary && source_term) rhs.x += source_term[idx];
        if (is_secondary && source_slope) rhs.y += source_slope[idx];
        if (g > 0) {
            EnergyVec2 prev = forward_previous;
            EnergyMat2 am{-0.5 * la.a00, -0.5 * la.a01,
                          -0.5 * la.a10, -0.5 * la.a11};
            EnergyVec2 corr = energyMatVec(am, prev);
            rhs.x -= corr.x;
            rhs.y -= corr.y;
        }
        EnergyVec2 dprime = energyMatVec(loadEnergyBlock(factors, 3, g*n_angle, Ng*n_angle), rhs);
        F_new[idx] = dprime.x;
        f_new[idx] = dprime.y;
        forward_previous=dprime; lo=cur; cur=hi;
    }

    EnergyVec2 next{F_new[static_cast<long long>(Ng - 1) * lanes + lane],
                    f_new[static_cast<long long>(Ng - 1) * lanes + lane]};
    for (int g = Ng - 2; g >= 0; --g) {
        long long idx = static_cast<long long>(g) * lanes + lane;
        EnergyVec2 dprime{F_new[idx], f_new[idx]};
        EnergyVec2 corr = energyMatVec(loadEnergyBlock(factors, 4, g*n_angle, Ng*n_angle), next);
        next = {dprime.x - corr.x, dprime.y - corr.y};
        F_new[idx] = next.x;
        f_new[idx] = next.y;
    }
}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
template<class T>T* dev(const std::vector<T>& x){T* p;CK(cudaMalloc(&p,x.size()*sizeof(T)));CK(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
void save(const std::string& s,const std::vector<double>& x){std::ofstream f(s,std::ios::binary);f.write((char*)x.data(),x.size()*8);if(!f)throw std::runtime_error("save failed");}
int main(){
 const int n=500,nom=11,nmu=7,na=nom*nmu,nyz=2,lanes=nyz*na;
 const double h=259./n,du=1.6/(nom+1),dv=2.4/(nmu+1),rho=1.757,dt=.01;
 CK(cudaMemcpyToSymbol(audit_nom,&nom,4));CK(cudaMemcpyToSymbol(audit_nmu,&nmu,4));
 CK(cudaMemcpyToSymbol(audit_du,&du,8));CK(cudaMemcpyToSymbol(audit_dv,&dv,8));
 std::ofstream checks("homogeneity.csv");checks<<"case,weighted,noflux,max_scaled_error\n";
 for(int kind=0;kind<5;++kind){
  std::vector<double>S(n+1),T(2*n+1),sig(n),initial(n*lanes),slope(n*lanes),geometry(na*3);
  for(int g=0;g<=n;++g){double E=1+g*h;S[g]=(kind==0||kind==3)?4.+.01*E:0.;T[n+g]=(kind==1||kind==3)?.06+.0002*E:0.;}
  for(int g=0;g<n;++g){double E=1+(g+.5)*h;sig[g]=(kind==2||kind==3||kind==4)?(kind==4?.17:.01+.0001*E):0.;T[g]=(kind==1||kind==3)?.06+.0002*E:0.;}
  if(kind==4)std::fill(S.begin(),S.end(),0.);
  for(int a=0;a<na;++a){geometry[3*a]=projectedQ(a,nom,nmu,du,dv);geometry[3*a+1]=(a%nom-nom/2)*du;geometry[3*a+2]=(a/nom-nmu/2)*dv;}
  for(int weighted:{0,1})for(int nf:{0,1}){
   double worst=0;
   for(int a=0;a<na;++a)for(int g=0;g<n;++g){
    double c=std::sqrt(geometry[3*a]);EnergyVec2 lo{sin(.2*g),cos(.3*g)},cu{cos(.4*g),sin(.7*g)},hi{sin(.3*g),cos(.5*g)};
    auto x=applyStrictEnergyOperator(g,n,lo,cu,hi,S.data(),sig.data(),T.data(),h,rho,weighted,true,true,nf,c);
    auto z=applyStrictEnergyOperator(g,n,lo,cu,hi,S.data(),sig.data(),T.data(),h,rho,weighted,true,true,nf,1.);
    worst=std::max(worst,std::abs(x.x-c*z.x)/(1+std::abs(c*z.x)));
    worst=std::max(worst,std::abs(x.y-c*z.y)/(1+std::abs(c*z.y)));
   }
   checks<<kind<<','<<weighted<<','<<nf<<','<<std::setprecision(17)<<worst<<'\n';
  }
  // Three-point blocks of the scale=1 operator, independently applied on CPU.
  std::vector<double>blocks(n*3*4);
  for(int g=0;g<n;++g)for(int side=0;side<3;++side)for(int k=0;k<2;++k){
   EnergyVec2 z{0,0},unit{k==0?1.:0.,k==1?1.:0.};
   auto x=applyStrictEnergyOperator(g,n,side==0?unit:z,side==1?unit:z,side==2?unit:z,
       S.data(),sig.data(),T.data(),h,rho,true,true,true,false,1.);
   blocks[(g*3+side)*4+k]=x.x;blocks[(g*3+side)*4+2+k]=x.y;
  }
  for(int g=0;g<n;++g)for(int p=0;p<nyz;++p)for(int a=0;a<na;++a){
   double E=1+(g+.5)*h,z=(E-150)/4;
   double f=exp(-.5*z*z)/(4*sqrt(2*3.14159265358979323846));
   // p=0 smooth physically relevant state, p=1 signed high dynamic range.
   initial[g*lanes+p*na+a]=p==0?f:sin(.17*g+.11*a)*pow(10.,-((a+g)%5));
   slope[g*lanes+p*na+a]=p==0?(-z/4*f*h/2):.2*cos(.13*g+.19*a)*pow(10.,-((a+g)%5));
  }
  std::string tag="case"+std::to_string(kind);
  save(tag+"_blocks.bin",blocks);save(tag+"_initial.bin",initial);save(tag+"_slope.bin",slope);
  save("geometry.bin",geometry);
  auto ds=dev(S),dtc=dev(T),dsig=dev(sig),df=dev(initial),dff=dev(slope);
  auto out=dev(initial),outf=dev(slope);std::vector<double>fac(na*20*n);auto factors=dev(fac);
  // Exercise BOTH production storage layouts (coalesced and streaming).
  for(int layout=0;layout<2;++layout){
   CK(cudaMemcpy(df,initial.data(),initial.size()*8,cudaMemcpyHostToDevice));
   CK(cudaMemcpy(dff,slope.data(),slope.size()*8,cudaMemcpyHostToDevice));
   if(layout==0)factorCoalescedEnergyKernel<<<(na+127)/128,128>>>(factors,ds,dsig,dtc,n,dt,h,rho,true,false,na);
   else factorStrictStreamingEnergyKernel<<<(na+127)/128,128>>>(factors,ds,dsig,dtc,n,dt,h,rho,true,false,na);
   for(int step=1;step<=25;++step){
    if(layout==0)coalescedEnergyDgCnKernel<<<(lanes+127)/128,128>>>(df,dff,out,outf,nullptr,nullptr,factors,n,lanes,dt,false,na);
    else strictStreamingEnergyDgCnKernel<<<(lanes+127)/128,128>>>(df,dff,out,outf,nullptr,nullptr,factors,n,lanes,dt,false,na);
    std::swap(df,out);std::swap(dff,outf);
    if(step==1||step==25){
     CK(cudaDeviceSynchronize());std::vector<double>x(initial.size()),y(slope.size());
     CK(cudaMemcpy(x.data(),df,x.size()*8,cudaMemcpyDeviceToHost));CK(cudaMemcpy(y.data(),dff,y.size()*8,cudaMemcpyDeviceToHost));
     auto name=tag+"_layout"+std::to_string(layout)+"_step"+std::to_string(step);
     save(name+"_psi1.bin",x);save(name+"_psi2.bin",y);
    }
   }
  }
  CK(cudaFree(ds));CK(cudaFree(dtc));CK(cudaFree(dsig));CK(cudaFree(df));CK(cudaFree(dff));CK(cudaFree(out));CK(cudaFree(outf));CK(cudaFree(factors));
 }
}
