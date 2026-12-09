
#include <cmath>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <vector>
using std::max;
#define __device__
#define __forceinline__ inline
namespace Numerics {constexpr double EPSILON=1e-30;}
struct EnergyVec2 {double x,y;};
int productTControl=1;
__device__ __forceinline__ EnergyVec2 oldOperator(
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
__device__ __forceinline__ EnergyVec2 applyStrictEnergyOperator(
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


    // Same PDE: 1/2 d_E^2(T psi), without a discrete product-rule split.
    // P1 L2 projection of the product of linear T_h and linear psi_h.
    if (productTControl && include_t_terms) {
        auto product = [&](int j, EnergyVec2 v) -> EnergyVec2 {
            if(j<0 || j>=Ng) return {0.,0.};
            double a=max(T_c[Ng+j],0.),b=max(T_c[Ng+j+1],0.);
            double mean=.5*(a+b),slope=.5*(b-a);
            return {mean*v.x+slope*v.y/3.,mean*v.y+slope*v.x};
        };
        EnergyVec2 a=product(g-1,lo),b=product(g,cur),c=product(g+1,hi);
        double jl=a.x+a.y-b.x+b.y,jh=b.x+b.y-c.x+c.y;
        double dl=(a.y+b.y)*inv_h,dh=(b.y+c.y)*inv_h;
        double q1=(dh-dl)*inv_h-2.*(jh-jl)*inv_h2;
        double q2=3.*(dh+dl)*inv_h+3.*(jh+jl)*inv_h2
                 -12.*b.y*inv_h2-6.*(jh+jl)*inv_h2;
        out.x+=.5*density*q1;out.y+=.5*density*q2;
        return out;
    }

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
int main(){
 double equivalence=0.,boundary_difference=0.;
 for(int n:{100,200,400,800}){
  double h=259./n;std::vector<double>S(n+1,0.),sig(n,0.),T(2*n+1,.1);
  std::vector<EnergyVec2>u(n),exact(n);
  // 8-point Gauss quadrature independent of DG operator algebra.
  double z[]={-.9602898564975363,-.7966664774136267,-.5255324099163290,-.1834346424956498,
               .1834346424956498,.5255324099163290,.7966664774136267,.9602898564975363};
  double w[]={.1012285362903763,.2223810344533745,.3137066458778873,.3626837833783620,
              .3626837833783620,.3137066458778873,.2223810344533745,.1012285362903763};
  for(int g=0;g<n;g++){
   double E=1+(g+.5)*h;
   u[g]={0,0};exact[g]={0,0};
   for(int k=0;k<8;k++){
    double e=E+.5*h*z[k],d=e-100.,p=std::exp(-d*d/225.);
    double dp=-2*d/225.*p,ddp=(4*d*d/(225.*225.)-2./225.)*p;
    double rhs=.5*((.1+.001*e)*ddp+.002*dp);
    u[g].x+=.5*w[k]*p;u[g].y+=1.5*w[k]*z[k]*p;
    exact[g].x+=.5*w[k]*rhs;exact[g].y+=1.5*w[k]*z[k]*rhs;
   }
  }
  auto call=[&](int g,bool old){
   auto a=g?u[g-1]:EnergyVec2{0,0},b=u[g],c=g+1<n?u[g+1]:EnergyVec2{0,0};
   return old?oldOperator(g,n,a,b,c,S.data(),sig.data(),T.data(),h,1,true,true,false,false)
             :applyStrictEnergyOperator(g,n,a,b,c,S.data(),sig.data(),T.data(),h,1,true,true,false,false);
  };
  auto smooth=u;
  for(int g=0;g<n;g++)u[g]={std::sin(1.37*g),std::cos(.93*g)};
  for(int g=0;g<n;g++){
   auto a=call(g,true),b=call(g,false);
   double difference=max(std::abs(a.x-b.x),std::abs(a.y-b.y));
   if(g>0 && g<n-1)equivalence=max(equivalence,difference);
   else boundary_difference=max(boundary_difference,difference);
  }
  u=smooth;
  for(int g=0;g<n;g++)T[g]=.1+.001*(1+(g+.5)*h);
  for(int g=0;g<=n;g++)T[n+g]=.1+.001*(1+g*h);
  double er=0,erold=0,mm=0,em=0;
  for(int g=0;g<n;g++){
   auto a=call(g,false),b=call(g,true);double E=1+(g+.5)*h;
   er+=h*(std::pow(a.x-exact[g].x,2)+std::pow(a.y-exact[g].y,2)/3);
   erold+=h*(std::pow(b.x-exact[g].x,2)+std::pow(b.y-exact[g].y,2)/3);
   mm+=h*a.x;em+=E*h*a.x+h*h/6*a.y;
  }
  std::cout<<n<<","<<std::setprecision(17)<<std::sqrt(er)<<","<<std::sqrt(erold)<<","<<mm<<","<<em<<"\n";
 }
 std::cerr<<std::setprecision(17)<<equivalence<<" "<<boundary_difference<<"\n";
}
