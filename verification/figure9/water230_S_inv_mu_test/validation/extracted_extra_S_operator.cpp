
#include <algorithm>
#include <cmath>
#include <iostream>
using std::max;
namespace Numerics {constexpr double EPSILON=1e-30;}
struct EnergyVec2 {double x,y;};
inline EnergyVec2 applyStrictEnergyOperator(
    int g, int Ng,
    const EnergyVec2& lo, const EnergyVec2& cur, const EnergyVec2& hi,
    const double* S_s, const double* sigma_c, const double* T_c,
    double dg, double density, bool t_weighted_penalty, bool include_t_terms,
    bool include_loss_terms, bool t_noflux_boundary,
    double projected_scale = 1.0, double extra_S_scale = 1.0) {
    density *= projected_scale;
    const double inv_h = 1.0 / max(dg, Numerics::EPSILON);
    const double inv_h2 = inv_h * inv_h;
    const double S_lo = max(S_s[g], 0.0) * extra_S_scale;
    const double S_hi = max(S_s[g + 1], 0.0) * extra_S_scale;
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
int main(){
 double worst=0; int count=0;
 for(double scale:{1.,1.05,1.3,1.7})for(bool incT:{false,true})for(bool loss:{false,true}){
  constexpr int ng=7;double s[ng+1],ss[ng+1],t[2*ng+1],sig[ng];
  for(int g=0;g<=ng;g++){s[g]=2.+.3*g;ss[g]=scale*s[g];}
  for(int g=0;g<2*ng+1;g++)t[g]=.02+.005*g;
  for(int g=0;g<ng;g++)sig[g]=.01*g;
  for(int g=0;g<ng;g++){
   EnergyVec2 lo{.4,-.02},cur{.8,.13},hi{.9,-.1};
   auto actual=applyStrictEnergyOperator(g,ng,lo,cur,hi,s,sig,t,.518,1.3,false,incT,loss,false,scale,scale);
   auto ref=applyStrictEnergyOperator(g,ng,lo,cur,hi,ss,sig,t,.518,1.3,false,incT,loss,false,scale);
   worst=std::max(worst,std::abs(actual.x-ref.x));worst=std::max(worst,std::abs(actual.y-ref.y));++count;
  }
 }
 std::cout<<"{\"cases\":"<<count<<",\"max_absolute_error\":"<<worst<<"}\n";
 return worst>1e-12;
}
