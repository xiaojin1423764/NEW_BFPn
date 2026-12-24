#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace projected_source {
// Incoming-cell quadrature; the legacy third data_cross column is reversed
// by its file convention. Callers must supply mu in INCREASING input energy.
inline std::pair<std::vector<double>,std::vector<double>> gauss(int n) {
    std::vector<double> x(n),w(n);
    const double pi=std::acos(-1.0);
    for(int k=0;k<(n+1)/2;++k) {
        double z=std::cos(pi*(k+.75)/(n+.5)),derivative=0;
        for(int it=0;it<100;++it) {
            double p=1,p0=0;
            for(int j=1;j<=n;++j) {double old=p;p=((2*j-1)*z*p-(j-1)*p0)/j;p0=old;}
            derivative=n*(z*p-p0)/(z*z-1);
            double next=z-p/derivative;
            if(std::abs(next-z)<2e-16) {z=next;break;}
            z=next;
        }
        x[k]=-z;x[n-1-k]=z;
        w[k]=w[n-1-k]=2/((1-z*z)*derivative*derivative);
    }
    return {x,w};
}

struct EnergyKernel {
    std::vector<double> mean,slope;
};

inline EnergyKernel energyKernel(int ng,double emin,double h,
    const std::vector<double>& sigma,const std::vector<double>& mu,int order=64) {
    if(ng<1||h<=0||sigma.size()!=static_cast<size_t>(ng)||mu.size()!=sigma.size())
        throw std::invalid_argument("Invalid projected source energy grid");
    EnergyKernel out{std::vector<double>(static_cast<size_t>(ng)*ng),
                     std::vector<double>(static_cast<size_t>(ng)*ng)};
    auto qw=gauss(order);
    for(int in=0;in<ng;++in) {
        if(sigma[in]<=0||mu[in]<=0) continue; // no fitted distribution in this column
        const double low=emin+in*h;
        for(int q=0;q<order;++q) {
            const double xi=qw.first[q],ein=low+.5*h*(1+xi);
            const double retained=-std::expm1(-(ein-emin)/mu[in]);
            const double weight=.5*qw.second[q]*sigma[in];
            for(int dest=0;dest<=in;++dest) {
                const double lo=emin+dest*h,hi=std::min(lo+h,ein);
                // Integrate the exponential law over the actual destination
                // cell, including the physically allowed SAME input cell.
                const double p=std::exp(-(ein-hi)/mu[in])*
                    (-std::expm1(-(hi-lo)/mu[in]))/retained;
                const size_t index=static_cast<size_t>(dest)*ng+in;
                out.mean[index]+=weight*p;
                // Eq61 writes K_E2*f/3. K_E2 is an INPUT-cell projection,
                // not a difference of neighboring OUTPUT rows.
                out.slope[index]+=3*weight*xi*p;
            }
        }
        // Redirect negligible tails to the self bin, preserving both modal
        // column sums. At most ng*1e-12 of the probability can be redirected.
        double tailmean=0,tailslope=0;
        for(int dest=0;dest<in;++dest) {
            const size_t index=static_cast<size_t>(dest)*ng+in;
            if(out.mean[index]<sigma[in]*1e-12) {
                tailmean+=out.mean[index];tailslope+=out.slope[index];
                out.mean[index]=out.slope[index]=0;
            }
        }
        out.mean[static_cast<size_t>(in)*ng+in]+=tailmean;
        out.slope[static_cast<size_t>(in)*ng+in]+=tailslope;
    }
    return out;
}
}
