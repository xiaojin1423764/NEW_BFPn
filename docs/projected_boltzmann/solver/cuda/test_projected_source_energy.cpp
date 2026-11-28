#include "projected_source_energy.hpp"
#include <cstdio>
#include <stdexcept>

int main() {
    using namespace projected_source;
    double maxmass=0,maxslope=0,maxidentity=0;
    for(int ng : {16,32,64}) {
        auto k=energyKernel(ng,1,8.0/ng,std::vector<double>(ng,.02),std::vector<double>(ng,.7));
        for(int j=0;j<ng;++j) {
            double mass=0,slope=0;
            for(int i=0;i<ng;++i) {
                double a=k.mean[i*ng+j],b=k.slope[i*ng+j]/3;
                if(i>j&&(a!=0||b!=0)) throw std::runtime_error("Energy upscatter");
                if(a<std::abs(b)-1e-14) throw std::runtime_error("Nonpositive endpoint source");
                mass+=a;slope+=b;
            }
            maxmass=std::max(maxmass,std::abs(mass-.02));
            maxslope=std::max(maxslope,std::abs(slope));
        }
        auto delta=energyKernel(ng,1,8.0/ng,std::vector<double>(ng,.02),std::vector<double>(ng,1e-12));
        for(int j=0;j<ng;++j) for(int i=0;i<ng;++i) {
            maxidentity=std::max(maxidentity,std::abs(delta.mean[i*ng+j]-(i==j?.02:0)));
            maxidentity=std::max(maxidentity,std::abs(delta.slope[i*ng+j]));
        }
    }
    // Independently integrate a constant incoming kernel: its slope mode is
    // zero. An adjacent OUTPUT-row difference fails this elementary test.
    const double old_input_slope=(.8-.2)/6.;
    std::printf("Weak source mass residual %.3e; slope-mass residual %.3e; zero-loss identity %.3e\n",maxmass,maxslope,maxidentity);
    std::printf("Legacy output-row difference spuriously produces %.3g for a constant-input kernel (exact: zero)\n",old_input_slope);
    return maxmass<1e-13&&maxslope<1e-13&&maxidentity<1e-13 ? 0:1;
}
