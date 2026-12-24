#include "projected_source.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__device__ double projectedQDevice(int angle) {
    double u = .2 * (angle-1);
    return 1.0 + u*u;
}
template<class T> T* device(const std::vector<T>& v) {
    T* d;
    check(cudaMalloc(&d, v.size()*sizeof(T)));
    check(cudaMemcpy(d, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
int main() {
    // Two spatial lanes, nontrivial angular metric, and a partial last tile.
    constexpr int ng=3, na=4, lanes=8, tile=2;
    std::vector<double> F(ng*lanes), oldF(F.size()), f(F.size()), oldf(F.size());
    std::vector<double> E1(ng*ng), E2(E1.size()), weights;
    std::vector<int> ptr, idx, tileptr={0,3,6}, tileidx={0,1,2,0,1,2};
    for (int i=0; i<(int)F.size(); ++i) {
        F[i] = i%5==0 ? -.7 : .1*(i+1);
        oldF[i] = i%7==0 ? -.4 : .07*(i+2);
        f[i] = .3*(i%4-2); oldf[i] = -.2*(i%3-1);
    }
    for (int o=0; o<ng; ++o) for (int s=0; s<ng; ++s) {
        E1[o*ng+s] = .2+.03*(o+s);
        E2[o*ng+s] = .08*(o-s+1);
    }
    for (int s=0; s<ng; ++s) {
        for (int a=0; a<na; ++a) {
            ptr.push_back(idx.size());
            for (int b=0; b<na; ++b) {
                idx.push_back(b); weights.push_back(.1+.02*(a+b+s));
            }
        }
        ptr.push_back(idx.size());
    }
    auto dF=device(F), dO=device(oldF), df=device(f), dof=device(oldf);
    auto dE1=device(E1), dE2=device(E2), dw=device(weights);
    auto dp=device(ptr), di=device(idx), dtp=device(tileptr), dti=device(tileidx);
    auto out=device(std::vector<double>(F.size()));
#ifdef BFPN_TEST_SEPARATED_SOURCE
    auto angular_F=device(std::vector<double>(F.size()));
    auto angular_f=device(std::vector<double>(F.size()));
    std::vector<int> energy_ptr{0,3,6,9}, energy_idx{0,1,2,0,1,2,0,1,2};
    auto dep=device(energy_ptr), dei=device(energy_idx);
    auto separated=device(std::vector<double>(F.size()));
    double separated_error=0;
#endif
    double maxerr=0, slope_effect=0;
    for (bool zero_slope : {false,true}) for (bool legacy : {false,true}) {
        if (zero_slope) {
            check(cudaMemset(df,0,f.size()*sizeof(double)));
            check(cudaMemset(dof,0,f.size()*sizeof(double)));
        }
        projectedSecondarySourceCenteredQ1Kernel<tile><<<dim3(1,2),32>>>(
            dF,dO,df,dof,out,dE1,dE2,dp,di,dw,dtp,dti,
            ng,ng,lanes,0,na,.52,legacy);
        check(cudaGetLastError()); check(cudaDeviceSynchronize());
        std::vector<double> got(F.size());
        check(cudaMemcpy(got.data(),out,got.size()*sizeof(double),cudaMemcpyDeviceToHost));
#ifdef BFPN_TEST_SEPARATED_SOURCE
        separatedSourceAngularKernel<<<1,32>>>(dF,dO,df,dof,angular_F,angular_f,dp,di,dw,ng,lanes,na);
        separatedSourceEnergyKernel<<<1,32>>>(angular_F,angular_f,separated,dE1,dE2,dep,dei,ng,lanes,.52,legacy);
        check(cudaGetLastError()); check(cudaDeviceSynchronize());
        std::vector<double> split(F.size());
        check(cudaMemcpy(split.data(),separated,split.size()*sizeof(double),cudaMemcpyDeviceToHost));
        for (int k=0;k<(int)got.size();++k)
            separated_error=std::max(separated_error,std::abs(got[k]-split[k]));
#endif
        for (int o=0; o<ng; ++o) for (int lane=0; lane<lanes; ++lane) {
            double expected=0, no_slope=0;
            for (int s=0; s<ng; ++s) for (int b=0; b<na; ++b) {
                const int k=s*lanes+lane/na*na+b;
                const double u=.2*(b-1), w=(.1+.02*(lane%na+b+s))/(1+u*u);
                for (int end=0; end<2; ++end) {
                    const double mean=std::max(end?oldF[k]:F[k],0.0);
                    const double slope=zero_slope?0:(end?oldf[k]:f[k]);
                    // Independent two-point Gauss integration of affine
                    // input and energy kernel; no hardcoded modal 1/3.
                    for (double xi : {-1/std::sqrt(3.0),1/std::sqrt(3.0)})
                        expected += .25*w*(E1[o*ng+s]+E2[o*ng+s]*xi)*(mean+slope*xi);
                    no_slope += .5*w*E1[o*ng+s]*mean;
                }
            }
            if (legacy) { expected*=.52; no_slope*=.52; }
            maxerr=std::max(maxerr,std::abs(got[o*lanes+lane]-expected));
            slope_effect=std::max(slope_effect,std::abs(expected-no_slope));
        }
    }
    for (void* p : {(void*)dF,(void*)dO,(void*)df,(void*)dof,(void*)dE1,(void*)dE2,
                    (void*)dw,(void*)dp,(void*)di,(void*)dtp,(void*)dti,(void*)out}) check(cudaFree(p));
    std::printf("Eq61 GPU vs independent Gauss: max error %.3e; omitted-slope effect %.3e\n",maxerr,slope_effect);
#ifdef BFPN_TEST_SEPARATED_SOURCE
    for (void* p : {(void*)angular_F,(void*)angular_f,(void*)dep,(void*)dei,(void*)separated}) check(cudaFree(p));
    std::printf("Separated production source vs fused reference: %.3e\n",separated_error);
    if (separated_error>=1e-13) return 1;
#endif
    return maxerr<1e-13 && slope_effect>1e-4 ? 0 : 1;
}
