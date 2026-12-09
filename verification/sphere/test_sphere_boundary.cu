#include <cuda_runtime.h>
#include "sphere_cuda.cuh"
#include <iostream>
#include <vector>
#include <cmath>

int main() {
    constexpr int ny=8,nz=8,angles=3,groups=2;
    constexpr size_t count=(ny+1)*(nz+1)*angles*groups;
    double *state=nullptr,*slope=nullptr;
    auto checked=[](cudaError_t e) {
        if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    checked(cudaMalloc(&state,count*sizeof(double)));
    checked(cudaMalloc(&slope,count*sizeof(double)));
    std::vector<double> ones(count,1),negative(count,-2),a(count),b(count);
    int checks=0;
    for(double tilt: {0.0,5.0,-5.0}) for(double depth: {0.0,0.01,1.0,2.0,3.99,4.0,4.01}) {
        checked(cudaMemcpy(state,ones.data(),count*sizeof(double),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(slope,negative.data(),count*sizeof(double),cudaMemcpyHostToDevice));
        const double alpha=10*std::acos(-1)/180, delta=tilt*std::acos(-1)/180;
        const double angle=alpha+delta;
        SphereRun::absorb<<<(count+255)/256,256>>>(state,slope,count,angles,ny,nz,.5,.5,depth,
                                                2,2*std::cos(delta),2*std::sin(delta));
        checked(cudaGetLastError());
        checked(cudaMemcpy(a.data(),state,count*sizeof(double),cudaMemcpyDeviceToHost));
        checked(cudaMemcpy(b.data(),slope,count*sizeof(double),cudaMemcpyDeviceToHost));
        for(size_t k=0;k<count;++k) {
            const int spatial=(k/angles)%((ny+1)*(nz+1));
            const double y=(spatial%(ny+1)-.5*ny)*.5,z=(spatial/(ny+1)-.5*nz)*.5;
            // Independent laboratory coordinates, without the kernel's local-center formula.
            const double X=-2*std::cos(alpha)+depth*std::cos(angle)+y*std::sin(angle);
            const double Y=2*std::sin(alpha)-depth*std::sin(angle)+y*std::cos(angle);
            const bool inside=X*X+Y*Y+z*z<=4*(1+1e-13);
            if(a[k]!=(inside?1.0:0.0)||b[k]!=(inside?-2.0:0.0)) {
                std::cerr<<"sphere boundary mismatch\n";return 1;
            }
            ++checks;
        }
    }
    checked(cudaFree(state));checked(cudaFree(slope));
    std::cout<<checks<<" independent world-coordinate GPU mask checks passed\n";
}
