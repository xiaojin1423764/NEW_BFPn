#include <cuda_runtime.h>
#include "sphere_cuda.cuh"
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    constexpr int ny=32,nz=32,angles=3,groups=2;
    constexpr size_t nyz=(ny+1)*(nz+1),count=nyz*angles*groups;
    constexpr double radius=20,spacing=.25,a1=1/(2*.3*.3);
    auto checked=[](cudaError_t error) {
        if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    };
    double *state,*slope,*incident,*incident_slope;
    checked(cudaMalloc(&state,count*sizeof(double)));
    checked(cudaMalloc(&slope,count*sizeof(double)));
    checked(cudaMalloc(&incident,groups*sizeof(double)));
    checked(cudaMalloc(&incident_slope,groups*sizeof(double)));
    const double amplitudes[groups]={1,2},slopes[groups]={-.2,.3};
    checked(cudaMemcpy(incident,amplitudes,sizeof(amplitudes),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(incident_slope,slopes,sizeof(slopes),cudaMemcpyHostToDevice));
    size_t checks=0;
    for(double tilt:{0.,-5.,5.}) {
        const double alpha=10*std::acos(-1)/180,delta=tilt*std::acos(-1)/180;
        const double cs=radius*std::cos(delta),cy=radius*std::sin(delta);
        std::vector<double> reference(count,0),reference_slope(count,0),actual(count),actual_slope(count);
        for(size_t lane=0;lane<nyz*groups;++lane) {
            const size_t spatial=lane%nyz,energy=lane/nyz,k=lane*angles+angles/2;
            const double y=(static_cast<int>(spatial%(ny+1))-.5*ny)*spacing;
            const double z=(static_cast<int>(spatial/(ny+1))-.5*nz)*spacing;
            const double weight=std::exp(-a1*(y*y+z*z));
            reference[k]=weight*amplitudes[energy];
            reference_slope[k]=weight*slopes[energy];
        }
        checked(cudaMemcpy(state,reference.data(),count*sizeof(double),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(slope,reference_slope.data(),count*sizeof(double),cudaMemcpyHostToDevice));
        SphereRun::absorb<<<(count+255)/256,256>>>(state,slope,count,angles,ny,nz,spacing,spacing,0,radius,cs,cy);
        for(int step=1;step<=40;++step) {
            const double depth=.05*step,previous=.05*(step-1);
            SphereRun::absorb<<<(count+255)/256,256>>>(state,slope,count,angles,ny,nz,spacing,spacing,depth,radius,cs,cy);
            SphereRun::inject<<<(nyz*groups+255)/256,256>>>(state,slope,incident,incident_slope,
                nyz*groups,angles,ny,nz,spacing,spacing,a1,previous,depth,radius,cs,cy);
            checked(cudaGetLastError());
            checked(cudaMemcpy(actual.data(),state,count*sizeof(double),cudaMemcpyDeviceToHost));
            checked(cudaMemcpy(actual_slope.data(),slope,count*sizeof(double),cudaMemcpyDeviceToHost));
            for(size_t k=0;k<count;++k) {
                const size_t spatial=(k/angles)%nyz;
                const double y=(static_cast<int>(spatial%(ny+1))-.5*ny)*spacing;
                const double z=(static_cast<int>(spatial/(ny+1))-.5*nz)*spacing;
                // Independent laboratory-space quadratic ray intersection.
                const double x0=-radius*std::cos(alpha)+y*std::sin(alpha+delta);
                const double y0=radius*std::sin(alpha)+y*std::cos(alpha+delta);
                const double b=x0*std::cos(alpha+delta)-y0*std::sin(alpha+delta);
                const double c=x0*x0+y0*y0+z*z-radius*radius;
                const double root=std::sqrt(b*b-c);
                const bool inside=depth>=-b-root-1e-10 && depth<=-b+root+1e-10;
                const double expected=inside?reference[k]:0,expected_slope=inside?reference_slope[k]:0;
                if(std::abs(actual[k]-expected)>1e-12 || std::abs(actual_slope[k]-expected_slope)>1e-12) {
                    std::cerr<<"Gaussian inflow mismatch: tilt="<<tilt<<" depth="<<depth<<" index="<<k<<'\n';
                    return 1;
                }
                ++checks;
            }
        }
    }
    checked(cudaFree(state));checked(cudaFree(slope));
    checked(cudaFree(incident));checked(cudaFree(incident_slope));
    std::cout<<checks<<" Gaussian inflow state/slope checks passed\n";
}
