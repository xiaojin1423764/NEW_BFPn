#ifndef PROJECTED_BOLTZMANN_WEIGHTS_CUH
#define PROJECTED_BOLTZMANN_WEIGHTS_CUH

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>


// Includes boundary nodes k=0,n+1. alpha=0 reproduces uniform mesh.
inline double angleMeshAlpha(){const char* s=std::getenv("BFPN_ANGLE_MESH_ALPHA");return s?std::atof(s):0.;}
__host__ __device__ inline double angleMeshNode(int k,int n,double h,double alpha){
 double t=-1.+2.*k/(n+1.);
 return .5*(n+1)*h*(alpha==0.?t:sinh(alpha*t)/sinh(alpha));
}
inline double angleMeshNode(int k,int n,double h){return angleMeshNode(k,n,h,angleMeshAlpha());}
__host__ __device__ inline double angleMeshWidth(int k,int n,double h,double alpha){
 return .5*(angleMeshNode(k+1,n,h,alpha)-angleMeshNode(k-1,n,h,alpha));
}
inline double angleMeshAreaRatio(int a,int nom,int nmu,double du,double dv){
 double alpha=angleMeshAlpha();
 return angleMeshWidth(a%nom+1,nom,du,alpha)*angleMeshWidth(a/nom+1,nmu,dv,alpha)/(du*dv);
}
__device__ double angleMeshAreaRatioDevice(int a);

struct ProjectedAngularDeviceGeometry {
    int nom;
    int nmu;
    double du;
    double dv;
    double alpha;
};

void uploadProjectedAngularGeometry(int nom, int nmu, double du, double dv);
__device__ double projectedQDevice(int angle);

__host__ __device__ inline double projectedQ(
    int angle, int nom, int nmu, double du, double dv) {
    const int i = angle % nom;
    const int j = angle / nom;
    const double u = (-0.5 * static_cast<double>(nom + 1) + i + 1) * du;
    const double v = (-0.5 * static_cast<double>(nmu + 1) + j + 1) * dv;
    return 1.0 + u * u + v * v;
}

__device__ inline double projectedQ(int angle) {
    return projectedQDevice(angle);
}

__device__ inline double projectedSqrtQ(int angle) {
    return sqrt(projectedQ(angle));
}

__device__ inline double projectedQInv(int angle) {
    return 1.0 / projectedQ(angle);
}

__device__ inline double projectedQMinusThreeHalves(int angle) {
    const double q = projectedQ(angle);
    return angleMeshAreaRatioDevice(angle) / (q * sqrt(q));
}

__device__ inline int projectedAngleFromLane(long long lane, int n_angle) {
    return static_cast<int>(lane % n_angle);
}

#endif
