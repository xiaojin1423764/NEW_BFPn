#ifndef PROJECTED_BOLTZMANN_WEIGHTS_CUH
#define PROJECTED_BOLTZMANN_WEIGHTS_CUH

#include <cuda_runtime.h>

#include <cmath>

struct ProjectedAngularDeviceGeometry {
    int nom;
    int nmu;
    double du;
    double dv;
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
    return 1.0 / (q * sqrt(q));
}

__device__ inline int projectedAngleFromLane(long long lane, int n_angle) {
    return static_cast<int>(lane % n_angle);
}

#endif
