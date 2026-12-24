// src/spatial_transport.cuh
#ifndef SPATIAL_TRANSPORT_CUH
#define SPATIAL_TRANSPORT_CUH

#include "utils.cuh"

// Eq. (18) spatial transport solver using a MUSCL predictor-corrector step.
class SpatialTransportSolver {
private:
    int Ny, Nz;
    int nyz;
    double dy, dz;
    bool zero_yz_inflow = true;
    int transport_limiter = 0;
    double limiter_beta = 1.0;
    int transport_scheme = 0; // 0 explicit predictor-corrector, 1 paper CN

    DeviceArray<double> d_F_pred;
    DeviceArray<double> d_flux_old;
    DeviceArray<double> d_flux_pred;

public:
    SpatialTransportSolver(int ny, int nz, double dy, double dz);
    ~SpatialTransportSolver() = default;
    void setZeroYzInflow(bool enabled) { zero_yz_inflow = enabled; }
    void setFirstOrder(bool enabled) { transport_limiter = enabled ? 1 : 0; }
    void setTransportLimiter(int limiter) { transport_limiter = limiter; }
    void setLimiterBeta(double beta) { limiter_beta = beta; }
    void setTransportScheme(int scheme) { transport_scheme = scheme; }
    
    // Eq. (18): run one YZ transport plane for every (energy, angle) pair.
    void solve(double* F, const double* Omend,
               int Ng, int NmuNom, double dt, 
               cudaStream_t stream = 0,
               bool preserve_sign = false);
    void solveEq18(double* F, const double* Omend,
                   int Ng, int NmuNom, double dt,
                   cudaStream_t stream = 0,
                   bool preserve_sign = false);
    void solveEq18PaperCn(double* F, const double* Omend,
                          int Ng, int NmuNom, double dt,
                          cudaStream_t stream = 0,
                          bool preserve_sign = false);
};

#endif
