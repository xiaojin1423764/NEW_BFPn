#ifndef FULL_METRIC_ANGLE_DIFFUSION_CUH
#define FULL_METRIC_ANGLE_DIFFUSION_CUH

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <vector>

#include "projected_weights.cuh"

struct FullMetricAngularGeometry {
    int nmu = 0;
    int nom = 0;
    double du = 0.0;
    double dv = 0.0;
    std::vector<double> dg_stencil;
    std::vector<double> sqrt_q;
    std::vector<double> weight;
};

// Host assembly used by both the CUDA solver and the independent regression test.
FullMetricAngularGeometry assembleFullMetricAngularGeometry(
    int nmu, int nom, double du, double dv);

// Drop-in replacement for BFPn_GPU_Solver/src/angle_diffusion.cu/.cuh.
// F is energy-major: F[energy][yz_cell][v][u].
class AngleDiffusionSolver {
public:
    AngleDiffusionSolver(int nmu, int nom, cublasHandle_t handle);
    ~AngleDiffusionSolver();

    AngleDiffusionSolver(const AngleDiffusionSolver&) = delete;
    AngleDiffusionSolver& operator=(const AngleDiffusionSolver&) = delete;

    void initializeDiffusionFactor(
        const double* sig_trg,
        double du,
        double dv,
        double dt,
        double density);

    void solve(
        double* F,
        const double* sig_trg,
        int nyz,
        int Ng,
        double dt,
        double density,
        cudaStream_t stream = 0);

    void solveEq19(
        double* F,
        const double* sig_trg,
        int nyz,
        int Ng,
        double dt,
        double density,
        cudaStream_t stream = 0);

    void solveBatch(
        double* F,
        const double* sig_trg,
        int nyz,
        int Ng,
        double dt,
        int batch_size,
        cudaStream_t stream = 0);

    void setPcgParameters(int max_iterations, double relative_tolerance);

    // Synchronizes the stream and returns 0 on convergence, 1 on PCG
    // breakdown, or 2 when at least one plane reaches max_iterations.
    int convergenceStatus(cudaStream_t stream = 0) const;

    // Evaluate Eq. (102a) from the same Q1 angular operator used by solveEq19.
    // The result includes E, y, z and angular quadrature and is divided by
    // density so that it has the same IDD units as Eq. (102).
    double computeIntegratedAngularEnergyMoment(
        const double* F,
        const double* f_F,
        const double* sigma_tr,
        const double* energy_faces,
        int nyz,
        int Ng,
        int Ny,
        int Nz,
        double dg,
        double dy,
        double dz,
        double density,
        bool trapezoidal_yz,
        cudaStream_t stream = 0);

private:
    void release();

    int Nmu;
    int Nom;
    int n_angle;
    int threads_per_plane;
    int max_iterations;
    double relative_tolerance;
    double cached_du;
    double cached_dv;
    double cached_density;
    bool geometry_ready;

    double* d_stencil_soa = nullptr;
    double* d_dg_stencil;
    double* d_sqrt_q;
    double* d_weight;
    int* d_failure;
    double* d_energy_moment;
    unsigned int* d_audit_max_relative_bits;
    unsigned int* d_audit_max_iterations;
    unsigned int* d_audit_counters;
    int audit_plane_count;
    int audit_nyz;
    int audit_id;
};

#endif
