# Add the documented transport-only subcycling without changing stable steps.
set(spatial "${GENERATED_PROJECT}/src/spatial_transport.cu")
set(spatial_header "${GENERATED_PROJECT}/src/spatial_transport.cuh")
file(READ "${spatial}" spatial_text)
file(READ "${spatial_header}" header_text)
set(wrapper [=[
void SpatialTransportSolver::solveEq18(double* F, const double* Omend,
                                        int Ng, int NmuNom, double dt,
                                        cudaStream_t stream,
                                        bool preserve_sign) {
    if (Ng <= 0 || NmuNom <= 0 || !std::isfinite(dt) || dt <= 0 ||
        !std::isfinite(dy) || !std::isfinite(dz) || dy <= 0 || dz <= 0)
        throw std::invalid_argument("Invalid transverse transport grid or step");
    if (transport_scheme == 1) {
        solveEq18Substep(F, Omend, Ng, NmuNom, dt, stream, preserve_sign);
        return;
    }
    // The solver's angular geometry is immutable after initialization.
    if (cfl_velocity_pointer != Omend || cfl_angle_count != NmuNom) {
        std::vector<double> velocities(2 * static_cast<size_t>(NmuNom));
        CUDA_CHECK(cudaMemcpyAsync(velocities.data(), Omend,
                   velocities.size()*sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double rate = 0.0;
        for (int a=0; a<NmuNom; ++a) {
            double r = std::abs(velocities[2*a])/dy + std::abs(velocities[2*a+1])/dz;
            if (!std::isfinite(r)) throw std::invalid_argument("Nonfinite transverse velocity");
            rate = std::max(rate, r);
        }
        cfl_velocity_pointer = Omend; cfl_angle_count = NmuNom; cfl_rate = rate;
    }
    const double required = std::ceil(dt*cfl_rate/0.45);
    if (!std::isfinite(required) || required > std::numeric_limits<int>::max())
        throw std::invalid_argument("Transverse CFL requires too many substeps");
    const int substeps = std::max(1, static_cast<int>(required));
    for (int k=0; k<substeps; ++k)
        solveEq18Substep(F, Omend, Ng, NmuNom, dt/substeps, stream, preserve_sign);
}

void SpatialTransportSolver::solveEq18Substep(]=])
string(FIND "${spatial_text}" "void SpatialTransportSolver::solveEq18(" position)
if(position LESS 0)
  message(FATAL_ERROR "Transport CFL: missing solveEq18 implementation")
endif()
string(REPLACE "void SpatialTransportSolver::solveEq18(" "${wrapper}" spatial_text "${spatial_text}")
string(PREPEND spatial_text "#include <vector>\n#include <limits>\n#include <algorithm>\n#include <cmath>\n")
set(members [=[private:
    const double* cfl_velocity_pointer = nullptr;
    int cfl_angle_count = 0;
    double cfl_rate = 0.0;
    void solveEq18Substep(double*, const double*, int, int, double, cudaStream_t, bool);
]=])
string(FIND "${header_text}" "private:" position)
if(position LESS 0)
  message(FATAL_ERROR "Transport CFL: missing private member section")
endif()
string(REPLACE "private:" "${members}" header_text "${header_text}")
file(WRITE "${spatial}" "${spatial_text}")
file(WRITE "${spatial_header}" "${header_text}")
