# Apply the small, mechanical overlay needed by the full projected path to the
# read-only paper source copied into the build tree.  Keeping this as a CMake
# patch makes the reference repository immutable while preserving its CLI and
# data readers.
if(NOT DEFINED GENERATED_PROJECT)
  message(FATAL_ERROR "GENERATED_PROJECT is required")
endif()

function(read_source path out_var)
  file(READ "${path}" value)
  set(${out_var} "${value}" PARENT_SCOPE)
endfunction()

function(write_source path value)
  file(WRITE "${path}" "${value}")
endfunction()

set(bfp "${GENERATED_PROJECT}/src/bfpm_solver.cu")
set(energy "${GENERATED_PROJECT}/src/energy_solver.cu")
read_source("${bfp}" bfp_text)
read_source("${energy}" energy_text)

# The CLI option disables spatial positivity clipping for both transported
# populations. Restricting it by the primary pointer silently clips secondary
# means in the full-memory coupled path, unlike the streaming pair path.
string(REPLACE
"F == d_F.data() && phys.no_spatial_clipping"
"phys.no_spatial_clipping"
bfp_text "${bfp_text}")

string(REPLACE "#include \"bfpm_solver.cuh\""
               "#include \"bfpm_solver.cuh\"\n#include \"projected_weights.cuh\""
               bfp_text "${bfp_text}")
string(REPLACE "#include \"energy_solver.cuh\""
               "#include \"energy_solver.cuh\"\n#include \"projected_weights.cuh\""
               energy_text "${energy_text}")

# The ordinary full-memory DG/CN kernel is the supported complete-projection
# energy path.  Its coefficient is angle-local: c=rho*sqrt(q),
# ell=sigma_c*sqrt(q), and the straggling coefficient is scaled identically.
string(REPLACE
"    const double dg2 = max(dg * dg, Numerics::EPSILON);\n\n    auto load"
"    const double dg2 = max(dg * dg, Numerics::EPSILON);\n    const int angle = static_cast<int>(lane % NmuNom);\n    const double projected_sqrt_q = projectedSqrtQ(angle);\n\n    auto load"
energy_text "${energy_text}")
string(REPLACE
"        double sig = max(sigma_c[ek], 0.0);\n        double S_lo = max(S_s[ek], 0.0);\n        double S_hi = max(S_s[ek + 1], 0.0);"
"        double sig = max(sigma_c[ek], 0.0) * projected_sqrt_q;\n        double S_lo = max(S_s[ek], 0.0) * projected_sqrt_q;\n        double S_hi = max(S_s[ek + 1], 0.0) * projected_sqrt_q;"
energy_text "${energy_text}")
string(REPLACE
"        double T_g = (enable_straggling && T_c) ? max(T_c[ek], 0.0) : 0.0;\n        double T_hi = (enable_straggling && T_c && ek + 1 < Ng) ? max(T_c[ek + 1], 0.0) : 0.0;\n        double T_lo = (enable_straggling && T_c && ek > 0) ? max(T_c[ek - 1], 0.0) : 0.0;"
"        double T_g = (enable_straggling && T_c) ? max(T_c[ek], 0.0) * projected_sqrt_q : 0.0;\n        double T_hi = (enable_straggling && T_c && ek + 1 < Ng) ? max(T_c[ek + 1], 0.0) * projected_sqrt_q : 0.0;\n        double T_lo = (enable_straggling && T_c && ek > 0) ? max(T_c[ek - 1], 0.0) * projected_sqrt_q : 0.0;"
energy_text "${energy_text}")

# The dense source is C[f](w)=sum_{w'} K(w',w) q(w')^-1 f(w').
string(REPLACE
"            q1 += max(F_primary[input], 0.0) * e1 * w;"
"            q1 += max(F_primary[input], 0.0) * e1 * w * projectedQInv(in_angle);"
bfp_text "${bfp_text}")
string(REPLACE
"                q2 += f_primary[input] * e2 * w;"
"                q2 += f_primary[input] * e2 * w * projectedQInv(in_angle);"
bfp_text "${bfp_text}")
# Streaming source kernels use a lane-local angle index.
string(REPLACE
"            q1 += max(primary_F[src], 0.0) * e1 * w;"
"            q1 += max(primary_F[src], 0.0) * e1 * w * projectedQInv(src_lane % NmuNom);"
bfp_text "${bfp_text}")
string(REPLACE
"                q2 += primary_f[src] * e2 * w;"
"                q2 += primary_f[src] * e2 * w * projectedQInv(src_lane % NmuNom);"
bfp_text "${bfp_text}")
string(REPLACE
"            angular_F += max(primary_F[src], 0.0) * w;"
"            angular_F += max(primary_F[src], 0.0) * w * projectedQInv(src_lane % NmuNom);"
bfp_text "${bfp_text}")
string(REPLACE
"                if (!Q1_ONLY) angular_f += primary_f[src] * w;"
"                if (!Q1_ONLY) angular_f += primary_f[src] * w * projectedQInv(src_lane % NmuNom);"
bfp_text "${bfp_text}")
string(REPLACE
"            angular_F += 0.5 * (max(primary_F[src], 0.0) +\n                                max(primary_old_F[src], 0.0)) * ker_v_values[p];"
"            angular_F += 0.5 * (max(primary_F[src], 0.0) +\n                                max(primary_old_F[src], 0.0)) * ker_v_values[p]\n                       * projectedQInv(src_lane % NmuNom);"
bfp_text "${bfp_text}")

# Eq. (103)-(105): physical angular integration uses dOmega=q^-3/2 du dv.
string(REPLACE
"            sum += yz_weight * dose / density;"
"            const int angle = static_cast<int>(cur % NmuNom);\n            sum += yz_weight * projectedQMinusThreeHalves(angle) * dose / density;"
bfp_text "${bfp_text}")
string(REPLACE
"            sum -= yz_weight * energy_rate / density;"
"            const int angle_weight_index = global_lane % NmuNom;\n            sum -= yz_weight * projectedQMinusThreeHalves(angle_weight_index) * energy_rate / density;"
bfp_text "${bfp_text}")
string(REPLACE
"        moments[2 * ek + 0] = shared_psi1[0] * weight;\n        moments[2 * ek + 1] = shared_psi2[0] * weight;"
"        moments[2 * ek + 0] = shared_psi1[0] * weight;\n        moments[2 * ek + 1] = shared_psi2[0] * weight;"
bfp_text "${bfp_text}")

# The energy moment is an integral of f dOmega, hence q^-3/2 for f.  The
# physical axis-flux/IDD functional is patched separately below; this moment
# is retained as the particle-mass diagnostic from the report.
string(REPLACE
"        sum1 += F[idx] + F1[idx];\n        sum2 += f_F[idx] + f_F1[idx];"
"        const int angle = static_cast<int>(lane % NmuNom);\n        const double angular_weight = projectedQMinusThreeHalves(angle);\n        sum1 += (F[idx] + F1[idx]) * angular_weight;\n        sum2 += (f_F[idx] + f_F1[idx]) * angular_weight;"
bfp_text "${bfp_text}")

# The energy-flux diagnostic also integrates over solid angle.  In the lateral
# boundary functional the same Jacobian multiplies the energy carried by u/v.
string(REPLACE
"            sum += yz_weight * (E_mid * psi1 * dg + psi2 * dg * dg / 6.0);"
"            const int angle = static_cast<int>(cur % NmuNom);\n            const double angular_weight = projectedQMinusThreeHalves(angle);\n            sum += yz_weight * angular_weight * (E_mid * psi1 * dg + psi2 * dg * dg / 6.0);"
bfp_text "${bfp_text}")
string(REPLACE
"            if (iy == 0) sum -= Epsi * u * tangential_z;\n            if (iy == Ny) sum += Epsi * u * tangential_z;\n            if (iz == 0) sum -= Epsi * v * tangential_y;\n            if (iz == Nz) sum += Epsi * v * tangential_y;"
"            const double angular_weight = projectedQMinusThreeHalves(angle);\n            if (iy == 0) sum -= angular_weight * Epsi * u * tangential_z;\n            if (iy == Ny) sum += angular_weight * Epsi * u * tangential_z;\n            if (iz == 0) sum -= angular_weight * Epsi * v * tangential_y;\n            if (iz == Nz) sum += angular_weight * Epsi * v * tangential_y;"
bfp_text "${bfp_text}")

# Normalize the host-side initial beam with the same solid-angle Jacobian.
string(REPLACE
"            angular_mass += std::exp(-phys.a_2 * (delta * delta + delta_u * delta_u))\n                          * grid.du * grid.dv;"
"            const double q0 = 1.0 + u * u + v * v;\n            angular_mass += std::exp(-phys.a_2 * (delta * delta + delta_u * delta_u))\n                          * std::pow(q0, -1.5) * grid.du * grid.dv;"
bfp_text "${bfp_text}")

# The strict SIPG/CN block-Thomas factors depend on the angular node in the
# projected equation.  Keep one 20*Ng factor set per angle.
string(REPLACE
"    bool include_loss_terms, bool t_noflux_boundary) {\n    const double inv_h"
"    bool include_loss_terms, bool t_noflux_boundary,\n    double projected_scale = 1.0) {\n    density *= projected_scale;\n    const double inv_h"
bfp_text "${bfp_text}")
string(REPLACE
"    const double sig = include_loss_terms ? max(sigma_c[g], 0.0) : 0.0;"
"    const double sig = include_loss_terms\n        ? max(sigma_c[g], 0.0) * projected_scale : 0.0;"
bfp_text "${bfp_text}")
string(REPLACE
"    int Ng, double dt, double dg, double density, bool t_weighted_penalty,\n    bool t_noflux_boundary) {\n    if (blockIdx.x != 0 || threadIdx.x != 0) return;"
"    int Ng, double dt, double dg, double density, bool t_weighted_penalty,\n    bool t_noflux_boundary, int n_angle) {\n    const int angle = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n    if (angle >= n_angle) return;\n    double* angle_factors = factors + static_cast<size_t>(angle) * 20 * Ng;\n    const double projected_scale = projectedSqrtQ(angle);"
bfp_text "${bfp_text}")
string(REPLACE
"                t_weighted_penalty, true, true, t_noflux_boundary);"
"                t_weighted_penalty, true, true, t_noflux_boundary, projected_scale);"
bfp_text "${bfp_text}")
string(REPLACE "storeEnergyBlock(factors," "storeEnergyBlock(angle_factors,"
               bfp_text "${bfp_text}")
string(REPLACE "loadEnergyBlock(factors, 4, g - 1, Ng)"
               "loadEnergyBlock(angle_factors, 4, g - 1, Ng)"
               bfp_text "${bfp_text}")
string(REPLACE
"    int Ng, int lanes, double dt, bool is_secondary) {\n    int lane"
"    int Ng, int lanes, double dt, bool is_secondary, int n_angle) {\n    int lane"
bfp_text "${bfp_text}")
string(REPLACE
"    if (lane >= lanes) return;\n    const EnergyVec2 zero{0.0, 0.0};\n    const double inv_dt"
"    if (lane >= lanes) return;\n    factors += static_cast<size_t>(lane % n_angle) * 20 * Ng;\n    const EnergyVec2 zero{0.0, 0.0};\n    const double inv_dt"
bfp_text "${bfp_text}")

string(REPLACE
"d_full_primary_strict_factors.allocate(static_cast<size_t>(20) * grid.Ng);"
"d_full_primary_strict_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);"
bfp_text "${bfp_text}")
string(REPLACE
"d_full_secondary_strict_factors.allocate(static_cast<size_t>(20) * grid.Ng);"
"d_full_secondary_strict_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);"
bfp_text "${bfp_text}")
string(REPLACE
"d_stream_primary_energy_factors.allocate(static_cast<size_t>(20) * grid.Ng);"
"d_stream_primary_energy_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);"
bfp_text "${bfp_text}")
string(REPLACE
"d_stream_secondary_energy_factors.allocate(static_cast<size_t>(20) * grid.Ng);"
"d_stream_secondary_energy_factors.allocate(static_cast<size_t>(20) * grid.Ng * n_angle);"
bfp_text "${bfp_text}")

string(REPLACE
"factorStrictStreamingEnergyKernel<<<1, 1, 0, stream>>>("
"factorStrictStreamingEnergyKernel<<<static_cast<unsigned int>(n_angle), 1, 0, stream>>>("
bfp_text "${bfp_text}")
string(REPLACE
"                phys.strict_t_noflux_boundary);"
"                phys.strict_t_noflux_boundary, static_cast<int>(n_angle));"
bfp_text "${bfp_text}")
string(REPLACE
"            grid.Ng, dt, grid.dg, phys.energy_density, phys.t_weighted_sipg_penalty,\n            phys.strict_t_noflux_boundary);"
"            grid.Ng, dt, grid.dg, phys.energy_density, phys.t_weighted_sipg_penalty,\n            phys.strict_t_noflux_boundary, grid.Nmu * grid.Nom);"
bfp_text "${bfp_text}")
string(REPLACE
"                active_energy_groups, lanes, dt, is_secondary);"
"                active_energy_groups, lanes, dt, is_secondary, static_cast<int>(n_angle));"
bfp_text "${bfp_text}")
string(REPLACE
"        source, nullptr, factors, grid.Ng, lanes, dt, is_secondary);"
"        source, nullptr, factors, grid.Ng, lanes, dt, is_secondary, grid.Nmu * grid.Nom);"
bfp_text "${bfp_text}")
string(REPLACE
"void BFPnSolver::strictEnergyStepFullInto(const double* F, const double* f_F,\n                                          double* F_new, double* f_F_new,\n                                          const double* source, bool is_secondary,\n                                          double dt, cudaStream_t stream) {\n    const int lanes"
"void BFPnSolver::strictEnergyStepFullInto(const double* F, const double* f_F,\n                                          double* F_new, double* f_F_new,\n                                          const double* source, bool is_secondary,\n                                          double dt, cudaStream_t stream) {\n    const int n_angle = grid.Nmu * grid.Nom;\n    const int lanes"
bfp_text "${bfp_text}")

# Strict Eq. (24) diagnostics must evaluate the same angle-scaled energy
# operator that generated the state before applying q^-3/2 quadrature.
string(REPLACE
"                include_t_terms, include_loss_terms, t_noflux_boundary);"
"                include_t_terms, include_loss_terms, t_noflux_boundary,\n                projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"                    include_t_terms, false, t_noflux_boundary);"
"                    include_t_terms, false, t_noflux_boundary,\n                    projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"                    mode == 0, true, t_noflux_boundary);"
"                    mode == 0, true, t_noflux_boundary,\n                    projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"                        mode == 0, false, t_noflux_boundary);"
"                        mode == 0, false, t_noflux_boundary,\n                        projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"include_t_terms, include_loss_terms, t_noflux_boundary);"
"include_t_terms, include_loss_terms, t_noflux_boundary,\n                projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"mode == 0, true, t_noflux_boundary);"
"mode == 0, true, t_noflux_boundary,\n                    projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"mode == 0, false, t_noflux_boundary);"
"mode == 0, false, t_noflux_boundary,\n                        projectedSqrtQ((lane_start + lane) % NmuNom));"
bfp_text "${bfp_text}")
string(REPLACE
"                const double sig = max(primary_sigma_c_for_loss[g], 0.0);"
"                const double sig = max(primary_sigma_c_for_loss[g], 0.0)\n                    * projectedSqrtQ((lane_start + lane) % NmuNom);"
bfp_text "${bfp_text}")
string(REPLACE
"                const double sigma = max(sigma_c[g], 0.0);\n                const double f_loss = loss_dose_fraction[g];"
"                const double sigma = max(sigma_c[g], 0.0)\n                    * projectedSqrtQ((lane_start + lane) % NmuNom);\n                const double f_loss = loss_dose_fraction[g];"
bfp_text "${bfp_text}")

# Prevent accidental use of disk-backed or reduced-memory paper paths.  Their
# chunk-local diagnostic storage has not yet been projected consistently.
string(REPLACE
"    grid.computeDeltas();\n\n    // 创建CUDA句柄"
"    grid.computeDeltas();\n    if (phys.lite_memory || phys.streaming_full || phys.legacy_energy || !phys.eq15_straggling) {\n        throw std::invalid_argument(\"full projected CUDA path requires full-memory strict DG/CN/SIPG (enable eq15 straggling; disable lite/streaming/legacy modes)\");\n    }\n\n    // 创建CUDA句柄"
bfp_text "${bfp_text}")

# Score the angular-diffusion energy moment (102a) with the same Q1 operator
# used by the CN angle step.  Keep it separate from the physical Eq. (102)
# material-deposition output and also save their literal sum for comparison.
string(REPLACE
"    std::vector<double> idd_history;\n    std::vector<double> total_idd_history;"
"    std::vector<double> idd_history;\n    std::vector<double> total_idd_history;\n    std::vector<double> angle_idd_history;\n    std::vector<double> total_angle_idd_history;\n    std::vector<double> idd_plus_angle_history;\n    std::vector<double> total_idd_plus_angle_history;"
bfp_text "${bfp_text}")
string(REPLACE
"        double proxy = computeScalarDoseProxy();\n        idd_history.push_back(idd);\n        total_idd_history.push_back(total_idd);"
"        double primary_angle_idd = 0.0;\n        double total_angle_idd = 0.0;\n        if (!phys.no_angle) {\n            const int nyz = (grid.Ny + 1) * (grid.Nz + 1);\n            primary_angle_idd = angle_solver->computeIntegratedAngularEnergyMoment(\n                d_F.data(), d_f_F.data(), d_sig_trg.data(), d_en.data(),\n                nyz, grid.Ng, grid.Ny, grid.Nz, grid.dg, grid.dy, grid.dz,\n                phys.density, phys.trapezoidal_yz);\n            total_angle_idd = primary_angle_idd;\n            if (!phys.primary_only && !phys.energy_only) {\n                total_angle_idd += angle_solver->computeIntegratedAngularEnergyMoment(\n                    d_F1.data(), d_f_F1.data(), d_sig_trg.data(), d_en.data(),\n                    nyz, grid.Ng, grid.Ny, grid.Nz, grid.dg, grid.dy, grid.dz,\n                    phys.density, phys.trapezoidal_yz);\n            }\n        }\n        double proxy = computeScalarDoseProxy();\n        idd_history.push_back(idd);\n        total_idd_history.push_back(total_idd);\n        angle_idd_history.push_back(primary_angle_idd);\n        total_angle_idd_history.push_back(total_angle_idd);\n        idd_plus_angle_history.push_back(idd + primary_angle_idd);\n        total_idd_plus_angle_history.push_back(total_idd + total_angle_idd);"
bfp_text "${bfp_text}")
string(REPLACE
"    saveResults(idd_history, \"idd_output.txt\");\n    if (phys.primary_idd_rangeout_kernel) {"
"    saveResults(idd_history, \"idd_output.txt\");\n    saveResults(angle_idd_history, \"idd_angle_102a_output.txt\");\n    saveResults(idd_plus_angle_history, \"idd_102_plus_102a_output.txt\");\n    if (phys.primary_idd_rangeout_kernel) {"
bfp_text "${bfp_text}")
string(REPLACE
"    if (!phys.primary_only && !phys.energy_only) {\n        saveResults(total_idd_history, \"idd_total_output.txt\");\n    }"
"    if (!phys.primary_only && !phys.energy_only) {\n        saveResults(total_idd_history, \"idd_total_output.txt\");\n        saveResults(total_angle_idd_history, \"idd_total_angle_102a_output.txt\");\n        saveResults(total_idd_plus_angle_history, \"idd_total_102_plus_102a_output.txt\");\n    }"
bfp_text "${bfp_text}")
string(REPLACE
"    std::cout << \"Solver completed. Primary Eq.24 IDD saved to idd_output.txt\" << std::endl;"
"    std::cout << \"Solver completed. Primary Eq.24 IDD saved to idd_output.txt\" << std::endl;\n    std::cout << \"Eq. (102a) angular moment saved to idd_angle_102a_output.txt\" << std::endl;\n    std::cout << \"Eq. (102)+(102a) saved to idd_102_plus_102a_output.txt\" << std::endl;"
bfp_text "${bfp_text}")

include("${CMAKE_CURRENT_LIST_DIR}/patch_weak_source.cmake")

write_source("${bfp}" "${bfp_text}")
write_source("${energy}" "${energy_text}")
include("${CMAKE_CURRENT_LIST_DIR}/patch_transport_cfl.cmake")
