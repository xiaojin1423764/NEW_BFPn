// src/bfpm_solver.cuh
#ifndef BFPM_SOLVER_CUH
#define BFPM_SOLVER_CUH

#include "utils.cuh"
#include "angle_diffusion.cuh"
#include "spatial_transport.cuh"
#include "energy_solver.cuh"
#include "collision_integral.cuh"
#include "../include/config.hpp"

#include <cublas_v2.h>
#include <cusparse.h>
#include <memory>
#include <vector>
#include <string>
#include <unordered_map>
#include <utility>

// 网格参数结构体
struct GridParams {
    int Nx, Ny, Nz, Ng, Nmu, Nom;
    double Lx, Ly, Lz, Lu, Lv, Lg;
    // Lower energy face.  The legacy solver used 1 MeV everywhere.
    double energy_min = 1.0;
    double dt, dy, dz, dg, du, dv;
    
    void computeDeltas();
};

// 物理参数
struct PhysicsParams {
    double sig_E;
    double a_1, a_2;
    double C_c;
    double beam_energy;
    // Default zero preserves the original single-Gaussian source spectrum.
    double energy_tail_fraction;
    double energy_tail_offset;
    double energy_tail_sigma;
    double density;
    double energy_density;
    double stopping_power_scale;
    double straggling_scale;
    double bone_low_energy_stopping_scale;
    double bone_low_energy_straggling_scale;
    double primary_stopping_power_scale;
    double primary_straggling_scale;
    double primary_bone_low_energy_stopping_scale;
    double primary_bone_low_energy_straggling_scale;
    // Diagnostic absolute S(E), MeV cm^2/g, shared by primary and secondary.
    std::vector<double> stopping_absolute_mass_faces;
    std::vector<double> primary_stopping_scale_faces;
    std::vector<double> primary_straggling_scale_centers;
    std::vector<double> primary_straggling_scale_faces;
    std::vector<double> primary_straggling_absolute_centers;
    std::vector<double> primary_straggling_absolute_faces;
    std::vector<double> primary_rangeout_removal_centers;
    double sigma_loss_scale;
    double sigma_source_scale;
    double loss_dose_fraction;
    std::vector<double> loss_dose_fraction_table;
    std::vector<double> loss_deposit_energy_table;
    bool loss_energy_ramp;
    double loss_ramp_low_energy;
    double loss_ramp_high_energy;
    double loss_ramp_low_scale;
    double loss_ramp_high_scale;
    bool source_energy_ramp;
    double source_ramp_low_energy;
    double source_ramp_high_energy;
    double source_ramp_low_scale;
    double source_ramp_high_scale;
    std::string material_name;
    std::string secondary_material_name;
    std::string secondary_data_path;
    // Optional sparse [input_group output_group probability] P1 replacement.
    // Empty preserves the legacy exponential energy kernel.
    std::string secondary_energy_kernel_path;
    // Optional sparse [input_group output_group weighted_Q1] source override.
    std::string secondary_source_q1_kernel_path;
    // Optional sparse [input_group input_angle output_angle probability] P2
    // replacement. Rows may sum below one to represent angular escape.
    std::string secondary_angle_kernel_path;
    // Optional sparse DG(P1) [input_group output_group K11 K12 K21 K22]
    // conditional primary continuous energy-loss kernel.  This is an
    // experimental FLUKA transition path and is not part of --paper-strict.
    std::string primary_energy_loss_modal_kernel_path;
    std::string primary_energy_loss_modal_kernel_after_path;
    double primary_energy_loss_modal_kernel_start_depth;
    double primary_energy_loss_modal_kernel_end_depth;
    double primary_energy_loss_modal_kernel_switch_depth;
    bool lite_memory;
    bool streaming_full;
    bool primary_only;
    bool legacy_energy;
    bool eq15_straggling;
    bool cache_strict_energy_factors;
    bool save_energy_moments;
    bool save_energy_flux;
    bool flux_idd;
    bool conservative_idd;
    bool ledger_idd;
    bool save_energy_components;
    bool save_local_stopping_dose;
    bool primary_idd_rangeout_kernel;
    double primary_idd_rangeout_theta;
    double primary_idd_rangeout_width;
    double primary_idd_rangeout_beta;
    double primary_idd_rangeout_width_exponent;
    bool energy_only;
    bool no_transport;
    bool no_angle;
    bool no_spatial_clipping;
    bool zero_yz_inflow;
    bool first_order_transport;
    int transport_limiter;
    double transport_limiter_beta;
    int transport_scheme;
    bool no_zero_chunk_skip;
    bool no_fused_stream_boundary;
    bool profile_steps;
    bool save_psi_depth_history;
    // Save the four discrete Eq. (10a) primary RHS terms, integrated over
    // y/z/u/v for every energy DG coefficient and depth substep.
    bool save_eq10a_term_history;
    bool initial_energy_dg_projection;
    bool discrete_angle_delta;
    bool normalize_initial_mass;
    bool trapezoidal_yz;
    bool dose_catastrophic_loss;
    bool primary_dose_exclude_loss;
    bool total_primary_dose_exclude_loss;
    bool secondary_loss_from_secondary_data;
    bool calibrate_cross_sections;
    bool low_energy_cross_section_correction;
    bool low_energy_loss_correction;
    bool subtract_secondary_source_energy;
    bool legacy_secondary_source_dg;
    bool catastrophic_loss_source_ledger;
    bool catastrophic_loss_local_deposit_energy;
    bool legacy_secondary_angle_kernel;
    bool bone_stopping_correction;
    bool bone_straggling_correction;
    bool primary_bone_stopping_correction;
    bool primary_bone_straggling_correction;
    bool t_weighted_sipg_penalty;
    bool strict_t_noflux_boundary;
    bool secondary_outflow_slope_reconstruction;
    bool strict_secondary_source_slope;
    bool secondary_source_q1_only;
    bool strict_dose_omit_t;
    bool secondary_dose_slope_only;
    bool secondary_dose_exclude_loss;
    bool secondary_dose_include_loss;
    bool secondary_source_energy_exclude;
    // Experimental third-part secondary Eq.24 IDD functional.
    bool secondary_eq24_formula;
    // Eq.13 variant: reverse only the secondary source-energy integral.
    // The primary catastrophic-loss add-back remains positive in Eq. (7),
    // Eq. (9), Eq. (11), and Eq. (13).
    bool secondary_eq13_formula;
    double secondary_dose_scale;
    double secondary_loss_dose_scale;
    bool paper_strict;
    bool projected_source_weak_form;
    int scattering_table_rows;
    int scattering_smoothing_window;
    int streaming_lane_chunk;
    int streaming_energy_chunk;
    std::string streaming_dir;
    std::vector<double> spot_depths;
    std::vector<double> uv_dose_depths;
    std::string spot_prefix;
    int idd_stride;
    // Split each reported depth cell into this many Strang substeps while
    // retaining the requested output-depth grid.
    int depth_substeps;
    // Optional diagnostic output at every depth substep; idd_output.txt
    // remains on the requested output-depth grid.
    bool save_substep_idd;
};

struct StepProfile {
    double energy_seconds = 0.0;
    double transport_seconds = 0.0;
    double angle_seconds = 0.0;
    double diagnostics_seconds = 0.0;
    double total_seconds = 0.0;
    EnergyTiming energy_timing;
    double primary_energy_solve_seconds = 0.0;
    size_t streaming_chunks_total = 0;
    size_t streaming_chunks_skipped = 0;
    int steps = 0;
};

class HostDoubleBuffer {
private:
    double* ptr;
    size_t capacity;
    bool pinned;
    std::vector<double> pageable;

    void releasePinned();

public:
    HostDoubleBuffer();
    ~HostDoubleBuffer();
    HostDoubleBuffer(const HostDoubleBuffer&) = delete;
    HostDoubleBuffer& operator=(const HostDoubleBuffer&) = delete;

    void resize(size_t count);
    double* data();
};

// BFPn求解器主类
class BFPnSolver {
private:
    GridParams grid;
    PhysicsParams phys;
    
    // CUDA句柄
    cublasHandle_t cublas_handle;
    cusparseHandle_t cusparse_handle;
    
    // 子求解器
    std::unique_ptr<AngleDiffusionSolver> angle_solver;
    std::unique_ptr<SpatialTransportSolver> transport_solver;
    // Independent scratch space for the primary DG slope.  It lets the two
    // modal coefficients advance on separate CUDA streams in primary-only
    // full-memory runs.
    std::unique_ptr<AngleDiffusionSolver> angle_solver_slope;
    std::unique_ptr<SpatialTransportSolver> transport_solver_slope;
    std::unique_ptr<EnergyDepositionSolver> energy_solver;
    std::unique_ptr<CollisionIntegral> collision_solver;
    
    // 多流并行
    cudaStream_t stream_primary[2];
    cudaStream_t stream_secondary;
    cudaStream_t stream_collision;
    cudaEvent_t event_primary_ready;
    cudaEvent_t event_collision_done;
    
    // 设备数据
    DeviceArray<double> d_F, d_f_F;       // 主质子
    DeviceArray<double> d_F1, d_f_F1;     // 二次质子
    // Primary endpoint before an energy half-step in the full-memory coupled path.
    DeviceArray<double> d_primary_stage_F, d_primary_stage_f_F;
    // Full-memory scratch for the literal Eq. (15) SIPG block-CN update.
    // This mirrors the strict streaming energy path so both storage modes
    // advance the same discrete operator.
    DeviceArray<double> d_full_strict_F_new, d_full_strict_f_new;
    DeviceArray<double> d_full_primary_strict_factors;
    DeviceArray<double> d_full_secondary_strict_factors;
    double full_strict_factors_dt = 0.0;
    double full_strict_factors_dg = 0.0;
    double full_strict_factors_density = 0.0;
    bool full_strict_factors_t_weighted_penalty = false;
    bool full_strict_factors_t_noflux_boundary = false;
    bool full_primary_strict_factors_valid = false;
    bool full_secondary_strict_factors_valid = false;
    DeviceArray<double> d_full_secondary_source, d_full_secondary_source_old;
    DeviceArray<double> d_reduction_sums;  // GPU归约临时缓冲
    DeviceArray<double> d_reduction_scratch;
    // Per-(energy,lane-block) partial sums for the Eq. (10a) term history.
    DeviceArray<double> d_eq10a_term_partials;
    DeviceArray<double> d_eq10a_state_F, d_eq10a_state_f;
    DeviceArray<double> d_energy_moments;   // [Ng][2] energy moment diagnostics
    DeviceArray<double> d_spot_plane;      // YZ dose plane output buffer
    DeviceArray<double> d_uv_dose_plane;   // Primary, secondary and total per angle
    
    // 物理量数组
    DeviceArray<double> d_mu;              // 截面数据 [Ng][3]
    DeviceArray<double> d_sigma_c;         // loss/dose total cross section [Ng]
    DeviceArray<double> d_sigma_source;    // secondary-production cross section [Ng]
    DeviceArray<double> d_loss_dose_fraction; // local loss-dose deposition fraction [Ng]
    DeviceArray<double> d_loss_deposit_energy; // local catastrophic-loss deposited energy [Ng]
    DeviceArray<double> d_S_s;             // 阻止本领 [Ng+1]
    DeviceArray<double> d_T_c;             // T centers [Ng], then faces [Ng+1]
    DeviceArray<double> d_primary_sigma_c; // primary-only loss/range-out cross section [Ng]
    DeviceArray<double> d_primary_S_s;     // primary-only stopping power [Ng+1]
    DeviceArray<double> d_primary_T_c;     // primary-only T centers/faces
    DeviceArray<double> d_sig_trg;         // 传输截面 [Ng]
    DeviceArray<double> d_en;              // 能量网格 [Ng+1]
    DeviceArray<double> d_y, d_z;          // 空间网格
    DeviceArray<double> d_Omend;           // 角度方向 [NmuNom][2]
    DeviceArray<double> d_utemp, d_vtemp;  // 角度辅助
    
    // 内核数组
    DeviceArray<double> d_ker_e, d_ker_e1, d_ker_e2;  // 能量核
    DeviceArray<double> d_ker_v;                      // 角度核 [Ng][Nangle][Nangle]
    DeviceArray<int> d_ker_v_col_ptr, d_ker_v_in_idx; // streaming source sparse angle kernel
    DeviceArray<double> d_ker_v_sparse_values;
    DeviceArray<int> d_ker_e_begin, d_ker_e_end;      // Legacy contiguous source-energy ranges
    DeviceArray<int> d_ker_e_ptr, d_ker_e_in_idx;     // CSR nonzero source-energy entries by output group
    DeviceArray<int> d_ker_e_tile_ptr, d_ker_e_tile_in_idx; // CSR union for each 4-output source tile
    DeviceArray<int> d_primary_loss_modal_ptr;
    DeviceArray<int> d_primary_loss_modal_in_idx;
    DeviceArray<int> d_primary_loss_modal_input_mask;
    DeviceArray<double> d_primary_loss_modal_survival;
    DeviceArray<double> d_primary_loss_modal_coeffs;
    DeviceArray<double> d_primary_loss_modal_out_energy_coeffs;
    int primary_loss_modal_nnz = 0;
    double primary_loss_modal_dx = 0.0;
    DeviceArray<int> d_primary_loss_modal_after_ptr;
    DeviceArray<int> d_primary_loss_modal_after_in_idx;
    DeviceArray<int> d_primary_loss_modal_after_input_mask;
    DeviceArray<double> d_primary_loss_modal_after_survival;
    DeviceArray<double> d_primary_loss_modal_after_coeffs;
    DeviceArray<double> d_primary_loss_modal_after_out_energy_coeffs;
    int primary_loss_modal_after_nnz = 0;
    double primary_loss_modal_after_dx = 0.0;

    // Out-of-core streaming state for full-grid development.
    DeviceArray<double> d_stream_F, d_stream_f_F;
    DeviceArray<double> d_stream_F1, d_stream_f_F1;
    DeviceArray<double> d_stream_primary_F, d_stream_primary_f_F;
    DeviceArray<double> d_stream_old_F, d_stream_old_f_F;
    DeviceArray<double> d_stream_modal_old_F, d_stream_modal_old_f;
    // Strict Eq. (15) SIPG operator blocks and block-Thomas factors (20 * Ng).
    DeviceArray<double> d_stream_primary_energy_factors;
    DeviceArray<double> d_stream_secondary_energy_factors;
    int stream_strict_factors_groups = 0;
    double stream_strict_factors_dt = 0.0;
    double stream_strict_factors_dg = 0.0;
    double stream_strict_factors_density = 0.0;
    bool stream_strict_factors_t_weighted_penalty = false;
    bool stream_strict_factors_t_noflux_boundary = false;
    bool stream_primary_strict_factors_valid = false;
    bool stream_secondary_strict_factors_valid = false;
    DeviceArray<double> d_stream_carry_old_F, d_stream_carry_old_f;
    DeviceArray<double> d_stream_carry_new_F, d_stream_carry_new_f;
    std::string stream_F_path, stream_f_F_path;
    std::string stream_F1_path, stream_f_F1_path;
    // Primary state immediately before an energy half-step.  The coupled
    // secondary CN update uses this and the post-step state for trapezoidal
    // source centering.
    std::string stream_primary_stage_F_path, stream_primary_stage_f_F_path;
    std::string stream_source_path;
    mutable std::unordered_map<std::string, int> stream_fds;
    std::unordered_map<std::string, int> stream_max_active_energy;
    bool stream_source_energy_nonincreasing = true;
    HostDoubleBuffer h_stream_lane;
    HostDoubleBuffer h_stream_f_lane;
    HostDoubleBuffer h_stream_primary_lane;
    HostDoubleBuffer h_stream_primary_f_lane;
    HostDoubleBuffer h_stream_primary_old_lane;
    HostDoubleBuffer h_stream_primary_old_f_lane;
    HostDoubleBuffer h_stream_chunk;
    HostDoubleBuffer h_stream_f_chunk;

public:
    BFPnSolver(const GridParams& g, const PhysicsParams& p);
    ~BFPnSolver();
    
    // 禁止拷贝
    BFPnSolver(const BFPnSolver&) = delete;
    BFPnSolver& operator=(const BFPnSolver&) = delete;
    
    // 初始化
    void initialize(const std::string& data_path);
    void initializeDistribution();
    
    // 求解
    void solve(double tFinal);
    
    // 保存结果
    void saveResults(const std::vector<double>& values, const std::string& filename);
    void savePrimaryRangeoutIdd(const std::vector<double>& values);
    void savePrimaryRangeoutIdd(const std::vector<std::pair<double, double>>& values);
    void saveDepthResults(const std::vector<std::pair<double, double>>& values,
                          const std::string& filename);
    void saveEnergyMoments(const std::vector<double>& values, const std::string& filename);
    void saveEnergySummary(const std::vector<std::pair<double, std::vector<double>>>& values,
                           const std::string& filename);
    void saveEnergyFlux(const std::vector<std::pair<double, std::vector<double>>>& values,
                        const std::string& filename);
    void saveEnergyComponents(const std::vector<std::pair<double, std::vector<double>>>& values,
                              const std::string& filename);

private:
    void allocateMemory();
    void preflightMemory() const;
    void freeMemory();
    void initializeKernels();
    void initializePrimaryEnergyLossModalKernel();
    void initializePhysicsQuantities();
    
    // 单步求解
    void stepPrimary(int ping, double t, StepProfile* profile = nullptr);
    void stepCoupled(StepProfile* profile = nullptr);
    void stepPrimaryEnergyOnly(StepProfile* profile = nullptr);
    void strictEnergyStepFull(double* F, double* f_F, const double* source,
                              bool is_secondary, double dt, cudaStream_t stream);
    void strictEnergyStepFullInto(const double* F, const double* f_F,
                                  double* F_new, double* f_F_new,
                                  const double* source, bool is_secondary,
                                  double dt, cudaStream_t stream);
    void stepLitePrimary();
    void solveStreamingFull(double tFinal);
    void initializeStreamingStore();
    void cleanupStreamingStore();
    void readStore(const std::string& path, size_t element_offset,
                   double* dst, size_t count) const;
    void writeStore(const std::string& path, size_t element_offset,
                    const double* src, size_t count) const;
    int getStoreFd(const std::string& path) const;
    const double* reduceDevicePartials(size_t count, cudaStream_t stream = 0);
    double reducePartialsToHost(size_t count, cudaStream_t stream = 0);
    void streamingEnergyStep(const std::string& F_path,
                             const std::string& f_F_path,
                             const std::string* primary_F_path,
                             const std::string* primary_f_F_path,
                             bool is_secondary,
                             double dt,
                             double* idd_accum = nullptr,
                             bool reuse_secondary_source = false,
                             const std::string* secondary_source_cache_path = nullptr,
                             bool read_cached_secondary_source = false,
                             bool write_cached_secondary_source = false,
                             EnergyTiming* timing = nullptr,
                             const std::string* primary_old_F_path = nullptr,
                             const std::string* primary_old_f_F_path = nullptr,
                             const std::string* snapshot_F_path = nullptr,
                             const std::string* snapshot_f_F_path = nullptr,
                             double* total_primary_idd_accum = nullptr,
                             double modal_step_start_depth = -1.0,
                             bool modal_apply_full_step = false);
    void streamingTransportStep(const std::string& F_path, double dt, bool preserve_sign = false);
    void streamingTransportPairStep(const std::string& F_path,
                                    const std::string& f_F_path,
                                    double dt);
    void streamingAngleStep(const std::string& F_path, double dt);
    void streamingAnglePairStep(const std::string& F_path,
                                const std::string& f_F_path,
                                double dt);
    void streamingTransportAngleTransportPairStep(const std::string& F_path,
                                                  const std::string& f_F_path,
                                                  double transport_dt,
                                                  double angle_dt,
                                                  StepProfile* profile = nullptr,
                                                  bool fuse_energy = false,
                                                  double energy_dt = 0.0,
                                                  double* idd_accum = nullptr,
                                                  double* total_primary_idd_accum = nullptr);
    double computeScalarDoseProxy();
    double computeEnergyFlux(const double* F, const double* f_F);
    double computeIntegratedDepthDose(bool include_secondary = false);
    double computeIntegratedDepthDoseLite();
    std::vector<double> computeEnergyMoments();
    std::vector<double> computeSpotDosePlane();
    void saveSpotPlane(double requested_depth, double actual_depth);
    void saveUvDosePlane(double requested_depth, double actual_depth,
                         double primary_idd, double total_idd);
    void saveSpotPlaneStreaming(double requested_depth, double actual_depth);
    double computeEnergyFluxStreaming(const std::string& F_path,
                                      const std::string& f_F_path);
    double computeLateralEnergyFluxStreaming(const std::string& F_path,
                                             const std::string& f_F_path);
    std::vector<double> computeStrictEnergyComponentsStreaming(
        const std::string& F_path, const std::string& f_F_path,
        bool is_secondary = false);
    double computeStrictEnergyComponentStreaming(const std::string& F_path,
                                                 const std::string& f_F_path,
                                                 int mode,
                                                 bool is_secondary = false);
    double computeSecondarySourceEnergyStreaming();
    double computeIntegratedDepthDoseStreaming();
    double computeLocalStoppingDoseStreaming(const std::string& F_path,
                                             const std::string& f_F_path);
    std::vector<double> computeEnergySummaryStreaming(const std::string& F_path,
                                                      const std::string& f_F_path);
    std::vector<double> computePsiHistoryIntegralStreaming(const std::string& F_path,
                                                            const std::string& f_F_path) const;
    std::vector<double> computeEq10aTermIntegralStreaming(
        const std::string& F_path, const std::string& f_F_path);
    
    // 辅助函数
    void computeCrossSections();
    void computeStoppingPower();
    void computeStraggling();
    void computeTransportCrossSection();
};

#endif
