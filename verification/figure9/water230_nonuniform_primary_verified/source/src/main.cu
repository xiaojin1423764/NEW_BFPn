// src/main.cu
#include "bfpm_solver.cuh"
#include "../include/config.hpp"
#include <iostream>
#include <string>
#include <sstream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <limits>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>

namespace {
std::vector<double> parseDepthList(const std::string& text) {
    std::vector<double> values;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            values.push_back(std::stod(item));
        }
    }
    return values;
}

std::vector<std::pair<double, double>> parseLossDoseFractionTable(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open loss-dose fraction table: " + path);
    }
    std::vector<std::pair<double, double>> rows;
    std::string line;
    while (std::getline(in, line)) {
        const size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        std::replace(line.begin(), line.end(), ',', ' ');
        std::stringstream ss(line);
        std::string first;
        std::string second;
        if (!(ss >> first >> second)) {
            continue;
        }
        try {
            rows.emplace_back(std::stod(first), std::stod(second));
        } catch (const std::exception&) {
            continue;
        }
    }
    if (rows.empty()) {
        throw std::runtime_error("Loss-dose fraction table has no numeric rows: " + path);
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& row : rows) {
        if (row.second < 0.0) {
            throw std::runtime_error("Loss-dose fraction table requires nonnegative values");
        }
    }
    return rows;
}

std::vector<std::pair<double, double>> parseEnergyValueTable(
    const std::string& path,
    const std::string& label
) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open " + label + " table: " + path);
    }
    std::vector<std::pair<double, double>> rows;
    std::string line;
    while (std::getline(in, line)) {
        const size_t comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        std::replace(line.begin(), line.end(), ',', ' ');
        std::stringstream ss(line);
        std::string first;
        std::string second;
        if (!(ss >> first >> second)) {
            continue;
        }
        try {
            rows.emplace_back(std::stod(first), std::stod(second));
        } catch (const std::exception&) {
            continue;
        }
    }
    if (rows.empty()) {
        throw std::runtime_error(label + " table has no numeric rows: " + path);
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& row : rows) {
        if (row.second < 0.0) {
            throw std::runtime_error(label + " table requires nonnegative values");
        }
    }
    return rows;
}

std::vector<double> resampleLossDoseFractionTable(
    const std::vector<std::pair<double, double>>& rows,
    int ng,
    double dg,
    double energy_min
) {
    std::vector<double> values(ng);
    for (int g = 0; g < ng; ++g) {
        const double energy = (g + 0.5) * dg + energy_min;
        auto hi = std::lower_bound(
            rows.begin(), rows.end(), energy,
            [](const auto& row, double value) { return row.first < value; });
        if (hi == rows.begin()) {
            values[g] = hi->second;
        } else if (hi == rows.end()) {
            values[g] = rows.back().second;
        } else {
            const auto lo = hi - 1;
            const double span = std::max(hi->first - lo->first, 1.0e-12);
            const double t = (energy - lo->first) / span;
            values[g] = (1.0 - t) * lo->second + t * hi->second;
        }
    }
    return values;
}

std::vector<double> resampleEnergyValueTable(
    const std::vector<std::pair<double, double>>& rows,
    int ng,
    double dg,
    double energy_min
) {
    std::vector<double> values(ng);
    for (int g = 0; g < ng; ++g) {
        const double energy = (g + 0.5) * dg + energy_min;
        auto hi = std::lower_bound(
            rows.begin(), rows.end(), energy,
            [](const auto& row, double value) { return row.first < value; });
        if (hi == rows.begin()) {
            values[g] = hi->second;
        } else if (hi == rows.end()) {
            values[g] = rows.back().second;
        } else {
            const auto lo = hi - 1;
            const double span = std::max(hi->first - lo->first, 1.0e-12);
            const double t = (energy - lo->first) / span;
            values[g] = (1.0 - t) * lo->second + t * hi->second;
        }
    }
    return values;
}

std::vector<double> resampleEnergyValueTableAt(
    const std::vector<std::pair<double, double>>& rows,
    const std::vector<double>& energies
) {
    std::vector<double> values(energies.size());
    for (size_t g = 0; g < energies.size(); ++g) {
        const double energy = energies[g];
        auto hi = std::lower_bound(
            rows.begin(), rows.end(), energy,
            [](const auto& row, double value) { return row.first < value; });
        if (hi == rows.begin()) {
            values[g] = hi->second;
        } else if (hi == rows.end()) {
            values[g] = rows.back().second;
        } else {
            const auto lo = hi - 1;
            const double span = std::max(hi->first - lo->first, 1.0e-12);
            const double t = (energy - lo->first) / span;
            values[g] = (1.0 - t) * lo->second + t * hi->second;
        }
    }
    return values;
}

std::string absolutePath(const std::string& path) {
    if (!path.empty() && path.front() == '/') {
        return path;
    }
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd))) {
        throw std::runtime_error(std::string("Cannot determine working directory: ") +
                                 std::strerror(errno));
    }
    return std::string(cwd) + "/" + path;
}

void createDirectories(const std::string& path) {
    for (size_t end = 1; end <= path.size(); ++end) {
        if (end != path.size() && path[end] != '/') {
            continue;
        }
        const std::string prefix = path.substr(0, end);
        if (prefix.empty()) {
            continue;
        }
        if (mkdir(prefix.c_str(), 0777) != 0 && errno != EEXIST) {
            throw std::runtime_error("Cannot create output directory " + prefix + ": " +
                                     std::strerror(errno));
        }
    }
}

int parseTransportLimiter(const std::string& name) {
    if (name == "paper" || name == "muscl") return 0;
    if (name == "upwind" || name == "first-order") return 1;
    if (name == "minmod") return 2;
    if (name == "mc" || name == "monotonized-central") return 3;
    if (name == "gminmod" || name == "generalized-minmod") return 4;
    if (name == "vanleer" || name == "van-leer") return 5;
    if (name == "vanalbada" || name == "van-albada") return 6;
    throw std::runtime_error("Unknown transport limiter: " + name);
}

std::string transportLimiterName(int limiter) {
    switch (limiter) {
    case 0: return "paper MUSCL";
    case 1: return "first-order upwind diagnostic";
    case 2: return "minmod TVD";
    case 3: return "MC TVD";
    case 4: return "generalized-minmod TVD";
    case 5: return "van Leer TVD";
    case 6: return "van Albada TVD";
    default: return "unknown";
    }
}

int parseTransportScheme(const std::string& name) {
    if (name == "explicit" || name == "heun" || name == "predictor-corrector") return 0;
    if (name == "paper-cn" || name == "cn") return 1;
    throw std::runtime_error("Unknown transport scheme: " + name);
}

std::string transportSchemeName(int scheme) {
    if (scheme == 1) return "paper-cn";
    return "explicit";
}
}

void printGPUInfo() {
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    
    std::cout << "Found " << deviceCount << " CUDA device(s)" << std::endl;
    
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
        
        std::cout << "\nDevice " << i << ": " << prop.name << std::endl;
        std::cout << "  Compute Capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "  Total Memory: " << prop.totalGlobalMem / (1024*1024) << " MB" << std::endl;
        std::cout << "  Multiprocessors: " << prop.multiProcessorCount << std::endl;
        std::cout << "  Max Threads/Block: " << prop.maxThreadsPerBlock << std::endl;
    }
    std::cout << std::endl;
}

int main(int argc, char** argv) {
    // 解析命令行参数
    std::string data_path = "./data";
    bool data_path_set = false;
    std::string material_name;
    double tFinal = 40.0;
    bool test_mode = false;
    int nx = DefaultGrid::NX;
    int ny = DefaultGrid::NY;
    int nz = DefaultGrid::NZ;
    int ng = DefaultGrid::NG;
    int nmu = DefaultGrid::NMU;
    int nom = DefaultGrid::NOM;
    double ly = DefaultGrid::LY;
    double lz = DefaultGrid::LZ;
    double lx = DefaultGrid::LX;
    double lu = DefaultGrid::LU;
    double lv = DefaultGrid::LV;
    double beam_energy = 230.0;
    double energy_min = 1.0;
    double sigma_e = 1.0;
    double energy_tail_fraction = 0.0;
    double energy_tail_offset = 0.0;
    double energy_tail_sigma = 1.0;
    double sigma_yz = 0.1;
    double density = 1.0;
    double energy_density = 1.0;
    double stopping_power_scale = 1.0;
    double straggling_scale = 1.0;
    double bone_low_energy_stopping_scale = 1.0;
    double bone_low_energy_straggling_scale = 1.0;
    double sigma_loss_scale = 1.0;
    double sigma_source_scale = 1.0;
    double loss_dose_fraction = 1.0;
    std::string loss_dose_fraction_table_path;
    std::string loss_deposit_energy_table_path;
    std::string stopping_absolute_table_path;
    std::string primary_stopping_scale_table_path;
    std::string primary_straggling_scale_table_path;
    std::string primary_straggling_absolute_table_path;
    std::string primary_rangeout_removal_table_path;
    bool loss_energy_ramp = false;
    double loss_ramp_low_energy = 0.0;
    double loss_ramp_high_energy = 0.0;
    double loss_ramp_low_scale = 1.0;
    double loss_ramp_high_scale = 1.0;
    bool source_energy_ramp = false;
    double source_ramp_low_energy = 0.0;
    double source_ramp_high_energy = 0.0;
    double source_ramp_low_scale = 1.0;
    double source_ramp_high_scale = 1.0;
    bool lite_memory = false;
    bool streaming_full = false;
    bool primary_only = false;
    bool legacy_energy = false;
    bool eq15_straggling = false;
    bool cache_strict_energy_factors = false;
    bool save_energy_moments = false;
    bool save_energy_flux = false;
    bool flux_idd = false;
    bool conservative_idd = false;
    bool ledger_idd = false;
    bool save_energy_components = false;
    bool save_local_stopping_dose = false;
    bool primary_idd_rangeout_kernel = false;
    double primary_idd_rangeout_theta = 87.5;
    double primary_idd_rangeout_width = 4.0;
    double primary_idd_rangeout_beta = 0.38;
    double primary_idd_rangeout_width_exponent = 1.0;
    bool energy_only = false;
    bool no_transport = false;
    bool no_angle = false;
    bool no_spatial_clipping = false;
    bool first_order_transport = false;
    int transport_limiter = 0;
    double transport_limiter_beta = 1.0;
    int transport_scheme = 0;
    bool legacy_yz_clamped_boundary = false;
    bool no_zero_chunk_skip = false;
    bool no_fused_stream_boundary = false;
    bool profile_steps = false;
    bool save_psi_depth_history = false;
    bool save_eq10a_term_history = false;
    bool initial_energy_dg_projection = false;
    bool discrete_angle_delta = false;
    // Opt-in guard for mono-directional beams on even zero-boundary grids.
    // The legacy path remains unchanged unless this flag is supplied.
    bool discrete_angle_axis_lock = false;
    bool normalize_initial_mass = false;
    bool trapezoidal_yz = false;
    bool dose_catastrophic_loss = true;
    bool primary_dose_exclude_loss = false;
    bool total_primary_dose_exclude_loss = false;
    bool secondary_loss_from_secondary_data = false;
    bool calibrate_cross_sections = false;
    bool low_energy_cross_section_correction = false;
    bool low_energy_loss_correction = false;
    bool subtract_secondary_source_energy = false;
    bool legacy_secondary_source_dg = false;
    bool catastrophic_loss_source_ledger = false;
    bool catastrophic_loss_local_deposit_energy = false;
    bool legacy_secondary_angle_kernel = false;
    bool bone_stopping_correction = true;
    bool bone_straggling_correction = true;
    bool t_weighted_sipg_penalty = true;
    bool strict_t_noflux_boundary = false;
    bool secondary_outflow_slope_reconstruction = false;
    bool strict_secondary_source_slope = false;
    bool secondary_source_q1_only = true;
    bool legacy_secondary_source_modal_mix = false;
    bool strict_dose_omit_t = false;
    bool secondary_dose_slope_only = false;
    bool secondary_dose_exclude_loss = false;
    bool secondary_dose_include_loss = false;
    bool secondary_source_energy_exclude = false;
    bool secondary_eq24_formula = false;
    bool secondary_eq13_formula = false;
    double secondary_dose_scale = 1.0;
    double secondary_loss_dose_scale = 1.0;
    bool paper_strict = false;
    bool projected_source_weak_form = false;
    std::string secondary_material_name;
    std::string secondary_data_path;
    std::string secondary_energy_kernel_path;
    std::string secondary_source_q1_kernel_path;
    std::string secondary_angle_kernel_path;
    std::string primary_energy_loss_modal_kernel_path;
    std::string primary_energy_loss_modal_kernel_after_path;
    double primary_energy_loss_modal_kernel_start_depth = 0.0;
    double primary_energy_loss_modal_kernel_end_depth =
        std::numeric_limits<double>::infinity();
    double primary_energy_loss_modal_kernel_switch_depth = -1.0;
    int scattering_table_rows = 0;
    int scattering_smoothing_window = 0;
    int streaming_lane_chunk = 262144;
    int streaming_energy_chunk = 128;
    int idd_stride = 1;
    int depth_substeps = 1;
    bool save_substep_idd = false;
    std::string streaming_dir = "/tmp";
    std::string output_dir;
    std::vector<double> spot_depths;
    std::vector<double> uv_dose_depths;
    std::string spot_prefix = "spot";
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) {
            data_path = argv[++i];
            data_path_set = true;
        } else if (arg == "--output-dir" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--time" && i + 1 < argc) {
            tFinal = std::stod(argv[++i]);
        } else if (arg == "--energy" && i + 1 < argc) {
            beam_energy = std::stod(argv[++i]);
        } else if (arg == "--energy-min" && i + 1 < argc) {
            energy_min = std::stod(argv[++i]);
        } else if (arg == "--sigma-e" && i + 1 < argc) {
            sigma_e = std::stod(argv[++i]);
        } else if (arg == "--energy-tail" && i + 3 < argc) {
            energy_tail_fraction = std::stod(argv[++i]);
            energy_tail_offset = std::stod(argv[++i]);
            energy_tail_sigma = std::stod(argv[++i]);
        } else if (arg == "--rho" && i + 1 < argc) {
            density = std::stod(argv[++i]);
            energy_density = density;
        } else if (arg == "--stopping-table" && i + 1 < argc) {
            stopping_absolute_table_path = argv[++i];
        } else if (arg == "--stopping-scale" && i + 1 < argc) {
            stopping_power_scale = std::stod(argv[++i]);
        } else if (arg == "--straggling-scale" && i + 1 < argc) {
            straggling_scale = std::stod(argv[++i]);
        } else if (arg == "--bone-low-energy-stopping-scale" && i + 1 < argc) {
            bone_low_energy_stopping_scale = std::stod(argv[++i]);
        } else if (arg == "--bone-low-energy-straggling-scale" && i + 1 < argc) {
            bone_low_energy_straggling_scale = std::stod(argv[++i]);
        } else if (arg == "--sigma-loss-scale" && i + 1 < argc) {
            sigma_loss_scale = std::stod(argv[++i]);
        } else if (arg == "--loss-dose-fraction" && i + 1 < argc) {
            loss_dose_fraction = std::stod(argv[++i]);
        } else if (arg == "--loss-dose-fraction-table" && i + 1 < argc) {
            loss_dose_fraction_table_path = argv[++i];
        } else if (arg == "--loss-deposit-energy-table" && i + 1 < argc) {
            loss_deposit_energy_table_path = argv[++i];
            catastrophic_loss_local_deposit_energy = true;
        } else if (arg == "--primary-stopping-scale-table" && i + 1 < argc) {
            primary_stopping_scale_table_path = argv[++i];
        } else if (arg == "--primary-straggling-scale-table" && i + 1 < argc) {
            primary_straggling_scale_table_path = argv[++i];
        } else if (arg == "--primary-straggling-absolute-table" && i + 1 < argc) {
            primary_straggling_absolute_table_path = argv[++i];
        } else if (arg == "--primary-rangeout-removal-table" && i + 1 < argc) {
            primary_rangeout_removal_table_path = argv[++i];
        } else if (arg == "--loss-energy-ramp" && i + 4 < argc) {
            loss_energy_ramp = true;
            loss_ramp_low_energy = std::stod(argv[++i]);
            loss_ramp_high_energy = std::stod(argv[++i]);
            loss_ramp_low_scale = std::stod(argv[++i]);
            loss_ramp_high_scale = std::stod(argv[++i]);
        } else if (arg == "--source-energy-ramp" && i + 4 < argc) {
            source_energy_ramp = true;
            source_ramp_low_energy = std::stod(argv[++i]);
            source_ramp_high_energy = std::stod(argv[++i]);
            source_ramp_low_scale = std::stod(argv[++i]);
            source_ramp_high_scale = std::stod(argv[++i]);
        } else if (arg == "--sigma-source-scale" && i + 1 < argc) {
            sigma_source_scale = std::stod(argv[++i]);
        } else if (arg == "--scattering-table-rows" && i + 1 < argc) {
            scattering_table_rows = std::stoi(argv[++i]);
        } else if (arg == "--scattering-smoothing-window" && i + 1 < argc) {
            scattering_smoothing_window = std::stoi(argv[++i]);
        } else if (arg == "--ny" && i + 1 < argc) {
            ny = std::stoi(argv[++i]);
        } else if (arg == "--nz" && i + 1 < argc) {
            nz = std::stoi(argv[++i]);
        } else if (arg == "--ly" && i + 1 < argc) {
            ly = std::stod(argv[++i]);
        } else if (arg == "--lx" && i + 1 < argc) {
            lx = std::stod(argv[++i]);
        } else if (arg == "--lz" && i + 1 < argc) {
            lz = std::stod(argv[++i]);
        } else if (arg == "--lu" && i + 1 < argc) {
            lu = std::stod(argv[++i]);
        } else if (arg == "--lv" && i + 1 < argc) {
            lv = std::stod(argv[++i]);
        } else if (arg == "--ng" && i + 1 < argc) {
            ng = std::stoi(argv[++i]);
        } else if (arg == "--nmu" && i + 1 < argc) {
            nmu = std::stoi(argv[++i]);
        } else if (arg == "--nom" && i + 1 < argc) {
            nom = std::stoi(argv[++i]);
        } else if (arg == "--material" && i + 1 < argc) {
            std::string material = argv[++i];
            material_name = material;
            if (material == "water") {
                density = 1.0;
                energy_density = 1.0;
            } else if (material == "bone") {
                density = 1.757;
                energy_density = density;
            } else if (material == "air") {
                density = 0.001205;
                energy_density = 0.001205;
            } else {
                std::cerr << "Unknown material: " << material << std::endl;
                return 1;
            }
        } else if (arg == "--secondary-material" && i + 1 < argc) {
            secondary_material_name = argv[++i];
            if (secondary_material_name != "water" &&
                secondary_material_name != "bone" &&
                secondary_material_name != "air") {
                std::cerr << "Unknown secondary material: "
                          << secondary_material_name << std::endl;
                return 1;
            }
        } else if (arg == "--secondary-data" && i + 1 < argc) {
            secondary_data_path = argv[++i];
        } else if (arg == "--secondary-energy-kernel" && i + 1 < argc) {
            secondary_energy_kernel_path = argv[++i];
        } else if (arg == "--secondary-source-q1-kernel" && i + 1 < argc) {
            secondary_source_q1_kernel_path = argv[++i];
        } else if (arg == "--secondary-angle-kernel" && i + 1 < argc) {
            secondary_angle_kernel_path = argv[++i];
        } else if (arg == "--primary-energy-loss-modal-kernel" && i + 1 < argc) {
            primary_energy_loss_modal_kernel_path = argv[++i];
        } else if (arg == "--primary-energy-loss-modal-kernel-start-depth" && i + 1 < argc) {
            primary_energy_loss_modal_kernel_start_depth = std::stod(argv[++i]);
        } else if (arg == "--primary-energy-loss-modal-kernel-end-depth" && i + 1 < argc) {
            primary_energy_loss_modal_kernel_end_depth = std::stod(argv[++i]);
        } else if (arg == "--primary-energy-loss-modal-kernel-after" && i + 1 < argc) {
            primary_energy_loss_modal_kernel_after_path = argv[++i];
        } else if (arg == "--primary-energy-loss-modal-kernel-after-depth" && i + 1 < argc) {
            primary_energy_loss_modal_kernel_switch_depth = std::stod(argv[++i]);
        } else if (arg == "--test") {
            test_mode = true;
        } else if (arg == "--lite-memory") {
            lite_memory = true;
        } else if (arg == "--streaming-full") {
            streaming_full = true;
        } else if (arg == "--primary-only") {
            primary_only = true;
        } else if (arg == "--energy-model" && i + 1 < argc) {
            std::string model = argv[++i];
            if (model == "legacy") {
                legacy_energy = true;
            } else if (model == "eq15") {
                legacy_energy = false;
            } else {
                std::cerr << "Unknown energy model: " << model << std::endl;
                return 1;
            }
        } else if (arg == "--eq15-straggling") {
            eq15_straggling = true;
        } else if (arg == "--cache-strict-energy-factors") {
            cache_strict_energy_factors = true;
        } else if (arg == "--save-energy-moments") {
            save_energy_moments = true;
        } else if (arg == "--save-energy-flux") {
            save_energy_flux = true;
        } else if (arg == "--flux-idd") {
            flux_idd = true;
        } else if (arg == "--conservative-idd") {
            conservative_idd = true;
        } else if (arg == "--ledger-idd") {
            ledger_idd = true;
        } else if (arg == "--save-energy-components") {
            save_energy_components = true;
        } else if (arg == "--save-local-stopping-dose") {
            save_local_stopping_dose = true;
        } else if (arg == "--primary-idd-rangeout-kernel") {
            primary_idd_rangeout_kernel = true;
        } else if (arg == "--primary-idd-rangeout-theta" && i + 1 < argc) {
            primary_idd_rangeout_theta = std::stod(argv[++i]);
        } else if (arg == "--primary-idd-rangeout-width" && i + 1 < argc) {
            primary_idd_rangeout_width = std::stod(argv[++i]);
        } else if (arg == "--primary-idd-rangeout-beta" && i + 1 < argc) {
            primary_idd_rangeout_beta = std::stod(argv[++i]);
        } else if (arg == "--primary-idd-rangeout-width-exponent" && i + 1 < argc) {
            primary_idd_rangeout_width_exponent = std::stod(argv[++i]);
        } else if (arg == "--energy-only") {
            energy_only = true;
        } else if (arg == "--no-transport") {
            no_transport = true;
        } else if (arg == "--no-angle") {
            no_angle = true;
        } else if (arg == "--no-spatial-clipping") {
            no_spatial_clipping = true;
        } else if (arg == "--first-order-transport") {
            first_order_transport = true;
            transport_limiter = 1;
        } else if (arg == "--transport-limiter" && i + 1 < argc) {
            try {
                transport_limiter = parseTransportLimiter(argv[++i]);
            } catch (const std::exception& e) {
                std::cerr << e.what() << std::endl;
                return 1;
            }
        } else if (arg == "--transport-limiter-beta" && i + 1 < argc) {
            transport_limiter_beta = std::stod(argv[++i]);
        } else if (arg == "--transport-scheme" && i + 1 < argc) {
            try {
                transport_scheme = parseTransportScheme(argv[++i]);
            } catch (const std::exception& ex) {
                std::cerr << ex.what() << std::endl;
                return 1;
            }
        } else if (arg == "--legacy-yz-clamped-boundary") {
            legacy_yz_clamped_boundary = true;
        } else if (arg == "--no-zero-chunk-skip") {
            no_zero_chunk_skip = true;
        } else if (arg == "--no-fused-stream-boundary") {
            no_fused_stream_boundary = true;
        } else if (arg == "--profile-steps") {
            profile_steps = true;
        } else if (arg == "--save-psi-depth-history") {
            save_psi_depth_history = true;
        } else if (arg == "--save-eq10a-term-history") {
            save_eq10a_term_history = true;
        } else if (arg == "--initial-energy-dg-projection") {
            initial_energy_dg_projection = true;
        } else if (arg == "--discrete-angle-delta") {
            discrete_angle_delta = true;
        } else if (arg == "--discrete-angle-axis-lock") {
            discrete_angle_axis_lock = true;
        } else if (arg == "--normalize-initial-mass") {
            normalize_initial_mass = true;
        } else if (arg == "--trapezoidal-yz") {
            trapezoidal_yz = true;
        } else if (arg == "--dose-catastrophic-loss") {
            dose_catastrophic_loss = true;
        } else if (arg == "--stopping-power-dose-only") {
            dose_catastrophic_loss = false;
        } else if (arg == "--primary-dose-exclude-loss") {
            primary_dose_exclude_loss = true;
        } else if (arg == "--total-primary-exclude-loss") {
            total_primary_dose_exclude_loss = true;
        } else if (arg == "--secondary-loss-from-secondary-data") {
            secondary_loss_from_secondary_data = true;
        } else if (arg == "--no-cross-section-calibration") {
            calibrate_cross_sections = false;
        } else if (arg == "--legacy-cross-section-calibration") {
            calibrate_cross_sections = true;
        } else if (arg == "--low-energy-cross-section-correction") {
            low_energy_cross_section_correction = true;
        } else if (arg == "--low-energy-loss-correction") {
            low_energy_loss_correction = true;
        } else if (arg == "--subtract-secondary-source-energy") {
            subtract_secondary_source_energy = true;
        } else if (arg == "--no-secondary-source-subtraction") {
            subtract_secondary_source_energy = false;
        } else if (arg == "--legacy-secondary-source-dg") {
            legacy_secondary_source_dg = true;
        } else if (arg == "--catastrophic-loss-source-ledger") {
            catastrophic_loss_source_ledger = true;
        } else if (arg == "--catastrophic-loss-local-deposit-energy") {
            catastrophic_loss_local_deposit_energy = true;
        } else if (arg == "--legacy-secondary-angle-kernel") {
            legacy_secondary_angle_kernel = true;
        } else if (arg == "--no-bone-stopping-correction") {
            bone_stopping_correction = false;
        } else if (arg == "--no-bone-straggling-correction") {
            bone_straggling_correction = false;
        } else if (arg == "--t-weighted-sipg-penalty") {
            t_weighted_sipg_penalty = true;
        } else if (arg == "--paper-sipg-penalty") {
            t_weighted_sipg_penalty = false;
        } else if (arg == "--strict-t-noflux-boundary") {
            strict_t_noflux_boundary = true;
        } else if (arg == "--secondary-outflow-slope-reconstruction") {
            secondary_outflow_slope_reconstruction = true;
        } else if (arg == "--projected-source-weak-form") {
            projected_source_weak_form = true;
        } else if (arg == "--strict-secondary-source-slope") {
            strict_secondary_source_slope = true;
        } else if (arg == "--secondary-source-q1-only") {
            secondary_source_q1_only = true;
            legacy_secondary_source_modal_mix = false;
        } else if (arg == "--legacy-secondary-source-modal-mix") {
            secondary_source_q1_only = false;
            legacy_secondary_source_modal_mix = true;
        } else if (arg == "--strict-dose-no-t") {
            strict_dose_omit_t = true;
        } else if (arg == "--secondary-dose-slope-only") {
            secondary_dose_slope_only = true;
        } else if (arg == "--secondary-dose-exclude-loss") {
            secondary_dose_exclude_loss = true;
        } else if (arg == "--secondary-dose-include-loss") {
            secondary_dose_include_loss = true;
        } else if (arg == "--no-secondary-source-energy") {
            secondary_source_energy_exclude = true;
        } else if (arg == "--secondary-eq24-formula") {
            secondary_eq24_formula = true;
        } else if (arg == "--secondary-eq13-formula") {
            secondary_eq13_formula = true;
            secondary_eq24_formula = true;
        } else if (arg == "--secondary-dose-scale" && i + 1 < argc) {
            secondary_dose_scale = std::stod(argv[++i]);
        } else if (arg == "--secondary-loss-dose-scale" && i + 1 < argc) {
            secondary_loss_dose_scale = std::stod(argv[++i]);
        } else if (arg == "--paper-strict") {
            paper_strict = true;
        } else if (arg == "--sigma-yz" && i + 1 < argc) {
            sigma_yz = std::stod(argv[++i]);
        } else if (arg == "--lane-chunk" && i + 1 < argc) {
            streaming_lane_chunk = std::stoi(argv[++i]);
        } else if (arg == "--energy-chunk" && i + 1 < argc) {
            streaming_energy_chunk = std::stoi(argv[++i]);
        } else if (arg == "--stream-dir" && i + 1 < argc) {
            streaming_dir = argv[++i];
        } else if (arg == "--idd-stride" && i + 1 < argc) {
            idd_stride = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--depth-substeps" && i + 1 < argc) {
            depth_substeps = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--save-substep-idd") {
            save_substep_idd = true;
        } else if (arg == "--spot-depths" && i + 1 < argc) {
            spot_depths = parseDepthList(argv[++i]);
        } else if (arg == "--uv-dose-depths" && i + 1 < argc) {
            uv_dose_depths = parseDepthList(argv[++i]);
        } else if (arg == "--spot-prefix" && i + 1 < argc) {
            spot_prefix = argv[++i];
        } else if (arg == "--help") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  <Nx>             Optional x grid points (default: " << DefaultGrid::NX << ")\n"
                      << "  --data <path>    Data file directory (default: ./data)\n"
                      << "  --output-dir <path>  Directory for IDD, diagnostics, and relative spot outputs\n"
                      << "  --time <value>   Final simulation time (default: 40.0)\n"
                      << "  --energy <MeV>   Incoming beam energy E0 (default: 230.0)\n"
                      << "  --energy-min <MeV> Lower energy face (default: 1.0; >= 0.1)\n"
                      << "  --sigma-e <MeV>  Initial energy Gaussian sigma (default: 1.0)\n"
                      << "  --energy-tail <fraction> <offset-MeV> <sigma-MeV>  Optional second Gaussian source component\n"
                      << "  --material <name> Material density preset: water, bone, air\n"
                      << "  --secondary-material <name> Diagnostic: use this material's secondary source tables only\n"
                      << "  --secondary-data <path> Use an explicit secondary-source table directory, leaving primary/loss tables from --data\n"
                      << "  --secondary-energy-kernel <path> Sparse input-group/output-group conditional P1 table replacing the exponential energy kernel\n"
                      << "  --secondary-source-q1-kernel <path> Experimental sparse input-group/output-group weighted Q1 source table\n"
                      << "  --secondary-angle-kernel <path> Sparse input-group/input-angle/output-angle P2 table; row sums below one represent angular escape\n"
                      << "  --primary-energy-loss-modal-kernel <path> Experimental sparse DG(P1) primary continuous-loss transition kernel\n"
                      << "  --primary-energy-loss-modal-kernel-start-depth <cm> Delay experimental primary loss kernel until this depth\n"
                      << "  --primary-energy-loss-modal-kernel-end-depth <cm> Stop experimental primary loss kernel at this depth\n"
                      << "  --primary-energy-loss-modal-kernel-after-depth <cm> Depth switch for a second experimental primary loss kernel\n"
                      << "  --primary-energy-loss-modal-kernel-after <path> Experimental primary loss kernel used at/after the switch depth\n"
                      << "  --rho <value>    Override material density in g/cm^3\n"
                      << "  --stopping-scale <value> Diagnostic multiplier for S(E) (default: 1.0)\n"
                      << "  --straggling-scale <value> Diagnostic multiplier for T(E) (default: 1.0)\n"
                      << "  --bone-low-energy-stopping-scale <value> Diagnostic bone S(E) factor at <=100 MeV, tapered to 1 at 230 MeV (default: 1.0)\n"
                      << "  --bone-low-energy-straggling-scale <value> Diagnostic bone T(E) factor at <=100 MeV, tapered to 1 at 230 MeV (default: 1.0)\n"
                      << "  --sigma-loss-scale <value> Diagnostic multiplier for catastrophic loss sigma_c (default: 1.0)\n"
                      << "  --loss-dose-fraction <value> Diagnostic local deposition fraction for the catastrophic-loss dose term only (default: 1.0)\n"
                      << "  --loss-dose-fraction-table <csv> Energy(MeV),fraction table overriding the scalar loss-dose fraction\n"
                      << "  --loss-deposit-energy-table <csv> Energy(MeV),E_local_deposit(MeV) table for catastrophic-loss dose\n"
                      << "  --stopping-table <csv> Diagnostic absolute S(E) in MeV/cm for BOTH primary and secondary; overrides paper S only\n"
                      << "  --primary-stopping-scale-table <csv> Experimental Energy(MeV),scale table for primary stopping/range-out\n"
                      << "  --primary-straggling-scale-table <csv> Experimental Energy(MeV),scale table for primary energy straggling\n"
                      << "  --primary-straggling-absolute-table <csv> Experimental Energy(MeV),absolute T(E) in MeV^2 cm^2/g\n"
                      << "  --primary-rangeout-removal-table <csv> Experimental Energy(MeV),sigma_range(cm^-1) primary-only removal table\n"
                      << "  --loss-energy-ramp <Elo> <Ehi> <Slo> <Shi> Diagnostic linear loss-sigma scale versus energy\n"
                      << "  --sigma-source-scale <value> Diagnostic multiplier for secondary source sigma_c (default: 1.0)\n"
                      << "  --source-energy-ramp <Elo> <Ehi> <Slo> <Shi> Diagnostic linear source-sigma scale versus energy\n"
                      << "  --scattering-table-rows <n> Diagnostic: use only the first n scattering-table rows (default: all)\n"
                      << "  --scattering-smoothing-window <odd n> Diagnostic centred energy-group smoothing for secondary-kernel parameters (default: disabled)\n"
                      << "  --ny <value>     Y grid cells (paper Figure 3 uses 80)\n"
                      << "  --nz <value>     Z grid cells (paper Figure 3 uses 80)\n"
                      << "  --ly <cm>        Y domain width (default: " << DefaultGrid::LY << ")\n"
                      << "  --lx <cm>        X domain depth (default: " << DefaultGrid::LX << ")\n"
                      << "  --lz <cm>        Z domain width (default: " << DefaultGrid::LZ << ")\n"
                      << "  --lu <value>     U angular domain width (default: " << DefaultGrid::LU << ")\n"
                      << "  --lv <value>     V angular domain width (default: " << DefaultGrid::LV << ")\n"
                      << "  --ng <value>     Energy groups (paper Figure 3 uses 500)\n"
                      << "  --nmu <value>    Angular u grid points (paper Figure 3 uses 20)\n"
                      << "  --nom <value>    Angular v grid points (paper Figure 3 uses 20)\n"
                      << "  --lite-memory    Primary-only low-memory mode for large grid development\n"
                      << "  --streaming-full Out-of-core full mode using host-backed chunks\n"
                      << "  --primary-only   Skip secondary proton evolution/source\n"
                      << "  --energy-model <eq15|legacy> Energy update model (default: eq15)\n"
                      << "  --eq15-straggling Enable Eq.15 straggling/SIPG terms during calibration\n"
                      << "  --cache-strict-energy-factors Reuse strict Eq.15 block-Thomas factors when A is unchanged\n"
                      << "  --save-energy-moments Save energy-moment diagnostics (streaming writes energy_summary.txt)\n"
                      << "  --save-energy-flux Save primary/secondary/total energy flux by depth\n"
                      << "  --flux-idd       Opt-in IDD from -d/dx of integrated total psi energy flux\n"
                      << "  --conservative-idd Opt-in IDD with axial flux and lateral boundary-energy correction\n"
                      << "  --ledger-idd    Opt-in IDD from stopping+straggling+removal-tracked-source ledger\n"
                      << "  --save-energy-components Save strict Eq.24 stopping/T/loss/source diagnostics\n"
                      << "  --save-local-stopping-dose Save local rho*S*psi primary IDD diagnostic\n"
                      << "  --primary-idd-rangeout-kernel Experimental one-sided material-generated range-out scoring output (writes idd_rangeout_output.txt)\n"
                      << "  --primary-idd-rangeout-theta <value> Dimensionless R/sigma terminal activation threshold (default: 87.5)\n"
                      << "  --primary-idd-rangeout-width <value> Logistic activation width in R/sigma units (default: 4.0)\n"
                      << "  --primary-idd-rangeout-beta <value> Range-out kernel width multiplier (default: 0.38)\n"
                      << "  --primary-idd-rangeout-width-exponent <0..1> Width blend exponent: upstream^a terminal^(1-a) (default: 1.0)\n"
                      << "  --energy-only    Only advance the primary energy subsystem for convergence isolation\n"
                      << "  --no-transport   Skip the spatial transport subsystem\n"
                      << "  --no-angle       Skip the angular diffusion subsystem\n"
                      << "  --no-spatial-clipping Disable positivity clipping in spatial transport\n"
                      << "  --first-order-transport Diagnostic: use first-order upwind spatial fluxes\n"
                      << "  --transport-limiter <paper|upwind|minmod|mc|gminmod|vanleer|vanalbada> Diagnostic spatial limiter (default: paper)\n"
                      << "  --transport-limiter-beta <value> Beta for generalized-minmod limiter (default: 1.0)\n"
                      << "  --transport-scheme <explicit|paper-cn> Spatial transport depth discretization (default: explicit)\n"
                      << "  --legacy-yz-clamped-boundary Diagnostic: restore pre-fix clamped Y/Z boundary traces\n"
                      << "  --no-zero-chunk-skip Disable inactive high-energy chunk skipping\n"
                      << "  --no-fused-stream-boundary Disable fused transport/second-energy pass\n"
                      << "  --profile-steps  Print energy/transport/angle step timing summary\n"
                      << "  --save-psi-depth-history  Write per-substep integrated DG coefficients for Eq.25 diagnostics\n"
                      << "  --save-eq10a-term-history Write primary Eq.10a RHS term histories for angular-grid diagnostics\n"
                      << "  --initial-energy-dg-projection  L2-project the initial energy spectrum onto the DG basis\n"
                      << "  --discrete-angle-delta Use a quadrature-normalized mono-directional beam\n"
                      << "  --discrete-angle-axis-lock With discrete delta, promote even angular counts to odd counts so zero direction is represented (opt-in)\n"
                      << "  --normalize-initial-mass Normalize the discrete y/z/u/v/E beam mass\n"
                      << "  --trapezoidal-yz Use trapezoidal y/z weights in normalization and IDD\n"
                      << "  --dose-catastrophic-loss Include the Eq.24 E*sigma_c*psi dose term (default)\n"
                      << "  --stopping-power-dose-only Omit the Eq.24 catastrophic-loss dose term\n"
                      << "  --primary-dose-exclude-loss Omit catastrophic-loss dose from primary IDD output only\n"
                      << "  --total-primary-exclude-loss Omit primary catastrophic-loss dose from total IDD diagnostic\n"
                      << "  --secondary-loss-from-secondary-data Load secondary sigma_c from --secondary-data\n"
                      << "  --secondary-dose-exclude-loss Omit catastrophic-loss dose from secondary IDD output only\n"
                      << "  --secondary-dose-scale <value> Scale secondary Eq.24 IDD output only (default: 1.0)\n"
                      << "  --secondary-loss-dose-scale <value> Scale only the secondary catastrophic-loss IDD term (default: 1.0)\n"
                      << "  --no-cross-section-calibration Use fitted sigma_c directly (default)\n"
                      << "  --legacy-cross-section-calibration Apply the legacy empirical sigma_c correction\n"
                      << "  --low-energy-cross-section-correction Diagnostic: scale sigma_c by 0.9 at <=100 MeV, linearly to 1.0 at >=230 MeV\n"
                      << "  --low-energy-loss-correction Diagnostic: scale only loss sigma_c by 0.9 at <=100 MeV, linearly to 1.0 at >=230 MeV\n"
                      << "  --subtract-secondary-source-energy Diagnostic: subtract secondary source energy in strict Eq.24 IDD\n"
                      << "  --no-secondary-source-subtraction Keep secondary source energy out of strict Eq.24 IDD (default)\n"
                      << "  --secondary-eq24-formula Use the third-part secondary Eq.24 functional (experimental)\n"
                      << "  --legacy-secondary-source-dg Diagnostic: restore the pre-fix extra dg multiplier in secondary source assignment\n"
                      << "  --catastrophic-loss-source-ledger Use source-kernel carried energy to reduce local catastrophic-loss dose\n"
                      << "  --catastrophic-loss-local-deposit-energy Replace Eq.24 E*sigma_c*psi loss dose with source-kernel local deposited energy\n"
                      << "  --legacy-secondary-angle-kernel Diagnostic: restore fixed-output secondary angular normalization\n"
                      << "  --no-bone-stopping-correction Disable the bone stopping correction fitted to supplied FLUKA curves\n"
                      << "  --no-bone-straggling-correction Disable the bone straggling correction fitted to supplied FLUKA curves\n"
                      << "  --t-weighted-sipg-penalty Use dimensionally weighted SIPG penalty for T*dE psi (default)\n"
                      << "  --paper-sipg-penalty Use the literal printed paper penalty without T weighting\n"
                      << "  --strict-t-noflux-boundary Diagnostic: use no-flux/one-sided closure for strict T energy diffusion boundaries\n"
                      << "  --projected-source-weak-form  Use incoming-cell Gauss source projection (Q2=0)\n"
                      << "  --strict-secondary-source-slope Diagnostic: include the secondary source DG slope component in strict streaming CN\n"
                      << "  --secondary-source-q1-only Project secondary source onto Q1 only, per Remark 1 (default)\n"
                      << "  --legacy-secondary-source-modal-mix Diagnostic: restore legacy q1+q2/3 secondary source modal mixing\n"
                      << "  --strict-dose-no-t Diagnostic: omit T/Q1/Q2 from strict Eq.24 IDD only\n"
                      << "  --paper-strict Disable empirical bone corrections and use the literal Eq.24 IDD functional\n"
                      << "  --sigma-yz <cm>  Initial transverse Gaussian sigma (default: 0.1; paper spot figures use 0.3)\n"
                      << "  --lane-chunk <n> Streaming energy lane chunk (default: 262144)\n"
                      << "  --energy-chunk <n> Streaming transport/angle energy chunk (default: 128)\n"
                      << "  --stream-dir <path> Streaming backing file directory (default: /tmp)\n"
                      << "  --idd-stride <n> Compute/save IDD every n steps in streaming mode (default: 1)\n"
                      << "  --depth-substeps <n> Split each reported depth step into n primary Strang substeps (default: 1)\n"
                      << "  --save-substep-idd Save diagnostic IDD at every depth substep\n"
                      << "  --spot-depths <x,...> Save YZ dose planes near requested depths\n"
                      << "  --uv-dose-depths <x,...> Save Eq.112/113 UV dose planes at requested depths\n"
                      << "  --spot-prefix <path> Prefix for spot plane files (default: spot)\n"
                      << "  --test           Run in test mode\n"
                      << "  --help           Show this help\n";
            return 0;
        } else if (!arg.empty() && arg[0] != '-') {
            nx = std::stoi(arg);
        }
    }

    if (!data_path_set && !material_name.empty()) {
        data_path = "BFPn_CPU_Solver/" + material_name;
    }

    if (lite_memory && streaming_full) {
        std::cerr << "--lite-memory and --streaming-full are mutually exclusive" << std::endl;
        return 1;
    }

    if (loss_energy_ramp &&
        (!(loss_ramp_low_energy < loss_ramp_high_energy) ||
         loss_ramp_low_scale < 0.0 || loss_ramp_high_scale < 0.0)) {
        std::cerr << "--loss-energy-ramp requires Elo < Ehi and nonnegative scales" << std::endl;
        return 1;
    }
    if (loss_dose_fraction < 0.0) {
        std::cerr << "--loss-dose-fraction requires a nonnegative value" << std::endl;
        return 1;
    }
    if (source_energy_ramp &&
        (!(source_ramp_low_energy < source_ramp_high_energy) ||
         source_ramp_low_scale < 0.0 || source_ramp_high_scale < 0.0)) {
        std::cerr << "--source-energy-ramp requires Elo < Ehi and nonnegative scales" << std::endl;
        return 1;
    }

    if (energy_tail_fraction < 0.0 || energy_tail_fraction >= 1.0 ||
        !(energy_tail_sigma > 0.0)) {
        std::cerr << "--energy-tail requires 0 <= fraction < 1 and sigma > 0" << std::endl;
        return 1;
    }
    if (scattering_smoothing_window < 0 ||
        (scattering_smoothing_window > 0 &&
         (scattering_smoothing_window < 3 || scattering_smoothing_window % 2 == 0))) {
        std::cerr << "--scattering-smoothing-window must be 0 or an odd integer >= 3" << std::endl;
        return 1;
    }
    if (!std::isfinite(energy_min) || energy_min < 0.1 || energy_min >= beam_energy) {
        std::cerr << "--energy-min must be finite, >= 0.1 MeV, and below --energy"
                  << std::endl;
        return 1;
    }


    if (projected_source_weak_form && !secondary_source_q1_kernel_path.empty()) {
        std::cerr << "--projected-source-weak-form cannot be combined with an external Q1 matrix" << std::endl;
        return 1;
    }

    if (paper_strict) {
        bone_stopping_correction = false;
        bone_straggling_correction = false;
        t_weighted_sipg_penalty = false;
    }
    if (paper_strict && (!primary_stopping_scale_table_path.empty() ||
                         !primary_straggling_scale_table_path.empty() ||
                         !primary_straggling_absolute_table_path.empty())) {
        std::cerr << "--primary-stopping-scale-table and "
                  << "--primary-straggling-scale-table are experimental and "
                  << "cannot be used with --paper-strict" << std::endl;
        return 1;
    }
    if (!stopping_absolute_table_path.empty() &&
        (!primary_stopping_scale_table_path.empty() ||
         stopping_power_scale != 1.0 || bone_low_energy_stopping_scale != 1.0)) {
        std::cerr << "--stopping-table cannot be combined with stopping scale overrides" << std::endl;
        return 1;
    }
    if (!primary_straggling_scale_table_path.empty() &&
        !primary_straggling_absolute_table_path.empty()) {
        std::cerr << "--primary-straggling-scale-table and "
                  << "--primary-straggling-absolute-table are mutually exclusive"
                  << std::endl;
        return 1;
    }
    if (primary_idd_rangeout_kernel) {

    if (paper_strict) {
            std::cerr << "--primary-idd-rangeout-kernel is experimental and cannot be used with --paper-strict"
                      << std::endl;
            return 1;
        }
        if (!std::isfinite(primary_idd_rangeout_theta) ||
            !std::isfinite(primary_idd_rangeout_width) ||
            !std::isfinite(primary_idd_rangeout_beta) ||
            !std::isfinite(primary_idd_rangeout_width_exponent) ||
            primary_idd_rangeout_width <= 0.0 ||
            primary_idd_rangeout_beta < 0.0 ||
            primary_idd_rangeout_width_exponent < 0.0 ||
            primary_idd_rangeout_width_exponent > 1.0) {
            std::cerr << "--primary-idd-rangeout-* parameters must be finite; "
                      << "width > 0, beta >= 0, and width-exponent in [0,1]"
                      << std::endl;
            return 1;
        }
    }
    if (!primary_energy_loss_modal_kernel_path.empty() ||
        !primary_energy_loss_modal_kernel_after_path.empty()) {

    if (paper_strict) {
            std::cerr << "--primary-energy-loss-modal-kernel is experimental and cannot be used with --paper-strict"
                      << std::endl;
            return 1;
        }
        if (!streaming_full || legacy_energy || !eq15_straggling) {
            std::cerr << "--primary-energy-loss-modal-kernel currently requires "
                      << "--streaming-full --energy-model eq15 --eq15-straggling"
                      << std::endl;
            return 1;
        }
        if (!std::isfinite(primary_energy_loss_modal_kernel_start_depth) ||
            primary_energy_loss_modal_kernel_start_depth < 0.0) {
            std::cerr << "--primary-energy-loss-modal-kernel-start-depth must be finite and >= 0"
                      << std::endl;
            return 1;
        }
        if (std::isnan(primary_energy_loss_modal_kernel_end_depth) ||
            primary_energy_loss_modal_kernel_end_depth <
                primary_energy_loss_modal_kernel_start_depth) {
            std::cerr << "--primary-energy-loss-modal-kernel-end-depth must be >= start depth"
                      << std::endl;
            return 1;
        }
        if (!primary_energy_loss_modal_kernel_after_path.empty() &&
            (primary_energy_loss_modal_kernel_path.empty() ||
             primary_energy_loss_modal_kernel_switch_depth < 0.0)) {
            std::cerr << "--primary-energy-loss-modal-kernel-after requires "
                      << "--primary-energy-loss-modal-kernel and "
                      << "--primary-energy-loss-modal-kernel-after-depth"
                      << std::endl;
            return 1;
        }
    }

    try {
        // Keep material inputs stable when output files are redirected.
        data_path = absolutePath(data_path);
        if (!secondary_data_path.empty()) {
            secondary_data_path = absolutePath(secondary_data_path);
        }
        if (!secondary_energy_kernel_path.empty()) {
            secondary_energy_kernel_path = absolutePath(secondary_energy_kernel_path);
        }
        if (!secondary_source_q1_kernel_path.empty()) {
            secondary_source_q1_kernel_path = absolutePath(secondary_source_q1_kernel_path);
        }
        if (!secondary_angle_kernel_path.empty()) {
            secondary_angle_kernel_path = absolutePath(secondary_angle_kernel_path);
        }
        if (!primary_energy_loss_modal_kernel_path.empty()) {
            primary_energy_loss_modal_kernel_path =
                absolutePath(primary_energy_loss_modal_kernel_path);
        }
        if (!primary_energy_loss_modal_kernel_after_path.empty()) {
            primary_energy_loss_modal_kernel_after_path =
                absolutePath(primary_energy_loss_modal_kernel_after_path);
        }
        if (!loss_dose_fraction_table_path.empty()) {
            loss_dose_fraction_table_path = absolutePath(loss_dose_fraction_table_path);
        }
        if (!loss_deposit_energy_table_path.empty()) {
            loss_deposit_energy_table_path = absolutePath(loss_deposit_energy_table_path);
        }
        if (!stopping_absolute_table_path.empty()) {
            stopping_absolute_table_path = absolutePath(stopping_absolute_table_path);
        }
        if (!primary_stopping_scale_table_path.empty()) {
            primary_stopping_scale_table_path =
                absolutePath(primary_stopping_scale_table_path);
        }
        if (!primary_straggling_scale_table_path.empty()) {
            primary_straggling_scale_table_path =
                absolutePath(primary_straggling_scale_table_path);
        }
        if (!primary_straggling_absolute_table_path.empty()) {
            primary_straggling_absolute_table_path =
                absolutePath(primary_straggling_absolute_table_path);
        }
        if (!output_dir.empty()) {
            const std::string target = absolutePath(output_dir);
            createDirectories(target);
            if (chdir(target.c_str()) != 0) {
                throw std::runtime_error("Cannot enter output directory " + target + ": " +
                                         std::strerror(errno));
            }
            std::cout << "Output directory: " << target << std::endl;
        }
    } catch (const std::exception& error) {
        std::cerr << "Cannot configure output directory: " << error.what() << std::endl;
        return 1;
    }
    
    // 打印GPU信息
    printGPUInfo();
    
    if (test_mode) {
        std::cout << "Running in test mode..." << std::endl;
        // 执行简单测试
        return 0;
    }
    
    // 配置网格参数
    if (discrete_angle_axis_lock && discrete_angle_delta) {
        const int requested_nmu = nmu;
        const int requested_nom = nom;
        if ((nmu & 1) == 0) ++nmu;
        if ((nom & 1) == 0) ++nom;
        if (nmu != requested_nmu || nom != requested_nom) {
            std::cout << "Discrete-angle axis lock: promoted angular grid "
                      << requested_nmu << "x" << requested_nom << " -> "
                      << nmu << "x" << nom
                      << " to include the zero-direction node" << std::endl;
        }
    }
    GridParams grid;
    grid.Nx = nx;
    grid.Ny = ny;
    grid.Nz = nz;
    grid.Ng = ng;
    grid.Nmu = nmu;
    grid.Nom = nom;
    
    grid.Lx = lx;
    grid.Ly = ly;
    grid.Lz = lz;
    grid.Lu = lu;
    grid.Lv = lv;
    grid.Lg = DefaultGrid::LG;
    grid.energy_min = energy_min;

    std::vector<double> loss_dose_fraction_table;
    if (!loss_dose_fraction_table_path.empty()) {
        loss_dose_fraction_table = resampleLossDoseFractionTable(
            parseLossDoseFractionTable(loss_dose_fraction_table_path),
            grid.Ng, grid.Lg / grid.Ng, grid.energy_min);
    }
    std::vector<double> loss_deposit_energy_table;
    if (!loss_deposit_energy_table_path.empty()) {
        loss_deposit_energy_table = resampleEnergyValueTable(
            parseEnergyValueTable(loss_deposit_energy_table_path,
                                  "loss-deposit energy"),
            grid.Ng, grid.Lg / grid.Ng, grid.energy_min);
    }
    std::vector<double> stopping_absolute_mass_faces;
    if (!stopping_absolute_table_path.empty()) {
        const auto rows = parseEnergyValueTable(stopping_absolute_table_path,
                                               "absolute stopping power");
        if (!std::isfinite(energy_density) || energy_density <= 0.0) {
            throw std::runtime_error("Stopping table requires positive finite energy density");
        }
        for (size_t j = 0; j < rows.size(); ++j) {
            if (!std::isfinite(rows[j].first) || !std::isfinite(rows[j].second) ||
                rows[j].second <= 0.0 ||
                (j > 0 && rows[j].first <= rows[j - 1].first)) {
                throw std::runtime_error("Stopping table needs finite increasing energies and positive stopping");
            }
        }
        if (rows.size() < 2 || rows.front().first > grid.energy_min ||
            rows.back().first < grid.energy_min + grid.Lg) {
            throw std::runtime_error("Stopping table must cover all energy faces; extrapolation prohibited");
        }
        std::vector<double> faces(static_cast<size_t>(grid.Ng) + 1);
        for (int j = 0; j <= grid.Ng; ++j) {
            faces[static_cast<size_t>(j)] = grid.energy_min + j * (grid.Lg / grid.Ng);
        }
        stopping_absolute_mass_faces = resampleEnergyValueTableAt(rows, faces);
        for (double& value : stopping_absolute_mass_faces) value /= energy_density;
    }
    std::vector<double> primary_stopping_scale_faces;
    if (!primary_stopping_scale_table_path.empty()) {
        const double dg = grid.Lg / grid.Ng;
        std::vector<double> face_energies(static_cast<size_t>(grid.Ng) + 1);
        for (int i = 0; i <= grid.Ng; ++i) {
            face_energies[static_cast<size_t>(i)] = i * dg + grid.energy_min;
        }
        primary_stopping_scale_faces = resampleEnergyValueTableAt(
            parseEnergyValueTable(primary_stopping_scale_table_path,
                                  "primary stopping scale"),
            face_energies);
    }
    std::vector<double> primary_straggling_scale_centers;
    std::vector<double> primary_straggling_scale_faces;
    if (!primary_straggling_scale_table_path.empty()) {
        const double dg = grid.Lg / grid.Ng;
        std::vector<double> center_energies(grid.Ng);
        std::vector<double> face_energies(static_cast<size_t>(grid.Ng) + 1);
        for (int i = 0; i < grid.Ng; ++i) {
            center_energies[static_cast<size_t>(i)] =
                (i + 0.5) * dg + grid.energy_min;
        }
        for (int i = 0; i <= grid.Ng; ++i) {
            face_energies[static_cast<size_t>(i)] = i * dg + grid.energy_min;
        }
        const auto rows = parseEnergyValueTable(primary_straggling_scale_table_path,
                                                "primary straggling scale");
        primary_straggling_scale_centers = resampleEnergyValueTableAt(rows, center_energies);
        primary_straggling_scale_faces = resampleEnergyValueTableAt(rows, face_energies);
    }
    std::vector<double> primary_straggling_absolute_centers;
    std::vector<double> primary_straggling_absolute_faces;
    if (!primary_straggling_absolute_table_path.empty()) {
        const double dg = grid.Lg / grid.Ng;
        std::vector<double> center_energies(grid.Ng);
        std::vector<double> face_energies(static_cast<size_t>(grid.Ng) + 1);
        for (int i = 0; i < grid.Ng; ++i) {
            center_energies[static_cast<size_t>(i)] =
                (i + 0.5) * dg + grid.energy_min;
        }
        for (int i = 0; i <= grid.Ng; ++i) {
            face_energies[static_cast<size_t>(i)] = i * dg + grid.energy_min;
        }
        const auto rows = parseEnergyValueTable(primary_straggling_absolute_table_path,
                                                "primary straggling absolute T");
        primary_straggling_absolute_centers = resampleEnergyValueTableAt(rows, center_energies);
        primary_straggling_absolute_faces = resampleEnergyValueTableAt(rows, face_energies);
        for (double value : primary_straggling_absolute_centers) {
            if (!std::isfinite(value) || value < 0.0) {
                std::cerr << "--primary-straggling-absolute-table values must be finite and >= 0"
                          << std::endl;
                return 1;
            }
        }
    }
    std::vector<double> primary_rangeout_removal_centers;
    if (!primary_rangeout_removal_table_path.empty()) {
        const double dg = grid.Lg / grid.Ng;
        std::vector<double> center_energies(grid.Ng);
        for (int i = 0; i < grid.Ng; ++i) {
            center_energies[static_cast<size_t>(i)] =
                (i + 0.5) * dg + grid.energy_min;
        }
        primary_rangeout_removal_centers = resampleEnergyValueTableAt(
            parseEnergyValueTable(primary_rangeout_removal_table_path,
                                  "primary range-out removal"),
            center_energies);
        for (double value : primary_rangeout_removal_centers) {
            if (!std::isfinite(value) || value < 0.0) {
                std::cerr << "--primary-rangeout-removal-table values must be finite and >= 0"
                          << std::endl;
                return 1;
            }
        }
    }
    
    // 配置物理参数
    PhysicsParams phys;
    phys.sig_E = sigma_e;
    phys.a_1 = 1.0 / 2.0 / sigma_yz / sigma_yz;
    phys.a_2 = 1.0 / 2.0 / 1e-6 / 1e-6;
    phys.C_c = 1.0 / sqrt(2.0 * Physics::PI * 0.1 * 1e-6);
    phys.beam_energy = beam_energy;
    phys.energy_tail_fraction = energy_tail_fraction;
    phys.energy_tail_offset = energy_tail_offset;
    phys.energy_tail_sigma = energy_tail_sigma;
    phys.density = density;
    phys.energy_density = energy_density;
    // The secondary path keeps the baseline material coefficients.  The
    // diagnostic CLI scales below are primary-only overrides.
    phys.stopping_power_scale = 1.0;
    phys.straggling_scale = 1.0;
    phys.bone_low_energy_stopping_scale = 1.0;
    phys.bone_low_energy_straggling_scale = 1.0;
    phys.primary_stopping_power_scale = stopping_power_scale;
    phys.primary_straggling_scale = straggling_scale;
    phys.primary_bone_low_energy_stopping_scale = bone_low_energy_stopping_scale;
    phys.primary_bone_low_energy_straggling_scale = bone_low_energy_straggling_scale;
    phys.stopping_absolute_mass_faces = stopping_absolute_mass_faces;
    phys.primary_stopping_scale_faces = primary_stopping_scale_faces;
    phys.primary_straggling_scale_centers = primary_straggling_scale_centers;
    phys.primary_straggling_scale_faces = primary_straggling_scale_faces;
    phys.primary_straggling_absolute_centers = primary_straggling_absolute_centers;
    phys.primary_straggling_absolute_faces = primary_straggling_absolute_faces;
    phys.primary_rangeout_removal_centers = primary_rangeout_removal_centers;
    phys.sigma_loss_scale = sigma_loss_scale;
    phys.sigma_source_scale = sigma_source_scale;
    phys.loss_dose_fraction = loss_dose_fraction;
    phys.loss_dose_fraction_table = loss_dose_fraction_table;
    phys.loss_deposit_energy_table = loss_deposit_energy_table;
    phys.loss_energy_ramp = loss_energy_ramp;
    phys.loss_ramp_low_energy = loss_ramp_low_energy;
    phys.loss_ramp_high_energy = loss_ramp_high_energy;
    phys.loss_ramp_low_scale = loss_ramp_low_scale;
    phys.loss_ramp_high_scale = loss_ramp_high_scale;
    phys.source_energy_ramp = source_energy_ramp;
    phys.source_ramp_low_energy = source_ramp_low_energy;
    phys.source_ramp_high_energy = source_ramp_high_energy;
    phys.source_ramp_low_scale = source_ramp_low_scale;
    phys.source_ramp_high_scale = source_ramp_high_scale;
    phys.material_name = material_name;
    phys.secondary_material_name = secondary_material_name;
    phys.secondary_data_path = secondary_data_path;
    phys.secondary_energy_kernel_path = secondary_energy_kernel_path;
    phys.secondary_source_q1_kernel_path = secondary_source_q1_kernel_path;
    phys.secondary_angle_kernel_path = secondary_angle_kernel_path;
    phys.primary_energy_loss_modal_kernel_path = primary_energy_loss_modal_kernel_path;
    phys.primary_energy_loss_modal_kernel_after_path =
        primary_energy_loss_modal_kernel_after_path;
    phys.primary_energy_loss_modal_kernel_start_depth =
        primary_energy_loss_modal_kernel_start_depth;
    phys.primary_energy_loss_modal_kernel_end_depth =
        primary_energy_loss_modal_kernel_end_depth;
    phys.primary_energy_loss_modal_kernel_switch_depth =
        primary_energy_loss_modal_kernel_switch_depth;
    phys.lite_memory = lite_memory;
    phys.streaming_full = streaming_full;
    phys.primary_only = primary_only;
    phys.legacy_energy = legacy_energy;
    phys.eq15_straggling = eq15_straggling;
    phys.cache_strict_energy_factors = cache_strict_energy_factors;
    phys.save_energy_moments = save_energy_moments;
    // Flux-derived IDD needs the same scalar flux audit output automatically.
    phys.save_energy_flux = save_energy_flux || flux_idd || conservative_idd;
    phys.flux_idd = flux_idd;
    phys.conservative_idd = conservative_idd;
    phys.ledger_idd = ledger_idd;
    phys.save_energy_components = save_energy_components || ledger_idd;
    phys.save_local_stopping_dose = save_local_stopping_dose;
    phys.primary_idd_rangeout_kernel = primary_idd_rangeout_kernel;
    phys.primary_idd_rangeout_theta = primary_idd_rangeout_theta;
    phys.primary_idd_rangeout_width = primary_idd_rangeout_width;
    phys.primary_idd_rangeout_beta = primary_idd_rangeout_beta;
    phys.primary_idd_rangeout_width_exponent =
        primary_idd_rangeout_width_exponent;
    phys.energy_only = energy_only;
    phys.no_transport = no_transport;
    phys.no_angle = no_angle;
    phys.no_spatial_clipping = no_spatial_clipping;
    phys.zero_yz_inflow = !legacy_yz_clamped_boundary;
    phys.first_order_transport = first_order_transport;
    phys.transport_limiter = transport_limiter;
    phys.transport_limiter_beta = transport_limiter_beta;
    phys.transport_scheme = transport_scheme;
    phys.no_zero_chunk_skip = no_zero_chunk_skip;
    phys.no_fused_stream_boundary = no_fused_stream_boundary;
    phys.profile_steps = profile_steps;
    phys.save_psi_depth_history = save_psi_depth_history;
    phys.save_eq10a_term_history = save_eq10a_term_history;
    phys.initial_energy_dg_projection = initial_energy_dg_projection;
    phys.discrete_angle_delta = discrete_angle_delta;
    phys.normalize_initial_mass = normalize_initial_mass;
    phys.trapezoidal_yz = trapezoidal_yz;
    phys.dose_catastrophic_loss = dose_catastrophic_loss;
    phys.primary_dose_exclude_loss = primary_dose_exclude_loss;
    phys.total_primary_dose_exclude_loss = total_primary_dose_exclude_loss;
    phys.secondary_loss_from_secondary_data = secondary_loss_from_secondary_data;
    phys.calibrate_cross_sections = calibrate_cross_sections;
    phys.low_energy_cross_section_correction = low_energy_cross_section_correction;
    phys.low_energy_loss_correction = low_energy_loss_correction;
    phys.subtract_secondary_source_energy = subtract_secondary_source_energy;
    phys.legacy_secondary_source_dg = legacy_secondary_source_dg;
    phys.catastrophic_loss_source_ledger = catastrophic_loss_source_ledger;
    phys.catastrophic_loss_local_deposit_energy = catastrophic_loss_local_deposit_energy;
    phys.legacy_secondary_angle_kernel = legacy_secondary_angle_kernel;
    phys.bone_stopping_correction = paper_strict ? false : true;
    phys.bone_straggling_correction = paper_strict ? false : true;
    phys.primary_bone_stopping_correction = bone_stopping_correction;
    phys.primary_bone_straggling_correction = bone_straggling_correction;
    phys.t_weighted_sipg_penalty = t_weighted_sipg_penalty;
    phys.strict_t_noflux_boundary = strict_t_noflux_boundary;
    phys.secondary_outflow_slope_reconstruction =
        secondary_outflow_slope_reconstruction;
    phys.strict_secondary_source_slope = strict_secondary_source_slope;
    phys.secondary_source_q1_only = secondary_source_q1_only;
    phys.strict_dose_omit_t = strict_dose_omit_t;
    phys.secondary_dose_slope_only = secondary_dose_slope_only;
    phys.secondary_dose_exclude_loss = secondary_dose_exclude_loss;
    phys.secondary_dose_include_loss = secondary_dose_include_loss;
    phys.secondary_source_energy_exclude = secondary_source_energy_exclude;
    phys.secondary_eq24_formula = secondary_eq24_formula;
    phys.secondary_eq13_formula = secondary_eq13_formula;
    phys.secondary_dose_scale = secondary_dose_scale;
    phys.secondary_loss_dose_scale = secondary_loss_dose_scale;
    phys.paper_strict = paper_strict;
    phys.projected_source_weak_form = projected_source_weak_form;
    phys.scattering_table_rows = scattering_table_rows;
    phys.scattering_smoothing_window = scattering_smoothing_window;
    phys.streaming_lane_chunk = streaming_lane_chunk;
    phys.streaming_energy_chunk = streaming_energy_chunk;
    phys.streaming_dir = streaming_dir;
    phys.spot_depths = spot_depths;
    phys.uv_dose_depths = uv_dose_depths;
    phys.spot_prefix = spot_prefix;
    phys.idd_stride = idd_stride;
    phys.depth_substeps = depth_substeps;
    phys.save_substep_idd = save_substep_idd;

    std::cout << "Domain widths: Lx=" << grid.Lx
              << ", Ly=" << grid.Ly << ", Lz=" << grid.Lz
              << ", Lu=" << grid.Lu << ", Lv=" << grid.Lv
              << ", E_min=" << grid.energy_min << " MeV" << std::endl;
    std::cout << "Initial beam sigmas: yz=" << sigma_yz
              << " cm, E=" << sigma_e << " MeV, angular=1e-6" << std::endl;
    std::cout << "Initial quadrature: angle="
              << (discrete_angle_delta ? "discrete-delta" : "sampled-gaussian")
              << ", mass normalization=" << (normalize_initial_mass ? "on" : "off")
              << ", y/z trapezoidal weights=" << (trapezoidal_yz ? "on" : "off")
              << std::endl;
    std::cout << "Dose catastrophic-loss term: "
              << (dose_catastrophic_loss ? "enabled" : "disabled") << std::endl;
    std::cout << "Catastrophic-loss dose local deposition fraction: "
              << loss_dose_fraction;
    if (!loss_dose_fraction_table.empty()) {
        const auto minmax = std::minmax_element(loss_dose_fraction_table.begin(),
                                                loss_dose_fraction_table.end());
        std::cout << " (table override: " << loss_dose_fraction_table_path
                  << ", min=" << *minmax.first
                  << ", max=" << *minmax.second << ")";
    }
    std::cout << std::endl;
    if (!loss_deposit_energy_table.empty()) {
        const auto minmax = std::minmax_element(loss_deposit_energy_table.begin(),
                                                loss_deposit_energy_table.end());
        std::cout << "Catastrophic-loss fitted local deposit energy table: "
                  << loss_deposit_energy_table_path
                  << ", min=" << *minmax.first
                  << " MeV, max=" << *minmax.second << " MeV"
                  << std::endl;
    }
    if (!stopping_absolute_mass_faces.empty()) {
        std::cout << "DIAGNOSTIC absolute stopping table: " << stopping_absolute_table_path
                  << "; both primary and secondary S replaced, MeV/cm divided by energy_density="
                  << energy_density << "; paper S formula overridden, other strict operators retained"
                  << std::endl;
    }
    if (!primary_stopping_scale_faces.empty()) {
        const auto minmax = std::minmax_element(primary_stopping_scale_faces.begin(),
                                                primary_stopping_scale_faces.end());
        std::cout << "Primary stopping scale table: "
                  << primary_stopping_scale_table_path
                  << " (face min=" << *minmax.first
                  << ", max=" << *minmax.second << ")"
                  << std::endl;
    }
    if (!primary_straggling_scale_centers.empty()) {
        const auto cminmax = std::minmax_element(
            primary_straggling_scale_centers.begin(),
            primary_straggling_scale_centers.end());
        const auto fminmax = std::minmax_element(
            primary_straggling_scale_faces.begin(),
            primary_straggling_scale_faces.end());
        std::cout << "Primary straggling scale table: "
                  << primary_straggling_scale_table_path
                  << " (center min=" << *cminmax.first
                  << ", max=" << *cminmax.second
                  << "; face min=" << *fminmax.first
                  << ", max=" << *fminmax.second << ")"
                  << std::endl;
    }
    if (!primary_energy_loss_modal_kernel_path.empty()) {
        std::cout << "Primary energy-loss modal kernel: "
                  << primary_energy_loss_modal_kernel_path
                  << " (start depth=" << primary_energy_loss_modal_kernel_start_depth
                  << " cm, end depth=" << primary_energy_loss_modal_kernel_end_depth
                  << " cm";
        if (!primary_energy_loss_modal_kernel_after_path.empty()) {
            std::cout << ", after-depth kernel="
                      << primary_energy_loss_modal_kernel_after_path
                      << " at x >= "
                      << primary_energy_loss_modal_kernel_switch_depth
                      << " cm";
        }
        std::cout << ")" << std::endl;
    }
    if (primary_idd_rangeout_kernel) {
        std::cout << "Primary IDD range-out scoring kernel: enabled"
                  << " (theta=" << primary_idd_rangeout_theta
                  << ", width=" << primary_idd_rangeout_width
                  << ", beta=" << primary_idd_rangeout_beta
                  << ", width_exponent="
                  << primary_idd_rangeout_width_exponent
                  << "; writes idd_rangeout_output.txt)"
                  << std::endl;
    }
    std::cout << "Primary IDD catastrophic-loss term: "
              << (primary_dose_exclude_loss ? "excluded from primary output"
                                            : "included in primary output")
              << std::endl;
    std::cout << "Total-IDD primary catastrophic-loss term: "
              << (total_primary_dose_exclude_loss ? "excluded" : "included")
              << std::endl;
    std::cout << "Secondary source energy subtraction: "
              << (subtract_secondary_source_energy ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Legacy secondary source dg multiplier: "
              << (legacy_secondary_source_dg ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Catastrophic-loss source ledger: "
              << (catastrophic_loss_source_ledger ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Catastrophic-loss local deposit energy: "
              << (catastrophic_loss_local_deposit_energy ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Legacy secondary angle kernel: "
              << (legacy_secondary_angle_kernel ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Secondary source material: "
              << (secondary_material_name.empty() ? material_name : secondary_material_name)
              << (secondary_material_name.empty() || secondary_material_name == material_name
                      ? " (same as primary)"
                      : " (diagnostic override)")
              << std::endl;
    std::cout << "Bone stopping correction: "
              << (bone_stopping_correction ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Bone straggling correction: "
              << (bone_straggling_correction ? "enabled" : "disabled")
              << std::endl;
    std::cout << "SIPG penalty: "
              << (t_weighted_sipg_penalty ? "T-weighted" : "paper literal")
              << std::endl;
    std::cout << "Strict T energy boundary: "
              << (strict_t_noflux_boundary ? "no-flux diagnostic" : "homogeneous exterior")
              << std::endl;
    std::cout << "Secondary low-energy outflow slope reconstruction: "
              << (secondary_outflow_slope_reconstruction ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Strict energy factor cache: "
              << (cache_strict_energy_factors ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Strict secondary source slope: "
              << (strict_secondary_source_slope ? "included for diagnostic" : "omitted")
              << std::endl;
    std::cout << "Secondary source projection: "
              << ((secondary_source_q1_only || paper_strict)
                      ? "paper Remark-1 Q1-only"
                      : "legacy modal mix q1+q2/3")
              << std::endl;
    std::cout << "Legacy secondary source modal mix: "
              << (legacy_secondary_source_modal_mix ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Secondary formula sign convention: "
              << (secondary_eq13_formula
                      ? "source-energy negative; primary-loss add-back positive"
                      : (secondary_eq24_formula
                          ? "source-energy positive; primary-loss add-back positive"
                          : "baseline secondary functional"))
              << std::endl;
    std::cout << "Strict IDD T/Q1/Q2 terms: "
                      << (strict_dose_omit_t ? "omitted for diagnostic" : "included")
              << ", secondary dose DG1 "
                      << (secondary_dose_slope_only ? "omitted" : "included")
                      << ", secondary loss "
              << (secondary_dose_include_loss && !secondary_dose_exclude_loss
                      ? "included by explicit diagnostic option"
                      : "omitted by Eq.10b source functional")
              << ", secondary source-energy term "
              << (secondary_source_energy_exclude ? "omitted" : "included")
              << ", secondary dose scale " << secondary_dose_scale
              << ", secondary loss dose scale " << secondary_loss_dose_scale
              << std::endl;
    std::cout << "Paper-strict mode: "
              << (paper_strict ? "enabled" : "disabled") << std::endl;
    std::cout << "Diagnostic physics scales: S=" << stopping_power_scale
              << ", T=" << straggling_scale
              << ", bone_lowE_S=" << bone_low_energy_stopping_scale
              << ", bone_lowE_T=" << bone_low_energy_straggling_scale
              << ", sigma_loss=" << sigma_loss_scale
              << ", sigma_source=" << sigma_source_scale << std::endl;
    if (loss_energy_ramp) {
        std::cout << "Loss sigma energy ramp: E=" << loss_ramp_low_energy
                  << ".." << loss_ramp_high_energy << " MeV, scale="
                  << loss_ramp_low_scale << ".." << loss_ramp_high_scale << std::endl;
    }
    if (source_energy_ramp) {
        std::cout << "Source sigma energy ramp: E=" << source_ramp_low_energy
                  << ".." << source_ramp_high_energy << " MeV, scale="
                  << source_ramp_low_scale << ".." << source_ramp_high_scale << std::endl;
    }
    std::cout << "Cross-section calibration: "
              << (calibrate_cross_sections ? "legacy empirical correction" : "disabled")
              << std::endl;
    std::cout << "Low-energy cross-section correction: "
              << (low_energy_cross_section_correction ? "enabled" : "disabled")
              << std::endl;
    std::cout << "Spatial positivity clipping: "
              << (no_spatial_clipping ? "disabled" : "enabled") << std::endl;
    std::cout << "Spatial transport flux: "
              << transportLimiterName(first_order_transport ? 1 : transport_limiter)
              << " (beta=" << transport_limiter_beta << ")"
              << std::endl;
    std::cout << "Spatial transport scheme: "
              << transportSchemeName(transport_scheme) << std::endl;
    
    try {
        // 创建并运行求解器
        BFPnSolver solver(grid, phys);
        solver.initialize(data_path);
        solver.solve(tFinal);
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
