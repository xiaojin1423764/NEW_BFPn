# Opt-in, independently tested source weak projection. Preserve legacy output
# unless --projected-source-weak-form is explicitly requested.
file(COPY "${CMAKE_CURRENT_LIST_DIR}/projected_source.cuh"
          "${CMAKE_CURRENT_LIST_DIR}/projected_source_energy.hpp"
     DESTINATION "${GENERATED_PROJECT}/src")
string(REPLACE "#include \"projected_weights.cuh\""
 "#include \"projected_weights.cuh\"\n#include \"projected_source.cuh\"\n#include \"projected_source_energy.hpp\""
 bfp_text "${bfp_text}")
set(old_call [=[                streamingSecondarySourceTiledEnergyCenteredQ1Kernel<source_out_tile><<<
                    source_grid, block_size, 0, stream_secondary>>>(
                    d_F.data(), d_primary_stage_F.data(), d_full_secondary_source.data(),
                    d_ker_e1.data(), d_ker_v_col_ptr.data(), d_ker_v_in_idx.data(),
                    d_ker_v_sparse_values.data(), d_ker_e_tile_ptr.data(),
                    d_ker_e_tile_in_idx.data(), grid.Ng, grid.Ng,
                    static_cast<int>(total / grid.Ng), 0, static_cast<int>(n_angle), grid.dg,
                    phys.legacy_secondary_source_dg);]=])
set(new_call [=[                if (phys.projected_source_weak_form) {
                    projectedSecondarySourceCenteredQ1Kernel<source_out_tile><<<
                        source_grid, block_size, 0, stream_secondary>>>(
                        d_F.data(), d_primary_stage_F.data(),
                        d_f_F.data(), d_primary_stage_f_F.data(), d_full_secondary_source.data(),
                        d_ker_e1.data(), d_ker_e2.data(), d_ker_v_col_ptr.data(), d_ker_v_in_idx.data(),
                        d_ker_v_sparse_values.data(), d_ker_e_tile_ptr.data(),
                        d_ker_e_tile_in_idx.data(), grid.Ng, grid.Ng,
                        static_cast<int>(total / grid.Ng), 0, static_cast<int>(n_angle), grid.dg,
                        phys.legacy_secondary_source_dg);
                } else {
]=])
string(APPEND new_call "${old_call}\n                }")
string(FIND "${bfp_text}" "${old_call}" position)
if(position LESS 0)
 message(FATAL_ERROR "Weak source: reference centered source call changed")
endif()
string(REPLACE "${old_call}" "${new_call}" bfp_text "${bfp_text}")
string(REPLACE [=[            if (!centered_q1_source) {
                d_primary_stage_f_F.allocate(total_size);
                d_full_secondary_source_old.allocate(total_size);
            }]=]
 [=[            if (!centered_q1_source || phys.projected_source_weak_form)
                d_primary_stage_f_F.allocate(total_size);
            if (!centered_q1_source)
                d_full_secondary_source_old.allocate(total_size);]=] bfp_text "${bfp_text}")
string(REPLACE [=[        if (!centered_q1_source) {
            CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data(), d_f_F.data(),]=]
 [=[        if (!centered_q1_source || phys.projected_source_weak_form) {
            CUDA_CHECK(cudaMemcpyAsync(d_primary_stage_f_F.data(), d_f_F.data(),]=] bfp_text "${bfp_text}")
string(REPLACE "phys.primary_only ? 5 : 7,"
 "phys.primary_only ? 5 : (phys.projected_source_weak_form ? 8 : 7)," bfp_text "${bfp_text}")

set(weak_builder [=[    if (phys.projected_source_weak_form) {
        std::vector<double> input_mu(grid.Ng);
        // File convention: P2 columns ascend, P1 loss-scale column descends.
        for (int j=0;j<grid.Ng;++j) input_mu[j]=h_mu[(grid.Ng-1-j)*3+2];
        auto weak=projected_source::energyKernel(grid.Ng,grid.energy_min,grid.dg,
                                                h_sigma,input_mu);
        h_ker_e1=std::move(weak.mean);
        h_ker_e2=std::move(weak.slope);
        std::ofstream audit("weak_source_energy_audit.csv");
        audit << "input_group,sigma,mu_MeV,mean_mass,slope_mass,mean_output_MeV\n";
        for (int j=0;j<grid.Ng;++j) {
            double mass=0,slope=0,moment=0;
            for (int i=0;i<grid.Ng;++i) {
                const size_t k=static_cast<size_t>(i)*grid.Ng+j;
                mass+=h_ker_e1[k];slope+=h_ker_e2[k]/3;
                moment+=(grid.energy_min+(i+.5)*grid.dg)*h_ker_e1[k];
            }
            energy_probability_sum[j]=h_sigma[j]>0 ? mass/h_sigma[j] : 0;
            energy_mean_output[j]=mass>0 ? moment/mass : 0;
            energy_active[j]=mass>0;
            audit << std::setprecision(17) << j << ',' << h_sigma[j] << ',' << input_mu[j]
                  << ',' << mass << ',' << slope << ',' << energy_mean_output[j] << '\n';
        }
        std::cout << "Projected source: incoming-cell Gauss weak projection, self-bin allowed, input slope included; Q2=0" << std::endl;
    }
]=])
set(builder_anchor "    if (!phys.secondary_source_q1_kernel_path.empty()) {")
string(REPLACE "${builder_anchor}" "${weak_builder}\n${builder_anchor}" bfp_text "${bfp_text}")

# Weak energy projection permits the highest input group to scatter into
# itself or lower groups. The legacy source discarded its angular row.
string(REPLACE
 "    double max_angular_closure_error = 0.0;\n    for (int ek = 0; ek < grid.Ng - 1; ++ek) {"
 "    double max_angular_closure_error = 0.0;\n    for (int ek = 0; ek < grid.Ng - (phys.projected_source_weak_form ? 0 : 1); ++ek) {"
 bfp_text "${bfp_text}")
string(REPLACE
 "            const double source_dg = grid.Lg / source_groups;\n            for (int ek = 0; ek < grid.Ng - 1; ++ek) {"
 "            const double source_dg = grid.Lg / source_groups;\n            for (int ek = 0; ek < grid.Ng - (phys.projected_source_weak_form ? 0 : 1); ++ek) {"
 bfp_text "${bfp_text}")
string(REPLACE
 "    if (!has_explicit_angle_kernel) {\n        const size_t last_ptr_base"
 "    if (!has_explicit_angle_kernel && !phys.projected_source_weak_form) {\n        const size_t last_ptr_base"
 bfp_text "${bfp_text}")

set(main "${GENERATED_PROJECT}/src/main.cu")
set(header "${GENERATED_PROJECT}/src/bfpm_solver.cuh")
file(READ "${main}" main_text)
file(READ "${header}" header_text)
string(REPLACE "    bool paper_strict = false;"
 "    bool paper_strict = false;\n    bool projected_source_weak_form = false;" main_text "${main_text}")
string(REPLACE "        } else if (arg == \"--strict-secondary-source-slope\") {"
 "        } else if (arg == \"--projected-source-weak-form\") {\n            projected_source_weak_form = true;\n        } else if (arg == \"--strict-secondary-source-slope\") {" main_text "${main_text}")
string(REPLACE "    phys.paper_strict = paper_strict;"
 "    phys.paper_strict = paper_strict;\n    phys.projected_source_weak_form = projected_source_weak_form;" main_text "${main_text}")
string(REPLACE "    bool paper_strict;"
 "    bool paper_strict;\n    bool projected_source_weak_form;" header_text "${header_text}")
set(guard [=[    if (projected_source_weak_form && !secondary_source_q1_kernel_path.empty()) {
        std::cerr << "--projected-source-weak-form cannot be combined with an external Q1 matrix" << std::endl;
        return 1;
    }
]=])
set(guard_anchor "    if (paper_strict) {\n        bone_stopping_correction = false;")
string(REPLACE "${guard_anchor}" "${guard}\n${guard_anchor}" main_text "${main_text}")
string(REPLACE "                      << \"  --strict-secondary-source-slope"
 "                      << \"  --projected-source-weak-form  Use incoming-cell Gauss source projection (Q2=0)\\n\"\n                      << \"  --strict-secondary-source-slope" main_text "${main_text}")
file(WRITE "${main}" "${main_text}")
file(WRITE "${header}" "${header_text}")
