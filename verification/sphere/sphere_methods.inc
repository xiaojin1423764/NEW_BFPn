void BFPnSolver::applySphereBoundary(double* F, double* slope, double depth, bool incoming) {
    const auto& g = SphereRun::geometry();
    const size_t count = static_cast<size_t>(grid.Ng)*(grid.Ny+1)*(grid.Nz+1)*grid.Nmu*grid.Nom;
    // Synchronize all species streams before changing shared state.
    CUDA_CHECK(cudaDeviceSynchronize());
    SphereRun::absorb<<<(count+255)/256,256>>>(F,slope,count,grid.Nmu*grid.Nom,
        grid.Ny,grid.Nz,grid.dy,grid.dz,depth,g.radius,g.center_s,g.center_y);
    CUDA_CHECK(cudaGetLastError());
    if (incoming) {
        const size_t lanes=count/(grid.Nmu*grid.Nom);
        SphereRun::inject<<<(lanes+255)/256,256>>>(F,slope,
            sphere_incident_F.data(),sphere_incident_f.data(),lanes,grid.Nmu*grid.Nom,
            grid.Ny,grid.Nz,grid.dy,grid.dz,phys.a_1,depth-0.5*grid.dt,depth,
            g.radius,g.center_s,g.center_y);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void BFPnSolver::saveSphereDose(double depth) {
    const int nyz = (grid.Ny+1)*(grid.Nz+1), angles = grid.Nmu*grid.Nom;
    const size_t total = static_cast<size_t>(nyz)*angles*grid.Ng;
    constexpr int block_size=256;
    const size_t blocks=(total+2*block_size-1)/(2*block_size);
    DeviceArray<double> plane(nyz);
    const char* local_path=std::getenv("BFPN_SPHERE_PRIMARY_LOCAL101_FRACTION");
    static DeviceArray<double> local_fraction;
    if (local_path && local_fraction.getSize()==0) {
        if (phys.material_name!="bone" || grid.Ng!=500 || grid.energy_min!=1.0 ||
            std::abs(grid.dg-.518)>1e-12 || !phys.dose_catastrophic_loss ||
            !std::getenv("BFPN_WATER230_PRIMARY_SIGMA101"))
            throw std::runtime_error("Local 101 dose scoring requires the Bone230 sigma101 setup");
        std::ifstream table(local_path);
        std::vector<double> fraction(grid.Ng);
        for (double& value : fraction) {
            if (!(table>>value) || !std::isfinite(value) || value<0 || value>1)
                throw std::runtime_error("Invalid primary local 101 dose fraction table");
        }
        std::string extra;
        if (table>>extra) throw std::runtime_error("Extra values in primary local 101 dose table");
        local_fraction.allocate(grid.Ng);
        local_fraction.copyFromHost(fraction.data(),fraction.size());
    }
    auto score = [&](const double* F,const double* slope,const double* S,
                     const double* sigma,const double* T,bool include_loss,
                     const double* source=nullptr,bool subtract_source=false,
                     const double* fraction=nullptr) {
        plane.setZero();
        sphereEnergyDepositionPlaneKernel<<<blocks,block_size,block_size*sizeof(double)>>>(
            F,slope,source,nullptr,nullptr,nullptr,S,sigma,T,d_en.data(),
            d_reduction_sums.data(),grid.Ng,nyz*angles,0,nyz,angles,grid.Ny,grid.Nz,
            grid.dg,phys.density,grid.du*grid.dv*grid.dy*grid.dz,phys.trapezoidal_yz,
            subtract_source,false,false,false,phys.t_weighted_sipg_penalty,!phys.strict_dose_omit_t,
            include_loss,phys.strict_t_noflux_boundary,
            fraction ? fraction : d_loss_dose_fraction.data(),nullptr,total,plane.data());
        CUDA_CHECK(cudaGetLastError());
        std::vector<double> host(nyz);
        plane.copyToHost(host.data(),nyz);
        return host;
    };
    auto primary=score(d_F.data(),d_f_F.data(),d_primary_S_s.data(),
                       d_primary_sigma_c.data(),d_primary_T_c.data(),phys.dose_catastrophic_loss);
    static const bool source_aware_loss=std::getenv("BFPN_SPHERE_SOURCE_AWARE_LOSS")!=nullptr;
    std::vector<double> source_aware_primary;
    if (source_aware_loss) {
        source_aware_primary=score(d_F.data(),d_f_F.data(),d_primary_S_s.data(),
            d_primary_sigma_c.data(),d_primary_T_c.data(),phys.dose_catastrophic_loss,
            d_full_secondary_source.data(),true);
    }
    std::vector<double> secondary(nyz,0.0);
    if (!phys.primary_only) secondary=score(d_F1.data(),d_f_F1.data(),d_S_s.data(),
                                           d_sigma_c.data(),d_T_c.data(),phys.dose_catastrophic_loss);
    static const bool primary_loss_once=std::getenv("BFPN_SPHERE_PRIMARY_LOSS_ONCE")!=nullptr;
    std::vector<double> primary_continuous,secondary_continuous;
    static std::ofstream corrected;
    if (primary_loss_once || local_path)
        primary_continuous=score(d_F.data(),d_f_F.data(),d_primary_S_s.data(),
                                 d_primary_sigma_c.data(),d_primary_T_c.data(),false);
    // Apply only to the primary score. The transport removal coefficient and
    // the secondary source and score continue to use their original tables.
    std::vector<double> primary_local101;
    static std::ofstream local_output;
    if (local_path) {
        if (!local_output.is_open()) {
            local_output.open("sphere_dose_local101_planes.csv");
            local_output<<"s_cm,y_cm,z_cm,primary_area_dose,total_area_dose,local101_area_dose\n";
        }
        primary_local101=score(d_F.data(),d_f_F.data(),d_primary_S_s.data(),
            d_primary_sigma_c.data(),d_primary_T_c.data(),true,nullptr,false,local_fraction.data());
    }
    if (primary_loss_once) {
        if (!corrected.is_open()) {
            corrected.open("sphere_dose_primary_loss_once_planes.csv");
            corrected<<"s_cm,y_cm,z_cm,primary_area_dose,total_area_dose\n";
        }
        secondary_continuous.assign(nyz,0.0);
        if (!phys.primary_only) secondary_continuous=score(d_F1.data(),d_f_F1.data(),d_S_s.data(),
                                                          d_sigma_c.data(),d_T_c.data(),false);
    }
    // Values already include transverse area and angular quadrature weights.
    // The Python remapper integrates ds and bins by laboratory X+R.
    static std::ofstream output("sphere_dose_planes.csv");
    static std::ofstream source_aware_output;
    if (source_aware_loss && !source_aware_output.is_open()) {
        source_aware_output.open("sphere_dose_source_aware_planes.csv");
        source_aware_output<<"s_cm,y_cm,z_cm,primary_area_dose,total_area_dose,source_energy_area\n";
    }
    if (depth==grid.dt) output<<"s_cm,y_cm,z_cm,primary_area_dose,total_area_dose\n";
    const auto& sphere=SphereRun::geometry();
    for (int j=0;j<=grid.Nz;++j) for (int i=0;i<=grid.Ny;++i) {
        const int k=j*(grid.Ny+1)+i;
        const double y=(i-0.5*grid.Ny)*grid.dy, z=(j-0.5*grid.Nz)*grid.dz;
        const double s=depth-sphere.center_s;
        if (s*s+(y-sphere.center_y)*(y-sphere.center_y)+z*z > sphere.radius*sphere.radius*(1+1e-13)) continue;
        output<<std::setprecision(17)<<depth<<','<<y<<','<<z<<','<<primary[k]<<','
              <<primary[k]+secondary[k]<<'\n';
        if (primary_loss_once)
            corrected<<std::setprecision(17)<<depth<<','<<y<<','<<z<<','<<primary_continuous[k]<<','
                     <<primary[k]+secondary_continuous[k]<<'\n';
        if (local_path)
            local_output<<std::setprecision(17)<<depth<<','<<y<<','<<z<<','
                <<primary_continuous[k]<<','<<primary_local101[k]+secondary[k]<<','
                <<primary_local101[k]-primary_continuous[k]<<'\n';
        if (source_aware_loss)
            source_aware_output<<std::setprecision(17)<<depth<<','<<y<<','<<z<<','
                <<primary[k]<<','<<source_aware_primary[k]+secondary[k]<<','
                <<primary[k]+secondary[k]-source_aware_primary[k]-secondary[k]<<'\n';
    }
    output.flush();
    if (!output) throw std::runtime_error("Cannot write sphere dose planes");
    if (primary_loss_once) {
        corrected.flush();
        if (!corrected) throw std::runtime_error("Cannot write primary-loss-once sphere dose planes");
    }
    if (local_path) {
        local_output.flush();
        if (!local_output) throw std::runtime_error("Cannot write local 101 sphere dose planes");
    }
    if (source_aware_loss) {
        source_aware_output.flush();
        if (!source_aware_output) throw std::runtime_error("Cannot write source-aware sphere dose planes");
    }
}
