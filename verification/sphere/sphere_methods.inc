void BFPnSolver::applySphereBoundary(double* F, double* slope, double depth) {
    const auto& g = SphereRun::geometry();
    const size_t count = static_cast<size_t>(grid.Ng)*(grid.Ny+1)*(grid.Nz+1)*grid.Nmu*grid.Nom;
    // Synchronize all species streams before changing shared state.
    CUDA_CHECK(cudaDeviceSynchronize());
    SphereRun::absorb<<<(count+255)/256,256>>>(F,slope,count,grid.Nmu*grid.Nom,
        grid.Ny,grid.Nz,grid.dy,grid.dz,depth,g.radius,g.center_s,g.center_y);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void BFPnSolver::saveSphereDose(double depth) {
    const int nyz = (grid.Ny+1)*(grid.Nz+1), angles = grid.Nmu*grid.Nom;
    const size_t total = static_cast<size_t>(nyz)*angles*grid.Ng;
    constexpr int block_size=256;
    const size_t blocks=(total+2*block_size-1)/(2*block_size);
    DeviceArray<double> plane(nyz);
    auto score = [&](const double* F,const double* slope,const double* S,
                     const double* sigma,const double* T) {
        plane.setZero();
        sphereEnergyDepositionPlaneKernel<<<blocks,block_size,block_size*sizeof(double)>>>(
            F,slope,nullptr,nullptr,nullptr,nullptr,S,sigma,T,d_en.data(),
            d_reduction_sums.data(),grid.Ng,nyz*angles,0,nyz,angles,grid.Ny,grid.Nz,
            grid.dg,phys.density,grid.du*grid.dv*grid.dy*grid.dz,phys.trapezoidal_yz,
            false,false,false,false,phys.t_weighted_sipg_penalty,!phys.strict_dose_omit_t,
            phys.dose_catastrophic_loss,phys.strict_t_noflux_boundary,
            d_loss_dose_fraction.data(),nullptr,total,plane.data());
        CUDA_CHECK(cudaGetLastError());
        std::vector<double> host(nyz);
        plane.copyToHost(host.data(),nyz);
        return host;
    };
    auto primary=score(d_F.data(),d_f_F.data(),d_primary_S_s.data(),
                       d_primary_sigma_c.data(),d_primary_T_c.data());
    std::vector<double> secondary(nyz,0.0);
    if (!phys.primary_only) secondary=score(d_F1.data(),d_f_F1.data(),d_S_s.data(),
                                           d_sigma_c.data(),d_T_c.data());
    // Values already include transverse area and angular quadrature weights.
    // The Python remapper integrates ds and bins by laboratory X+R.
    static std::ofstream output("sphere_dose_planes.csv");
    if (depth==grid.dt) output<<"s_cm,y_cm,z_cm,primary_area_dose,total_area_dose\n";
    const auto& sphere=SphereRun::geometry();
    for (int j=0;j<=grid.Nz;++j) for (int i=0;i<=grid.Ny;++i) {
        const int k=j*(grid.Ny+1)+i;
        const double y=(i-0.5*grid.Ny)*grid.dy, z=(j-0.5*grid.Nz)*grid.dz;
        const double s=depth-sphere.center_s;
        if (s*s+(y-sphere.center_y)*(y-sphere.center_y)+z*z > sphere.radius*sphere.radius*(1+1e-13)) continue;
        output<<std::setprecision(17)<<depth<<','<<y<<','<<z<<','<<primary[k]<<','
              <<primary[k]+secondary[k]<<'\n';
    }
    output.flush();
    if (!output) throw std::runtime_error("Cannot write sphere dose planes");
}
