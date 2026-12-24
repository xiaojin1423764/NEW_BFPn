// Included only by the isolated spherical build, after the normal headers.
#pragma once
#include <cstdlib>
#include <string>
#include <cmath>
#include <stdexcept>

namespace SphereRun {
struct Geometry {
    double radius, source_angle, tilt, center_s, center_y, length;
};
inline const Geometry& geometry() {
    static Geometry g = [] {
        auto read = [](const char* key, double fallback) {
            const char* text = std::getenv(key);
            if (!text) return fallback;
            char* end = nullptr;
            double value = std::strtod(text, &end);
            if (end == text || *end || !std::isfinite(value))
                throw std::runtime_error(std::string("Invalid sphere parameter: ")+key);
            return value;
        };
        Geometry v{};
        v.radius = read("BFPN_SPHERE_RADIUS", 20.0);
        v.source_angle = read("BFPN_SPHERE_SOURCE_DEG", 10.0);
        v.tilt = read("BFPN_SPHERE_TILT_DEG", 0.0);
        if (v.radius <= 0 || std::abs(v.tilt) >= 90)
            throw std::runtime_error("Sphere requires R>0 and |tilt|<90 degrees");
        const double rad = 3.14159265358979323846/180;
        v.center_s = v.radius*std::cos(v.tilt*rad);
        v.center_y = v.radius*std::sin(v.tilt*rad);
        v.length = v.center_s+v.radius;
        return v;
    }();
    return g;
}

__global__ void absorb(double* F, double* slope, size_t total, int angles,
                       int Ny, int Nz, double dy, double dz, double depth,
                       double radius, double center_s, double center_y) {
    const size_t k = static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (k >= total) return;
    const size_t spatial = (k/angles)%((Ny+1)*(Nz+1));
    const double y = (static_cast<int>(spatial%(Ny+1))-0.5*Ny)*dy;
    const double z = (static_cast<int>(spatial/(Ny+1))-0.5*Nz)*dz;
    const double s = depth-center_s;
    if (s*s+(y-center_y)*(y-center_y)+z*z > radius*radius*(1+1e-13)) {
        F[k]=0;
        slope[k]=0;
    }
}

// Each parallel incident ray reaches the curved surface at its own depth.
// Inject it once, without applying material losses in the exterior vacuum.
__global__ void inject(double* F, double* slope, const double* incident_F,
                      const double* incident_slope, size_t lanes, int angles,
                      int Ny, int Nz, double dy, double dz, double a1,
                      double previous, double depth, double radius,
                      double center_s, double center_y) {
    const size_t lane=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (lane>=lanes) return;
    const size_t nyz=static_cast<size_t>(Ny+1)*(Nz+1);
    const size_t spatial=lane%nyz, energy=lane/nyz;
    const double y=(static_cast<int>(spatial%(Ny+1))-0.5*Ny)*dy;
    const double z=(static_cast<int>(spatial/(Ny+1))-0.5*Nz)*dz;
    const double discriminant=radius*radius-(y-center_y)*(y-center_y)-z*z;
    if (discriminant<0) return;
    const double root=sqrt(discriminant), entry=center_s-root;
    const double tolerance=1e-12*fmax(1.0,radius);
    if (entry<=previous+tolerance || entry>depth+tolerance || depth>center_s+root) return;
    const size_t k=lane*angles+angles/2;
    const double spatial_weight=exp(-a1*(y*y+z*z));
    F[k]+=spatial_weight*incident_F[energy];
    slope[k]+=spatial_weight*incident_slope[energy];
}
}
