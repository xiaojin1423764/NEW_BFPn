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
}
