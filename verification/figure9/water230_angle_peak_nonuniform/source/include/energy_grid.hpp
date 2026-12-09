#ifndef ENERGY_GRID_HPP
#define ENERGY_GRID_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace energy_grid {

struct Grid1D {
    std::vector<double> faces;
    std::vector<double> centers;
    std::vector<double> widths;

    explicit Grid1D(std::vector<double> input_faces) : faces(std::move(input_faces)) {
        if (faces.size() < 2) {
            throw std::invalid_argument("energy grid needs at least two faces");
        }
        centers.reserve(faces.size() - 1);
        widths.reserve(faces.size() - 1);
        for (size_t i = 0; i + 1 < faces.size(); ++i) {
            if (!std::isfinite(faces[i]) || !std::isfinite(faces[i + 1]) ||
                !(faces[i + 1] > faces[i])) {
                throw std::invalid_argument(
                    "energy-grid faces must be finite and strictly increasing");
            }
            widths.push_back(faces[i + 1] - faces[i]);
            centers.push_back(0.5 * (faces[i + 1] + faces[i]));
        }
    }

    static Grid1D uniform(double lower, double upper, int cells) {
        if (!std::isfinite(lower) || !std::isfinite(upper) ||
            !(upper > lower) || cells <= 0) {
            throw std::invalid_argument("invalid uniform energy grid");
        }
        std::vector<double> result(static_cast<size_t>(cells) + 1);
        const double width = (upper - lower) / cells;
        for (int i = 0; i <= cells; ++i) {
            result[static_cast<size_t>(i)] = lower + i * width;
        }
        result.back() = upper;
        return Grid1D(std::move(result));
    }

    size_t cells() const { return widths.size(); }
};

struct P1Coefficients {
    std::vector<double> mean;
    std::vector<double> slope;
};

inline bool nearlyEqual(double lhs, double rhs, double scale) {
    constexpr double tolerance = 128.0e-15;
    return std::abs(lhs - rhs) <= tolerance * std::max({1.0, scale, std::abs(lhs),
                                                        std::abs(rhs)});
}

// Exact L2 restriction when every coarse cell consists of two nested fine
// cells. Coefficients use the local basis mean + slope*xi, xi in [-1, 1].
inline P1Coefficients restrictNestedP1(const Grid1D& coarse, const Grid1D& fine,
                                       const P1Coefficients& values) {
    if (fine.cells() != 2 * coarse.cells() ||
        values.mean.size() != fine.cells() ||
        values.slope.size() != fine.cells()) {
        throw std::invalid_argument("nested P1 restriction size mismatch");
    }
    const double domain_scale = coarse.faces.back() - coarse.faces.front();
    for (size_t i = 0; i < coarse.faces.size(); ++i) {
        if (!nearlyEqual(coarse.faces[i], fine.faces[2 * i], domain_scale)) {
            throw std::invalid_argument("coarse and fine energy faces are not nested");
        }
    }

    P1Coefficients result;
    result.mean.resize(coarse.cells());
    result.slope.resize(coarse.cells());
    for (size_t i = 0; i < coarse.cells(); ++i) {
        const size_t left = 2 * i;
        const size_t right = left + 1;
        const double h_left = fine.widths[left];
        const double h_right = fine.widths[right];
        const double h = h_left + h_right;
        const double h2 = h * h;
        result.mean[i] = (h_left * values.mean[left] +
                          h_right * values.mean[right]) / h;
        result.slope[i] =
            3.0 * h_left * h_right *
                (values.mean[right] - values.mean[left]) / h2
            + (h_left * h_left * values.slope[left] +
               h_right * h_right * values.slope[right]) / h2;
    }
    return result;
}

}  // namespace energy_grid

#endif
