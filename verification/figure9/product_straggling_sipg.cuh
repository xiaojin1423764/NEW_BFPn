    if (!include_t_terms) return out;

    // Interpolate B=T*psi at the two faces of each energy group. Apply
    // constant-coefficient SIPG to B, with the original penalty and exterior
    // face closures. Use the same B jump and B gradient from either side.
    constexpr double alpha = 2.0;
    const double Tf_lo = max(T_c[Ng + g], 0.0);
    const double Tf_hi = max(T_c[Ng + g + 1], 0.0);
    const double B_lo = Tf_lo * (cur.x - cur.y);
    const double B_hi = Tf_hi * (cur.x + cur.y);
    const double Bg = (B_hi - B_lo) * inv_h;
    double jump_lo = lo.x + lo.y - cur.x + cur.y;
    double jump_hi = cur.x + cur.y - hi.x + hi.y;
    double grad_lo, grad_hi;
    if (g > 0) {
        const double Bprev_lo = max(T_c[Ng + g - 1], 0.0) * (lo.x - lo.y);
        const double Bprev_hi = Tf_lo * (lo.x + lo.y);
        grad_lo = 0.5 * (Bg + (Bprev_hi - Bprev_lo) * inv_h);
    } else if (t_noflux_boundary) {
        grad_lo = jump_lo = 0.0;
    } else {
        // Keep the baseline numerical flux at the lower domain endpoint,
        // including its exterior T=0 contribution to the drift flux.
        grad_lo = (Tf_lo * (lo.y + cur.y) + T_g * here) * inv_h;
    }
    if (g + 1 < Ng) {
        const double Bnext_lo = Tf_hi * (hi.x - hi.y);
        const double Bnext_hi = max(T_c[Ng + g + 2], 0.0) * (hi.x + hi.y);
        grad_hi = 0.5 * (Bg + (Bnext_hi - Bnext_lo) * inv_h);
    } else if (t_noflux_boundary) {
        grad_hi = jump_hi = 0.0;
    } else {
        grad_hi = (Tf_hi * (cur.y + hi.y) - T_g * up) * inv_h;
    }
    const double Bj_lo = Tf_lo * jump_lo;
    const double Bj_hi = Tf_hi * jump_hi;
    const double pen_lo = alpha * (t_weighted_penalty ? Bj_lo * inv_h : jump_lo);
    const double pen_hi = alpha * (t_weighted_penalty ? Bj_hi * inv_h : jump_hi);
    const double flux_lo = grad_lo - pen_lo;
    const double flux_hi = grad_hi - pen_hi;
    const double Q1 = (flux_hi - flux_lo) * inv_h;
    const double Q2 = 3.0 * (flux_hi + flux_lo - 2.0 * Bg) * inv_h
                    + 3.0 * (Bj_hi + Bj_lo) * inv_h2;
    out.x += 0.5 * density * Q1;
    out.y += 0.5 * density * Q2;
    return out;
