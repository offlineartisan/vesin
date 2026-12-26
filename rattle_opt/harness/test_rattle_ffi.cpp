#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "vesin_rattle.h"

namespace {

uint64_t bits64(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

bool same_f64_bits(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    return bits64(a) == bits64(b);
}

// Deterministic xorshift64* PRNG for reproducible test vectors
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 2685821657736338717ULL;
    }
    double uniform(double lo, double hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }
};

// Exact scalar reference matching unmodified vesin/src/cpu/cell_list.cpp
size_t ref_cell_dist2(
    const double* x, const double* y, const double* z,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n,
    double* out_vx, double* out_vy, double* out_vz, double* out_d2
) {
    size_t count = 0;
    for (size_t j = 0; j < n; j++) {
        double vx = (x[j] - xi) + sx;
        double vy = (y[j] - yi) + sy;
        double vz = (z[j] - zi) + sz;
        double d2 = (vx * vx + vy * vy) + vz * vz;
        out_vx[j] = vx;
        out_vy[j] = vy;
        out_vz[j] = vz;
        out_d2[j] = d2;
        if (d2 < cutoff2) {
            count += 1;
        }
    }
    return count;
}

size_t ref_filter_chunk(
    const double* x, const double* y, const double* z,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n,
    uint32_t* out_idx, double* out_vx, double* out_vy, double* out_vz, double* out_d2
) {
    size_t n_passing = 0;
    for (size_t j = 0; j < n; j++) {
        double vx = (x[j] - xi) + sx;
        double vy = (y[j] - yi) + sy;
        double vz = (z[j] - zi) + sz;
        double d2 = (vx * vx + vy * vy) + vz * vz;
        if (d2 < cutoff2) {
            out_idx[n_passing] = static_cast<uint32_t>(j);
            out_vx[n_passing] = vx;
            out_vy[n_passing] = vy;
            out_vz[n_passing] = vz;
            out_d2[n_passing] = d2;
            n_passing += 1;
        }
    }
    return n_passing;
}

void check_case(size_t n, uint64_t seed, bool inject_edge_values) {
    Rng rng(seed);
    std::vector<double> x(std::max<size_t>(1, n)), y(std::max<size_t>(1, n)), z(std::max<size_t>(1, n));
    double xi = rng.uniform(-10.0, 10.0);
    double yi = rng.uniform(-10.0, 10.0);
    double zi = rng.uniform(-10.0, 10.0);
    double sx = rng.uniform(-15.0, 15.0);
    double sy = rng.uniform(-15.0, 15.0);
    double sz = rng.uniform(-15.0, 15.0);
    double cutoff = 5.0;
    double cutoff2 = cutoff * cutoff;

    for (size_t j = 0; j < n; j++) {
        x[j] = rng.uniform(-12.0, 12.0);
        y[j] = rng.uniform(-12.0, 12.0);
        z[j] = rng.uniform(-12.0, 12.0);
    }

    if (inject_edge_values && n >= 6) {
        // Exact boundary: vx = 5.0, vy = 0, vz = 0 => d2 == cutoff2 (must NOT pass strict <)
        x[0] = xi + (cutoff - sx);
        y[0] = yi - sy;
        z[0] = zi - sz;
        // 1 ULP below cutoff2
        x[1] = std::nextafter(x[0], -std::numeric_limits<double>::infinity());
        y[1] = y[0];
        z[1] = z[0];
        // 1 ULP above cutoff2
        x[2] = std::nextafter(x[0], std::numeric_limits<double>::infinity());
        y[2] = y[0];
        z[2] = z[0];
        // Zero distance
        x[3] = xi - sx;
        y[3] = yi - sy;
        z[3] = zi - sz;
        // NaN coordinate (must NOT pass `< cutoff2`)
        x[4] = std::numeric_limits<double>::quiet_NaN();
        y[4] = yi;
        z[4] = zi;
        // Negative zero / signed shift edge
        x[5] = -0.0;
        y[5] = -0.0;
        z[5] = -0.0;
    }

    size_t alloc = std::max<size_t>(1, n);
    std::vector<double> rvx(alloc), rvy(alloc), rvz(alloc), rd2(alloc);
    std::vector<double> bvx(alloc), bvy(alloc), bvz(alloc), bd2(alloc);
    std::vector<double> ovx(alloc), ovy(alloc), ovz(alloc), od2(alloc);

    size_t rc = ref_cell_dist2(x.data(), y.data(), z.data(), xi, yi, zi, sx, sy, sz, cutoff2, n,
                               rvx.data(), rvy.data(), rvz.data(), rd2.data());
    size_t bc = vesin_rattle_cell_dist2_base(
        x.data(), x.size(), y.data(), y.size(), z.data(), z.size(),
        xi, yi, zi, sx, sy, sz, cutoff2, n,
        bvx.data(), bvx.size(), bvy.data(), bvy.size(), bvz.data(), bvz.size(), bd2.data(), bd2.size());
    size_t oc = vesin_rattle_cell_dist2_opt(
        x.data(), x.size(), y.data(), y.size(), z.data(), z.size(),
        xi, yi, zi, sx, sy, sz, cutoff2, n,
        ovx.data(), ovx.size(), ovy.data(), ovy.size(), ovz.data(), ovz.size(), od2.data(), od2.size());

    size_t bc_cnt = vesin_rattle_count_in_range_base(
        x.data(), x.size(), y.data(), y.size(), z.data(), z.size(),
        xi, yi, zi, sx, sy, sz, cutoff2, n);
    size_t oc_cnt = vesin_rattle_count_in_range_opt(
        x.data(), x.size(), y.data(), y.size(), z.data(), z.size(),
        xi, yi, zi, sx, sy, sz, cutoff2, n);

    if (rc != bc || rc != oc || rc != bc_cnt || rc != oc_cnt) {
        std::fprintf(stderr, "FAIL count mismatch at n=%zu: ref=%zu base=%zu opt=%zu bcnt=%zu ocnt=%zu\n",
                     n, rc, bc, oc, bc_cnt, oc_cnt);
        std::exit(1);
    }

    for (size_t j = 0; j < n; j++) {
        if (!same_f64_bits(rvx[j], bvx[j]) || !same_f64_bits(rvx[j], ovx[j]) ||
            !same_f64_bits(rvy[j], bvy[j]) || !same_f64_bits(rvy[j], ovy[j]) ||
            !same_f64_bits(rvz[j], bvz[j]) || !same_f64_bits(rvz[j], ovz[j]) ||
            !same_f64_bits(rd2[j], bd2[j]) || !same_f64_bits(rd2[j], od2[j])) {
            std::fprintf(stderr, "FAIL cell_dist2 bit mismatch at n=%zu j=%zu\n", n, j);
            std::exit(1);
        }
    }

    // sqrt_dists parity
    std::vector<double> rdist(alloc), bdist(alloc), odist(alloc);
    for (size_t j = 0; j < n; j++) {
        rdist[j] = std::sqrt(rd2[j]);
    }
    vesin_rattle_sqrt_dists_base(rd2.data(), rd2.size(), n, bdist.data(), bdist.size());
    vesin_rattle_sqrt_dists_opt(rd2.data(), rd2.size(), n, odist.data(), odist.size());
    for (size_t j = 0; j < n; j++) {
        if (!same_f64_bits(rdist[j], bdist[j]) || !same_f64_bits(rdist[j], odist[j])) {
            std::fprintf(stderr, "FAIL sqrt_dists bit mismatch at n=%zu j=%zu\n", n, j);
            std::exit(1);
        }
    }

    // filter_chunk parity (n <= 128)
    if (n <= 128) {
        std::vector<uint32_t> ridx(alloc), bidx(alloc), oidx(alloc);
        std::vector<double> rfvx(alloc), rfvy(alloc), rfvz(alloc), rfd2(alloc);
        std::vector<double> bfvx(alloc), bfvy(alloc), bfvz(alloc), bfd2(alloc);
        std::vector<double> ofvx(alloc), ofvy(alloc), ofvz(alloc), ofd2(alloc);

        size_t rfc = ref_filter_chunk(x.data(), y.data(), z.data(), xi, yi, zi, sx, sy, sz, cutoff2, n,
                                      ridx.data(), rfvx.data(), rfvy.data(), rfvz.data(), rfd2.data());
        size_t bfc = vesin_rattle_filter_chunk_base(
            x.data(), x.size(), y.data(), y.size(), z.data(), z.size(),
            xi, yi, zi, sx, sy, sz, cutoff2, n,
            bidx.data(), bidx.size(), bfvx.data(), bfvx.size(), bfvy.data(), bfvy.size(),
            bfvz.data(), bfvz.size(), bfd2.data(), bfd2.size());
        size_t ofc = vesin_rattle_filter_chunk_opt(
            x.data(), x.size(), y.data(), y.size(), z.data(), z.size(),
            xi, yi, zi, sx, sy, sz, cutoff2, n,
            oidx.data(), oidx.size(), ofvx.data(), ofvx.size(), ofvy.data(), ofvy.size(),
            ofvz.data(), ofvz.size(), ofd2.data(), ofd2.size());

        if (rfc != rc || bfc != rc || ofc != rc) {
            std::fprintf(stderr, "FAIL filter_chunk count mismatch at n=%zu: rc=%zu rfc=%zu bfc=%zu ofc=%zu\n",
                         n, rc, rfc, bfc, ofc);
            std::exit(1);
        }

        for (size_t k = 0; k < rfc; k++) {
            if (ridx[k] != bidx[k] || ridx[k] != oidx[k] ||
                !same_f64_bits(rfvx[k], bfvx[k]) || !same_f64_bits(rfvx[k], ofvx[k]) ||
                !same_f64_bits(rfvy[k], bfvy[k]) || !same_f64_bits(rfvy[k], ofvy[k]) ||
                !same_f64_bits(rfvz[k], bfvz[k]) || !same_f64_bits(rfvz[k], ofvz[k]) ||
                !same_f64_bits(rfd2[k], bfd2[k]) || !same_f64_bits(rfd2[k], ofd2[k])) {
                std::fprintf(stderr, "FAIL filter_chunk hit mismatch at n=%zu k=%zu\n", n, k);
                std::exit(1);
            }
        }
    }
}

} // namespace

int main() {
    const size_t lengths[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17,
        31, 32, 33, 63, 64, 65, 125, 126, 127, 128, 129, 255, 256, 257, 1025
    };
    uint64_t seed = 0x564553494E524154ULL;
    size_t cases = 0;
    for (size_t n : lengths) {
        check_case(n, seed++, false);
        check_case(n, seed++, true);
        cases += 2;
    }
    std::printf("PASS: test_rattle_ffi (%zu cases, 0-ULP bit-exact across C++ ref / vesin_base / vesin_opt)\n", cases);
    return 0;
}
