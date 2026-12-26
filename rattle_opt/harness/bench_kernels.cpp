#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
#include <time.h>
#include <vector>

#include "vesin_rattle.h"

namespace {

double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
}

constexpr uint8_t POPCNT4[16] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
alignas(16) constexpr uint32_t PERM_IDX[16][4] = {
    {0,0,0,0},{0,0,0,0},{1,0,0,0},{0,1,0,0},{2,0,0,0},{0,2,0,0},{1,2,0,0},{0,1,2,0},
    {3,0,0,0},{0,3,0,0},{1,3,0,0},{0,1,3,0},{2,3,0,0},{0,2,3,0},{1,2,3,0},{0,1,2,3},
};

__attribute__((noinline))
size_t upstream_count(
    const double* __restrict x, const double* __restrict y, const double* __restrict z,
    double xi, double yi, double zi, double sx, double sy, double sz, double cutoff2, size_t n
) {
    size_t count = 0;
    for (size_t j = 0; j < n; j++) {
        double vx = (x[j] - xi) + sx;
        double vy = (y[j] - yi) + sy;
        double vz = (z[j] - zi) + sz;
        double d2 = (vx * vx + vy * vy) + vz * vz;
        count += (d2 < cutoff2) ? 1 : 0;
    }
    return count;
}

__attribute__((noinline, target("avx2")))
size_t native_avx2_count(
    const double* __restrict x, const double* __restrict y, const double* __restrict z,
    double xi, double yi, double zi, double sx, double sy, double sz, double cutoff2, size_t n
) {
    __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi), vzi = _mm256_set1_pd(zi);
    __m256d vsx = _mm256_set1_pd(sx), vsy = _mm256_set1_pd(sy), vsz = _mm256_set1_pd(sz);
    __m256d vcut2 = _mm256_set1_pd(cutoff2);
    __m256i vcnt = _mm256_setzero_si256();
    for (size_t j = 0; j + 4 <= n; j += 4) {
        __m256d vx = _mm256_add_pd(_mm256_sub_pd(_mm256_loadu_pd(x + j), vxi), vsx);
        __m256d vy = _mm256_add_pd(_mm256_sub_pd(_mm256_loadu_pd(y + j), vyi), vsy);
        __m256d vz = _mm256_add_pd(_mm256_sub_pd(_mm256_loadu_pd(z + j), vzi), vsz);
        __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)), _mm256_mul_pd(vz, vz));
        vcnt = _mm256_sub_epi64(vcnt, _mm256_castpd_si256(_mm256_cmp_pd(d2, vcut2, _CMP_LT_OQ)));
    }
    __m128i lo = _mm256_castsi256_si128(vcnt);
    __m128i hi = _mm256_extracti128_si256(vcnt, 1);
    __m128i s2 = _mm_add_epi64(lo, hi);
    __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
    return static_cast<size_t>(_mm_cvtsi128_si64(s1));
}

__attribute__((noinline))
size_t upstream_filter(
    const double* __restrict x, const double* __restrict y, const double* __restrict z,
    double xi, double yi, double zi, double sx, double sy, double sz, double cutoff2, size_t n,
    uint32_t* __restrict out_idx
) {
    size_t np = 0;
    for (size_t j = 0; j < n; j++) {
        double vx = (x[j] - xi) + sx;
        double vy = (y[j] - yi) + sy;
        double vz = (z[j] - zi) + sz;
        double d2 = (vx * vx + vy * vy) + vz * vz;
        out_idx[np] = static_cast<uint32_t>(j);
        np += (d2 < cutoff2) ? 1 : 0;
    }
    return np;
}

__attribute__((noinline, target("avx2")))
size_t native_avx2_filter(
    const double* __restrict x, const double* __restrict y, const double* __restrict z,
    double xi, double yi, double zi, double sx, double sy, double sz, double cutoff2, size_t n,
    uint32_t* __restrict out_idx
) {
    __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi), vzi = _mm256_set1_pd(zi);
    __m256d vsx = _mm256_set1_pd(sx), vsy = _mm256_set1_pd(sy), vsz = _mm256_set1_pd(sz);
    __m256d vcut2 = _mm256_set1_pd(cutoff2);
    size_t np = 0;
    for (size_t j = 0; j + 4 <= n; j += 4) {
        __m256d vx = _mm256_add_pd(_mm256_sub_pd(_mm256_loadu_pd(x + j), vxi), vsx);
        __m256d vy = _mm256_add_pd(_mm256_sub_pd(_mm256_loadu_pd(y + j), vyi), vsy);
        __m256d vz = _mm256_add_pd(_mm256_sub_pd(_mm256_loadu_pd(z + j), vzi), vsz);
        __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)), _mm256_mul_pd(vz, vz));
        int mask = _mm256_movemask_pd(_mm256_cmp_pd(d2, vcut2, _CMP_LT_OQ));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_idx + np),
            _mm_add_epi32(_mm_set1_epi32(static_cast<int32_t>(j)),
                          _mm_load_si128(reinterpret_cast<const __m128i*>(PERM_IDX[mask]))));
        np += POPCNT4[mask];
    }
    return np;
}

} // namespace

int main() {
    constexpr size_t N = 128;
    constexpr size_t REPS = 4096;
    std::vector<double> x(N + 4, 0.0), y(N + 4, 0.0), z(N + 4, 0.0);
    uint64_t s = 0x123456789abcdef0ULL;
    auto rnd = [&]() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<double>((s * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    };
    for (size_t i = 0; i < N; i++) { x[i] = rnd() * 10.0; y[i] = rnd() * 10.0; z[i] = rnd() * 10.0; }
    double xi = 5.0, yi = 5.0, zi = 5.0, sx = 0.25, sy = -0.5, sz = 0.125, cutoff2 = 25.0;
    uint32_t idx[N + 4];
    double vx[N], vy[N], vz[N], d2[N];

    auto bench = [&](const char* label, auto fn) -> double {
        volatile size_t sink = 0;
        for (int w = 0; w < 5; w++) sink += fn();
        std::vector<double> ts;
        for (int r = 0; r < 25; r++) {
            double t0 = now_ns();
            size_t acc = 0;
            for (size_t k = 0; k < REPS; k++) acc += fn();
            double t1 = now_ns();
            sink += acc;
            ts.push_back((t1 - t0) / double(REPS));
        }
        std::sort(ts.begin(), ts.end());
        double med = ts[ts.size() / 2];
        std::printf("%-30s: med=%6.1f ns/chunk  (sink=%zu)\n", label, med, (size_t)sink);
        return med;
    };

    double c_up = bench("count: upstream-scalar", [&]() { return upstream_count(x.data(), y.data(), z.data(), xi, yi, zi, sx, sy, sz, cutoff2, N); });
    double c_na = bench("count: native-avx2", [&]() { return native_avx2_count(x.data(), y.data(), z.data(), xi, yi, zi, sx, sy, sz, cutoff2, N); });
    double c_rb = bench("count: rattle-base FFI", [&]() { return vesin_rattle_count_in_range_base(x.data(), N, y.data(), N, z.data(), N, xi, yi, zi, sx, sy, sz, cutoff2, N); });
    double c_ro = bench("count: rattle-opt FFI", [&]() { return vesin_rattle_count_in_range_opt(x.data(), N, y.data(), N, z.data(), N, xi, yi, zi, sx, sy, sz, cutoff2, N); });
    std::printf("  => count speedup: native-avx2=%.2fx, rattle-opt=%.2fx vs upstream-scalar\n", c_up / c_na, c_up / c_ro);

    double f_up = bench("filter: upstream-scalar", [&]() { return upstream_filter(x.data(), y.data(), z.data(), xi, yi, zi, sx, sy, sz, cutoff2, N, idx); });
    double f_na = bench("filter: native-avx2", [&]() { return native_avx2_filter(x.data(), y.data(), z.data(), xi, yi, zi, sx, sy, sz, cutoff2, N, idx); });
    double f_rb = bench("filter: rattle-base FFI", [&]() { return vesin_rattle_filter_chunk_base(x.data(), N, y.data(), N, z.data(), N, xi, yi, zi, sx, sy, sz, cutoff2, N, idx, N, vx, N, vy, N, vz, N, d2, N); });
    double f_ro = bench("filter: rattle-opt FFI", [&]() { return vesin_rattle_filter_chunk_opt(x.data(), N, y.data(), N, z.data(), N, xi, yi, zi, sx, sy, sz, cutoff2, N, idx, N, vx, N, vy, N, vz, N, d2, N); });
    std::printf("  => filter speedup: native-avx2=%.2fx, rattle-opt=%.2fx vs upstream-scalar\n", f_up / f_na, f_up / f_ro);
    return 0;
}
