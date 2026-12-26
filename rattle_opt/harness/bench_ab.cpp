#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <time.h>
#include <vector>

#include <vesin.h>

namespace {

using NeighborsFn = int32_t (*)(
    const double (*)[3], size_t, const double[3][3], const bool[3],
    VesinDevice, void*, VesinOptions, VesinNeighborList*, const char**
);
using FreeFn = void (*)(VesinNeighborList*);

double now_thread_us() {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    double uniform(double lo, double hi) {
        return lo + (hi - lo) * (static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0));
    }
};

struct System {
    std::string name;
    std::vector<std::array<double, 3>> points;
    double box[3][3];
    bool periodic[3];
    double cutoff;
};

System make_diamond(size_t replicas, double cutoff, const char* name) {
    const double A = 3.567;
    const std::array<double, 3> uc[8] = {
        {0.0, 0.0, 0.0}, {0.25*A, 0.25*A, 0.25*A}, {0.0, 0.5*A, 0.5*A}, {0.25*A, 0.75*A, 0.75*A},
        {0.5*A, 0.0, 0.5*A}, {0.75*A, 0.25*A, 0.75*A}, {0.5*A, 0.5*A, 0.0}, {0.75*A, 0.75*A, 0.25*A},
    };
    System sys; sys.name = name; sys.cutoff = cutoff;
    sys.points.reserve(8 * replicas * replicas * replicas);
    Rng rng(0xD1A00001ULL + replicas);
    for (size_t x = 0; x < replicas; x++)
        for (size_t y = 0; y < replicas; y++)
            for (size_t z = 0; z < replicas; z++)
                for (const auto& p : uc)
                    sys.points.push_back({
                        p[0] + A * double(x) + rng.uniform(-0.05, 0.05),
                        p[1] + A * double(y) + rng.uniform(-0.05, 0.05),
                        p[2] + A * double(z) + rng.uniform(-0.05, 0.05),
                    });
    double L = A * double(replicas);
    double m[3][3] = {{L, 0, 0}, {0, L, 0}, {0, 0, L}};
    std::memcpy(sys.box, m, sizeof(m));
    sys.periodic[0] = sys.periodic[1] = sys.periodic[2] = true;
    return sys;
}

System make_triclinic(size_t n_points, double cutoff, const char* name) {
    System sys; sys.name = name; sys.cutoff = cutoff;
    double m[3][3] = {{32.0, 0.0, 0.0}, {8.0, 30.0, 0.0}, {5.0, 6.0, 28.0}};
    std::memcpy(sys.box, m, sizeof(m));
    sys.periodic[0] = sys.periodic[1] = sys.periodic[2] = true;
    Rng rng(0x721C1101ULL + n_points);
    sys.points.reserve(n_points);
    for (size_t i = 0; i < n_points; i++) {
        double u = rng.uniform(0, 1), v = rng.uniform(0, 1), w = rng.uniform(0, 1);
        sys.points.push_back({u*m[0][0]+v*m[1][0]+w*m[2][0], u*m[0][1]+v*m[1][1]+w*m[2][1], u*m[0][2]+v*m[1][2]+w*m[2][2]});
    }
    return sys;
}

System make_nanodroplet(size_t n_points, double cutoff, const char* name) {
    System sys; sys.name = name; sys.cutoff = cutoff;
    std::memset(sys.box, 0, sizeof(sys.box));
    sys.periodic[0] = sys.periodic[1] = sys.periodic[2] = false;
    Rng rng(0xD2091E70ULL + n_points);
    double r = std::cbrt(double(n_points) / 0.12);
    sys.points.reserve(n_points);
    while (sys.points.size() < n_points) {
        double x = rng.uniform(-r, r), y = rng.uniform(-r, r), z = rng.uniform(-r, r);
        if (x*x + y*y + z*z <= r*r) sys.points.push_back({x, y, z});
    }
    return sys;
}

uint64_t fnv1a(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

uint64_t hash_nl(const VesinNeighborList& nl, const VesinOptions& opt) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a(h, &nl.length, sizeof(nl.length));
    h = fnv1a(h, nl.pairs, nl.length * sizeof(size_t[2]));
    if (opt.return_shifts) h = fnv1a(h, nl.shifts, nl.length * sizeof(int32_t[3]));
    if (opt.return_distances) h = fnv1a(h, nl.distances, nl.length * sizeof(double));
    if (opt.return_vectors) h = fnv1a(h, nl.vectors, nl.length * sizeof(double[3]));
    return h;
}

void run_ab(NeighborsFn fn_base, FreeFn free_base, NeighborsFn fn_opt, FreeFn free_opt,
            const System& sys, bool full, bool ret_geom, int rounds) {
    VesinOptions opt{};
    opt.cutoff = sys.cutoff;
    opt.full = full;
    opt.sorted = false;
    opt.padded_to = 0;
    opt.algorithm = VesinCellList;
    opt.skin = 0.0;
    opt.n_threads = 1;
    opt.return_shifts = true;
    opt.return_distances = ret_geom;
    opt.return_vectors = ret_geom;

    VesinNeighborList nl_b, nl_o;
    const char* err = nullptr;
    const double (*pts)[3] = reinterpret_cast<const double (*)[3]>(sys.points.data());

    for (int w = 0; w < 5; w++) {
        fn_base(pts, sys.points.size(), sys.box, sys.periodic, {VesinCPU, 0}, nullptr, opt, &nl_b, &err);
        fn_opt(pts, sys.points.size(), sys.box, sys.periodic, {VesinCPU, 0}, nullptr, opt, &nl_o, &err);
    }

    uint64_t hb = hash_nl(nl_b, opt);
    uint64_t ho = hash_nl(nl_o, opt);
    if (hb != ho) {
        std::fprintf(stderr, "PARITY MISMATCH on %s: base=%016llx opt=%016llx\n",
                     sys.name.c_str(), (unsigned long long)hb, (unsigned long long)ho);
        std::exit(1);
    }

    std::vector<double> tb, to;
    tb.reserve(size_t(rounds)); to.reserve(size_t(rounds));
    for (int r = 0; r < rounds; r++) {
        if ((r & 1) == 0) {
            double t0 = now_thread_us();
            fn_base(pts, sys.points.size(), sys.box, sys.periodic, {VesinCPU, 0}, nullptr, opt, &nl_b, &err);
            double t1 = now_thread_us();
            tb.push_back(t1 - t0);

            double t2 = now_thread_us();
            fn_opt(pts, sys.points.size(), sys.box, sys.periodic, {VesinCPU, 0}, nullptr, opt, &nl_o, &err);
            double t3 = now_thread_us();
            to.push_back(t3 - t2);
        } else {
            double t2 = now_thread_us();
            fn_opt(pts, sys.points.size(), sys.box, sys.periodic, {VesinCPU, 0}, nullptr, opt, &nl_o, &err);
            double t3 = now_thread_us();
            to.push_back(t3 - t2);

            double t0 = now_thread_us();
            fn_base(pts, sys.points.size(), sys.box, sys.periodic, {VesinCPU, 0}, nullptr, opt, &nl_b, &err);
            double t1 = now_thread_us();
            tb.push_back(t1 - t0);
        }
    }

    std::sort(tb.begin(), tb.end());
    std::sort(to.begin(), to.end());
    double mb = tb[tb.size() / 2];
    double mo = to[to.size() / 2];
    std::printf("%-18s (f=%d g=%d) | pairs=%8zu | base=%8.1f us | opt=%8.1f us | speedup=%5.2fx | hash=%016llx\n",
                sys.name.c_str(), full?1:0, ret_geom?1:0, nl_b.length, mb, mo, mb / mo, (unsigned long long)hb);
    free_base(&nl_b);
    free_opt(&nl_o);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <base.so> <opt.so> [rounds]\n", argv[0]);
        return 1;
    }
    int rounds = (argc > 3) ? std::atoi(argv[3]) : 25;
    void* hb = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void* ho = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!hb || !ho) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    auto fn_b = reinterpret_cast<NeighborsFn>(dlsym(hb, "vesin_neighbors"));
    auto fr_b = reinterpret_cast<FreeFn>(dlsym(hb, "vesin_free"));
    auto fn_o = reinterpret_cast<NeighborsFn>(dlsym(ho, "vesin_neighbors"));
    auto fr_o = reinterpret_cast<FreeFn>(dlsym(ho, "vesin_free"));

    auto d4k = make_diamond(8, 5.0, "diamond-4k-c5");
    auto d14k = make_diamond(12, 5.0, "diamond-14k-c5");
    auto d4k_c7 = make_diamond(8, 7.0, "diamond-4k-c7");
    auto tri8k = make_triclinic(8000, 5.0, "triclinic-8k-c5");
    auto drop5k = make_nanodroplet(5000, 5.0, "nanodroplet-5k-c5");
    auto d512 = make_diamond(4, 3.5, "diamond-512-c3.5");

    run_ab(fn_b, fr_b, fn_o, fr_o, d4k, true, true, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, d4k, false, true, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, d4k, true, false, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, d14k, true, true, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, d4k_c7, true, true, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, tri8k, true, true, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, drop5k, true, true, rounds);
    run_ab(fn_b, fr_b, fn_o, fr_o, d512, true, true, rounds);
    dlclose(hb);
    dlclose(ho);
    return 0;
}
