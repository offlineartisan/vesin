#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using namespace Catch::Matchers;

#include <vesin.h>

#define CHECK_APPROX_EQUAL(a, b) CHECK_THAT(a, WithinULP(b, 4));

/// A single neighbor list entry, used to compare actual and expected
/// half-list output independently of pair ordering (see `canonicalize`).
struct Pair {
    size_t i = 0;
    size_t j = 0;
    std::array<int32_t, 3> shift = {0, 0, 0};
    double distance = 0.0;
    std::array<double, 3> vector = {0.0, 0.0, 0.0};

    /// Canonicalize a half-list pair so that swapping which point is `i` vs `j`
    /// (and correspondingly negating the shift/vector) does not affect comparison.
    void canonicalize() {
        bool negate = false;
        if (this->i > this->j) {
            std::swap(this->i, this->j);
            negate = true;
        } else if (this->i == this->j) {
            auto total = this->shift[0] + this->shift[1] + this->shift[2];
            if (total < 0 || (total == 0 && (this->shift[2] < 0 || (this->shift[2] == 0 && this->shift[1] < 0)))) {
                negate = true;
            }
        }

        if (negate) {
            for (size_t d = 0; d < 3; d++) {
                this->shift[d] = -this->shift[d];
                this->vector[d] = -this->vector[d];
            }
        }
    }
};



static bool by_canonical_key(const Pair& a, const Pair& b) {
    if (a.i != b.i) {
        return a.i < b.i;
    }
    if (a.j != b.j) {
        return a.j < b.j;
    }
    return a.shift < b.shift;
}

static void check_neighbors(
    const double (*points)[3],
    size_t n_points,
    const double box[3][3],
    bool periodic[3],
    double cutoff,
    bool full_list,
    std::vector<std::array<size_t, 2>> expected_pairs,
    std::vector<std::array<int32_t, 3>> expected_shifts,
    std::vector<double> expected_distances,
    std::vector<std::array<double, 3>> expected_vectors
) {
    auto options = VesinOptions();
    options.cutoff = cutoff;
    options.full = full_list;
    options.sorted = false;
    options.algorithm = VesinAutoAlgorithm;
    options.return_shifts = !expected_shifts.empty();
    options.return_distances = !expected_distances.empty();
    options.return_vectors = !expected_vectors.empty();
    options.padded_to = 0;

    VesinNeighborList neighbors;

    const char* error_message = nullptr;
    auto status = vesin_neighbors(
        points,
        n_points,
        box,
        periodic,
        {VesinDeviceKind::VesinCPU, 0},
        nullptr,
        options,
        &neighbors,
        &error_message
    );
    REQUIRE(status == VESIN_SUCCESS);
    REQUIRE(error_message == nullptr);

    auto n = neighbors.length;
    if (!expected_pairs.empty()) {
        REQUIRE(n == expected_pairs.size());
    }
    if (!expected_shifts.empty()) {
        REQUIRE(n == expected_shifts.size());
    }
    if (!expected_distances.empty()) {
        REQUIRE(n == expected_distances.size());
    }
    if (!expected_vectors.empty()) {
        REQUIRE(n == expected_vectors.size());
    }

    if (full_list || expected_pairs.empty()) {
        // Full lists (and calls that don't check pairs at all) have no
        // pair-ordering ambiguity: compare positionally, as before.
        for (size_t i = 0; i < n; i++) {
            if (!expected_pairs.empty()) {
                CHECK(neighbors.pairs[i][0] == expected_pairs[i][0]);
                CHECK(neighbors.pairs[i][1] == expected_pairs[i][1]);
            }

            if (!expected_shifts.empty()) {
                CHECK(neighbors.shifts[i][0] == expected_shifts[i][0]);
                CHECK(neighbors.shifts[i][1] == expected_shifts[i][1]);
                CHECK(neighbors.shifts[i][2] == expected_shifts[i][2]);
            }

            if (!expected_distances.empty()) {
                CHECK_APPROX_EQUAL(neighbors.distances[i], expected_distances[i]);
            }

            if (!expected_vectors.empty()) {
                CHECK_APPROX_EQUAL(neighbors.vectors[i][0], expected_vectors[i][0]);
                CHECK_APPROX_EQUAL(neighbors.vectors[i][1], expected_vectors[i][1]);
                CHECK_APPROX_EQUAL(neighbors.vectors[i][2], expected_vectors[i][2]);
            }
        }
    } else {
        // Half lists: which point ends up as `i` vs `j` for a given pair is
        // not guaranteed to be stable (see `canonicalize`), so compare the
        // canonicalized records as an order-independent collection.
        auto actual = std::vector<Pair>(n);
        for (size_t i = 0; i < n; i++) {
            actual[i].i = neighbors.pairs[i][0];
            actual[i].j = neighbors.pairs[i][1];

            if (!expected_shifts.empty()) {
                actual[i].shift = std::array<int32_t, 3>{
                    neighbors.shifts[i][0],
                    neighbors.shifts[i][1],
                    neighbors.shifts[i][2]
                };
            }

            if (!expected_distances.empty()) {
                actual[i].distance = neighbors.distances[i];
            }

            if (!expected_vectors.empty()) {
                actual[i].vector = std::array<double, 3>{
                    neighbors.vectors[i][0],
                    neighbors.vectors[i][1],
                    neighbors.vectors[i][2]
                };
            }

            actual[i].canonicalize();
        }

        auto expected = std::vector<Pair>(n);
        for (size_t i = 0; i < n; i++) {
            expected[i].i = expected_pairs[i][0];
            expected[i].j = expected_pairs[i][1];

            if (!expected_shifts.empty()) {
                expected[i].shift = expected_shifts[i];
            }

            if (!expected_distances.empty()) {
                expected[i].distance = expected_distances[i];
            }

            if (!expected_vectors.empty()) {
                expected[i].vector = expected_vectors[i];
            }

            expected[i].canonicalize();
        }

        std::sort(actual.begin(), actual.end(), by_canonical_key);
        std::sort(expected.begin(), expected.end(), by_canonical_key);

        for (size_t i = 0; i < n; i++) {
            CHECK(actual[i].i == expected[i].i);
            CHECK(actual[i].j == expected[i].j);

            if (!expected_shifts.empty()) {
                CHECK(actual[i].shift[0] == expected[i].shift[0]);
                CHECK(actual[i].shift[1] == expected[i].shift[1]);
                CHECK(actual[i].shift[2] == expected[i].shift[2]);
            }

            if (!expected_distances.empty()) {
                CHECK_APPROX_EQUAL(actual[i].distance, expected[i].distance);
            }

            if (!expected_vectors.empty()) {
                CHECK_APPROX_EQUAL(actual[i].vector[0], expected[i].vector[0]);
                CHECK_APPROX_EQUAL(actual[i].vector[1], expected[i].vector[1]);
                CHECK_APPROX_EQUAL(actual[i].vector[2], expected[i].vector[2]);
            }
        }
    }

    vesin_free(&neighbors);
}

TEST_CASE("padded_to") {
    double points[][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 2.0, 0.0},
        {0.0, 0.0, 2.0},
        {-6.0, 0.0, 0.0},
        {-6.0, -2.0, 0.0},
        {-6.0, 0.0, -2.0},
    };

    double box[3][3] = {
        {54.0, 0.0, 0.0},
        {0.0, 54.0, 0.0},
        {0.0, 0.0, 54.0},
    };
    bool periodic[3] = {true, true, true};

    auto options = VesinOptions();
    options.cutoff = 2.1;
    options.full = true;
    options.sorted = false;
    options.algorithm = VesinAutoAlgorithm;
    options.return_shifts = true;
    options.return_distances = true;
    options.return_vectors = true;
    options.padded_to = 3;

    VesinNeighborList neighbors;
    const char* error_message = nullptr;


    auto status = vesin_neighbors(
        points,
        /*n_points=*/6,
        box,
        periodic,
        {VesinDeviceKind::VesinCPU, 0},
        nullptr,
        options,
        &neighbors,
        &error_message
    );

    REQUIRE(status == VESIN_SUCCESS);
    REQUIRE(error_message == nullptr);
    REQUIRE(neighbors.length == 18);

    auto counts = std::array<size_t, 6>{0, 0, 0, 0, 0, 0};
    auto n_padding = size_t(0);
    for (size_t i = 0; i < neighbors.length; i++) {
        auto first = neighbors.pairs[i][0];
        auto second = neighbors.pairs[i][1];
        REQUIRE(first < 6);
        counts[first] += 1;

        if (second == std::numeric_limits<size_t>::max()) {
            n_padding += 1;
            CHECK(neighbors.shifts[i][0] == 0);
            CHECK(neighbors.shifts[i][1] == 0);
            CHECK(neighbors.shifts[i][2] == 0);
            CHECK(neighbors.distances[i] == 0.0);
            CHECK(neighbors.vectors[i][0] == 0.0);
            CHECK(neighbors.vectors[i][1] == 0.0);
            CHECK(neighbors.vectors[i][2] == 0.0);
        }
    }

    for (auto count : counts) {
        CHECK(count == 3);
    }
    CHECK(n_padding == 10);

    // error when padded_to is smaller than the number of neighbors for a point
    options.padded_to = 1;
    status = vesin_neighbors(
        points,
        /*n_points=*/6,
        box,
        periodic,
        {VesinDeviceKind::VesinCPU, 0},
        nullptr,
        options,
        &neighbors,
        &error_message
    );
    REQUIRE(status == VESIN_FAILURE);
    REQUIRE(error_message != nullptr);
    std::string expected = "point 0 has more neighbors than the requested `padded_to` (1)";
    CHECK(std::string(error_message) == expected);

    vesin_free(&neighbors);
}

TEST_CASE("Non-periodic") {
    double points[][3] = {
        {0.134, 1.282, 1.701},
        {-0.273, 1.026, -1.471},
        {1.922, -0.124, 1.900},
        {1.400, -0.464, 0.480},
        {0.149, 1.865, 0.635},
    };

    double box[3][3] = {{0}};
    bool periodic[3] = {false, false, false};

    // reference computed with ASE
    auto expected_pairs = std::vector<std::array<size_t, 2>>{
        {0, 1},
        {0, 2},
        {0, 3},
        {0, 4},
        {1, 3},
        {1, 4},
        {2, 3},
        {2, 4},
        {3, 4},
    };

    auto expected_distances = std::vector<double>{
        3.2082345612501593,
        2.283282943482914,
        2.4783286706972505,
        1.215100818862369,
        2.9707625283755013,
        2.3059143522689647,
        1.550639867925496,
        2.9495550511899244,
        2.6482573515427084,
    };

    check_neighbors(
        points,
        /*n_points=*/5,
        box,
        periodic,
        /*cutoff=*/3.42,
        /*full_list=*/false,
        expected_pairs,
        {},
        expected_distances,
        {}
    );
}

TEST_CASE("FCC unit cell") {
    double points[][3] = {
        {0.0, 0.0, 0.0},
    };

    double box[3][3] = {
        {0.0, 1.5, 1.5},
        {1.5, 0.0, 1.5},
        {1.5, 1.5, 0.0},
    };
    bool periodic[3] = {true, true, true};

    auto expected_vectors = std::vector<std::array<double, 3>>{
        {0.0, 1.5, 1.5},
        {1.5, -1.5, 0.0},
        {1.5, 0.0, 1.5},
        {0.0, 1.5, -1.5},
        {1.5, 0.0, -1.5},
        {1.5, 1.5, 0.0},
    };

    auto expected_shifts = std::vector<std::array<int32_t, 3>>{
        {1, 0, 0},
        {-1, 1, 0},
        {0, 1, 0},
        {0, -1, 1},
        {-1, 0, 1},
        {0, 0, 1},
    };

    auto expected_pairs = std::vector<std::array<size_t, 2>>(6, {0, 0});
    auto expected_distances = std::vector<double>(6, 2.1213203435596424);

    check_neighbors(
        points,
        /*n_points=*/1,
        box,
        periodic,
        /*cutoff=*/3.0,
        /*full_list=*/false,
        expected_pairs,
        expected_shifts,
        expected_distances,
        expected_vectors
    );
}

TEST_CASE("Large box, small cutoff") {
    double points[][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 2.0, 0.0},
        {0.0, 0.0, 2.0},
        // points outside the box natural boundaries
        {-6.0, 0.0, 0.0},
        {-6.0, -2.0, 0.0},
        {-6.0, 0.0, -2.0},
    };

    double box[3][3] = {
        {54.0, 0.0, 0.0},
        {0.0, 54.0, 0.0},
        {0.0, 0.0, 54.0},
    };
    bool periodic[3] = {true, true, true};

    auto expected_pairs = std::vector<std::array<size_t, 2>>{
        {0, 1},
        {0, 2},
        {3, 5},
        {3, 4},
    };
    auto expected_shifts = std::vector<std::array<int32_t, 3>>(4, {0, 0, 0});
    auto expected_distances = std::vector<double>(4, 2.0);

    check_neighbors(
        points,
        /*n_points=*/6,
        box,
        periodic,
        /*cutoff=*/2.1,
        /*full_list=*/false,
        expected_pairs,
        expected_shifts,
        expected_distances,
        {}
    );
}

TEST_CASE("Cutoff larger than the box size") {
    double points[][3] = {
        {0.0, 0.0, 0.0},
    };

    double box[3][3] = {
        {0.5, 0.0, 0.0},
        {0.0, 0.5, 0.0},
        {0.0, 0.0, 0.5},
    };
    bool periodic[3] = {true, true, true};

    auto expected_pairs = std::vector<std::array<size_t, 2>>(3, {0, 0});
    auto expected_distances = std::vector<double>(3, 0.5);
    auto expected_shifts = std::vector<std::array<int32_t, 3>>{
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1},
    };
    auto expected_vectors = std::vector<std::array<double, 3>>{
        {0.5, 0.0, 0.0},
        {0.0, 0.5, 0.0},
        {0.0, 0.0, 0.5},
    };

    check_neighbors(
        points,
        /*n_points=*/1,
        box,
        periodic,
        /*cutoff=*/0.6,
        /*full_list=*/false,
        expected_pairs,
        expected_shifts,
        expected_distances,
        expected_vectors
    );
}

TEST_CASE("Slanted box") {
    double points[][3] = {
        {1.42, 0.0, 0.0},
        {2.84, 0.0, 0.0},
        {3.55, -1.22975607, 0.0},
        {4.97, -1.22975607, 0.0},
    };

    double box[3][3] = {
        {4.26, -2.45951215, 0.0},
        {2.13, 1.22975607, 0.0},
        {0.0, 0.0, 50.0},
    };
    bool periodic[3] = {true, true, true};

    auto options = VesinOptions();
    options.cutoff = 6.4;
    options.full = false;
    options.sorted = false;
    options.algorithm = VesinAutoAlgorithm;
    options.return_shifts = true;
    options.return_distances = false;
    options.return_vectors = false;

    VesinNeighborList neighbors;

    const char* error_message = nullptr;
    auto status = vesin_neighbors(
        points,
        /*n_points=*/4,
        box,
        periodic,
        {VesinDeviceKind::VesinCPU, 0},
        nullptr,
        options,
        &neighbors,
        &error_message
    );
    REQUIRE(status == VESIN_SUCCESS);

    REQUIRE(neighbors.length == 90);
    auto previously_missing = std::vector<std::array<int32_t, 3>>{
        {-2, 0, 0},
        {-2, 1, 0},
        {-2, 2, 0},
    };

    for (const auto& missing : previously_missing) {
        bool found = false;
        for (size_t i = 0; i < neighbors.length; i++) {
            auto pair = Pair{
                neighbors.pairs[i][0],
                neighbors.pairs[i][1],
                {neighbors.shifts[i][0], neighbors.shifts[i][1], neighbors.shifts[i][2]},
                0.0,
                {0.0, 0.0, 0.0},
            };
            pair.canonicalize();

            if (pair.i != 0 || pair.j != 3) {
                continue;
            }

            if (pair.shift[0] == missing[0] && pair.shift[1] == missing[1] && pair.shift[2] == missing[2]) {
                found = true;
                break;
            }
        }
        REQUIRE(found);
    }

    vesin_free(&neighbors);
}

namespace {

// Brute-force O(N^2) reference for non-periodic and orthorhombic periodic boxes,
// using the exact `(r_j - r_i) + shift` and `((vx*vx) + (vy*vy)) + (vz*vz)` order.
std::vector<Pair> brute_force_reference(
    const std::vector<std::array<double, 3>>& points,
    const double box[3][3],
    const bool periodic[3],
    double cutoff,
    bool full_list
) {
    const double cutoff2 = cutoff * cutoff;
    int32_t max_s[3] = {
        periodic[0] ? static_cast<int32_t>(std::ceil(cutoff / std::abs(box[0][0]))) + 1 : 0,
        periodic[1] ? static_cast<int32_t>(std::ceil(cutoff / std::abs(box[1][1]))) + 1 : 0,
        periodic[2] ? static_cast<int32_t>(std::ceil(cutoff / std::abs(box[2][2]))) + 1 : 0,
    };

    std::vector<Pair> expected;
    const size_t n = points.size();
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            for (int32_t sx = -max_s[0]; sx <= max_s[0]; sx++) {
                for (int32_t sy = -max_s[1]; sy <= max_s[1]; sy++) {
                    for (int32_t sz = -max_s[2]; sz <= max_s[2]; sz++) {
                        if (i == j && sx == 0 && sy == 0 && sz == 0) {
                            continue;
                        }
                        if (!full_list) {
                            if (i > j) {
                                continue;
                            }
                            if (i == j) {
                                int32_t total = sx + sy + sz;
                                if (total < 0 || (total == 0 && (sz < 0 || (sz == 0 && sy < 0)))) {
                                    continue;
                                }
                            }
                        }
                        double shift_x = sx * box[0][0] + sy * box[1][0] + sz * box[2][0];
                        double shift_y = sx * box[0][1] + sy * box[1][1] + sz * box[2][1];
                        double shift_z = sx * box[0][2] + sy * box[1][2] + sz * box[2][2];
                        double vx = (points[j][0] - points[i][0]) + shift_x;
                        double vy = (points[j][1] - points[i][1]) + shift_y;
                        double vz = (points[j][2] - points[i][2]) + shift_z;
                        double d2 = (vx * vx + vy * vy) + vz * vz;
                        if (d2 < cutoff2) {
                            Pair pair;
                            pair.i = i;
                            pair.j = j;
                            pair.shift = {sx, sy, sz};
                            pair.distance = std::sqrt(d2);
                            pair.vector = {vx, vy, vz};
                            if (!full_list) {
                                pair.canonicalize();
                            }
                            expected.push_back(pair);
                        }
                    }
                }
            }
        }
    }
    std::sort(expected.begin(), expected.end(), by_canonical_key);
    return expected;
}

void check_against_brute_force(
    const std::vector<std::array<double, 3>>& points,
    const double box[3][3],
    const bool periodic[3],
    double cutoff,
    bool full_list,
    bool return_shifts,
    bool return_distances,
    bool return_vectors,
    int32_t n_threads = 1
) {
    VesinOptions options{};
    options.cutoff = cutoff;
    options.full = full_list;
    options.sorted = false;
    options.padded_to = 0;
    options.algorithm = VesinCellList;
    options.skin = 0.0;
    options.n_threads = n_threads;
    options.return_shifts = return_shifts;
    options.return_distances = return_distances;
    options.return_vectors = return_vectors;

    VesinNeighborList neighbors;
    const char* error_message = nullptr;
    const double (*pts)[3] = points.empty()
        ? nullptr
        : reinterpret_cast<const double (*)[3]>(points.data());

    auto status = vesin_neighbors(
        pts,
        points.size(),
        box,
        periodic,
        {VesinDeviceKind::VesinCPU, 0},
        nullptr,
        options,
        &neighbors,
        &error_message
    );
    REQUIRE(status == VESIN_SUCCESS);
    REQUIRE(error_message == nullptr);

    auto expected = brute_force_reference(points, box, periodic, cutoff, full_list);
    REQUIRE(neighbors.length == expected.size());

    std::vector<Pair> actual(neighbors.length);
    for (size_t k = 0; k < neighbors.length; k++) {
        actual[k].i = neighbors.pairs[k][0];
        actual[k].j = neighbors.pairs[k][1];
        if (return_shifts) {
            actual[k].shift = {neighbors.shifts[k][0], neighbors.shifts[k][1], neighbors.shifts[k][2]};
        }
        if (return_distances) {
            actual[k].distance = neighbors.distances[k];
        }
        if (return_vectors) {
            actual[k].vector = {neighbors.vectors[k][0], neighbors.vectors[k][1], neighbors.vectors[k][2]};
        }
        if (!full_list) {
            actual[k].canonicalize();
        }
    }
    std::sort(actual.begin(), actual.end(), by_canonical_key);

    for (size_t k = 0; k < expected.size(); k++) {
        REQUIRE(actual[k].i == expected[k].i);
        REQUIRE(actual[k].j == expected[k].j);
        if (return_shifts) {
            REQUIRE(actual[k].shift == expected[k].shift);
        }
        if (return_distances) {
            if (periodic[0] || periodic[1] || periodic[2]) {
                CHECK_THAT(actual[k].distance, WithinAbs(expected[k].distance, 1e-13));
            } else {
                CHECK_THAT(actual[k].distance, WithinULP(expected[k].distance, 0));
            }
        }
        if (return_vectors) {
            if (periodic[0] || periodic[1] || periodic[2]) {
                CHECK_THAT(actual[k].vector[0], WithinAbs(expected[k].vector[0], 1e-13));
                CHECK_THAT(actual[k].vector[1], WithinAbs(expected[k].vector[1], 1e-13));
                CHECK_THAT(actual[k].vector[2], WithinAbs(expected[k].vector[2], 1e-13));
            } else {
                CHECK_THAT(actual[k].vector[0], WithinULP(expected[k].vector[0], 0));
                CHECK_THAT(actual[k].vector[1], WithinULP(expected[k].vector[1], 0));
                CHECK_THAT(actual[k].vector[2], WithinULP(expected[k].vector[2], 0));
            }
        }
    }

    vesin_free(&neighbors);
}

} // namespace

TEST_CASE("Cell-list segment edge lengths, chunk boundaries, and all 4-lane masks") {
    // Non-periodic points in a single cell exercise every SIMD remainder (0..3),
    // chunk boundary (127, 128, 129, 130, 131, 132, 260), and all 16 4-bit movemasks.
    double box[3][3] = {{0}};
    bool periodic[3] = {false, false, false};

    SECTION("All 16 4-bit hit masks in one segment") {
        // Point 0 sits at the origin; points 1..64 form 16 groups of 4 where lane b of
        // group m is inside cutoff (1.0 < 2.0) iff ((m >> b) & 1) != 0, else outside (5.0).
        std::vector<std::array<double, 3>> points;
        points.push_back({0.0, 0.0, 0.0});
        for (uint32_t m = 0; m < 16; m++) {
            for (uint32_t b = 0; b < 4; b++) {
                bool hit = ((m >> b) & 1u) != 0;
                double dist = hit ? (0.5 + 0.01 * static_cast<double>(m * 4 + b)) : 5.0;
                points.push_back({dist, 0.0, 0.0});
            }
        }
        for (bool full : {false, true}) {
            for (int flags = 0; flags < 8; flags++) {
                check_against_brute_force(
                    points, box, periodic, /*cutoff=*/2.0, full,
                    (flags & 4) != 0, (flags & 2) != 0, (flags & 1) != 0
                );
            }
        }
    }

    SECTION("Segment lengths across SIMD remainders and FILL_CHUNK=128 boundary") {
        const size_t sizes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 127, 128, 129, 130, 131, 132, 260};
        for (size_t n : sizes) {
            std::vector<std::array<double, 3>> points;
            points.reserve(n);
            uint64_t state = 0x564553494EULL + n;
            auto next_coord = [&]() {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                double u = static_cast<double>((state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
                return -2.5 + 5.0 * u;
            };
            for (size_t i = 0; i < n; i++) {
                points.push_back({next_coord(), next_coord(), next_coord()});
            }
            check_against_brute_force(points, box, periodic, /*cutoff=*/1.75, /*full=*/true, true, true, true);
            check_against_brute_force(points, box, periodic, /*cutoff=*/1.75, /*full=*/false, true, true, true);
            check_against_brute_force(points, box, periodic, /*cutoff=*/1.75, /*full=*/true, true, false, false);
        }
    }
}

TEST_CASE("Exact cutoff boundary and periodic shifts parity") {
    SECTION("Strict less-than cutoff boundary (d2 == cutoff2 excluded)") {
        const double cutoff = 2.0;
        const double below = std::nextafter(cutoff, 0.0);
        const double above = std::nextafter(cutoff, std::numeric_limits<double>::infinity());

        // Place candidates across lanes 0..7 to test both SIMD and tail lanes.
        std::vector<std::array<double, 3>> points = {
            {0.0, 0.0, 0.0},
            {below, 0.0, 0.0},
            {cutoff, 0.0, 0.0},
            {above, 0.0, 0.0},
            {0.0, below, 0.0},
            {0.0, cutoff, 0.0},
            {0.0, 0.0, below},
            {0.0, 0.0, cutoff},
            {0.0, 0.0, above},
        };
        double box[3][3] = {{0}};
        bool periodic[3] = {false, false, false};

        check_against_brute_force(points, box, periodic, cutoff, /*full=*/true, true, true, true);
        check_against_brute_force(points, box, periodic, cutoff, /*full=*/false, true, true, true);
    }

    SECTION("Periodic orthorhombic box with multi-cell shifts and thread parity") {
        double box[3][3] = {
            {10.0, 0.0, 0.0},
            {0.0, 10.0, 0.0},
            {0.0, 0.0, 10.0},
        };
        bool periodic[3] = {true, true, true};
        std::vector<std::array<double, 3>> points;
        uint64_t state = 0xBEEF1234ULL;
        auto next_u = [&]() {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            return static_cast<double>((state * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
        };
        // Include out-of-box coordinates to stress periodic wrap shifts.
        for (size_t i = 0; i < 180; i++) {
            points.push_back({-5.0 + 20.0 * next_u(), -5.0 + 20.0 * next_u(), -5.0 + 20.0 * next_u()});
        }
        check_against_brute_force(points, box, periodic, /*cutoff=*/3.1, /*full=*/true, true, true, true, 1);
        check_against_brute_force(points, box, periodic, /*cutoff=*/3.1, /*full=*/false, true, true, true, 1);
        check_against_brute_force(points, box, periodic, /*cutoff=*/3.1, /*full=*/true, true, true, true, 4);
    }
}
