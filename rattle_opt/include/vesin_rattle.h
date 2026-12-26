/*------------------------------------------------------------------------------
 * vesin_rattle.h : C ABI header for proved Rattle vesin kernels
 *
 * Links against `libvesin_rattle.so` built from `rattle_opt/` on x86-64 Linux.
 * Every slice parameter in Rattle (`&[T]` / `&mut [T]`) crosses the C ABI as an
 * explicit `(pointer, element_count)` pair.
 *
 * Preconditions (enforced by Rattle's `requires` contracts on callers):
 *   - All pointers are non-NULL and valid for at least `*_len` elements.
 *   - Output slices do not alias input slices.
 *   - For all kernels: `n <= x_len`, `n <= y_len`, `n <= z_len`, and `n <= out_*_len`.
 *   - For `vesin_rattle_filter_chunk_{base,opt}`: `n <= 128`.
 *----------------------------------------------------------------------------*/
#ifndef VESIN_RATTLE_H
#define VESIN_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*============================================================================
 * Proved scalar baseline kernels (`vesin_base`)
 *===========================================================================*/

/**
 * Compute `(x[j] - xi) + sx`, `(y[j] - yi) + sy`, `(z[j] - zi) + sz` and
 * `d2 = ((vx*vx) + (vy*vy)) + (vz*vz)` for `0 <= j < n`, returning the count
 * of candidates with `d2 < cutoff2`.
 */
size_t vesin_rattle_cell_dist2_base(
    const double* x_ptr, size_t x_len,
    const double* y_ptr, size_t y_len,
    const double* z_ptr, size_t z_len,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n,
    double* out_vx_ptr, size_t out_vx_len,
    double* out_vy_ptr, size_t out_vy_len,
    double* out_vz_ptr, size_t out_vz_len,
    double* out_d2_ptr, size_t out_d2_len
);

/**
 * Count candidates in `0 <= j < n` with exact shifted squared distance `< cutoff2`.
 */
size_t vesin_rattle_count_in_range_base(
    const double* x_ptr, size_t x_len,
    const double* y_ptr, size_t y_len,
    const double* z_ptr, size_t z_len,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n
);

/**
 * Single-pass filtered compaction for a chunk of `n <= 128` candidates.
 * Writes passing relative indices and cached `(vx, vy, vz, d2)` and returns `n_passing`.
 */
size_t vesin_rattle_filter_chunk_base(
    const double* x_ptr, size_t x_len,
    const double* y_ptr, size_t y_len,
    const double* z_ptr, size_t z_len,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n,
    uint32_t* out_idx_ptr, size_t out_idx_len,
    double* out_vx_ptr, size_t out_vx_len,
    double* out_vy_ptr, size_t out_vy_len,
    double* out_vz_ptr, size_t out_vz_len,
    double* out_d2_ptr, size_t out_d2_len
);

/**
 * Compute `sqrt(in_d2[j])` for `0 <= j < n`.
 */
void vesin_rattle_sqrt_dists_base(
    const double* in_d2_ptr, size_t in_d2_len,
    size_t n,
    double* out_d_ptr, size_t out_d_len
);

/*============================================================================
 * Proved 4-lane AVX2 f64x4 optimized kernels (`vesin_opt`, 0-ULP Regime B)
 *===========================================================================*/

size_t vesin_rattle_cell_dist2_opt(
    const double* x_ptr, size_t x_len,
    const double* y_ptr, size_t y_len,
    const double* z_ptr, size_t z_len,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n,
    double* out_vx_ptr, size_t out_vx_len,
    double* out_vy_ptr, size_t out_vy_len,
    double* out_vz_ptr, size_t out_vz_len,
    double* out_d2_ptr, size_t out_d2_len
);

size_t vesin_rattle_count_in_range_opt(
    const double* x_ptr, size_t x_len,
    const double* y_ptr, size_t y_len,
    const double* z_ptr, size_t z_len,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n
);

size_t vesin_rattle_filter_chunk_opt(
    const double* x_ptr, size_t x_len,
    const double* y_ptr, size_t y_len,
    const double* z_ptr, size_t z_len,
    double xi, double yi, double zi,
    double sx, double sy, double sz,
    double cutoff2, size_t n,
    uint32_t* out_idx_ptr, size_t out_idx_len,
    double* out_vx_ptr, size_t out_vx_len,
    double* out_vy_ptr, size_t out_vy_len,
    double* out_vz_ptr, size_t out_vz_len,
    double* out_d2_ptr, size_t out_d2_len
);

void vesin_rattle_sqrt_dists_opt(
    const double* in_d2_ptr, size_t in_d2_len,
    size_t n,
    double* out_d_ptr, size_t out_d_len
);

#ifdef __cplusplus
}
#endif

#endif /* VESIN_RATTLE_H */
