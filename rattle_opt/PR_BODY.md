> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

CPU `vesin_neighbors` callers on x86-64 get 1.25x to 1.56x faster cell-list neighbor construction under GCC 16.2.1 `-O3` and 1.36x to 1.54x faster under Clang 23.1.5 `-O3`. The speedup works in the default portable Release build with no extra compiler flags.

## What users get

Default portable Release builds (`cmake -S vesin -DCMAKE_BUILD_TYPE=Release`, no `-mavx2` or `-march=native`) now dispatch CPU cell-list counting and filtering to 4-lane AVX2 (`__m256d`) at runtime on AVX2 hosts. The SIMD path keeps the exact `(r_j - r_i) + shift` and `((vx * vx) + (vy * vy)) + (vz * vz)` evaluation order.

Benchmarks ran on an AMD Ryzen 9 7900X3D (Linux x86-64, pinned CPU-0 via `taskset -c 0`, `n_threads=1`). Each number is the median `CLOCK_THREAD_CPUTIME_ID` over 30 interleaved A/B rounds after warm-up in default Release (`-O3`).

| Workload (`VesinCPU`, `VesinCellList`, `skin=0`) | Pairs | GCC 16.2.1 base | GCC 16.2.1 patch | GCC speedup | Clang 23.1.5 base | Clang 23.1.5 patch | Clang speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Diamond 4,096 atoms, cutoff 5.0 (full, shifts+dist+vec) | 359,476 | 6,643.8 us | 5,090.1 us | 1.31x | 11,131.5 us | 7,377.0 us | 1.51x |
| Diamond 4,096 atoms, cutoff 5.0 (half, shifts+dist+vec) | 179,738 | 4,599.2 us | 3,296.6 us | 1.40x | 3,412.3 us | 2,337.1 us | 1.46x |
| Diamond 4,096 atoms, cutoff 5.0 (full, pairs+shifts only) | 359,476 | 8,225.0 us | 5,731.9 us | 1.43x | 9,233.6 us | 6,055.1 us | 1.52x |
| Diamond 13,824 atoms, cutoff 5.0 (full, shifts+dist+vec) | 1,212,276 | 23,298.3 us | 18,587.1 us | 1.25x | 24,418.5 us | 17,712.2 us | 1.38x |
| Diamond 4,096 atoms, cutoff 7.0 (full, shifts+dist+vec) | 1,122,304 | 15,047.5 us | 11,678.6 us | 1.29x | 16,513.5 us | 12,149.1 us | 1.36x |
| Triclinic 8,000 atoms, cutoff 5.0 (full, shifts+dist+vec) | 1,246,316 | 23,737.2 us | 18,376.6 us | 1.29x | 22,444.0 us | 16,161.5 us | 1.39x |
| Nanodroplet 5,000 atoms, cutoff 5.0 (full, non-periodic) | 69,446 | 3,109.4 us | 2,294.5 us | 1.36x | 2,330.8 us | 1,653.6 us | 1.41x |
| Diamond 512 atoms, cutoff 3.5 (full, shifts+dist+vec) | 14,516 | 547.6 us | 350.7 us | 1.56x | 353.6 us | 229.4 us | 1.54x |

Who sees no change:
- CUDA (`VesinCUDA`) bypasses `vesin/src/cpu/cell_list.cpp`.
- Verlet cache hits (`skin > 0`, no rebuild) run `vesin/src/cpu/verlet.cpp`. Verlet rebuilds benefit via `cell_list_candidates`.
- Non-AVX2 x86-64, ARM64, and MSVC builds run the scalar path. The scalar path still skips geometry recomputation for pairs-only queries.

Complete cost on a minimal linked C++17 binary calling `vesin_neighbors` (GCC 16.2.1 `-O3`, x86-64 Linux):
- Linked `.text`: `660,723 B` to `718,235 B` (`+57,512 B` from `fill_task_avx2<Writer>`, `count_task_avx2`, and 336 B of LUTs). `.data` grows by `+8 B`, `.bss` by `+72 B`.
- Runtime helpers (`nm -u` diff): 0 new undefined symbols.
- Stack (`g++ -O3 -fstack-usage`): peak frame stays at `2,160 B`. `fill_task_avx2<NeighborListWriter<true,true,true>>` uses `992 B` (`+80 B`), and `fill_task_avx2<CandidatesWriter>` drops from `1,920 B` to `896 B`.
- Code added: `+468 / -27` lines in `vesin/src/cpu/cell_list.cpp` and `+265 / -1` lines in `vesin/tests/neighbors.cpp`.

## What changed

- `vesin/src/cpu/cell_list.cpp`:
  - Reached by `vesin::cpu::cell_list_neighbors` and `vesin::cpu::cell_list_candidates` (via `vesin_neighbors` on `VesinCPU`).
  - Appends `SIMD_TAIL_PAD = 4` zero elements to `buffers_.sorted_x/y/z` in `CellList::build`. This keeps 4-lane `_mm256_loadu_pd` tail loads in bounds.
  - Adds runtime-dispatched `__attribute__((target("avx2")))` loops (`count_task_avx2` and `fill_task_avx2`) on GCC/Clang x86-64, guarded by cached `__builtin_cpu_supports("avx2")`.
  - Uses non-FMA `_mm256_sub_pd`, `_mm256_add_pd`, `_mm256_mul_pd`, and `_CMP_LT_OQ` with masked tail loads, `vpsubq` counts, and 16-entry `PERM_IDX`/`POPCNT4` LUT compaction.
  - Skips geometry recomputation in `foreach_in_range_scalar` and `fill_range_avx2` when `Writer::NEEDS_GEOMETRY` is false.
- `vesin/tests/neighbors.cpp`:
  - Adds Catch2 tests for all 16 4-bit movemask patterns, segment lengths `0..260`, and the `FILL_CHUNK = 128` boundary.
  - Covers exact `d2 == cutoff2` (`±1 ULP`) strict `<` checks, periodic shifts, all 8 output flag combos, and brute-force parity.

## Testing

> **Parity scope:** "bit-exact", "0 ULP", "0 LSB" and similar wording here means our tests found no differences on our Linux x86-64 host (AMD Ryzen 9 7900X3D) and ARM64 QEMU emulation (`zig c++ -target aarch64-linux-musl`), with the compilers and flags we used. We have not tested other architectures.

- Linux x86-64 GCC 16.2.1 (`Release` `-O3`): run. `ctest` passed 5/5 (440,962 assertions in `neighbors`), with 0-ULP hashes vs upstream across all 8 workloads.
- Linux x86-64 Clang 23.1.5 (`Release` `-O3`): run. `ctest` passed 5/5 with 0-ULP hashes vs upstream across all 8 workloads.
- Linux x86-64 GCC 16.2.1 (`Debug`): run. CPU `ctest` passed 4/4.
- Linux x86-64 GCC 16.2.1 ASan + UBSan (`-fsanitize=address,undefined -Wall -Wextra`): run. CPU `ctest` passed 4/4 with 0 warnings in `cell_list.cpp`.
- Single-file amalgamation (`vesin/scripts/create-single-cpp.py`): run. Both `main` and `main-nocuda` built and passed.
- Forced scalar fallback (`cpu_supports_avx2()` forced `false`): run. `neighbors` passed 440,962/440,962 assertions.
- ARM64 (`zig c++ -target aarch64-linux-musl -O3`, default and `-ffp-contract=off`) under `qemu-aarch64-static`: run (emulated, correctness only). 0 diffs vs upstream across all 8 workloads.
- Windows MSVC, MinGW, and macOS Apple Silicon: not tested.

Commands to rerun:

```sh
cmake -S vesin -B build -DCMAKE_BUILD_TYPE=Release -DVESIN_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

We proved separate scalar (`vesin_base`) and 4-lane AVX2 `f64x4` (`vesin_opt`) shifted squared-distance, cutoff-counting, chunk-filtering, and square-root kernels in Rattle (`#![total]`, 0 axioms, 0 duplicates of `dsp_core`). The proofs establish 0-ULP IEEE-754 binary64 equivalence between scalar and 4-lane vector execution. Checked locally with `bazel test @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...`.
