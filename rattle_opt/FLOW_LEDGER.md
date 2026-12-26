# Flow Ledger — `Luthaf/vesin`

## Step 1 — Repo Audit, Policy, Target Sheet, and Baseline

- **Repository:** `Luthaf/vesin` at `/home/offlineartisan/code/rattle-scratchpad/vesin`
- **Upstream Base:** `upstream/main` (`9309419`, *"Install a CUDA version of JAX when possible in tests"*)
- **Effective License:** `BSD-3-Clause` (root `LICENSE` and all touched files under `vesin/src/cpu/` and `vesin/tests/`). Permissive; `rattle-opt` stays local unless requested.
- **AI Policy:** None stated in repository (`README.md`, `LICENSE`, `.github/`).
- **Issue-First Rule:** None stated.
- **Base Branch / Template:** `main`; no `.github/PULL_REQUEST_TEMPLATE.md` or `CONTRIBUTING.md`.
- **Required Tests / CI:** `cxx-tests.yml` builds `vesin` (`-DVESIN_BUILD_TESTS=ON`) with GCC, Clang, MSVC, MinGW, runs `ctest` (5/5: `cuda`, `memory`, `neighbors`, `pre_allocated`, `verlet`), Fortran tests, and `single-build-tests` (`vesin/scripts/create-single-cpp.py`).
- **Open & Recent PRs:**
  - Open PR #173 touches Python ASE plugin files only (no overlap).
  - Merged PR #225 introduced SoA `sorted_x/sorted_y/sorted_z` and `PointInSegment` in `vesin/src/cpu/cell_list.cpp`.
- **Host Environment:**
  - CPU: AMD Ryzen 9 7900X3D 12-Core Processor (x86-64, AVX2, FMA, AVX-512)
  - Compilers: `g++ (GCC) 16.2.1 20260810`, `clang version 23.1.5`, `zig 0.17.1`, `qemu-aarch64-static`
- **Frozen Oracle Digests (FNV-1a over `length`, `pairs`, `shifts`, `distances`, `vectors`; identical across GCC 16.2.1 `-O3`, Clang 23.1.5 `-O3`, and ARM64 `-ffp-contract=off`):**
  - `diamond-4k-c5 (full=1, geom=1)`: `359,476` pairs, `931959f3b542a3e4`
  - `diamond-4k-c5 (full=0, geom=1)`: `179,738` pairs, `a785ef4728428085`
  - `diamond-4k-c5 (full=1, geom=0)`: `359,476` pairs, `12ada22f277ed960`
  - `diamond-14k-c5 (full=1, geom=1)`: `1,212,276` pairs, `324190f5f712fbc6`
  - `diamond-4k-c7 (full=1, geom=1)`: `1,122,304` pairs, `4c184a16b0cea22c`
  - `triclinic-8k-c5 (full=1, geom=1)`: `1,246,316` pairs, `b8a5aaef21cb9dff`
  - `nanodroplet-5k-c5 (full=1, geom=1)`: `69,446` pairs, `a2ce2d75511d2307`
  - `diamond-512-c3.5 (full=1, geom=1)`: `14,516` pairs, `b276d7960d00808d`
- **Jev Proof Match:**
  - Scout dossier matched `@rattle_dsp_proofs//dsp_core`: `load_f64x4`, `store_f64x4`, `dot3_fma_f64x4`, `dot3_fma64`, `sqrt64_total`, `Near` (family `cellhash_grid`, cov 1.08, headroom 2.89).
  - Local `jev_proof_match.py` invocation failed to parse `pub fn load_f64x4`, so `$RATTLE_DSP/proofs/dsp_core/` was inspected directly per `rattlecage/SKILL.md` §2.2.

## Step 2 & 3 — Proved Rattle Crates & Direct C++ FFI (`rattle_opt/`)

- **Proved Targets (`#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, 0 axioms, 0 `dsp_core` duplicates):**
  - `@rattle_dsp_proofs//dsp_core:dsp_core_test`: **PASSED**
  - `//base:vesin_base_test`: **PASSED** (`vesin_cell_dist2_base`, `vesin_count_in_range_base`, `vesin_filter_chunk_base`, `vesin_sqrt_dists_base`; reuses `dsp_core::{sub64, add64, mul64, sqrt64_total}`)
  - `//opt:vesin_opt_test`: **PASSED** (`cell_dist2_f64x4`, `vesin_cell_dist2_opt`, `vesin_count_in_range_opt`, `vesin_filter_chunk_opt`, `vesin_sqrt_dists_opt`; reuses `dsp_core::{load_f64x4, store_f64x4, sub64, add64, mul64, sqrt64_total}`, `SimdLanes64`, `Canon`; proves exact 0-ULP Regime B equivalence to `vesin_base`)
  - `//:vesin_bridge` + `//:libvesin_rattle.so`: **BUILT** (8 exported C ABI symbols in `rattle_opt/include/vesin_rattle.h`)
- **Axiom & Duplicate Audit:**
  - Axiom/unproved scan: **0 axioms, 0 unproved**
  - `dup_scan.py --min 2 --extra rattle_opt`: **0 duplicates of `dsp_core`**
- **Codegen Audit (`objdump -d libvesin_rattle.so`):**
  - Confirmed 256-bit non-FMA AVX2 `vsubpd`, `vaddpd`, `vmulpd`, `vcmpltpd`, `vsqrtpd`; 0 `ud2` traps in exported kernel paths.
- **Rattle Planted-Bug Checks:**
  1. `let vx = dx + sx;` -> `dx - sx;` in `cell_dist2_f64x4`: **REJECTED** (`exit 1`)
  2. `let d2 = xy2 + vz2;` -> `xy2 + vx2;` in `cell_dist2_f64x4` (semantic math bug): **REJECTED** (`exit 1`, type mismatch on `add-d2`)
- **Direct C++ FFI Parity (`rattle_opt/harness/test_rattle_ffi.cpp`):**
  - **PASS:** 64 cases across lengths `0..1025`, exact cutoff boundaries (`d2 == cutoff2`, `±1 ULP`), NaN, negative zero, periodic shifts — **0-ULP bit-exact** across C++ reference, `vesin_base`, and `vesin_opt`.

## Step 4 — Native C++17 Backport (`perf/cell-list-avx2-filter`, commit `677600a`)

- **Bucket A (backported to `vesin/src/cpu/cell_list.cpp`):**
  - Task-level runtime AVX2 dispatch (`__attribute__((target("avx2")))` + cached `__builtin_cpu_supports("avx2")` on GCC/Clang x86-64) so portable default `-O3` builds (including PyPI wheels) use 4-lane `__m256d` automatically without `-mavx2`/`-march=native`.
  - Exact non-FMA `(r_j - r_i) + shift` and `((vx*vx) + (vy*vy)) + (vz*vz)` with `_CMP_LT_OQ` (0-ULP Regime B match to scalar SSE2).
  - 4-element zero tail pad (`SIMD_TAIL_PAD = 4`) on `sorted_x/y/z` allowing masked-AVX2 tail handling (`TAIL_MASK_I64`, `TAIL_BITMASK`) with zero scalar tail loop.
  - Per-atom 4-lane `vpsubq` counter accumulation across all segments with single register horizontal sum (`count_task_avx2`).
  - Branchless `_mm256_movemask_pd` + 16-entry `PERM_IDX`/`POPCNT4` LUT index compaction (`filter_chunk_indices_avx2`, `fill_task_avx2`) and skipping geometry recomputation when `Writer::NEEDS_GEOMETRY == false` (`CandidatesWriter`, pairs-only queries).
  - Rejected during micro-benchmarking: `vpermd`-based full `(vx, vy, vz, d2)` caching (`PassingChunk`) and 4-wide `vsqrtpd` hit pass — both regressed on typical ~11.5-candidate cell segments with ~22% hit rate due to extra stack/permute traffic on non-passing lanes.
- **Bucket B (Rattle-only):**
  - Machine-checked functional refinement / `#![total]` proof verdicts stay in `rattle_opt/`.

### Verification Matrix

| Target / Gate | Result | Notes |
|---|---|---|
| GCC 16.2.1 Release (`-O3`) `ctest` | **5/5 PASSED** (run) | `cuda`, `memory`, `neighbors` (440,962 assertions), `pre_allocated`, `verlet` |
| Clang 23.1.5 Release (`-O3`) `ctest` | **5/5 PASSED** (run) | All 5 suites pass |
| GCC 16.2.1 Debug (`-g`) `ctest` (CPU) | **4/4 PASSED** (run) | Assertions enabled (`assert(offset == point_end)`) |
| GCC 16.2.1 ASan + UBSan + `-Wall -Wextra` | **4/4 PASSED** (run) | 0 warnings in `cell_list.cpp`, 0 sanitizer findings |
| Single-file amalgamation (`create-single-cpp.py`) | **PASSED** (run) | Both `main` (with CUDA) and `main-nocuda` build and pass |
| Scalar fallback (`cpu_supports_avx2() == false`) | **PASSED** (run) | 440,962/440,962 Catch2 assertions pass |
| ARM64 `zig c++ -target aarch64-linux-musl -O3` (default FP contract) + `qemu-aarch64-static` | **0-diff PASS** (run, emulated) | Base vs opt identical across all 8 workloads (parity only, no timing claims) |
| ARM64 `zig c++ -target aarch64-linux-musl -O3 -ffp-contract=off` + `qemu-aarch64-static` | **0-diff PASS** (run, emulated) | Identical to x86-64 GCC/Clang oracle hashes across all 8 workloads |
| Windows MSVC / MinGW / macOS Apple Silicon | **not tested** | Guarded by `#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))` |

### Native Planted-Bug Checks (5/5 Caught Red by `vesin/tests/neighbors.cpp`)

| Mutation | Caught? |
|---|---|
| M1: `_CMP_LT_OQ` -> `_CMP_LE_OQ` | **CAUGHT RED** (strict `<` boundary test) |
| M2: `POPCNT4[7]` `3` -> `2` | **CAUGHT RED** (all 16 4-bit masks test) |
| M3: `PERM_IDX[10]` `{1,3,0,0}` -> `{1,2,0,0}` | **CAUGHT RED** (all 16 4-bit masks test) |
| M4: `TAIL_BITMASK[3]` `7` -> `3` | **CAUGHT RED** (remainder=3 length test) |
| M5: `TAIL_MASK_I64[2]` `{-1,-1,0,0}` -> `{-1,0,0,0}` | **CAUGHT RED** (ASan + Catch2) |

### Complete Cost (x86-64 Linux, GCC 16.2.1 `-O3`)

| Metric | Upstream (`9309419`) | Patch (`677600a`) | Delta |
|---|---|---|---|
| Linked `.text` (`min_base` vs `min_opt`) | `660,723 B` | `718,235 B` | `+57,512 B` (`+56.2 KB`, 9 `fill_task_avx2<Writer>` + `count_task_avx2` + 336 B LUTs) |
| Linked `.data` / `.bss` | `3,320 B` / `1,360 B` | `3,328 B` / `1,432 B` | `+8 B` / `+72 B` |
| New undefined / runtime helper symbols (`nm -u`) | 0 | 0 | **0 new helpers** |
| Peak `-fstack-usage` frame in `cell_list.cpp` | `2,160 B` (`measure_candidate_cost_us`) | `2,160 B` (`measure_candidate_cost_us`) | **+0 B** (peak unchanged) |
| `fill_pairs<true,true,true>` hot task frame | `912 B` | `992 B` (`fill_task_avx2`) | `+80 B` (well under 8 KB budget) |
| `fill_pairs<CandidatesWriter>` hot task frame | `1,920 B` | `896 B` (`fill_task_avx2`) | `-1,024 B` |
| Source LoC (`vesin/src/cpu/cell_list.cpp`) | — | `+468 / -27` | +441 net lines |
| Test LoC (`vesin/tests/neighbors.cpp`) | — | `+265 / -1` | +264 net lines |

### Pinned CPU-0 Benchmarks (`taskset -c 0`, AMD Ryzen 9 7900X3D, `CLOCK_THREAD_CPUTIME_ID`, 30 interleaved rounds, default portable `-O3`)

#### End-to-End `vesin_neighbors(..., VesinCPU, n_threads=1)` (GCC 16.2.1 `-O3`, default portable build)

| Workload | Pairs | Upstream (`us`) | Native AVX2 (`us`) | Speedup | Bit-Exact Hash |
|---|---:|---:|---:|---:|---|
| `diamond-4k-c5` (full, shifts+dist+vec) | 359,476 | 6,643.8 | 5,090.1 | **1.31x** | `931959f3b542a3e4` |
| `diamond-4k-c5` (half, shifts+dist+vec) | 179,738 | 4,599.2 | 3,296.6 | **1.40x** | `a785ef4728428085` |
| `diamond-4k-c5` (full, pairs+shifts only) | 359,476 | 8,225.0 | 5,731.9 | **1.43x** | `12ada22f277ed960` |
| `diamond-14k-c5` (full, shifts+dist+vec) | 1,212,276 | 23,298.3 | 18,587.1 | **1.25x** | `324190f5f712fbc6` |
| `diamond-4k-c7` (full, shifts+dist+vec) | 1,122,304 | 15,047.5 | 11,678.6 | **1.29x** | `4c184a16b0cea22c` |
| `triclinic-8k-c5` (full, shifts+dist+vec) | 1,246,316 | 23,737.2 | 18,376.6 | **1.29x** | `b8a5aaef21cb9dff` |
| `nanodroplet-5k-c5` (full, non-periodic) | 69,446 | 3,109.4 | 2,294.5 | **1.36x** | `a2ce2d75511d2307` |
| `diamond-512-c3.5` (full, small cell) | 14,516 | 547.6 | 350.7 | **1.56x** | `b276d7960d00808d` |

#### End-to-End `vesin_neighbors(..., VesinCPU, n_threads=1)` (Clang 23.1.5 `-O3`, default portable build)

| Workload | Pairs | Upstream (`us`) | Native AVX2 (`us`) | Speedup | Bit-Exact Hash |
|---|---:|---:|---:|---:|---|
| `diamond-4k-c5` (full, shifts+dist+vec) | 359,476 | 11,131.5 | 7,377.0 | **1.51x** | `931959f3b542a3e4` |
| `diamond-4k-c5` (half, shifts+dist+vec) | 179,738 | 3,412.3 | 2,337.1 | **1.46x** | `a785ef4728428085` |
| `diamond-4k-c5` (full, pairs+shifts only) | 359,476 | 9,233.6 | 6,055.1 | **1.52x** | `12ada22f277ed960` |
| `diamond-14k-c5` (full, shifts+dist+vec) | 1,212,276 | 24,418.5 | 17,712.2 | **1.38x** | `324190f5f712fbc6` |
| `diamond-4k-c7` (full, shifts+dist+vec) | 1,122,304 | 16,513.5 | 12,149.1 | **1.36x** | `4c184a16b0cea22c` |
| `triclinic-8k-c5` (full, shifts+dist+vec) | 1,246,316 | 22,444.0 | 16,161.5 | **1.39x** | `b8a5aaef21cb9dff` |
| `nanodroplet-5k-c5` (full, non-periodic) | 69,446 | 2,330.8 | 1,653.6 | **1.41x** | `a2ce2d75511d2307` |
| `diamond-512-c3.5` (full, small cell) | 14,516 | 353.6 | 229.4 | **1.54x** | `b276d7960d00808d` |
