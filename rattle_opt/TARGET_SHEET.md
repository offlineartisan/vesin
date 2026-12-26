# Target Sheet — `Luthaf/vesin`

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/Luthaf/vesin.git` (base branch: `main`, commit `9309419`)
- **Fork URL:** `https://github.com/offlineartisan/vesin.git`
- **Root License:** `BSD-3-Clause` (`LICENSE`, Copyright (c) 2024, Guillaume Fraux). Permissive; no copyleft files, no optional GPL flags.
- **Target File Licenses:** `vesin/src/cpu/cell_list.cpp`, `vesin/src/cpu/cell_list.hpp`, `vesin/include/vesin.h`, `vesin/tests/neighbors.cpp` inherit the repository `BSD-3-Clause` license (no conflicting per-file headers).
- **AI Policy:** None stated in `README.md`, `LICENSE`, or `.github/` (no `CONTRIBUTING.md` or `.github/PULL_REQUEST_TEMPLATE.md`).
- **Issue-First Rule:** None stated.
- **Language Standard & Build System:** C++17 (`target_compile_features(vesin PRIVATE cxx_std_17)`), CMake >= 3.16 (`vesin/CMakeLists.txt`), default `CMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG` on GCC/Clang; `/O2 /DNDEBUG` on MSVC), no `-march=native` or `-mavx2` flags by default.
- **Single-File Build Requirement:** CI (`cxx-tests.yml`) runs `python -m tox -e single-build-tests` (`vesin/scripts/create-single-cpp.py`), which amalgamates `vesin/src/cpu/*.cpp` into `vesin-single-build.cpp` and `vesin-single-build-nocuda.cpp`. Any new headers/includes in `cell_list.cpp` must be standard/system headers (`<...>`) so `create-single-cpp.py` preserves them cleanly, and internal helpers must stay in an anonymous namespace or `static` to avoid symbol collisions in the amalgamated TU.
- **Formatter / Lint:** No `.clang-format` in repository (`ruff.toml` covers Python only). Match surrounding C++17 style in `vesin/src/cpu/cell_list.cpp` (4-space indentation, `snake_case` functions/variables, `CamelCase` types, `SCREAMING_SNAKE_CASE` constants, `VESIN_RESTRICT` macro).
- **Work in Flight (Open & Recent PRs):**
  - Open PR #173 touches Python ASE plugin files only (no overlap with `vesin/src/cpu/`).
  - Recently merged PR #225 (*Memory access optimizations*) refactored `vesin/src/cpu/cell_list.cpp` to SoA `sorted_x/sorted_y/sorted_z` (`const double* VESIN_RESTRICT x/y/z`) and introduced `PointInSegment`, `count_in_range`, and `foreach_in_range`. Our optimization builds directly on that SoA layout.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 default Release (`-O3`) | CPU `cell_list_neighbors` / `cell_list_candidates` | GCC 16.2.1 (`-O3 -DNDEBUG`, baseline SSE2 + runtime AVX2 dispatch) | `-ffp-contract=fast` (no FMA emitted in baseline SSE2 or `target("avx2")` without `fma`) | Worker thread stacks (POSIX default 8 MB, portable target < 8 KB/frame) | **run** (native x86-64 Linux, `ctest`, ASan+UBSan, pinned CPU-0 bench) |
| Linux x86-64 Clang Release (`-O3`) | CPU `cell_list_neighbors` / `cell_list_candidates` | Clang 23.1.5 (`-O3 -DNDEBUG`, baseline SSE2 + runtime AVX2 dispatch) | `-ffp-contract=on` (no FMA without `-mfma`) | Same | **run** (native x86-64 Linux, `ctest`, ASan+UBSan, pinned CPU-0 bench) |
| Linux x86-64 Debug (`-g`) | CPU `cell_list_neighbors` | GCC / Clang (`cxx-tests.yml` CI config) | Off | Same | **run** (native x86-64 Linux, `ctest`) |
| Single-file amalgamation (`create-single-cpp.py`) | CPU `cell_list.cpp` merged into single TU | GCC / Clang C++17 | Default | Same | **run** (native x86-64 Linux, `vesin/tests/single-cpp`) |
| Linux / macOS ARM64 (`aarch64`) | CPU scalar path (`count_in_range` / `foreach_in_range`) | `zig c++ -target aarch64-linux-musl -O3` (Clang/LLVM) | Default ON (`fmadd`) & `-ffp-contract=off` tested separately | Same | **run (emulated)** via `qemu-aarch64-static` (parity only, no timing claims) |
| Windows x86-64 (MSVC / MinGW) | CPU scalar fallback (MSVC) or runtime AVX2 (MinGW GCC) | MSVC / MinGW | Default | Windows default 1 MB thread stack | **not tested** (code guarded by `#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))`) |
| CUDA (`VesinCUDA`) | NVRTC `.cu` kernels (`vesin/src/cuda/`) | NVRTC | N/A | N/A | **run** (`ctest` CUDA test passes; unaffected by CPU patch) |

## 3. Configuration Options

| Option | Default | Effect on output | Effect on speed or memory | Upstream tests that build it |
|---|---|---|---|---|
| `CMAKE_BUILD_TYPE` | `Release` (`vesin/CMakeLists.txt`) | None (FP order preserved) | `-O3 -DNDEBUG` vs Debug | CI tests `Debug`; wheels/users build `Release` |
| `BUILD_SHARED_LIBS` | `OFF` | None | Static vs shared library | `OFF` in `cxx-tests.yml` |
| `VESIN_BUILD_TESTS` | `OFF` | None | Builds Catch2 test suite (`cuda`, `memory`, `neighbors`, `pre_allocated`, `verlet`) | `ON` in `cxx-tests.yml` |
| `VesinOptions::full` | `false`/`true` per caller | Half vs full neighbor list | Half skips `j <= sorted_i` in self segment | `neighbors`, `pre_allocated`, `verlet` |
| `VesinOptions::return_{shifts,distances,vectors}` | Caller-selected (8 template instantiations) | Selects returned arrays | Specializes `NeighborListWriter<S,D,V>` | All CPU tests |
| `VesinOptions::padded_to` | `0` | Fixed per-atom output slots with padding | Writes padding entries | `neighbors`, `pre_allocated` |
| `VesinOptions::skin` | `0.0` (cell list) or `> 0` (Verlet list) | Same pairs; Verlet caches candidates via `cell_list_candidates` | Verlet calls `cell_list_candidates` on rebuild | `verlet` |
| `VesinOptions::n_threads` | `0` (auto) / `1` (single-threaded) | Deterministic output independent of thread count | Parallelism via `ThreadPool` | All CPU tests |

Default configuration (tested and benchmarked first): `CMAKE_BUILD_TYPE=Release`, `BUILD_SHARED_LIBS=OFF`, `VesinOptions::algorithm=VesinAutoAlgorithm` (`VesinCellList` on CPU), `skin=0.0`, `return_shifts=true`, `return_distances=true`, `return_vectors=true`.

## 4. Shipped-Build Impact Truth Table

| Target / Caller | Executes `vesin/src/cpu/cell_list.cpp` (`count_in_range` / `foreach_in_range`)? | Notes |
|---|---|---|
| C / C++ / Fortran `vesin_neighbors(..., VesinCPU, ...)` | **Yes** | Directly executes `cell_list_neighbors` (`skin == 0`) and `cell_list_candidates` (`skin > 0` rebuild). |
| Python `vesin` (`manylinux` wheels, x86-64 / ARM64) | **Yes** | Wheels build `vesin_objects` with default portable `-O3` (no `-mavx2`); runtime AVX2 dispatch activates automatically on AVX2 x86-64 CPUs! |
| PyTorch `vesin-torch` (CPU tensors) & JAX `vesin-jax` (CPU) | **Yes** | Links `vesin_objects` directly. |
| CUDA (`VesinCUDA`) | **No (bypassed)** | Dispatches to `vesin/src/cuda/` NVRTC kernels. No CUDA speedup claimed. |
| Verlet cache hit (`skin > 0`, no rebuild) | **No (bypassed)** | Executes `VerletList::filter` in `vesin/src/cpu/verlet.cpp`. Rebuild still benefits via `cell_list_candidates`. |

## 5. Numerical & Cross-Backend API Contract

- **Precision Regime:** **Regime B (exact IEEE-754 binary64, 0 ULP)** on x86-64 builds without FP contraction (both default GCC/Clang portable `-O3` SSE2 and runtime-dispatched `target("avx2")` without `fma`, as well as `-ffp-contract=off`).
- **Exact Operation Order (specified in `cell_list.cpp` lines 35–37):**
  - `vx = (x[j] - xi) + shift_x`
  - `vy = (y[j] - yi) + shift_y`
  - `vz = (z[j] - zi) + shift_z`
  - `distance2 = ((vx * vx) + (vy * vy)) + (vz * vz)`
  - Cutoff test: `distance2 < cutoff2` (IEEE-754 ordered quiet `<`; `false` on NaN; strict `<`, never `<=`).
  - Distance output (when `return_distances` is true): `std::sqrt(distance2)`.
- **Two References:**
  1. **Previous implementation (compatibility oracle):** unmodified `upstream/main` (`9309419`) built with GCC 16.2.1 `-O3` (`-ffp-contract=off` and default `-O3`), recording deterministic SHA-256 digests and per-pair `(i, j, shift, distance, vector)` comparisons.
  2. **Independent reference (accuracy):** brute-force exact $O(N^2)$ periodic image enumeration computed in Python `decimal` / `mpmath` (or 128-bit `__float128` / `long double` reference) independent of vesin's cell list.
- **ARM64 Contraction Note:** Under `zig c++ -target aarch64-linux-musl -O3` with default `-ffp-contract=on`, Clang may contract `vx*vx + vy*vy + vz*vz` into `fmadd` on BOTH baseline and candidate scalar paths. Parity is verified at both default flags (baseline vs candidate) and `-ffp-contract=off` (0 ULP exact match to x86-64 oracle).

## 6. Stack Frame Budget

- **Baseline `-fstack-usage` (`g++ -O3 -std=c++17 -fstack-usage -c vesin/src/cpu/cell_list.cpp`):**
  - `measure_candidate_cost_us()`: `2160` bytes (`dynamic,bounded`)
  - `fill_pairs<CandidatesWriter>::<lambda>`: `1920` bytes (`static`)
  - `fill_pairs<NeighborListWriter<true,true,true>>::<lambda>`: `912` bytes (`static`)
  - `cell_list_candidates()`: `896` bytes (`dynamic,bounded`)
  - `cell_list_neighbors()`: `640` bytes (`dynamic,bounded`)
- **Budget:**
  - Hard fail: any function grows by `> 32 KB`, or wrapper frame exceeds `> 4 KB` on unused scratch.
  - Review warning: any function grows by `> 8 KB`.
  - Planned chunk cache in `foreach_in_range` (`FILL_CHUNK = 128`): `uint32_t[128]` (512 B) + `Vector[128]` (3072 B) + `double[128]` (1024 B) = `4608` B (~4.5 KB, matching `verlet.cpp` `CandidateLoop::foreach_pair` which already uses 5120 B for `CHUNK_SIZE = 128`), well below the 8 KB warning threshold.

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle_opt/` on branch `rattle-opt`):** Proved `#![total]`, `proved = True`, 0-axiom Rattle kernels (`vesin_base` scalar model + `vesin_opt` 4-lane `f64x4` AVX2 kernels) reusing `@rattle_dsp_proofs//dsp_core` + `libvesin_rattle.so` direct C++ FFI oracle & performance reference ceiling.
- **All upstream platforms (x86-64 Linux/macOS/Windows, ARM64 Linux/macOS):** Clean, idiomatic C++17 native backport on branch `perf/cell-list-avx2-filter` with zero Rattle dependencies.
