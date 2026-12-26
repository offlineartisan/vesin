# Flow Ledger — `Luthaf/vesin`

## Step 1 — Repo Audit, Policy, Target Sheet, and Baseline

- **Repository:** `Luthaf/vesin` at `/home/offlineartisan/code/rattle-scratchpad/vesin`
- **Upstream Base:** `upstream/main` (`9309419`, *"Install a CUDA version of JAX when possible in tests"*)
- **Effective License:** `BSD-3-Clause` (root `LICENSE` and all touched files under `vesin/src/cpu/` and `vesin/tests/`). Permissive; `rattle-opt` branch stays local unless explicitly requested.
- **AI Policy:** None stated in repository.
- **Issue-First Rule:** None stated.
- **Base Branch / Template:** `main`; no `.github/PULL_REQUEST_TEMPLATE.md` or `CONTRIBUTING.md`.
- **Required Tests / CI:** `cxx-tests.yml` builds `vesin` (`-DVESIN_BUILD_TESTS=ON`) with GCC, Clang, MSVC, MinGW, runs `ctest` (5/5: `cuda`, `memory`, `neighbors`, `pre_allocated`, `verlet`), Fortran tests, and `single-build-tests` (`vesin/scripts/create-single-cpp.py`).
- **Open & Recent PRs:**
  - Open PR #173 touches Python ASE plugin files only (no conflict).
  - Merged PR #225 introduced SoA `sorted_x/sorted_y/sorted_z` and `PointInSegment` in `vesin/src/cpu/cell_list.cpp`.
- **Host Environment:**
  - CPU: AMD Ryzen 9 7900X3D 12-Core Processor (x86-64, AVX2, FMA, AVX-512)
  - Compilers: `g++ (GCC) 16.2.1 20260810`, `clang version 23.1.5`, `zig 0.17.1`, `qemu-aarch64-static`
- **Baseline Unmodified Upstream Verification:**
  - GCC 16.2.1 Release (`-O3`): `ctest` 5/5 passed (`cuda`, `memory`, `neighbors`, `pre_allocated`, `verlet`).
  - Baseline `-fstack-usage` peak frames in `vesin/src/cpu/cell_list.cpp`:
    - `measure_candidate_cost_us`: `2160 B` (`dynamic,bounded`)
    - `fill_pairs<CandidatesWriter>::lambda`: `1920 B` (`static`)
    - `fill_pairs<NeighborListWriter<true,true,true>>::lambda`: `912 B` (`static`)
- **Jev Proof Match (`jev_proof_match.py`):**
  - Scout dossier matched `@rattle_dsp_proofs//dsp_core`: `load_f64x4`, `store_f64x4`, `dot3_fma_f64x4`, `dot3_fma64`, `sqrt64_total`, `Near` (family `cellhash_grid`, cov 1.08, headroom 2.89).
  - Running `jev_proof_match.py match vesin/src/cpu/cell_list.cpp` errored locally (`failed to locate body for pub fn load_f64x4`), so `$RATTLE_DSP/proofs/dsp_core/` was inspected directly per `rattlecage/SKILL.md` §2.2.
  - Selected exact `dsp_core` reuse: `sub64`, `add64`, `mul64`, `sqrt64_total` in `vesin_base`; `load_f64x4`, `store_f64x4`, `SimdLanes64::{simd_op64, simd_add64_cr, simd_add64_cc, simd_mul64_cc, simd_lt64, simd_sqrt64, elem_lane_f64}`, `Canon::canon` in `vesin_opt` for 0-ULP Regime B equivalence.

*(Steps 2–5 results appended below as each stage completes.)*
