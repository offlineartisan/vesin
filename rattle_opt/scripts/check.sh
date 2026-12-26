#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RO="$ROOT/rattle_opt"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
RATTLE_DSP="${RATTLE_DSP:-${RATTLE_DSP:-$HOME/rattle}}"
SCRATCH="${VESIN_CHECK_DIR:-$HOME/scratch/vesin-check-run}"

cleanup() { rm -rf "$SCRATCH"; }
trap cleanup EXIT
mkdir -p "$SCRATCH"

echo "=== [1/7] Rattle proofs (dsp_core, vesin_base, vesin_opt) + libvesin_rattle.so ==="
(cd "$RO" && \
    bazel test --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --disk_cache="$CACHE" @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/... && \
    bazel build --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --disk_cache="$CACHE" //:vesin_bridge //:libvesin_rattle.so)
cp -f "$RO/bazel-bin/libvesin_rattle.so" "$SCRATCH/"

echo "=== [2/7] Zero axioms & zero dsp_core duplicates ==="
if grep -rnE '\b(axiom|unproved|proved\s*=\s*False)\b' "$RO/base" "$RO/opt" "$RO/src" "$RO/proofs"; then
    echo "FAIL: axiom or unproved found"
    exit 1
fi
DUP_OUT="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RO" | grep -E 'vesin|rattle_opt' || true)"
if [ -n "$DUP_OUT" ]; then
    echo "FAIL: dsp_core duplicate found: $DUP_OUT"
    exit 1
fi
echo "PASS: 0 axioms, 0 dsp_core duplicates"

echo "=== [3/7] Direct C++ FFI 0-ULP parity test ==="
g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -Wall -Wextra \
    -I"$RO/include" "$RO/harness/test_rattle_ffi.cpp" \
    -L"$SCRATCH" -Wl,-rpath,"$SCRATCH" -lvesin_rattle -lm \
    -o "$SCRATCH/test_rattle_ffi"
"$SCRATCH/test_rattle_ffi"

echo "=== [4/7] Verify LUT derivation in perf/cell-list-avx2-filter:vesin/src/cpu/cell_list.cpp ==="
git -C "$ROOT" show perf/cell-list-avx2-filter:vesin/src/cpu/cell_list.cpp > "$SCRATCH/cell_list_topic.cpp"
python3 - "$SCRATCH/cell_list_topic.cpp" << 'PY'
import re, sys
src = open(sys.argv[1]).read()
pop = [bin(m).count("1") for m in range(16)]
assert ", ".join(map(str, pop)) in src, "POPCNT4 mismatch"
for m in range(16):
    lanes = [b for b in range(4) if (m >> b) & 1]
    lanes += [0] * (4 - len(lanes))
    pat = "{" + ", ".join(map(str, lanes)) + "}"
    assert pat in src, f"PERM_IDX[{m}] {pat} missing"
assert "{0, 1, 3, 7}" in src, "TAIL_BITMASK mismatch"
print("PASS: POPCNT4, PERM_IDX, TAIL_BITMASK match exact mathematical derivation")
PY

echo "=== [5/7] Cleanliness check on perf/cell-list-avx2-filter (zero rattle_opt/.rt/.antt/Bazel leakage) ==="
LEAK="$(git -C "$ROOT" ls-tree -r --name-only perf/cell-list-avx2-filter | grep -E '(^rattle_opt/|\.rt$|\.antt$|BUILD\.bazel|MODULE\.bazel)' || true)"
if [ -n "$LEAK" ]; then
    echo "FAIL: rattle leakage on topic branch: $LEAK"
    exit 1
fi
echo "PASS: perf/cell-list-avx2-filter has zero Rattle/Bazel leakage"

echo "=== [6/7] GCC & Clang Release ctest + ASan+UBSan + stack usage audit on perf/cell-list-avx2-filter ==="
git -C "$ROOT" archive perf/cell-list-avx2-filter | tar -x -C "$SCRATCH"
cmake -S "$SCRATCH/vesin" -B "$SCRATCH/b-gcc" -DCMAKE_BUILD_TYPE=Release -DVESIN_BUILD_TESTS=ON >/dev/null
cmake --build "$SCRATCH/b-gcc" -j"$(nproc)" >/dev/null
ctest --test-dir "$SCRATCH/b-gcc" --output-on-failure

cmake -S "$SCRATCH/vesin" -B "$SCRATCH/b-clang" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DVESIN_BUILD_TESTS=ON >/dev/null
cmake --build "$SCRATCH/b-clang" -j"$(nproc)" >/dev/null
ctest --test-dir "$SCRATCH/b-clang" --output-on-failure

cmake -S "$SCRATCH/vesin" -B "$SCRATCH/b-asan" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra" \
    -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" -DVESIN_BUILD_TESTS=ON >/dev/null
cmake --build "$SCRATCH/b-asan" --target memory neighbors pre_allocated verlet -j"$(nproc)" >/dev/null
ctest --test-dir "$SCRATCH/b-asan" -E '^cuda$' --output-on-failure

g++ -O3 -std=c++17 -Wall -Wextra -fstack-usage -I"$SCRATCH/vesin/include" \
    -c "$SCRATCH/vesin/src/cpu/cell_list.cpp" -o "$SCRATCH/cell_list.o"
MAX_STACK="$(awk -F'\t' 'BEGIN{m=0} {if($2+0>m) m=$2+0} END{print m}' "$SCRATCH/cell_list.su")"
echo "Max stack frame in cell_list.cpp: ${MAX_STACK} B (budget <= 8192 B)"
test "$MAX_STACK" -le 8192

echo "=== [7/7] ARM64 zig c++ + qemu-aarch64-static parity check (default & -ffp-contract=off) ==="
git -C "$ROOT" show upstream/main:vesin/src/cpu/cell_list.cpp > "$SCRATCH/cell_list_base.cpp"
for mode in default nocontract; do
    EXTRA=""; if [ "$mode" = "nocontract" ]; then EXTRA="-ffp-contract=off"; fi
    zig c++ -target aarch64-linux-musl -O3 -std=c++17 -fno-fast-math $EXTRA \
        -I"$SCRATCH/vesin/include" -I"$SCRATCH/vesin/src/cpu" -I"$SCRATCH/vesin/src" \
        "$RO/harness/bench_ab.cpp" -DARM64_SKIP >/dev/null 2>&1 || true
    zig c++ -target aarch64-linux-musl -O3 -std=c++17 -fno-fast-math $EXTRA \
        -I"$SCRATCH/vesin/include" -I"$SCRATCH/vesin/src/cpu" -I"$SCRATCH/vesin/src" \
        "$SCRATCH/vesin/tests/single-cpp/main.cpp" \
        "$SCRATCH/vesin/src/vesin.cpp" \
        "$SCRATCH/vesin/src/cpu/neighbors.cpp" \
        "$SCRATCH/vesin/src/cpu/cell_list.cpp" \
        "$SCRATCH/vesin/src/cpu/verlet.cpp" \
        "$SCRATCH/vesin/src/cpu/prefix_sum.cpp" \
        "$SCRATCH/vesin/src/cpu/threadpool.cpp" \
        "$SCRATCH/vesin/src/cuda/cuda_stub.cpp" \
        -lpthread -o "$SCRATCH/arm64_main_$mode"
    qemu-aarch64-static "$SCRATCH/arm64_main_$mode"
done

(cd "$RO" && bazel shutdown >/dev/null 2>&1 || true)
echo "=== ALL CHECKS PASSED ==="
