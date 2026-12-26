#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RO="$ROOT/rattle_opt"
SCRATCH="${VESIN_BENCH_DIR:-$HOME/scratch/vesin-bench-run}"
ROUNDS="${1:-25}"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"

cleanup() { rm -rf "$SCRATCH"; }
trap cleanup EXIT
mkdir -p "$SCRATCH"

echo "=== Building libvesin_rattle.so ==="
(cd "$RO" && bazel build --disk_cache="$CACHE" //:libvesin_rattle.so >/dev/null)
cp -f "$RO/bazel-bin/libvesin_rattle.so" "$SCRATCH/"

echo "=== Extracting upstream/main and perf/cell-list-avx2-filter cell_list.cpp ==="
git -C "$ROOT" show upstream/main:vesin/src/cpu/cell_list.cpp > "$SCRATCH/cell_list_base.cpp"
git -C "$ROOT" show perf/cell-list-avx2-filter:vesin/src/cpu/cell_list.cpp > "$SCRATCH/cell_list_opt.cpp"

build_so() {
    local cxx="$1" src="$2" out="$3"
    "$cxx" -O3 -std=c++17 -shared -fPIC -DVESIN_SHARED -DVESIN_EXPORTS \
        -I"$ROOT/vesin/include" -I"$ROOT/vesin/src/cpu" -I"$ROOT/vesin/src" \
        "$ROOT/vesin/src/vesin.cpp" \
        "$ROOT/vesin/src/cpu/neighbors.cpp" \
        "$src" \
        "$ROOT/vesin/src/cpu/verlet.cpp" \
        "$ROOT/vesin/src/cpu/prefix_sum.cpp" \
        "$ROOT/vesin/src/cpu/threadpool.cpp" \
        "$ROOT/vesin/src/cuda/cuda_stub.cpp" \
        -lpthread -o "$out"
}

build_so g++ "$SCRATCH/cell_list_base.cpp" "$SCRATCH/libvesin_base_gcc.so"
build_so g++ "$SCRATCH/cell_list_opt.cpp"  "$SCRATCH/libvesin_opt_gcc.so"
build_so clang++ "$SCRATCH/cell_list_base.cpp" "$SCRATCH/libvesin_base_clang.so"
build_so clang++ "$SCRATCH/cell_list_opt.cpp"  "$SCRATCH/libvesin_opt_clang.so"

g++ -O3 -std=c++17 -I"$ROOT/vesin/include" "$RO/harness/bench_ab.cpp" -ldl -o "$SCRATCH/bench_ab"
g++ -O3 -std=c++17 -fno-fast-math -ffp-contract=off -I"$RO/include" \
    "$RO/harness/bench_kernels.cpp" -L"$SCRATCH" -Wl,-rpath,"$SCRATCH" -lvesin_rattle -lm \
    -o "$SCRATCH/bench_kernels"

echo ""
echo "=== Kernel multi-arm benchmark (N=128 chunk, pinned CPU-0, 25 rounds, CLOCK_THREAD_CPUTIME_ID) ==="
taskset -c 0 "$SCRATCH/bench_kernels"

echo ""
echo "=== End-to-end interleaved A/B: GCC ($(g++ --version | head -1), -O3 default portable, CPU-0, $ROUNDS rounds) ==="
taskset -c 0 "$SCRATCH/bench_ab" "$SCRATCH/libvesin_base_gcc.so" "$SCRATCH/libvesin_opt_gcc.so" "$ROUNDS"

echo ""
echo "=== End-to-end interleaved A/B: Clang ($(clang++ --version | head -1), -O3 default portable, CPU-0, $ROUNDS rounds) ==="
taskset -c 0 "$SCRATCH/bench_ab" "$SCRATCH/libvesin_base_clang.so" "$SCRATCH/libvesin_opt_clang.so" "$ROUNDS"
