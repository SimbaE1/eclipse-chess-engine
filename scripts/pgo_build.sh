#!/usr/bin/env bash
# Profile-guided optimization build for Eclipse.
#
# Three stages:
#   1. Build an instrumented binary (ECLIPSE_PGO=generate, LTO off for speed).
#   2. Run a representative workload (opening / middlegame / endgame / tactical,
#      single- and multi-threaded) so the .profraw counters cover the real hot
#      paths the engine takes in a game.
#   3. Merge the profiles and produce the final optimized binary into build/
#      (ECLIPSE_PGO=use + LTO on). PGO only affects speed, not move choice.
#
# Environment (all optional; used by CI, .github/workflows/build.yml):
#   ECLIPSE_NET      net for the workload (default data/eclipse.nnue)
#   PGO_CMAKE_ARGS   extra CMake args for BOTH builds, e.g. "-G Ninja -DECLIPSE_ARCH=x86-64-v3"
#   PGO_MOVETIME     ms per workload search (default 5000)
#   PGO_JOBS         parallel build jobs (default: all cores)
#
# After this finishes, build/src/eclipse is the PGO+LTO binary and `cmake
# --build build` keeps rebuilding it in PGO-use mode (the merged profile is
# cached at build/eclipse.profdata; if it is ever deleted the build silently
# falls back to a plain optimized binary).
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
NET="${ECLIPSE_NET:-data/eclipse.nnue}"
GEN_BUILD="build-pgo-gen"
RAW_DIR="$ROOT/$GEN_BUILD/pgo-raw"
PROFDATA="$ROOT/build/eclipse.profdata"
MOVETIME="${PGO_MOVETIME:-5000}"
read -r -a EXTRA_ARGS <<< "${PGO_CMAKE_ARGS:-}"
JOBS=(-j); [[ -n "${PGO_JOBS:-}" ]] && JOBS=(-j "$PGO_JOBS")

# llvm-profdata must match the compiler's LLVM version: prefer the unversioned
# tool, then the one named after the clang major (Ubuntu), then Xcode's.
PROFDATA_TOOL=()
if [[ "$(uname)" == Darwin && -z "${CXX:-}" ]] && xcrun -f llvm-profdata >/dev/null 2>&1; then
    PROFDATA_TOOL=(xcrun llvm-profdata)          # matches Apple clang
elif command -v llvm-profdata >/dev/null 2>&1; then
    PROFDATA_TOOL=(llvm-profdata)
else
    cc_major="$( ("${CXX:-c++}" --version 2>/dev/null || true) | grep -oE 'version [0-9]+' | head -1 | grep -oE '[0-9]+' || true)"
    if [[ -n "$cc_major" ]] && command -v "llvm-profdata-$cc_major" >/dev/null 2>&1; then
        PROFDATA_TOOL=("llvm-profdata-$cc_major")
    elif command -v xcrun >/dev/null 2>&1; then
        PROFDATA_TOOL=(xcrun llvm-profdata)
    fi
fi
if (( ${#PROFDATA_TOOL[@]} == 0 )); then
    echo "error: llvm-profdata not found (PGO needs clang + llvm-profdata)." >&2
    exit 1
fi

if [[ ! -f "$NET" ]]; then
    echo "error: net '$NET' not found (set ECLIPSE_NET=path)." >&2
    exit 1
fi

echo "==> Stage 1/3: instrumented build ($GEN_BUILD)"
cmake -S . -B "$GEN_BUILD" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} -DECLIPSE_PGO=generate -DECLIPSE_LTO=OFF \
      -DECLIPSE_BUILD_TESTS=OFF >/dev/null
cmake --build "$GEN_BUILD" "${JOBS[@]}" --target eclipse

echo "==> Stage 2/3: running representative training workload"
rm -rf "$RAW_DIR"; mkdir -p "$RAW_DIR"

# Positions: startpos (opening), an open middlegame, Kiwipete (tactical, castling
# rights -> exercises the castling accumulator path), and a KPK pawn endgame
# (low material -> exercises refresh_perspective / endgame eval).
FENS=(
  "startpos"
  "fen r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 1"
  "fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
  "fen 8/2k5/8/4P3/3K4/8/8/8 w - - 0 1"
)

# Native Windows .exe under MSYS2 needs Windows-style paths in its stdin (EvalFile)
# and in LLVM_PROFILE_FILE.
NET_ARG="$NET"; RAW_ARG="$RAW_DIR"
if command -v cygpath >/dev/null 2>&1; then
    NET_ARG="$(cygpath -m "$NET")"; RAW_ARG="$(cygpath -m "$RAW_DIR")"
fi

run_workload() {  # $1 = threads
    # One engine process per position, fed through a pipe that stays open
    # until the search has had MOVETIME + 2 s, so `quit` never cuts a search
    # short (that would leave the profile blind to the deep-search hot paths).
    # Plain pipes + sleep work everywhere, including a native Windows .exe
    # under MSYS2, where FIFOs do not.
    local threads="$1" f
    export LLVM_PROFILE_FILE="$RAW_ARG/eclipse-t${threads}-%p.profraw"
    for f in "${FENS[@]}"; do
        { printf 'uci\nsetoption name EvalFile value %s\nsetoption name Threads value %s\nisready\n' \
                 "$NET_ARG" "$threads"
          printf 'position %s\ngo movetime %s\n' "$f" "$MOVETIME"
          sleep $(( MOVETIME / 1000 + 2 ))
          printf 'quit\n'
        } | "./$GEN_BUILD/src/eclipse" >/dev/null 2>&1 || true
    done
}

run_workload 1
run_workload 4

shopt -s nullglob
raw=( "$RAW_DIR"/*.profraw )
if (( ${#raw[@]} == 0 )); then
    echo "error: no .profraw files emitted -- PGO instrumentation failed." >&2
    exit 1
fi
echo "    collected ${#raw[@]} raw profile(s)"

echo "==> Stage 3/3: merge profiles + final optimized build (build/)"
mkdir -p "$(dirname "$PROFDATA")"
"${PROFDATA_TOOL[@]}" merge -output="$PROFDATA" "${raw[@]}"
echo "    merged -> $PROFDATA"

cmake -S . -B build ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} -DECLIPSE_PGO=use -DECLIPSE_PGO_DATA="$PROFDATA" >/dev/null
# --clean-first forces a FULL recompile against the freshly merged profdata.
# Without it, an incremental rebuild (when build/ was already PGO=use, so the
# reconfigure above is a no-op) only recompiles changed sources -- the rest keep
# the ProfileSummary embedded from the previous profdata, and ThinLTO aborts the
# link with "module flags 'ProfileSummary': IDs have conflicting values". A
# changed profile summary isn't a tracked dependency, so the recompile must be
# forced. (The merged profdata lives at build/eclipse.profdata, which the clean
# target does not touch -- it only removes CMake-generated build outputs.)
cmake --build build "${JOBS[@]}" --clean-first

echo "==> PGO build complete: build/src/eclipse"
