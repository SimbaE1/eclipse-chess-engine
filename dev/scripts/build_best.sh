#!/bin/bash
# eclipse-latest: one executable that is always the best development version of Eclipse —
# the newest code + net that has won its SPRTs — built with PGO + LTO.
#
#   dev/scripts/build_best.sh                       rebuild if dev/best/best.env changed (--force: always)
#   dev/scripts/build_best.sh set SPEC "WHY"        make SPEC the best and build it
#   dev/scripts/build_best.sh promote LOG NEW OLD   if the SPRT in LOG went to the new side AND OLD is the
#                                                   current best, promote NEW and build it
#   dev/scripts/build_best.sh show                  print the current best
#
# SPEC = COMMIT:ARCH:NET   e.g. dd733b0:wide:data/eclipse_v10_ft_mix20_cos2000_s2000.nnue
#   ARCH wide   = the committed constants (2048x2-1024-256)
#   ARCH narrow = 1024x2-16-32 (constants patched at build time, as in .sprt-work/wt-small)
# The net is baked in as the default EvalFile, and `uci` reports "Eclipse <ver>-dev+<sha>[-narrow]",
# so the binary needs no setoption. SPRT verdict: H1 -> new, H0 -> old, inconclusive -> higher Elo estimate.
#
# Output: ./eclipse-latest (replaced atomically). History: dev/best/history.log. Build log: dev/best/build.log
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
D=dev/best; mkdir -p $D
WT=.sprt-work/best-src
OUTBIN="$REPO/eclipse-latest"
log(){ echo "[$(date '+%F %T')] $*" | tee -a $D/history.log; }

# normalise a spec: full sha, absolute net path
norm(){
  local c a n; IFS=: read -r c a n <<<"$1"
  c=$(git rev-parse --verify -q "${c}^{commit}") || { echo "bad commit in spec '$1'" >&2; return 1; }
  case "$a" in wide|narrow) ;; *) echo "bad arch in spec '$1'" >&2; return 1;; esac
  [[ "$n" = /* ]] || n="$REPO/$n"
  [ -s "$n" ] || { echo "net not found: $n" >&2; return 1; }
  echo "$c:$a:$n"
}
cur(){ [ -s $D/best.env ] && sed -n 's/^SPEC=//p' $D/best.env; }

verdict_of_log(){   # prints new|old
  local f="$1"
  grep -q "H1 was accepted" "$f" && { echo new; return; }
  grep -q "H0 was accepted" "$f" && { echo old; return; }
  local e; e=$(grep -E "^Elo difference" "$f" | tail -1 | awk '{print $3}')
  awk -v e="${e:-0}" 'BEGIN{print (e+0>0)?"new":"old"}'
}

build(){
  local spec; spec=$(cur); [ -n "$spec" ] || { echo "no best set (use: set SPEC WHY)" >&2; return 1; }
  if [ "${1:-}" != --force ] && [ -x "$OUTBIN" ] && [ "$(cat $D/built.spec 2>/dev/null)" = "$spec" ]; then
    echo "eclipse-latest is already $spec"; return 0; fi
  # one build at a time
  until mkdir $D/.lock 2>/dev/null; do sleep 30; done; trap 'rmdir $D/.lock 2>/dev/null' RETURN
  local c a n short ver; IFS=: read -r c a n <<<"$spec"; short=${c:0:7}
  log "building $short $a $(basename "$n")"
  if [ -d $WT ]; then git -C $WT checkout -q -f --detach "$c" || return 1
  else git worktree add -q --detach $WT "$c" || return 1; fi
  # Fathom submodule: copy from the main checkout (worktrees don't populate submodules)
  [ -e $WT/extern/fathom/src/tbprobe.c ] || rsync -a --exclude .git extern/fathom/ $WT/extern/fathom/
  # bake in the net + a traceable version string
  ver="-dev+$short"; [ "$a" = narrow ] && ver="$ver-narrow"
  sed -i '' -E "s|(kDefaultEvalFile +=) \"[^\"]*\"|\1 \"$n\"|; s|(kEngineVersion += \"[^\"]*)\"|\1$ver\"|" $WT/src/uci.cpp
  # v1.3.0+ source is narrow by default with an ECLIPSE_WIDE_NET option; older commits are wide
  # and get the narrow constants patched in. Each sed is a no-op on the source it doesn't fit.
  if [ "$a" = wide ]; then
    sed -i '' -E 's/^(option\(ECLIPSE_WIDE_NET .*) OFF\)$/\1 ON)/' $WT/CMakeLists.txt
  fi
  if [ "$a" = narrow ]; then
    sed -i '' -E 's/(constexpr int kFtOutSize = )2048;/\11024;/' $WT/src/accumulator.hpp
    sed -i '' -E 's/(constexpr int kL1OutSize += )1024;/\116;/; s/(constexpr int kL2OutSize += )256;/\132;/' $WT/src/nnue.hpp
  fi
  grep -qF -- "\"$n\"" $WT/src/uci.cpp && grep -qF -- "$ver\"" $WT/src/uci.cpp || { log "BUILD FAILED: uci.cpp patch did not apply"; return 1; }
  if [ "$a" = narrow ]; then
    grep -q "kFtOutSize = 1024;" $WT/src/accumulator.hpp && grep -qE "kL1OutSize += 16;" $WT/src/nnue.hpp \
      || { log "BUILD FAILED: narrow patch did not apply"; return 1; }
  fi
  # PGO + LTO (the commit's own scripts/pgo_build.sh), niced so running SPRTs keep priority
  if ! (cd $WT && ECLIPSE_NET="$n" nice -n 15 bash scripts/pgo_build.sh) > $D/build.log 2>&1; then
    log "BUILD FAILED (see $D/build.log)"; return 1; fi
  # smoke test: default net loads with no setoption, and it plays a move
  local out; out=$( (printf 'uci\nisready\nposition startpos\ngo movetime 1000\n'; sleep 4; printf 'quit\n') \
                    | $WT/build/src/eclipse 2>&1 )
  if ! grep -q "^bestmove [a-h][1-8]" <<<"$out" || ! grep -qF -- "$ver" <<<"$out" \
     || grep -qiE "failed to load|error" <<<"$out"; then
    log "SMOKE TEST FAILED, keeping the previous eclipse-latest"; echo "$out" > $D/smoke.log; return 1; fi
  cp $WT/build/src/eclipse "$OUTBIN.tmp" && chmod +x "$OUTBIN.tmp" && mv -f "$OUTBIN.tmp" "$OUTBIN"
  echo "$spec" > $D/built.spec
  log "installed eclipse-latest = $(grep -m1 '^id name' <<<"$out" | cut -c9-)  net=$(basename "$n")"
}

case "${1:-}" in
  set)
    spec=$(norm "$2") || exit 1
    printf 'SPEC=%s\nWHY=%s\nSINCE=%s\n' "$spec" "${3:-}" "$(date '+%F %T')" > $D/best.env
    log "best := ${spec}  (${3:-})"; build ;;
  promote)
    logf="$2"; new=$(norm "$3") || exit 1; old=$(norm "$4") || exit 1
    [ -s "$logf" ] || { echo "no log $logf" >&2; exit 1; }
    v=$(verdict_of_log "$logf"); run=$(basename "$(dirname "$logf")")
    if [ "$v" != new ]; then log "$run: old side kept, no promotion"; exit 0; fi
    if [ "$old" != "$(cur)" ]; then log "$run: new side won, but its opponent is not the current best -> not promoted"; exit 0; fi
    printf 'SPEC=%s\nWHY=%s\nSINCE=%s\n' "$new" "won SPRT $run" "$(date '+%F %T')" > $D/best.env
    log "best := ${new}  (won SPRT $run)"; build ;;
  show) cat $D/best.env 2>/dev/null; echo "built: $(cat $D/built.spec 2>/dev/null)";;
  --force|"") build "${1:-}" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
