#!/bin/bash
# narrow-net quiet fine-tune pipeline (2026-12-02 audit). Log: dev/jobs/ft_narrow/run.log
#  1. retry `kaggle kernels push` every 2h until the weekly GPU quota frees up
#  2. wait for the kernel, download its .pt snapshots
#  3. convert the final snapshot of each config to .nnue (cp 300)
#  4. after the audit queue is done, SPRT each vs the base narrow net on the small build
export PATH=/Users/ezra/cutechess/cutechess/build:/usr/local/bin:$PATH
export KAGGLE_API_TOKEN=${KAGGLE_API_TOKEN:-$(cat "$HOME/.kaggle/eclipse_token")}
cd /Users/ezra/eclipse-chess-engine
J=dev/jobs/ft_narrow; K=simbae11/eclipse-ft-narrow; OUT=$J/kout
BASE=data/eclipse_narrow_e5c171.nnue; BIN=.sprt-work/bin/eclipse_abfeat_small
log(){ echo "[$(date '+%F %T')] $*"; }

if [ ! -e $J/pushed ]; then
  until out=$(kaggle kernels push -p $J/push 2>&1); echo "$out" | grep -q "successfully pushed\|Kernel version"; do
    log "push failed: $(echo "$out" | tail -1)"; sleep 7200; done
  log "pushed: $(echo "$out" | tail -1)"; touch $J/pushed
fi

while :; do
  s=$(kaggle kernels status $K 2>&1 | tail -1); log "status: $s"
  case "$s" in *COMPLETE*) break;; *ERROR*|*CANCEL*) log "KERNEL FAILED"; exit 1;; esac
  sleep 1800
done
mkdir -p $OUT; kaggle kernels output $K -p $OUT >/dev/null 2>&1; ls $OUT

NETS=()
for c in quiet_s1000 mix20_cos2000_s2000 mix20_cos2000_lr1e-4_s2000 mix20_cos2000_adamw_s2000; do
  [ -s $OUT/ft_$c.pt ] || { log "missing ft_$c.pt"; continue; }
  n=data/eclipse_narrow_ft_$c.nnue
  .venv_train/bin/python dev/scripts/convert_halfkav2_nnue.py from-torch --state-dict $OUT/ft_$c.pt \
    --out $n --output-cp-per-unit 300 >/dev/null 2>&1 && NETS+=($n) && log "converted $n"
done

log "waiting for audit queue"
until grep -q "QUEUE DONE" dev/jobs/audit_queue.log 2>/dev/null; do sleep 300; done
for n in "${NETS[@]}"; do
  L=narrowft_$(basename $n .nnue | sed 's/eclipse_narrow_ft_//'); log "start $L"
  bash dev/scripts/sprt_run.sh $BIN $BIN -t 60+0.6 -0 0 -1 5 -g 2000 -c 4 -T 2 -A 1 -M 2048 \
    -N "option.EvalFile=$n" -O "option.EvalFile=$BASE" -l $L; log "end $L rc=$?"
done
log "ALL DONE"
