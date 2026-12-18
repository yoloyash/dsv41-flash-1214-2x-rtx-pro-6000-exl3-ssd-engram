#!/usr/bin/env bash
# ab.sh <label> [ENV=VAL ...]: (re)start serve-ssd.sh with the given env and benchmark it.
#  decode:  diffbot's bench-fixed.py twice (first pass warms page cache, second is measured).
#  prefill: bench/prefill_ab.py on disjoint slices of PREFILL_CORPUS (set ARM=0,1,... per run).
# Logs go to logs/.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"
: "${API_KEY:?set API_KEY}"
: "${PACK:?set PACK to the downloaded diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 directory}"
export PACK
export PORT=${PORT:-8002}
export CORPUS=${CORPUS:-$ROOT/bench-work/corpus.txt}
PREFILL_CORPUS=${PREFILL_CORPUS:-$ROOT/bench-work/corpus-py.txt}
L=$1; shift; mkdir -p logs
docker rm -f "${NAME:-dsv41-flash-exl3}" >/dev/null 2>&1; sleep 3
env "$@" nohup serve/serve-ssd.sh > "logs/serve-$L.log" 2>&1 &
timeout 3600 bash -c "until grep -qE '\[warmup\] done|Traceback|RuntimeError' logs/serve-$L.log; do sleep 5; done"
grep -qE 'Traceback|RuntimeError' "logs/serve-$L.log" && { echo "$L: FAILED (logs/serve-$L.log)"; exit 1; }
if [[ -f $PREFILL_CORPUS ]]; then
  CORPUS=$PREFILL_CORPUS ARM=${ARM:-0} python3 bench/prefill_ab.py > "logs/ab-$L-prefill.log" 2>&1
fi
for pass in warm measured; do
  python3 "$PACK/recipe/bench/bench-fixed.py" > "logs/ab-$L-$pass.log" 2>&1
done
echo "$L [$*]: $(sed 's/ | fresh prefill.*//' "logs/ab-$L-measured.log")"
[[ -f logs/ab-$L-prefill.log ]] && echo "  prefill: $(tail -1 "logs/ab-$L-prefill.log")"
grep "engram prestage" "logs/serve-$L.log" | tail -2 | sed 's/.*steps, //'
