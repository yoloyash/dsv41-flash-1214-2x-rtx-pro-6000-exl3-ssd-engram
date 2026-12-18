#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 EXL3 3bpw in 128 GB host RAM by keeping the int4 Engram tables
# on SSD and staging rows per step via zz_engram_ssd.pth (matching diffbot's n40/n82/n197 pattern).
# Wraps diffbot's stock recipe/serve/serve.sh unmodified.
#
# Defaults target 2x RTX PRO 6000 (96 GB each, dedicated) + 128 GB host RAM (Zen 3 / no AVX-512):
#   - 1M total KV pool (2.81 GiB/GPU via DS41_N197_F=3) shared across MAX_NUM_SEQS=4
#   - CPU_EXPERTS=0 (GPU-only PCIe path), KV_OFFLOAD_GB=0 (no 64 GiB host KV tier)
#   - DS41_ENGRAM_EXACT=0 (keeps n197 compact KV while disabling pinned-RAM engram88/n123/n133)
#
# Requires API_KEY in the environment. Override any knob via env vars before calling.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${PACK:?set PACK to the downloaded diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 directory}"
export PACK
RECIPE=${RECIPE:-$PACK/recipe}
[[ -f "$RECIPE/serve/serve.sh" ]] || { echo "missing $RECIPE/serve/serve.sh"; exit 1; }

# 128 GB RAM + non-AVX-512 host overrides (override release.env defaults before serve.sh sources it)
export CPU_EXPERTS=${CPU_EXPERTS:-0}
export CPU_EXPERTS_STRICT=${CPU_EXPERTS_STRICT:-0}
export EXL3_N77=${EXL3_N77:-0}
export KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-0}
export DS41_N117=${DS41_N117-}
export DS41_ENGRAM_EXACT=${DS41_ENGRAM_EXACT:-0}
export DS41_N82=${DS41_N82:-0}
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
export CONTAINER_MEM=${CONTAINER_MEM:-120g}
export CACHE_DIR=${CACHE_DIR:-$ROOT/.cache}
export PLAN=${PLAN:-plan-1214-bl70k300-c512.json}
export HOST_CACHE=${HOST_CACHE:-1408}
export EXL3_HOST_CACHE_MOVES=${EXL3_HOST_CACHE_MOVES:-16}
[[ ${CACHE_METRICS:-1} == 1 ]] && export EXTRA_ARGS="--enable-prompt-tokens-details ${EXTRA_ARGS:-}"

# SSD-Engram runtime knobs
ENGRAM_SSD=${ENGRAM_SSD:-1}
ENGRAM_SSD_THREADS=${ENGRAM_SSD_THREADS:-16}
ENGRAM_SSD_PREFETCH=${ENGRAM_SSD_PREFETCH:-16384}
ENGRAM_SSD_PREFETCH_THREADS=${ENGRAM_SSD_PREFETCH_THREADS:-16}
ENGRAM_SSD_DEFER=${ENGRAM_SSD_DEFER:-1}
ENGRAM_SSD_DEFER_MIN_TOKENS=${ENGRAM_SSD_DEFER_MIN_TOKENS:-512}
ENGRAM_SSD_EVICT=${ENGRAM_SSD_EVICT:-1}
ENGRAM_SSD_NATIVE=${ENGRAM_SSD_NATIVE:-1}
ENGRAM_SSD_RESIDENT_SCALES=${ENGRAM_SSD_RESIDENT_SCALES:-1}
ENGRAM_SSD_CHECK=${ENGRAM_SSD_CHECK:-0}
ENGRAM_SSD_LOG_EVERY=${ENGRAM_SSD_LOG_EVERY:-500}

EXTRA_MOUNTS=(
  -v "$ROOT/overlay:/engram_ssd:ro"
  -v "$ROOT/overlay/zz_engram_ssd.pth:/usr/local/lib/python3.12/dist-packages/zz_engram_ssd.pth:ro"
  -e "DSV41_ENGRAM_SSD=$ENGRAM_SSD"
  -e "DSV41_ENGRAM_SSD_THREADS=$ENGRAM_SSD_THREADS"
  -e "DSV41_ENGRAM_SSD_PREFETCH=$ENGRAM_SSD_PREFETCH"
  -e "DSV41_ENGRAM_SSD_PREFETCH_THREADS=$ENGRAM_SSD_PREFETCH_THREADS"
  -e "DSV41_ENGRAM_SSD_DEFER=$ENGRAM_SSD_DEFER"
  -e "DSV41_ENGRAM_SSD_DEFER_MIN_TOKENS=$ENGRAM_SSD_DEFER_MIN_TOKENS"
  -e "DSV41_ENGRAM_SSD_EVICT=$ENGRAM_SSD_EVICT"
  -e "DSV41_ENGRAM_SSD_NATIVE=$ENGRAM_SSD_NATIVE"
  -e "DSV41_ENGRAM_SSD_RESIDENT_SCALES=$ENGRAM_SSD_RESIDENT_SCALES"
  -e "DSV41_ENGRAM_SSD_CHECK=$ENGRAM_SSD_CHECK"
  -e "DSV41_ENGRAM_SSD_LOG_EVERY=$ENGRAM_SSD_LOG_EVERY"
)

if [[ -n ${SSD_PLAN:-} ]]; then
  [[ -f "$SSD_PLAN" ]] || { echo "SSD_PLAN not found: $SSD_PLAN"; exit 1; }
  SSD_PLAN_ABS=$(realpath "$SSD_PLAN")
  EXTRA_MOUNTS+=(-v "$SSD_PLAN_ABS:/opt/ssd-plan.json:ro")
  export EXL3_HOST_EXPERTS=/opt/ssd-plan.json
fi

export DOCKER_EXTRA="${DOCKER_EXTRA:-} ${EXTRA_MOUNTS[*]}"
exec bash "$RECIPE/serve/serve.sh"
