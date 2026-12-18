# DeepSeek-V4.1-Flash-1214 EXL3 3bpw on 2× RTX PRO 6000 (96 GB) in 128 GB RAM

Serves [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) at full **1M context** (up to **4 concurrent streams**) inside **128 GB host RAM** on a non-AVX-512 PCIe 4.0 workstation by keeping the ~104 GiB int4 Engram tables on NVMe SSD and staging each step's rows through a `.pth` runtime hook.

Diffbot's `recipe/serve/serve.sh`, `recipe/serve/release.env`, Docker image (`dsv41-flash-1017-exl3-3bpw-sm120`), prebuilt GPU kernels, and stock host-expert plan (`plan-1214-bl70k300-c512.json`) are used **unmodified**.

## Quick start
```bash
export PACK=/path/to/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000
export API_KEY=<your-token>
./serve/serve-ssd.sh
```

Prerequisites: download diffbot's 1214 pack (its GPU kernels ship prebuilt in `recipe/kernels/build/`) and build the serving image once via `bash "$PACK/recipe/docker/build.sh"` (reuses `dsv41-flash-1017-exl3-3bpw-sm120` unchanged if you already built it for 1017).

Defaults in `serve/serve-ssd.sh` (all overridable via environment variables):

- `PACK=<required>`: path to your downloaded diffbot 1214 pack (`RECIPE` defaults to `$PACK/recipe`)
- `PLAN=plan-1214-bl70k300-c512.json` (stock 4,996 host experts — no custom plan needed)
- `MAX_NUM_SEQS=4`, `MAX_MODEL_LEN=1048576`, `KV_MEM=3020405760` (2.81 GiB/GPU = 1,071,577 FP8 KV tokens via `DS41_N197_F=3`)
- `HOST_CACHE=1408` (8.70 GiB/GPU dynamic VRAM cache for host experts, `EXL3_HOST_CACHE_MOVES=16`)
- `CPU_EXPERTS=0`, `CPU_EXPERTS_STRICT=0`, `EXL3_N77=0` (GPU-only PCIe path for non-AVX-512 hosts)
- `KV_OFFLOAD_GB=0`, `DS41_N117=` (disables 1214's 64 GiB host-RAM KV tier)
- `DS41_ENGRAM_EXACT=0` (keeps `n197`'s compact 2.81 GiB KV cache while skipping pinned-RAM `engram88`/`n123`/`n133`)
- `DS41_N82=0` (avoids rank-1 `cudaHostRegister` error in `n82` at `HOST_CACHE >= 1024`; identical `anon+shmem` host RAM total)
- `CONTAINER_MEM=120g`, `ENGRAM_SSD_THREADS=16`, `ENGRAM_SSD_PREFETCH=16384`, `ENGRAM_SSD_DEFER=1`, `ENGRAM_SSD_RESIDENT_SCALES=1`, `ENGRAM_SSD_EVICT=1`, `ENGRAM_SSD_NATIVE=1`

## How it works

1. **`overlay/zz_engram_ssd.pth` + `overlay/engram_ssd_hook.py`**: Uses the same `MetaPathFinder` pattern as diffbot's `n40`/`n197` hooks to patch `common.engram`, `nvidia.model`, and `nvidia.model_state` (layering cleanly on top of 1214's bind-mounted `model_state_skip.py` so `REPLAY_SKIP=True` is preserved with no mount collisions or forked vLLM files).
2. **`overlay/engram_ssd.py` + `overlay/engram_gather.cpp`**: Skips loading the two 52 GiB int4 Engram shards (`model-00047/48`), mmaps them read-only, pins only their 11.4 GiB fp16 scales (`ENGRAM_SSD_RESIDENT_SCALES=1`), evicts non-Engram checkpoint shards from page cache after load (`ENGRAM_SSD_EVICT=1`), gathers rows via a GIL-free C++ thread pool (16 threads/rank), prefetches the next 16K prefill tokens asynchronously, and defers layer-1 / layer-14 waits to overlap with GPU compute (`ENGRAM_SSD_DEFER=1`).
3. **VRAM allocation (`HOST_CACHE=1408`)**: 1214's `n40` (-2.4 GiB/GPU) + `n197` compact KV (-1.44 GiB/GPU) + `MAX_NUM_SEQS=4` + dedicated GPUs free ~5.2 GiB/GPU past `HOST_CACHE=768`. Spending that headroom on a 1,408-slot adaptive VRAM cache (`EXL3_HOST_CACHE=1408`) raises cold-decode VRAM cache hit rate from 80.2% → **94.6%** without a custom workload-specific expert plan, while leaving **1.39 GiB/GPU free** at full 1M+ token load.

## Measured results
Hardware: **2× RTX PRO 6000 Blackwell Workstation Edition (96 GB, capped at 450 W, PCIe 4.0 x16)**, **AMD Threadripper PRO 5955WX (16C/32T Zen 3, no AVX-512)**, **128 GB DDR4 (125 GiB usable)**, **WD_BLACK SN7100 4 TB NVMe**.
### Tuning progression (`plan-1214-bl70k300-c512.json`, `MAX_NUM_SEQS=4`, `CONTAINER_MEM=120g`)

| Config | 1-stream 2K | 1-stream 46K (med) | 4-stream 46K (agg) | Cold cache hit | Prefill warm (KV miss) | Prefill cold (new text) | Peak VRAM (1M / 4×250K) | Host RAM (`anon` / `cg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`HOST_CACHE=512`, `t=8`) | 173.7 | 193.5 | 307.0 | 80.2% | 15,039 | 5,356 | 88,918 idle | 82.1G / — |
| `HOST_CACHE=768`, `t=16` | 207.7 | 194.9 | 336.4 | 86.6% | 15,645 | 5,837 | 92,588 / 97,887 MiB | 82.3G / 118.9G |
| `HOST_CACHE=1280`, `MOVES=16`, `t=16`, `N82=0` | 216.1 | 219.4 | 474.1 | 92.8% | 15,257 | 6,334 | 95,826 / 97,887 MiB | 83.6G / 118.9G |
| `HOST_CACHE=1408`, `MOVES=16`, `t=24`, `N82=0` | 225.6 | 239.0 | 473.8 | 94.3% | 14,905 | 6,013 | 96,464 / 97,887 MiB | 83.7G / 118.9G |
| **Default (`HOST_CACHE=1408`, `MOVES=16`, `t=16`, `N82=0`)** | **227.9** | **229.9** | **445.8** | **94.6%** | **15,643** | **6,504** | **96,468 / 97,887 MiB** | **83.7G / 119.0G** |

*Reference (diffbot `RESULTS.md`, Engram in RAM):*
- *1214 GPU-only (`f39eeeba`, 2× Max-Q, 96-core 9995WX, 503 GiB RAM): 156.7 / 195.4 (1-stream 2K/46K), 386.8 (4-stream 46K), 11,510 prefill.*
- *1214 CPU-runtime (`f39eeeba`, 96-core 9995WX, 503 GiB RAM): 218.1 / 247.3 (1-stream 2K/46K), 473.3 (4-stream 46K), 14,810 prefill.*
- *1214 CPU-runtime (2026-12-17, 2× 600W Server Edition, 84-core EPYC 9B45, 300+ GiB RAM): 246.8 / 256.5 (1-stream 2K/46K), 585.4 (4-stream 46K), 24,075 prefill.*

### Verification & 1M stress checks (all passed on default `serve/serve-ssd.sh`)

- **C++ gather pool regression (`tests/test_engram_pool.py`)**: 5,000 detached jobs + exact-byte awaited gathers PASS.
- **Shard bit-identity (`tests/test_engram_ssd.py`)**: layers 1 & 14 × TP ranks 0 & 1 × T ∈ {1, 6, 48, 4096} all bit-identical to stock `_engram_lookup_int4_kernel` and CPU pread+dequant.
- **Full-server eager parity (`EAGER=1 ENGRAM_SSD_CHECK=1`)**: 39/39 step hash parity checks, prefill prefetch-builder checks, and sampled row pread checks PASS with 0 errors.
- **Tool call & vision (`recipe/bench/test-toolcall.py`, `recipe/bench/test-image.py`)**: `TOOLCALL TEST OK`, `IMAGE OK`.
- **1× 990,791-token (~1M) needle (`bench/needle_test.py`)**: **PASS** in **64.58 s (15,342 tok/s)**, peak VRAM **96,468 / 97,887 MiB** (1.39 GiB free/GPU), `anon=83.7 GiB`, `cg=118.8 GiB`.
- **4× 256K–276K concurrent needles (1,074,032 total prompt tokens)**: **4/4 PASS** in **58.86 s (18,246 tok/s agg)**, peak VRAM **96,468 / 97,887 MiB** (1.39 GiB free/GPU), `anon=83.6 GiB`, `cg=119.0 GiB`.
- **Engram prestage decode latency**: `row gather+stage` p50 **0.63–0.85 ms** (1-stream and 4-stream decode).

## Repo layout

- `overlay/engram_ssd_hook.py`, `overlay/zz_engram_ssd.pth` — `.pth` runtime hook patching `engram.py`, `model.py`, and `model_state.py`
- `overlay/engram_ssd.py`, `overlay/engram_gather.cpp` — mmap + resident scales + C++ thread pool + deferred staging + shard page-cache eviction
- `serve/serve-ssd.sh` — production launcher wrapping diffbot's stock `serve/serve.sh`
- `serve/ab.sh`, `serve/memlog.sh` — A/B benchmark and cgroup memory logger
- `tests/test_engram_pool.py`, `tests/test_engram_ssd.py`, `tests/page_cache.py` — unit & parity tests
- `bench/make_corpus_py.py`, `bench/prefill_ab.py`, `bench/needle_test.py` — prefill A/B and 1M / 4×250K needle stress tests
