# DeepSeek-V4.1-Flash-1214 EXL3 3bpw on 2× RTX PRO 6000 (96 GB) in 128 GB RAM

Serves [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) at full **1M context** (up to **4 concurrent streams**) inside **128 GB host RAM** on a non-AVX-512 PCIe 4.0 workstation by keeping the ~104 GiB int4 Engram tables on NVMe SSD and staging each step's rows through a `.pth` runtime hook backed by native Linux `io_uring` + `O_DIRECT` + an asymmetric 128-byte CLOCK row cache.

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
- `HOST_CACHE=1408` (8.70 GiB/GPU dynamic VRAM cache for host experts, `EXL3_HOST_CACHE_MOVES=16`; `HOST_CACHE=1536` also fits at 97,192 MiB peak if you want 95.2% hit rate with ~695 MiB/GPU margin)
- `CPU_EXPERTS=0`, `CPU_EXPERTS_STRICT=0`, `EXL3_N77=0` (GPU-only PCIe path for non-AVX-512 hosts)
- `KV_OFFLOAD_GB=0`, `DS41_N117=` (disables 1214's 64 GiB host-RAM KV tier)
- `DS41_ENGRAM_EXACT=0` (keeps `n197`'s compact 2.81 GiB KV cache while skipping pinned-RAM `engram88`/`n123`/`n133`)
- `DS41_N82=0` (avoids rank-1 `cudaHostRegister` error in `n82` at `HOST_CACHE >= 1024`; identical `anon+shmem` host RAM total)
- `CONTAINER_MEM=120g`, `ENGRAM_SSD_IO=iouring` (automatically passes `--security-opt seccomp=unconfined`, falls back to `mmap` if blocked)
- `ENGRAM_SSD_CACHE_GB=20` (pre-faulted asymmetric 128 B CLOCK row cache: `L1_SHARE=0.75`, `TP1_SHARE=0.62`), `ENGRAM_SSD_QD=128`, `ENGRAM_SSD_DIRECT=1`, `ENGRAM_SSD_SPIN_US=40000`, `ENGRAM_SSD_KEEPALIVE_MS=5`
- `ENGRAM_SSD_CPU_HASH=1`, `ENGRAM_SSD_PREFETCH=16384`, `ENGRAM_SSD_PREFETCH_L1_ONLY=1`, `ENGRAM_SSD_DEFER=1`, `ENGRAM_SSD_RESIDENT_SCALES=1`, `ENGRAM_SSD_EVICT=1`

## How it works

1. **`overlay/zz_engram_ssd.pth` + `overlay/engram_ssd_hook.py`**: Uses the same `MetaPathFinder` pattern as diffbot's `n40`/`n197` hooks to patch `common.engram`, `nvidia.model`, and `nvidia.model_state` (layering cleanly on top of 1214's bind-mounted `model_state_skip.py` so `REPLAY_SKIP=True` is preserved with no mount collisions or forked vLLM files). Pure-prefill and prefetch chunks hash directly on CPU via C++ (`DSV41_ENGRAM_SSD_CPU_HASH=1`, ~1.7 ms for 16,384 tokens, bit-identical to GPU Triton `_hash_ids_kernel`) instead of round-tripping through the GPU stream.
2. **`overlay/engram_ssd.py` + `overlay/engram_io.cpp` (with `overlay/engram_gather.cpp` fallback)**:
   - Skips loading the two 52 GiB int4 Engram shards (`model-00047/48`) and pins only their 11.4 GiB fp16 scales (`ENGRAM_SSD_RESIDENT_SCALES=1`).
   - Runs one dedicated worker thread per table with raw Linux `io_uring` (`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`, `IORING_OP_READ_FIXED`, `IOSQE_FIXED_FILE`, `O_DIRECT` 512 B/1024 B sector reads at `QD=128`), a 40 ms decode spin window, and a 5 ms idle NVMe APST keepalive read.
   - Replaces the 4 KiB Linux page cache with a pre-faulted **20 GiB 15-way set-associative 128-byte CLOCK row cache** (64 B AVX2-probed cache-line metadata, 162.4M rows = 32× denser than 4 KiB pages, zero runtime page faults / zero cgroup memory pressure), split asymmetrically across layers (75% Layer 1 / 25% Layer 14) and TP ranks (62% TP1 4-grams / 38% TP0 bigrams+trigrams).
   - Deduplicates repeated rows within each prefill chunk before I/O, gives demand reads global priority over background prefetch, and focuses the Layers 15–39 prefetch window on Layer 1 (`ENGRAM_SSD_PREFETCH_L1_ONLY=1`) while Layer 14 fetches lazily during Layers 1–13.
3. **VRAM allocation (`HOST_CACHE=1408`)**: 1214's `n40` (-2.4 GiB/GPU) + `n197` compact KV (-1.44 GiB/GPU) + `MAX_NUM_SEQS=4` + dedicated GPUs free ~5.2 GiB/GPU past `HOST_CACHE=768`. Spending that headroom on a 1,408-slot adaptive VRAM cache (`EXL3_HOST_CACHE=1408`) raises cold-decode VRAM cache hit rate from 80.2% → **94.0–94.6%** without a custom workload-specific expert plan, while leaving **1.39 GiB/GPU free** at full 1M+ token load.

## Measured results
Hardware: **2× RTX PRO 6000 Blackwell Workstation Edition (96 GB, capped at 450 W, PCIe 4.0 x16)**, **AMD Threadripper PRO 5955WX (16C/32T Zen 3, no AVX-512)**, **128 GB DDR4 (125 GiB usable)**, **WD_BLACK SN7100 4 TB NVMe**.

### Progression (`plan-1214-bl70k300-c512.json`, `MAX_NUM_SEQS=4`, `CONTAINER_MEM=120g`)

| Config | 1-stream 2K | 1-stream 46K (med) | 4-stream 46K (agg) | Cold cache hit | Prefill warm (KV miss) | Prefill new text (warmed cache) | Peak VRAM (1M / 4×250K) | Host RAM (`anon` / `cg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mmap` baseline (`HOST_CACHE=512`, `t=8`) | 173.7 | 193.5 | 307.0 | 80.2% | 15,039 | 5,356 | 88,918 idle | 82.1G / — |
| `mmap` (`HOST_CACHE=768`, `t=16`) | 207.7 | 194.9 | 336.4 | 86.6% | 15,645 | 5,837 | 92,588 / 97,887 MiB | 82.3G / 118.9G |
| `mmap` (`HOST_CACHE=1280`, `MOVES=16`, `t=16`, `N82=0`) | 216.1 | 219.4 | 474.1 | 92.8% | 15,257 | 6,334 | 95,826 / 97,887 MiB | 83.6G / 118.9G |
| `mmap` (`HOST_CACHE=1408`, `MOVES=16`, `t=16`, `N82=0`) | 227.9 | 229.9 | 445.8 | 94.6% | 15,643 | 6,504 | 96,468 / 97,887 MiB | 83.7G / 119.0G |
| **`io_uring` + 20 GiB CLOCK + CPU hash (default, `HOST_CACHE=1408`)** | **219.0** | **217.5** | **460.3** | **94.0%** | **15,396** | **8,199** (up to 8,735) | **96,466 / 97,887 MiB** | **103.5G / 105.5G** |

*Notes:*
- *Prefill new text*: on a brand-new empty CLOCK cache (`ARM=6`, first 4 unseen 40K-token Python slices), cold start begins at 2,898–5,737 tok/s (median 3,284) as the drive serves ~1.25M cold 512 B reads at ~110–140 KIOPS; once those 4 slices populate ~2.6% of the 20 GiB CLOCK cache (`ARM=7`, next 4 disjoint unseen slices), new-text prefill reaches **8,199 tok/s median (8,735 peak, +1.98 s SSD cost)** — **+26% faster** than `mmap`'s 6,504 tok/s after 4 prior warm-up runs.
- *EXL3 host-cache sweep*: `HOST_CACHE=1536` (`EXL3_HOST_CACHE_EVERY=8`) fits at **97,192 / 97,887 MiB** peak (95.2% cold hit, 472.6 agg pass 1 / 423.8 pass 2), but `EVERY=8` doubled PCIe eviction churn (7,050 vs 4,000 moves) and `EXL3_HOST_OVERLAP_SMS=48` regressed steady-state 4-stream decode (409.3 agg). Keeping `HOST_CACHE=1408`, `EVERY=16`, `SM=32` preserves 1.39 GiB/GPU headroom and highest steady-state 4-stream throughput (**460.3 agg**).
- *Reference (diffbot `RESULTS.md`, Engram in RAM)*:
  - *1214 GPU-only (`f39eeeba`, 2× Max-Q, 96-core 9995WX, 503 GiB RAM): 156.7 / 195.4 (1-stream 2K/46K), 386.8 (4-stream 46K), 11,510 prefill.*
  - *1214 CPU-runtime (2026-12-17, 2× 600W Server Edition, 84-core EPYC 9B45, 300+ GiB RAM): 246.8 / 256.5 (1-stream 2K/46K), 585.4 (4-stream 46K), 24,075 prefill.*

### Verification & 1M stress checks (all passed on default `serve/serve-ssd.sh`)

- **Native `io_uring` + CLOCK + dedup + C++ hash unit suite (`tests/test_engram_io.py`)**: `O_DIRECT` misaligned/EOF 512 B/1024 B reads (`direct=1, fixed_buf=1`), 15-way CLOCK eviction stress, in-batch dedup, prefetch preemption, `RESIDENT_SCALES=0/1`, and C++ `hash_spans` bit-identity vs GPU Triton `_hash_ids_kernel` (including `IMAGE_SENTINEL_BASE_ID`, **1.67 ms / 101.7 ns/tok** for 16,384 tokens) — all PASS.
- **Shard bit-identity (`tests/test_engram_ssd.py`)**: layers 1 & 14 × TP ranks 0 & 1 × T ∈ {1, 6, 48, 4096} × cold/warm (32/32) + seccomp-blocked fallback to `mmap` (8/8) — all bit-identical to stock `_engram_lookup_int4_kernel` and CPU pread+dequant.
- **Full-server eager parity (`EAGER=1 ENGRAM_SSD_CHECK=1`)**: `test-toolcall.py` (`TOOLCALL TEST OK`), `test-image.py` (`4/4 IMAGE OK`), and 28,805-token multi-chunk deferred prefill with C++ CPU hashing + prefetch builder check — **83/83 checked steps PASS with 0 errors**.
- **1× 1,020,050-token (~1M) needle (`bench/needle_test.py`)**: **PASS** in **71.60 s (14,246 tok/s)**, peak VRAM **96,466 / 97,887 MiB** (1.39 GiB free/GPU), `anon=103.6 GiB`, `cg=105.5 GiB`, **0.00 s runtime cgroup memory pressure**.
- **4× 255K concurrent needles (1,010,778 total prompt tokens)**: **4/4 PASS** in **55.11 s (18,342 tok/s agg)**, peak VRAM **96,466 / 97,887 MiB** (1.39 GiB free/GPU), `anon=103.5 GiB`, `cg=105.4 GiB`.
- **Steady-state Engram prestage telemetry**: across 96 consecutive 16K prefill chunks (~1.5M tokens), `hash+sync` p50 **1.11–1.14 ms** (CPU-hashed), Layer 1 deferred wait p50 **0.13–0.14 ms** (TP0 max 0.19 ms, TP1 max 230.9 ms), Layer 14 deferred wait p50 **0.13 ms** (max 0.16 ms), L1 hit rate **97.6–99.3%**; warm decode `row gather+stage` p50 **0.23 ms**.

## Repo layout

- `overlay/engram_ssd_hook.py`, `overlay/zz_engram_ssd.pth` — `.pth` runtime hook patching `engram.py`, `model.py`, and `model_state.py`
- `overlay/engram_io.cpp` — native `io_uring` + `O_DIRECT` + 15-way AVX2 CLOCK cache + dedup + C++ n-gram hasher
- `overlay/engram_ssd.py`, `overlay/engram_gather.cpp` — SSD-Engram table manager (`iouring` primary + `mmap` fallback), resident scales, shard page-cache eviction
- `serve/serve-ssd.sh` — production launcher wrapping diffbot's stock `serve/serve.sh`
- `serve/ab.sh`, `serve/memlog.sh` — A/B benchmark and cgroup memory logger
- `tests/test_engram_io.py`, `tests/test_engram_pool.py`, `tests/test_engram_ssd.py`, `tests/page_cache.py` — unit & parity tests
- `bench/make_corpus_py.py`, `bench/prefill_ab.py`, `bench/needle_test.py` — prefill A/B and 1M / 4×250K needle stress tests
