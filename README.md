# DeepSeek-V4.1-Flash-1214 EXL3 3bpw on 2× RTX PRO 6000 (96 GB) in 128 GB RAM

Serves [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) at full **1M context** (up to **4 concurrent streams**) inside **128 GB host RAM** on a non-AVX-512 PCIe 4.0 workstation by keeping the ~104 GiB int4 Engram tables on NVMe SSD and staging each step's rows through a `.pth` runtime hook backed by native Linux `io_uring` + `O_DIRECT`, a pre-faulted **26 GiB asymmetric 128-byte CLOCK row cache**, **CUDA-graph async decode overlap (`cuStreamWaitValue32`)**, and **packed int4 P2P prefill exchange (`n133`)**.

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
- `DS41_ENGRAM_EXACT=0` (keeps `n197`'s compact 2.81 GiB KV cache while skipping pinned-RAM `engram88`/`n123`)
- `DS41_N82=0` (avoids rank-1 `cudaHostRegister` error in `n82` at `HOST_CACHE >= 1024`; identical `anon+shmem` host RAM total)
- `CONTAINER_MEM=120g`, `ENGRAM_SSD_IO=iouring` (automatically passes `--security-opt seccomp=unconfined`, falls back to `mmap` if blocked)
- `ENGRAM_SSD_CACHE_GB=26` (pre-faulted asymmetric 128 B CLOCK row cache: `L1_SHARE=0.75`, `TP1_SHARE=0.62`), `ENGRAM_SSD_QD=128`, `ENGRAM_SSD_DIRECT=1`, `ENGRAM_SSD_SORT=1` (2-pass 14-bit radix file-offset sort for prefill misses), `ENGRAM_SSD_CQ_BATCH=16` (`IORING_ENTER_EXT_ARG` batched CQ waits), `ENGRAM_SSD_SPIN_US=40000`, `ENGRAM_SSD_KEEPALIVE_MS=5`
- `ENGRAM_SSD_ASYNC_DECODE=1` (zero-sync GPU-triggered CUDA-graph decode overlap via `cuStreamWaitValue32_v2` + direct UVA dequant), `ENGRAM_SSD_N133=1` (packed int4 P2P prefill exchange via `exchange133.so`), `SAMPLED_N216=1` (enables diffbot's `n216` confidence-head dead-draft MoE skipping on `temperature > 0` requests with 0 extra CUDA graphs/VRAM)
- `ENGRAM_SSD_CPU_HASH=1`, `ENGRAM_SSD_PREFETCH=16384`, `ENGRAM_SSD_PREFETCH_L1_ONLY=1`, `ENGRAM_SSD_DEFER=1`, `ENGRAM_SSD_RESIDENT_SCALES=1`, `ENGRAM_SSD_EVICT=1`

## How it works

1. **`overlay/zz_engram_ssd.pth` + `overlay/engram_ssd_hook.py`**: Uses the same `MetaPathFinder` pattern as diffbot's `n40`/`n197` hooks to patch `common.engram`, `nvidia.model`, and `nvidia.model_state` (layering cleanly on top of 1214's bind-mounted `model_state_skip.py` so `REPLAY_SKIP=True` is preserved with no mount collisions or forked vLLM files).
   - **Zero-sync CUDA-graph async decode (`ENGRAM_SSD_ASYNC_DECODE=1`)**: During decode, `engram_prestage` launches `_hash_ids_kernel`, queues an async D2H copy into an 8-slot pinned hash ring plus a `cuStreamWriteValue32_v2` sequence doorbell, and enqueues both layers' gathers into `TableEngine`'s 4-slot SPSC ring **without synchronizing the GPU stream** (`hash+sync` p50 **0.13 ms** + `gather+stage` p50 **0.03 ms** = **0.16 ms total CPU overhead**, down from 10–19 ms). Inside captured FULL CUDA graphs, Layer 1 and Layer 14 wait via `cuStreamWaitValue32_v2` on per-layer pinned `ready_flag`s and dequantize directly from UVA-mapped host buffers, overlapping Layer 14's SSD reads behind Layers 0–13.
   - **C++ CPU prefill hashing (`ENGRAM_SSD_CPU_HASH=1`)**: Pure-prefill and prefetch chunks hash directly on CPU via C++ (~1.7 ms for 16,384 tokens, bit-identical to GPU Triton `_hash_ids_kernel`).
   - **Packed int4 P2P prefill exchange (`ENGRAM_SSD_N133=1`)**: On 4K–16K prefill chunks, packs `[w_host, s_host]` directly into `staged_rows` and overlaps diffbot's `n133/exchange133.so` P2P transfer with `mhc_post_tilelang` (skipping local Triton dequant and cutting TP Engram exchange traffic 3.56×).
2. **`overlay/engram_ssd.py` + `overlay/engram_io.cpp` (with `overlay/engram_gather.cpp` fallback)**:
   - Skips loading the two 52 GiB int4 Engram shards (`model-00047/48`) and pins only their 11.4 GiB fp16 scales (`ENGRAM_SSD_RESIDENT_SCALES=1`).
   - Runs one dedicated worker thread per table with raw Linux `io_uring` (`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`, `IORING_OP_READ_FIXED`, `IOSQE_FIXED_FILE`, `O_DIRECT` 512 B/1024 B sector reads at `QD=128`), a 2-pass 14-bit radix file-offset sort (`ENGRAM_SSD_SORT=1`, ~0.6 ms for 132K rows) + `IORING_ENTER_EXT_ARG` batched CQ waits (`ENGRAM_SSD_CQ_BATCH=16`) that eliminate DRAM-less NVMe HMB L2P thrashing on cold prefills, a 4-slot SPSC demand ring, a 40 ms decode spin window, and a 5 ms idle NVMe APST keepalive read.
   - Replaces the 4 KiB Linux page cache with a pre-faulted **26 GiB 15-way set-associative 128-byte CLOCK row cache** (64 B AVX2-probed cache-line metadata, ~211M rows = 32× denser than 4 KiB pages, zero runtime cgroup memory pressure), split asymmetrically across layers (75% Layer 1 / 25% Layer 14) and TP ranks (62% TP1 4-grams / 38% TP0 bigrams+trigrams).
   - **`overlay/sampled_n216.py` (`SAMPLED_N216=1`)**: Diffbot's `n216` dead-draft MoE skip already wires `RejectionSampler.__call__` for probabilistic verification but only populates confidence survival during greedy (`T=0`) `msc` drafter replays. Running `_conf_store` inside the existing stock drafter capture enables exact dead-draft MoE skipping for all `T > 0` requests (including `top_p < 1`, `logprobs`, and structured JSON output) with 0 extra CUDA graphs or VRAM.
3. **VRAM allocation (`HOST_CACHE=1408`)**: Spending 8.70 GiB/GPU on a 1,408-slot adaptive VRAM cache raises cold-decode VRAM cache hit rate from 80.2% → **90–94.6%** without a custom workload-specific expert plan, while leaving **~0.9–1.4 GiB/GPU free** at full 1M+ token load.

## Measured results
Hardware: **2× RTX PRO 6000 Blackwell Workstation Edition (96 GB, capped at 450 W, PCIe 4.0 x16)**, **AMD Threadripper PRO 5955WX (16C/32T Zen 3, no AVX-512)**, **128 GB DDR4 (125 GiB usable)**, **WD_BLACK SN7100 4 TB NVMe**.

### Quality / Accuracy (`recipe/bench/quality-probe.py`, greedy, thinking off)

| Benchmark | **Ours (SSD-Engram, 128 GB RAM)** | Diffbot published (`RESULTS.md`, RAM-Engram) |
|---|---:|---:|
| **GSM8K (first 200 test questions)** | **198/200 (99.0%)** & **197/200 (98.5%)** *(2 runs, 0 errors)* | 197/200 (98.5%) |
| **HumanEval (164 problems, pass@1)** | **161/164 (98.2%)** & **160/164 (97.6%)** *(2 runs, 0 errors)* | 161/164 (98.2%) |
| **Bit-identity (`test_engram_io.py`, `test_engram_ssd.py`, `ENGRAM_SSD_CHECK=1`)** | **100% bit-identical** (lookup, scales, C++ hash, CUDA-graph async decode, `n133` packed P2P) | reference |

### Speed progression (`plan-1214-bl70k300-c512.json`, `MAX_NUM_SEQS=4`, `CONTAINER_MEM=120g`)

| Config | 1-stream 2K | 1-stream 46K (med / peak) | 4-stream 46K (agg med / peak) | Prefill warm (KV miss) | Prefill new text (warmed cache) | Peak VRAM (1M / 4×255K) | Host RAM (`anon` / `cg`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mmap` baseline (`HOST_CACHE=512`, `t=8`) | 173.7 | 193.5 | 307.0 | 15,039 | 5,356 | 88,918 idle | 82.1G / — |
| `mmap` (`HOST_CACHE=1408`, `MOVES=16`, `t=16`, `N82=0`) | 227.9 | 229.9 | 445.8 | 15,643 | 6,504 | 96,468 / 97,887 MiB | 83.7G / 119.0G |
| Pass 1: `io_uring` + 20 GiB CLOCK + CPU hash | 219.0 | 217.5 / 253.2 | 460.3 / 462.5 | 15,396 | 8,199 (8,735 peak) | 96,466 / 97,887 MiB | 103.5G / 105.5G |
| Pass 2: + CUDA-graph async decode + `n133` + 26 GiB CLOCK | 239.9–272.8 | 214.9 / 272.9 | 478.2 / 513.9 | 15,528 (16,445 peak) | 7,929 (8,193 peak; 6,456 empty cache) | 96,954 / 97,887 MiB | 109.7G / 111.6G |
| **Pass 3 (default): + radix-sorted `io_uring` + CQ batching + `sampled_n216`** | **239.9–272.8** | **214.9 / 272.9** *(T=1.0 c4: −2.5 ms/step)* | **478.2 / 513.9** | **16,443** | **11,736** (**9,125** empty cache, **+41–48%**) | **96,954 / 97,887 MiB** | **109.7G / 111.6G** |

*Reference (diffbot `RESULTS.md`, Engram in RAM):*
- *1214 GPU-only (`f39eeeba`, 2× 300 W Max-Q, 96-core 9995WX, 503 GiB RAM): 156.7 / 195.4 (1-stream 2K/46K), 386.8 (4-stream 46K), 11,510 prefill.*
- *1214 CPU-runtime (2026-12-17, 2× 600 W Server Edition + 84-core AVX-512 EPYC 9B45 `CPU_EXPERTS=1`, 300+ GiB RAM): 246.8 / 256.5 (1-stream 2K/46K), 585.4 (4-stream 46K), 24,075 prefill.*

### Verification & 1M stress checks (all passed)

- **Native `io_uring` + radix sort + CQ batch + CLOCK + dedup + C++ hash + CUDA-graph async decode unit suite (`tests/test_engram_io.py`)**: `O_DIRECT` misaligned/EOF 512 B/1024 B reads, radix-sorted demand/prefetch scatter with batched CQ waits, 15-way CLOCK eviction, in-batch dedup, prefetch preemption, C++ `hash_spans` bit-identity vs GPU Triton, and **250 back-to-back zero-sync GPU-triggered CUDA-graph replays** (bit-identical + `0x88`/`0x00` dead-row neutrality for `n133`) — all PASS.
- **Full-server eager parity (`EAGER=1 ENGRAM_SSD_CHECK=1`)**: `test-toolcall.py` (`TOOLCALL TEST OK`), 29,642-token multi-chunk prefill with `n133` packed P2P on Layer 1 & Layer 14 (`early=True`) + CPU hashing + async decode transition, and `test-image.py` (`4/4 IMAGE OK`) — **69/69 checked steps PASS with 0 errors**.
- **1× ~1M-token needle (`bench/needle_test.py`)**: **PASS** (`991,914` prompt tokens, `13,635 tok/s`), peak VRAM **96,952 / 97,887 MiB**, `anon=109.7 GiB`, `cg=111.6 GiB`, **0.00 s runtime cgroup memory pressure**.
- **4× 255K concurrent needles (`1,020,219` total prompt tokens)**: **4/4 PASS** in **54.66 s (`18,666 tok/s` agg)**, peak VRAM **96,954 / 97,887 MiB** (933 MiB free/GPU), `anon=109.7 GiB`, `cg=111.6 GiB`.
- **Decode & prefill Engram telemetry**: across 100% of 1-stream and 4-stream decode steps (`mean tokens 6.0–43.8`), `hash+sync` p50 is **0.13 ms** (p99 **0.14–0.28 ms**) and `row gather+stage` p50 is **0.03 ms** (p99 **0.04–0.07 ms**); steady-state 16K prefill Layer 1 & Layer 14 deferred wait p50 is **0.07–0.08 ms**.

## Shared workstation & systemd notes

- **Running alongside heavy host workloads (builds, IDEs, emulators):** The default 26 GiB CLOCK cache is pre-faulted anonymous RAM (~110 GiB total container RSS) and cannot be reclaimed by Linux like OS page cache. On a shared 128 GB workstation, override:
  ```bash
  ENGRAM_SSD_CACHE_GB=8 ENGRAM_SSD_CACHE_L1_SHARE=0.55 CONTAINER_MEM=104g ./serve/serve-ssd.sh
  ```
  Because 128-byte rows are 32× denser than 4 KiB pages, 8 GiB still holds ~65M unique n-grams (well above typical multi-day coding/chat working sets) while returning ~18 GiB of host RAM with negligible impact on decode or normal prefill.
- **Running under `systemd`:** Use `Restart=always` (with `StartLimitBurst=3` / `StartLimitIntervalSec=3600`) rather than `Restart=on-failure`. If a worker dies (e.g., OOM), vLLM's `APIServer` catches `EngineDeadError` and can exit with status `0`, which `on-failure` will not restart.

## Repo layout

- `overlay/engram_ssd_hook.py`, `overlay/zz_engram_ssd.pth` — `.pth` runtime hook patching `engram.py`, `model.py`, `model_state.py`, and `dspark/speculator.py` (CPU prefill hashing, zero-sync CUDA-graph async decode, `n133` packed P2P prefill overlap, sampled `n216`)
- `overlay/sampled_n216.py` — enables diffbot's `n216` dead-draft MoE skipping on `temperature > 0` sampled decode (0 extra CUDA graphs/VRAM)
- `overlay/engram_io.cpp` — native `io_uring` + `O_DIRECT` + 2-pass radix file-offset sort + batched CQ waits + 4-slot SPSC demand ring + 15-way AVX2 CLOCK cache + dedup + GPU-doorbell handshake + C++ n-gram hasher
- `overlay/engram_ssd.py`, `overlay/engram_gather.cpp` — SSD-Engram table manager (`iouring` primary + `mmap` fallback), UVA memops, resident scales, shard page-cache eviction
- `serve/serve-ssd.sh` — production launcher wrapping diffbot's stock `serve/serve.sh`
- `serve/ab.sh`, `serve/memlog.sh` — A/B benchmark and cgroup memory logger
- `tests/test_engram_io.py`, `tests/test_engram_pool.py`, `tests/test_engram_ssd.py`, `tests/page_cache.py` — unit & parity tests
- `bench/make_corpus_py.py`, `bench/prefill_ab.py`, `bench/needle_test.py` — prefill A/B and 1M / 4×250K needle stress tests
