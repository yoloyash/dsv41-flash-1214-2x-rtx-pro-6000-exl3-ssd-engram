"""Int4 Engram tables read from the checkpoint shards on SSD (DSV41_ENGRAM_SSD=1).

The stock 2x recipe pins both int4 Engram tables (~111 GB) in host RAM and reads them over UVA
inside the CUDA graphs. Here they stay in the safetensors shards: each step the model runner
hashes the batch eagerly (model.py engram_prestage), this module gathers the rows the step needs
into pinned host memory, copies them to the GPU once, and dequantizes them into the layer's
persistent `staged_rows` with the stock int4 lookup kernel. The graphed forward then only reads
`staged_rows`. The bytes and the dequant kernel are the stock ones, so the WKV input is
bit-identical to the pinned-RAM path.

Backends (DSV41_ENGRAM_SSD_IO):
- `iouring` (default): native C++ worker per table (engram_io.cpp) with Linux io_uring +
  O_DIRECT 512B/1024B reads (READ_FIXED), in-batch row deduplication, cooperative prefetch
  preemption, spinning decode wakeup, NVMe APST keepalive, and a 15-way set-associative
  128-byte CLOCK row cache sized asymmetrically across layers (L1 > L14) and TP ranks (TP1 > TP0).
  Automatically falls back to `mmap` if io_uring_setup is blocked (e.g. Docker default seccomp).
- `mmap`: legacy MADV_RANDOM mmap + engram_gather.cpp native thread pool (or Python pool fallback).

Prefill chunks (DSV41_ENGRAM_SSD_DEFER=1) run eagerly, so they skip the wait before the forward:
layer 1's rows are read first and staged when the forward reaches layer 1, then layer 14's are
read while layers 1-13 compute and staged when it reaches layer 14 (Project Maya's ordering).
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from vllm.logger import init_logger

logger = init_logger("vllm.models.deepseek_v41.common.engram_ssd")

_EMBED_SUFFIXES = (".engram.embed.weight", ".engram.embed.scale")


def engram_ssd_enabled() -> bool:
    return os.environ.get("DSV41_ENGRAM_SSD", "0") == "1"


def engram_ssd_check_enabled() -> bool:
    """Every step re-reads a sample of rows with plain pread, dequantizes them on the CPU
    and raises unless they equal the staged rows; in eager mode the in-forward hashes are
    also compared with the prestaged ones."""
    return os.environ.get("DSV41_ENGRAM_SSD_CHECK", "0") == "1"


def install_loader_skip() -> None:
    """Keep the weight iterator from reading the Engram tables (it would copy ~55 GB per rank)."""
    from vllm.model_executor.model_loader import weight_utils

    orig = weight_utils.should_skip_weight
    if getattr(orig, "_engram_ssd", False):
        return

    def should_skip_weight(name, *args, **kwargs):
        return name.endswith(_EMBED_SUFFIXES) or orig(name, *args, **kwargs)

    should_skip_weight._engram_ssd = True
    weight_utils.should_skip_weight = should_skip_weight


def _tensor_meta(path: str, name: str) -> tuple[int, tuple[int, ...], str]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        meta = json.loads(fh.read(n))[name]
    return 8 + n + meta["data_offsets"][0], tuple(meta["shape"]), meta["dtype"]


class _ShardView:
    """Metadata (and optional MADV_RANDOM mmap) of one tensor in a safetensors shard."""

    def __init__(self, path: str, name: str, row_bytes: int, use_mmap: bool = True) -> None:
        self.path = path
        offset, shape, self.dtype = _tensor_meta(path, name)
        self.rows = shape[0]
        self.offset, self.row_bytes = offset, row_bytes
        nbytes = self.rows * row_bytes
        assert np.prod(shape) * {"U8": 1, "F16": 2}[self.dtype] == nbytes, (name, shape, row_bytes)
        self._mm: mmap.mmap | None = None
        self.table: torch.Tensor | None = None
        if use_mmap:
            self.ensure_mmap()

    def ensure_mmap(self) -> None:
        if self.table is not None:
            return
        nbytes = self.rows * self.row_bytes
        page = self.offset - self.offset % mmap.ALLOCATIONGRANULARITY
        with open(self.path, "rb") as fh:
            self._mm = mmap.mmap(
                fh.fileno(), nbytes + self.offset - page, prot=mmap.PROT_READ, offset=page
            )
        # Rows are hashed: readahead only drags in neighbours nobody asked for.
        self._mm.madvise(mmap.MADV_RANDOM)
        arr = np.frombuffer(self._mm, dtype=np.uint8, count=nbytes, offset=self.offset - page)
        self.table = torch.from_numpy(arr.reshape(self.rows, self.row_bytes))
        _KEEP.setdefault(os.path.realpath(self.path), []).append((self.offset, self.offset + nbytes))

    def read_range(self, lo: int, hi: int) -> torch.Tensor:
        """Rows [lo, hi) into anonymous host memory with plain reads, then drop them from the
        page cache: nothing reads them from the file again."""
        out = torch.empty(hi - lo, self.row_bytes, dtype=torch.uint8, device="cpu")
        buf, start = memoryview(out.numpy()).cast("B"), self.offset + lo * self.row_bytes
        fd = os.open(self.path, os.O_RDONLY)
        try:
            done = 0
            while done < len(buf):
                got = os.preadv(fd, [buf[done:done + (1 << 30)]], start + done)
                if got <= 0:
                    raise OSError(f"short read from {self.path}")
                done += got
            os.posix_fadvise(fd, start, len(buf), os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return out

    def pread_rows(self, rows: list[int]) -> torch.Tensor:
        """Independent reference read (check mode), bypassing mmap and cache."""
        out = torch.empty(len(rows), self.row_bytes, dtype=torch.uint8, device="cpu")
        with open(self.path, "rb", buffering=0) as fh:
            for i, r in enumerate(rows):
                fh.seek(self.offset + r * self.row_bytes)
                out[i] = torch.frombuffer(bytearray(fh.read(self.row_bytes)), dtype=torch.uint8)
        return out


# Byte ranges of mmap'd Engram tensors per shard: evict_loaded_shards() leaves them cached.
_KEEP: dict[str, list[tuple[int, int]]] = {}
_EVICTED = False


def evict_loaded_shards(model_dir: str) -> None:
    """Once per process, after load: drop every checkpoint byte outside mmap'd Engram tensors
    from the page cache. Loading leaves ~35 GB of shards cached that otherwise consume cgroup
    memory headroom. POSIX_FADV_DONTNEED only drops clean, unmapped pages, so it cannot affect
    correctness. DSV41_ENGRAM_SSD_EVICT=0 disables it."""
    global _EVICTED
    if _EVICTED or os.environ.get("DSV41_ENGRAM_SSD_EVICT", "1") != "1":
        return
    _EVICTED = True
    threading.Thread(target=_evict, args=(model_dir,), name="engram-evict", daemon=True).start()


def _evict(model_dir: str) -> None:
    t0, files = time.perf_counter(), 0
    for root, _, names in os.walk(model_dir):
        for name in names:
            if not name.endswith(".safetensors"):
                continue
            path = os.path.join(root, name)
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                lo, size = 0, os.fstat(fd).st_size
                for a, b in sorted(_KEEP.get(os.path.realpath(path), [])) + [(size, size)]:
                    if a > lo:
                        os.posix_fadvise(fd, lo, a - lo, os.POSIX_FADV_DONTNEED)
                    lo = max(lo, b)
                files += 1
            finally:
                os.close(fd)
    logger.info(
        "Engram SSD: dropped the page cache of %d loaded checkpoint files outside mmap'd "
        "Engram tables in %.2f s",
        files,
        time.perf_counter() - t0,
    )


_POOL: ThreadPoolExecutor | None = None
_PREFETCH_POOL: ThreadPoolExecutor | None = None
_NATIVE = None   # engram_gather.cpp extension, False if disabled or unbuildable
_NATIVE_POOLS: dict[str, int] = {}
_IO_EXT = None   # engram_io.cpp extension, False if unbuildable
_CUDA_MEMOPS = None  # (get_dev_ptr, wait_value32, write_value32) from libcuda.so.1, or False

CU_STREAM_WAIT_VALUE_EQ = 0x1


def _cuda_memops():
    """Load CUDA driver stream memory op entry points for CUDA-graph async decode."""
    global _CUDA_MEMOPS
    if _CUDA_MEMOPS is None:
        _CUDA_MEMOPS = False
        try:
            lib = ctypes.CDLL("libcuda.so.1")
            get_dp = lib.cuMemHostGetDevicePointer_v2
            get_dp.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
            get_dp.restype = ctypes.c_int
            wait32 = lib.cuStreamWaitValue32_v2
            wait32.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
            wait32.restype = ctypes.c_int
            write32 = lib.cuStreamWriteValue32_v2
            write32.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
            write32.restype = ctypes.c_int
            _CUDA_MEMOPS = (get_dp, wait32, write32)
        except Exception as e:
            logger.warning("Engram SSD: libcuda stream memops unavailable (%s); async decode disabled", e)
    return _CUDA_MEMOPS


def host_flag_dev_ptr(flag_t: torch.Tensor, device: torch.device) -> int:
    """Return the UVA device pointer for a pinned CPU int32 flag tensor."""
    ops = _cuda_memops()
    assert ops, "CUDA driver stream memops unavailable"
    get_dp = ops[0]
    with torch.cuda.device(device):
        dev_ptr = ctypes.c_uint64(0)
        rc = get_dp(ctypes.byref(dev_ptr), ctypes.c_void_p(flag_t.data_ptr()), 0)
        if rc != 0:
            raise RuntimeError(f"cuMemHostGetDevicePointer_v2 failed: rc={rc}")
        return int(dev_ptr.value)


def stream_wait_u32_eq(stream_ptr: int, dev_ptr: int, val: int) -> None:
    ops = _cuda_memops()
    assert ops
    rc = ops[1](ctypes.c_void_p(stream_ptr), ctypes.c_uint64(dev_ptr), ctypes.c_uint32(val), CU_STREAM_WAIT_VALUE_EQ)
    if rc != 0:
        raise RuntimeError(f"cuStreamWaitValue32_v2 failed: rc={rc}")


def stream_write_u32(stream_ptr: int, dev_ptr: int, val: int) -> None:
    ops = _cuda_memops()
    assert ops
    rc = ops[2](ctypes.c_void_p(stream_ptr), ctypes.c_uint64(dev_ptr), ctypes.c_uint32(val), 0)
    if rc != 0:
        raise RuntimeError(f"cuStreamWriteValue32_v2 failed: rc={rc}")
def _io_ext():
    """Load engram_io.cpp (io_uring + O_DIRECT + CLOCK row cache + C++ n-gram hash)."""
    global _IO_EXT
    if _IO_EXT is None:
        _IO_EXT = False
        from torch.utils.cpp_extension import load

        t0 = time.perf_counter()
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engram_io.cpp")
        try:
            _IO_EXT = load(
                "dsv41_engram_io",
                [src],
                extra_cflags=["-O3", "-march=native"],
            )
            logger.info("Engram SSD: native io_uring/hash extension ready (%.1f s)", time.perf_counter() - t0)
        except Exception as e:
            logger.warning("Engram SSD: engram_io.cpp unavailable: %s", e)
    return _IO_EXT


def cpu_hash_available() -> bool:
    return bool(_io_ext())


def hash_spans_cpu(
    token_arrays: list[torch.Tensor],
    starts: list[int],
    lengths: list[int],
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    dead_id: int,
    image_sentinel_id: int,
    out_hashes: torch.Tensor,
) -> None:
    ext = _io_ext()
    assert ext, "engram_io extension unavailable for CPU hashing"
    ext.hash_spans(
        token_arrays,
        starts,
        lengths,
        token_map,
        multipliers,
        primes,
        offsets,
        pad_id,
        dead_id,
        image_sentinel_id,
        out_hashes,
    )


def _native():
    """DSV41_ENGRAM_SSD_NATIVE=1: engram_gather.cpp, built once into the torch extension cache."""
    global _NATIVE
    if _NATIVE is None:
        _NATIVE = False
        if os.environ.get("DSV41_ENGRAM_SSD_NATIVE", "1") == "1":
            from torch.utils.cpp_extension import load

            t0 = time.perf_counter()
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engram_gather.cpp")
            try:
                _NATIVE = load("dsv41_engram_gather", [src], extra_cflags=["-O3"])
                logger.info("Engram SSD: native row gather ready (%.1f s)", time.perf_counter() - t0)
            except Exception as e:  # no compiler, no source: the Python pool still works
                logger.warning("Engram SSD: native row gather unavailable, using the Python pool: %s", e)
    return _NATIVE


def _native_pool(name: str, threads: int) -> int:
    if name not in _NATIVE_POOLS:
        _NATIVE_POOLS[name] = _native().new_pool(threads)
    return _NATIVE_POOLS[name]


class _NativeJob:
    """A started native gather; result() waits for it like a future."""

    def __init__(self, pool: int, job: int) -> None:
        self.pool, self.job = pool, job
    def result(self) -> None:
        _native().wait(self.pool, self.job)

def _native_block(n: int, threads: int) -> int:
    """Rows per claim: a few for decode-sized steps, ~16 claims per thread for prefill chunks."""
    return max(4, -(-n // (16 * threads)))


def _pool(threads: int) -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(threads, thread_name_prefix="engram-ssd")
    return _POOL


def _prefetch_pool(threads: int) -> ThreadPoolExecutor:
    """Separate from _pool so a step's own reads never queue behind prefetches for later steps."""
    global _PREFETCH_POOL
    if _PREFETCH_POOL is None:
        _PREFETCH_POOL = ThreadPoolExecutor(threads, thread_name_prefix="engram-pf")
    return _PREFETCH_POOL


def _compute_cache_bytes(
    emb, layer_id: int, layer_hash_index: int | None, num_engram_layers: int
) -> int:
    """Compute asymmetric 128B CLOCK cache budget for one (rank, layer) table."""
    if (per_table_mb := os.environ.get("DSV41_ENGRAM_SSD_CACHE_MB")) is not None:
        return max(0, int(float(per_table_mb) * (1 << 20)))

    total_gb = float(os.environ.get("DSV41_ENGRAM_SSD_CACHE_GB", "26"))
    if total_gb <= 0:
        return 0

    tp_size = getattr(emb, "tp_size", 1)
    is_tp1 = emb.head_start > 0
    if tp_size <= 1:
        rank_share = 1.0
    elif tp_size == 2:
        tp1_share = float(os.environ.get("DSV41_ENGRAM_SSD_CACHE_TP1_SHARE", "0.62"))
        rank_share = tp1_share if is_tp1 else (1.0 - tp1_share)
    else:
        rank_share = 1.0 / tp_size

    if num_engram_layers <= 1:
        layer_share = 1.0
    elif num_engram_layers == 2:
        l1_share = float(os.environ.get("DSV41_ENGRAM_SSD_CACHE_L1_SHARE", "0.75"))
        is_first = (layer_hash_index == 0) if layer_hash_index is not None else (layer_id == 1)
        layer_share = l1_share if is_first else (1.0 - l1_share)
    else:
        layer_share = 1.0 / num_engram_layers

    return max(0, int(total_gb * (1 << 30) * rank_share * layer_share))


class SsdEngramTable:
    """One Engram layer's int4 table on SSD, for the heads this rank owns."""

    def __init__(
        self,
        emb,
        layer_id: int,
        max_tokens: int,
        device: torch.device,
        model_dir: str | None = None,
        layer_hash_index: int | None = None,
        num_engram_layers: int = 2,
    ) -> None:
        if model_dir is None:
            from vllm.config import get_current_vllm_config

            model_dir = get_current_vllm_config().model_config.model
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as fh:
            weight_map = json.load(fh)["weight_map"]
        prefix = f"layers.{layer_id}.engram.embed"
        self.emb = emb
        self.layer_id = layer_id
        self.device = device
        self.dim, self.block = emb.dim, emb.block_size
        self.local_heads = emb.part_n_hash_cols
        self.total_heads = getattr(emb, "n_hash_cols", emb.head_start + self.local_heads)
        io_mode = os.environ.get("DSV41_ENGRAM_SSD_IO", "iouring").strip().lower()
        want_iouring = io_mode == "iouring"
        io_ext = _io_ext() if want_iouring else False
        if want_iouring and io_ext and not io_ext.probe_io_uring():
            logger.warning(
                "Engram layer %d: io_uring_setup blocked (pass --security-opt seccomp=unconfined); "
                "falling back to mmap backend",
                layer_id,
            )
            want_iouring = False
        elif want_iouring and not io_ext:
            want_iouring = False

        self.w = _ShardView(
            os.path.join(model_dir, weight_map[f"{prefix}.weight"]),
            f"{prefix}.weight",
            self.dim // 2,
            use_mmap=not want_iouring,
        )
        self.s = _ShardView(
            os.path.join(model_dir, weight_map[f"{prefix}.scale"]),
            f"{prefix}.scale",
            2 * (self.dim // self.block),
            use_mmap=not want_iouring,
        )
        assert self.w.dtype == "U8" and self.s.dtype == "F16", "DSV41_ENGRAM_SSD serves int4 Engram tables only"
        assert self.w.rows == self.s.rows >= emb.vocab_end_idx, (self.w.rows, emb.vocab_end_idx)

        max_rows = max_tokens * self.local_heads
        pin = {"dtype": torch.uint8, "device": "cpu", "pin_memory": True}
        self.w_host = torch.empty(max_rows, self.w.row_bytes, **pin)
        self.s_host = torch.empty(max_rows, self.s.row_bytes, **pin)
        self.ids_host = torch.empty(max_rows, dtype=torch.int32, device="cpu", pin_memory=True)
        self.w_dev = torch.empty(max_rows, self.w.row_bytes, dtype=torch.uint8, device=device)
        self.s_dev = torch.empty(max_rows, self.s.row_bytes, dtype=torch.uint8, device=device)
        self.ids_dev = torch.empty(max_rows, dtype=torch.int32, device=device)
        self._copied = torch.cuda.Event()
        self._copied.record()
        self.threads = int(os.environ.get("DSV41_ENGRAM_SSD_THREADS", "64"))
        self.min_chunk = int(os.environ.get("DSV41_ENGRAM_SSD_MIN_CHUNK", "32"))
        self.inline_rows = int(os.environ.get("DSV41_ENGRAM_SSD_INLINE_ROWS", "0"))
        self.pf_threads = int(os.environ.get("DSV41_ENGRAM_SSD_PREFETCH_THREADS", str(self.threads)))
        self._pf_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
        self.check = engram_ssd_check_enabled()
        self.model_dir = model_dir

        # DSV41_ENGRAM_SSD_RESIDENT_SCALES=1: this rank's fp16 scales (1/9 of the table) live in
        # host RAM, so a cold row costs one SSD read instead of two.
        self.s_res: torch.Tensor | None = None
        if os.environ.get("DSV41_ENGRAM_SSD_RESIDENT_SCALES", "0") == "1":
            t0 = time.perf_counter()
            self.s_res = self.s.read_range(emb.vocab_start_idx, emb.vocab_end_idx)
            logger.info(
                "Engram layer %d: %.2f GiB of scales resident in host RAM (%.1f s)",
                layer_id,
                self.s_res.nbytes / 2**30,
                time.perf_counter() - t0,
            )

        self._io_handle: int | None = None
        if want_iouring:
            cache_bytes = _compute_cache_bytes(emb, layer_id, layer_hash_index, num_engram_layers)
            qd = int(os.environ.get("DSV41_ENGRAM_SSD_QD", "128"))
            spin_us = int(os.environ.get("DSV41_ENGRAM_SSD_SPIN_US", "40000"))
            is_primary = (emb.head_start == 0) and (
                layer_hash_index == 0 if layer_hash_index is not None else layer_id == 1
            )
            keepalive_ms = int(os.environ.get("DSV41_ENGRAM_SSD_KEEPALIVE_MS", "5")) if is_primary else 0
            use_direct = os.environ.get("DSV41_ENGRAM_SSD_DIRECT", "1") == "1"
            try:
                self._io_handle = io_ext.create_table(
                    self.w.path,
                    self.w.offset,
                    self.w.row_bytes,
                    self.w.rows,
                    self.s.path,
                    self.s.offset,
                    self.s.row_bytes,
                    self.s.rows,
                    self.s_res,
                    emb.head_start,
                    self.local_heads,
                    self.total_heads,
                    emb.vocab_start_idx,
                    emb.vocab_end_idx,
                    cache_bytes,
                    qd,
                    spin_us,
                    keepalive_ms,
                    use_direct,
                )
                st = io_ext.table_stats(self._io_handle)
                logger.info(
                    "Engram layer %d io_uring backend: rows [%d, %d) of %s, %d local heads, "
                    "CLOCK cache %.2f GiB (%.2fM rows = %.1f%%), QD=%d, direct=%d, fixed_buf=%d, "
                    "fixed_files=%d, spin=%d us, keepalive=%d ms",
                    layer_id,
                    emb.vocab_start_idx,
                    emb.vocab_end_idx,
                    os.path.basename(self.w.path),
                    self.local_heads,
                    st["cache_bytes"] / 2**30,
                    st["cache_rows_cap"] / 1e6,
                    100.0 * st["cache_rows_cap"] / max(1, emb.vocab_end_idx - emb.vocab_start_idx),
                    qd,
                    st["direct_io"],
                    st["fixed_buf"],
                    st["fixed_files"],
                    spin_us,
                    keepalive_ms,
                )
            except Exception as e:
                logger.warning(
                    "Engram layer %d: io_uring init failed (%s); falling back to mmap backend",
                    layer_id,
                    e,
                )
                self._io_handle = None
                self.w.ensure_mmap()
                if self.s_res is None:
                    self.s.ensure_mmap()

        if self._io_handle is None:
            self.w.ensure_mmap()
            if self.s_res is None:
                self.s.ensure_mmap()
            _native()  # build now, not on the first request
            logger.info(
                "Engram layer %d mmap backend: rows [%d, %d) of %s, %d local heads, staging %d rows (%.1f MiB pinned)",
                layer_id,
                emb.vocab_start_idx,
                emb.vocab_end_idx,
                os.path.basename(self.w.path),
                self.local_heads,
                max_rows,
                (self.w_host.nbytes + self.s_host.nbytes) / 2**20,
            )

        # CUDA-graph-safe async decode overlap (cuStreamWaitValue32_v2 + direct UVA dequant).
        self.async_decode_enabled = False
        self.async_max_tokens = int(os.environ.get("DSV41_ENGRAM_SSD_ASYNC_MAX_TOKENS", "511"))
        self._ready_flag: torch.Tensor | None = None
        self._done_flag: torch.Tensor | None = None
        self._ready_flag_dev: int = 0
        self._done_flag_dev: int = 0
        self._w_host_uva: torch.Tensor | None = None
        self._s_host_uva: torch.Tensor | None = None
        self._ids_host_uva: torch.Tensor | None = None
        self._async_seq: int | None = None
        self._async_check_hashes: torch.Tensor | None = None
        want_async = (
            os.environ.get("DSV41_ENGRAM_SSD_ASYNC_DECODE", "1") == "1"
            and self._io_handle is not None
            and device.type == "cuda"
            and bool(_cuda_memops())
        )
        if want_async:
            try:
                from vllm.models.deepseek_v41.common.engram import get_accelerator_view_from_cpu_tensor

                with torch.cuda.device(device):
                    self._ready_flag = torch.ones(1, dtype=torch.int32, device="cpu", pin_memory=True)
                    self._done_flag = torch.ones(1, dtype=torch.int32, device="cpu", pin_memory=True)
                    self._ready_flag_dev = host_flag_dev_ptr(self._ready_flag, device)
                    self._done_flag_dev = host_flag_dev_ptr(self._done_flag, device)
                    self._w_host_uva = get_accelerator_view_from_cpu_tensor(self.w_host)
                    self._s_host_uva = get_accelerator_view_from_cpu_tensor(self.s_host)
                    self._ids_host_uva = get_accelerator_view_from_cpu_tensor(self.ids_host)
                self.async_decode_enabled = True
                logger.info(
                    "Engram layer %d: CUDA-graph async decode overlap enabled (max_tokens=%d, UVA direct dequant)",
                    layer_id,
                    self.async_max_tokens,
                )
            except Exception as e:
                logger.warning(
                    "Engram layer %d: async decode init failed (%s); using sync decode staging",
                    layer_id,
                    e,
                )
                self.async_decode_enabled = False

    def io_stats(self) -> dict[str, int] | None:
        if self._io_handle is None:
            return None
        return _io_ext().table_stats(self._io_handle)

    def async_decode_ready(self, num_tokens: int) -> bool:
        return self.async_decode_enabled and 0 < num_tokens <= self.async_max_tokens

    def wait_async_idle(self) -> None:
        """Wait for any in-flight async decode worker AND its GPU UVA consumer to finish."""
        if self._async_seq is not None:
            seq = self._async_seq
            self._async_seq = None
            _io_ext().wait_gather(self._io_handle, seq)
            if self._done_flag is not None:
                _io_ext().wait_flag_eq(self._done_flag, 1, 30000)

    def prepare_dummy_async(self, num_tokens: int) -> None:
        """Prepare neutral dummy UVA buffers & flags before CUDA graph warmup/capture or profiling."""
        self.wait_async_idle()
        if not self.async_decode_ready(num_tokens):
            return
        torch.cuda.current_stream(self.device).synchronize()
        n = num_tokens * self.local_heads
        self.ids_host[:n].fill_(-1)
        self.w_host[:n].fill_(0x88)
        self.s_host[:n].zero_()
        assert self._ready_flag is not None and self._done_flag is not None
        # Keep done_flag=1 so CUDA graph capture (which records writeValue without executing it)
        # never leaves done_flag stuck at 0 between capture sizes.
        _io_ext().set_flag_u32(self._done_flag, 1)
        _io_ext().set_flag_u32(self._ready_flag, 1)

    def start_async(
        self,
        hashes: torch.Tensor,
        hash_seq_flag: torch.Tensor,
        wait_hash_seq: int,
        stream_ptr: int,
        check_hashes: torch.Tensor | None = None,
    ) -> None:
        """Enqueue zero-sync GPU-triggered async gather for a decode or small-batch step."""
        assert self.async_decode_enabled and self._io_handle is not None
        assert self._ready_flag is not None and self._done_flag is not None
        evict_loaded_shards(self.model_dir)
        # TableEngine's 4-slot SPSC ring enqueues without blocking on the prior step's
        # GPU-gated worker (only backpressures if 4 steps are already queued).
        # Reset ready/done on the GPU stream strictly AFTER the previous step's Layer 14 and
        # BEFORE the caller writes hash_seq_flag = wait_hash_seq.
        stream_write_u32(stream_ptr, self._ready_flag_dev, 0)
        stream_write_u32(stream_ptr, self._done_flag_dev, 0)
        self._async_check_hashes = check_hashes
        self._async_seq = _io_ext().start_gather(
            self._io_handle,
            hashes,
            self.w_host,
            self.s_host,
            self.ids_host,
            self._ready_flag,
            hash_seq_flag,
            wait_hash_seq,
        )

    def emit_async_dequant(self, num_tokens: int, staged_rows: torch.Tensor) -> None:
        """Emit cuStreamWaitValue32 + direct UVA int4 dequant + flag resets (graph-capturable)."""
        from vllm.models.deepseek_v41.common.engram import _engram_lookup_int4_kernel
        from vllm.triton_utils import triton

        n = num_tokens * self.local_heads
        out = staged_rows[:num_tokens]
        assert out.is_contiguous() and out.shape[1:] == (self.local_heads, self.dim)
        st = torch.cuda.current_stream(self.device)
        stream_ptr = int(st.cuda_stream)
        stream_wait_u32_eq(stream_ptr, self._ready_flag_dev, 1)
        grid = min(triton.cdiv(n, 16), self.emb._num_sms)
        _engram_lookup_int4_kernel[(grid,)](
            self._w_host_uva,
            self._s_host_uva.view(torch.float16),
            self._ids_host_uva[:n].view(num_tokens, self.local_heads),
            out,
            0,
            n,
            n,
            self.local_heads,
            1,
            HEAD_START=0,
            LOCAL_HEADS=self.local_heads,
            TOTAL_HEADS=self.local_heads,
            DIM=self.dim,
            QUANT_BLOCK=self.block,
            BLOCK_R=16,
            GRID=grid,
        )
        stream_write_u32(stream_ptr, self._ready_flag_dev, 0)
        stream_write_u32(stream_ptr, self._done_flag_dev, 1)
        if (
            self.check
            and self._async_check_hashes is not None
            and not torch.cuda.is_current_stream_capturing()
        ):
            hashes = self._async_check_hashes
            self._async_check_hashes = None
            st.synchronize()
            rows, owned = self._rows_owned_from_hashes(hashes)
            self._check(rows, owned, out)

    def _rows_owned_from_hashes(self, hashes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.emb
        local = hashes[:, emb.head_start : emb.head_start + self.local_heads].to(torch.int64)
        if (pad := self.local_heads - local.shape[1]) > 0:
            local = torch.nn.functional.pad(local, (0, pad), value=-1)
        rows = local.reshape(-1)
        owned = (rows >= emb.vocab_start_idx) & (rows < emb.vocab_end_idx)
        return rows, owned
    def _scale_ids(self, idx: torch.Tensor) -> torch.Tensor:
        """Table row ids -> rows of the scale source: the file (global ids) or s_res (local)."""
        if self.s_res is None:
            return idx
        return (idx - self.emb.vocab_start_idx).clamp_(min=0)

    @property
    def _scale_table(self) -> torch.Tensor:
        return self.s.table if self.s_res is None else self.s_res

    def _submit(self, idx: torch.Tensor, n: int) -> list:
        """Legacy mmap gather path."""
        sidx, stab = self._scale_ids(idx), self._scale_table
        if _native():
            pool = _native_pool("step", self.threads)
            job = _native().start(
                pool,
                self.w.table,
                idx,
                self.w_host,
                stab,
                sidx,
                self.s_host,
                _native_block(n, self.threads),
                False,
            )
            return [_NativeJob(pool, job)]
        if n <= self.inline_rows:
            torch.index_select(self.w.table, 0, idx, out=self.w_host[:n])
            torch.index_select(stab, 0, sidx, out=self.s_host[:n])
            return []
        chunk = max(self.min_chunk, -(-n // self.threads))

        def work(lo: int) -> None:
            hi = min(lo + chunk, n)
            torch.index_select(self.w.table, 0, idx[lo:hi], out=self.w_host[lo:hi])
            torch.index_select(stab, 0, sidx[lo:hi], out=self.s_host[lo:hi])

        return [_pool(self.threads).submit(work, lo) for lo in range(0, n, chunk)]

    def prefetch(self, hashes: torch.Tensor) -> int:
        """Warm the cache with rows a later prefill chunk will read (hashes: [T, n_hash_cols]
        int32 CPU). Returns the owned rows submitted."""
        if self._io_handle is not None:
            if hashes.shape[0] == 0:
                return 0
            return int(_io_ext().start_prefetch(self._io_handle, hashes))

        emb = self.emb
        local = hashes[:, emb.head_start : emb.head_start + self.local_heads].reshape(-1)
        idx = local[(local >= emb.vocab_start_idx) & (local < emb.vocab_end_idx)].to(torch.int64)
        n = idx.numel()
        if n == 0:
            return 0
        if self._pf_scratch is None or self._pf_scratch[0].shape[0] < n:
            self._pf_scratch = (
                torch.empty(n, self.w.row_bytes, dtype=torch.uint8, device="cpu"),
                torch.empty(n, self.s.row_bytes, dtype=torch.uint8, device="cpu"),
            )
        w_out, s_out = self._pf_scratch
        scales = self.s_res is None
        if _native():
            pool = _native_pool("prefetch", self.pf_threads)
            block = _native_block(n, self.pf_threads)
            if scales:
                _native().start(pool, self.w.table, idx, w_out, self.s.table, idx, s_out, block, True)
            else:
                _native().start(pool, self.w.table, idx, w_out, None, None, None, block, True)
            return n
        chunk = max(self.min_chunk, -(-n // self.pf_threads))

        def work(lo: int) -> None:
            hi = min(lo + chunk, n)
            torch.index_select(self.w.table, 0, idx[lo:hi], out=w_out[lo:hi])
            if scales:
                torch.index_select(self.s.table, 0, idx[lo:hi], out=s_out[lo:hi])

        pool = _prefetch_pool(self.pf_threads)
        for lo in range(0, n, chunk):
            pool.submit(work, lo)
        return n

    def start(self, hashes: torch.Tensor, lazy: bool = False) -> list | None:
        """hashes: [T, n_hash_cols] int32 CPU (this layer). Starts the row gather; finish()
        completes it. Layers start before any finishes, so their reads overlap; lazy=True
        leaves the reads to begin() (or finish())."""
        t = hashes.shape[0]
        n = t * self.local_heads
        if n == 0:
            return None
        evict_loaded_shards(self.model_dir)
        # Host staging is reused every step: any prior async UVA read or H2D copy must be done.
        self.wait_async_idle()
        self._copied.synchronize()
        if self._io_handle is not None:
            seq = (
                None
                if lazy
                else _io_ext().start_gather(
                    self._io_handle, hashes, self.w_host, self.s_host, self.ids_host
                )
            )
            return ["io", t, n, hashes, seq]

        emb = self.emb
        local = hashes[:, emb.head_start : emb.head_start + self.local_heads].to(torch.int64)
        if (pad := self.local_heads - local.shape[1]) > 0:
            local = torch.nn.functional.pad(local, (0, pad), value=-1)
        rows = local.reshape(-1)
        owned = (rows >= emb.vocab_start_idx) & (rows < emb.vocab_end_idx)
        idx = torch.where(owned, rows, 0)  # file rows are global ids
        return ["mmap", t, n, rows, owned, idx, None if lazy else self._submit(idx, n)]

    def begin(self, state: list | None) -> None:
        """Submit a lazy start()'s reads (no-op once submitted)."""
        if state is None:
            return
        if state[0] == "io":
            if state[4] is None:
                state[4] = _io_ext().start_gather(
                    self._io_handle, state[3], self.w_host, self.s_host, self.ids_host
                )
        else:
            if state[6] is None:
                state[6] = self._submit(state[5], state[2])

    def finish(self, state: list | None, staged_rows: torch.Tensor) -> None:
        """Fills staged_rows[:T] on the current stream with exactly what the stock lookup writes."""
        from vllm.models.deepseek_v41.common.engram import _engram_lookup_int4_kernel
        from vllm.triton_utils import triton

        if state is None:
            return
        self.begin(state)
        if state[0] == "io":
            _, t, n, hashes, seq = state
            _io_ext().wait_gather(self._io_handle, seq)
            ids = self.ids_host[:n]
        else:
            _, t, n, rows, owned, _, futs = state
            for fut in futs:
                fut.result()
            ids = self.ids_host[:n]
            torch.where(
                owned,
                torch.arange(n, dtype=torch.int32, device="cpu"),
                torch.full((), -1, dtype=torch.int32, device="cpu"),
                out=ids,
            )

        self.w_dev[:n].copy_(self.w_host[:n], non_blocking=True)
        self.s_dev[:n].copy_(self.s_host[:n], non_blocking=True)
        self.ids_dev[:n].copy_(ids, non_blocking=True)
        self._copied.record()
        out = staged_rows[:t]
        assert out.is_contiguous() and out.shape[1:] == (self.local_heads, self.dim)
        grid = min(triton.cdiv(n, 16), self.emb._num_sms)
        _engram_lookup_int4_kernel[(grid,)](
            self.w_dev,
            self.s_dev.view(torch.float16),
            self.ids_dev[:n].view(t, self.local_heads),
            out,
            0,
            n,
            n,
            self.local_heads,
            1,
            HEAD_START=0,
            LOCAL_HEADS=self.local_heads,
            TOTAL_HEADS=self.local_heads,
            DIM=self.dim,
            QUANT_BLOCK=self.block,
            BLOCK_R=16,
            GRID=grid,
        )
        if self.check:
            if state[0] == "io":
                rows, owned = self._rows_owned_from_hashes(hashes)
            self._check(rows, owned, out)

    def finish_packed_n133(
        self, state: list | None, staged_rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Pack [w_host (n*12*128 B), s_host (n*12*16 B)] directly into staged_rows[:t] for
        diffbot's n133 packed int4 P2P exchange (skips Triton dequant + cuts TP transfer 3.56x).
        Returns (rows, owned) for post-exchange verification when check mode is on."""
        if state is None:
            return None
        self.begin(state)
        if state[0] == "io":
            _, t, n, hashes, seq = state
            _io_ext().wait_gather(self._io_handle, seq)
        else:
            _, t, n, rows, owned, _, futs = state
            for fut in futs:
                fut.result()
            if not bool(owned.all()):
                dead = ~owned
                self.w_host[:n][dead] = 0x88
                self.s_host[:n][dead] = 0

        w_bytes = n * self.w.row_bytes
        s_bytes = n * self.s.row_bytes
        dest = staged_rows[:t].view(torch.uint8).flatten()
        assert dest.numel() >= w_bytes + s_bytes, (dest.numel(), w_bytes + s_bytes)
        dest[:w_bytes].copy_(self.w_host[:n].reshape(-1), non_blocking=True)
        dest[w_bytes : w_bytes + s_bytes].copy_(self.s_host[:n].reshape(-1), non_blocking=True)
        self._copied.record()
        if self.check:
            if state[0] == "io":
                rows, owned = self._rows_owned_from_hashes(hashes)
            return rows, owned
        return None

    def prestage(self, hashes: torch.Tensor, staged_rows: torch.Tensor) -> None:
        self.finish(self.start(hashes), staged_rows)

    def _check(self, rows: torch.Tensor, owned: torch.Tensor, out: torch.Tensor, sample: int = 64) -> None:
        """Re-read a sample of rows with pread, dequantize on the CPU, compare bit for bit."""
        n = rows.numel()
        pick = torch.randperm(n, device="cpu")[:sample]
        got = out.reshape(n, self.dim)[pick.to(out.device)].cpu()
        file_rows = [int(r) for r in rows[pick]]
        safe = [r if o else 0 for r, o in zip(file_rows, owned[pick].tolist())]
        packed = self.w.pread_rows(safe).to(torch.int32)
        nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(len(safe), self.dim)
        scale = self.s.pread_rows(safe).view(torch.float16).to(torch.float32)
        ref = ((nib - 8).to(torch.float32) * scale.repeat_interleave(self.block, dim=1)).to(torch.bfloat16)
        ref[~owned[pick]] = 0
        if not torch.equal(got.view(torch.int16), ref.view(torch.int16)):
            bad = int((got.view(torch.int16) != ref.view(torch.int16)).any(dim=1).sum())
            raise RuntimeError(f"engram SSD check: {bad} of {len(safe)} sampled rows differ from the shard bytes")
