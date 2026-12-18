"""Runtime import hook for DSV41_ENGRAM_SSD=1 on DeepSeek-V4.1-Flash-1214.

Loaded via zz_engram_ssd.pth (matching diffbot's n40/n82/n197 convention) so
stock recipe/serve/serve.sh and recipe/serve/release.env run unmodified without
forking vLLM files or colliding with release.env's model_state_skip.py mount.
"""
from __future__ import annotations

import __future__
import importlib.abc
import inspect
import os
import statistics as _st
import sys
import textwrap
import time
import typing
from itertools import islice


def _say(msg: str) -> None:
    print(f"[engram-ssd] pid {os.getpid()} {msg}", file=sys.stderr, flush=True)


def _patch_engram(m) -> None:
    import torch
    import engram_ssd

    if os.environ.get("DSV41_ENGRAM_INT4", "0") != "1":
        raise RuntimeError(
            "DSV41_ENGRAM_SSD=1 serves int4 Engram tables only: set DSV41_ENGRAM_INT4=1"
        )
    sys.modules.setdefault("vllm.models.deepseek_v41.common.engram_ssd", engram_ssd)
    engram_ssd.install_loader_skip()

    # 1. ParallelEngramEmbedding: skip pinned host allocation & fail closed on direct lookup.
    P = m.ParallelEngramEmbedding
    orig_p_init = P.__init__
    p_sig = inspect.signature(orig_p_init)

    def _p_init(self, *args, **kwargs):
        bound = p_sig.bind(self, *args, **kwargs)
        bound.arguments["cpu_offload"] = False
        bound.arguments["dp_shared_memory"] = False
        bound.arguments["use_thp"] = False
        return orig_p_init(*bound.args, **bound.kwargs)

    def _allocate_weights(self):
        return (
            torch.zeros(1, self.dim // 2, dtype=torch.uint8),
            torch.zeros(1, self.dim // self.block_size, dtype=torch.float16),
        )

    orig_lookup = P.lookup

    def _lookup(self, indices, out, background=False):
        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        raise RuntimeError(
            "Engram lookup reached with DSV41_ENGRAM_SSD=1: rows must come from engram_prestage"
        )

    P.__init__ = _p_init
    P._allocate_weights = _allocate_weights
    P.lookup = _lookup

    # 2. Engram: attach SsdEngramTable, prestage helpers, and deferred-wait hook.
    E = m.Engram
    E._pending = None
    orig_e_init = E.__init__
    e_sig = inspect.signature(orig_e_init)

    def _e_init(self, *args, **kwargs):
        orig_e_init(self, *args, **kwargs)
        bound = e_sig.bind(self, *args, **kwargs)
        layout = bound.arguments["layout"]
        layer_hash_index = bound.arguments["layer_hash_index"]
        self._pending = None
        self.ssd_table = engram_ssd.SsdEngramTable(
            self.embed_tokens,
            layout.layer_ids[layer_hash_index],
            self.staged_rows.shape[0],
            self.staged_rows.device,
            layer_hash_index=layer_hash_index,
            num_engram_layers=len(layout.layer_ids),
        )
    def prestage_start(self, hash_ids, lazy: bool = False):
        assert self.ssd_table is not None
        return self.ssd_table.start(hash_ids, lazy)

    def prestage_begin(self, state) -> None:
        assert self.ssd_table is not None
        self.ssd_table.begin(state)

    def prestage_finish(self, state) -> None:
        assert self.ssd_table is not None
        self.ssd_table.finish(state, self.staged_rows)

    def prestage_defer(self, state, then) -> None:
        if self._pending is not None:
            raise RuntimeError(
                "engram prestage: the previous step's deferred rows were never staged"
            )
        self._pending = (state, then)

    def _finish_deferred(self) -> None:
        state, then = self._pending
        self._pending = None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("engram prestage: deferred rows reached a CUDA graph capture")
        t0 = time.perf_counter()
        self.prestage_finish(state)
        then(time.perf_counter() - t0)

    def prestage_prefetch(self, hash_ids) -> int:
        assert self.ssd_table is not None
        return self.ssd_table.prefetch(hash_ids)

    orig_ready_rows = E._ready_rows

    def _ready_rows(self, num_tokens: int):
        if self._pending is not None:
            self._finish_deferred()
        return orig_ready_rows(self, num_tokens)

    E.__init__ = _e_init
    E.prestage_start = prestage_start
    E.prestage_begin = prestage_begin
    E.prestage_finish = prestage_finish
    E.prestage_defer = prestage_defer
    E._finish_deferred = _finish_deferred
    E.prestage_prefetch = prestage_prefetch
    E._ready_rows = _ready_rows
    _say("patched common.engram (loader skip + SsdEngramTable)")


class _PrestageStats:
    """Per-step Engram prestage timing, logged every DSV41_ENGRAM_SSD_LOG_EVERY steps."""

    def __init__(self, logger) -> None:
        self._logger = logger
        self.every = int(os.environ.get("DSV41_ENGRAM_SSD_LOG_EVERY", "500"))
        self.rows: list[tuple[int, float, float, int]] = []
        self.waits: dict[int, list[float]] = {}
        self.checked = 0
        self.cpu_hashed_steps = 0
        self._last_io: dict[int, dict[str, int]] = {}

    def wait(self, layer: int, seconds: float) -> None:
        self.waits.setdefault(layer, []).append(seconds)

    def record(
        self,
        tokens: int,
        hash_s: float,
        stage_s: float,
        prefetched: int = 0,
        engrams: list | None = None,
        cpu_hashed: bool = False,
    ) -> None:
        self.rows.append((tokens, hash_s, stage_s, prefetched))
        if cpu_hashed:
            self.cpu_hashed_steps += 1
        if len(self.rows) < self.every:
            return

        def q(vals: list[float], p: float) -> float:
            vals = sorted(vals)
            return 1e3 * vals[min(len(vals) - 1, int(p * len(vals)))]

        def ms(i: int, p: float) -> float:
            return q([r[i] for r in self.rows], p)

        waits = "".join(
            f", layer {layer} deferred wait p50 {q(v, .5):.2f} max {q(v, 1):.2f} ms ({len(v)} steps)"
            for layer, v in sorted(self.waits.items())
        )
        io_parts = []
        if engrams:
            for e in engrams:
                st = e.ssd_table.io_stats()
                if st is None:
                    continue
                lid = e.ssd_table.layer_id
                prev = self._last_io.get(lid, {})
                dh = st["hits"] - prev.get("hits", 0)
                dm = st["misses"] - prev.get("misses", 0)
                dd = st["dedup_hits"] - prev.get("dedup_hits", 0)
                dio = st["io_reads"] - prev.get("io_reads", 0)
                dpf = st["pf_reads"] - prev.get("pf_reads", 0)
                dpre = st["pf_preempted"] - prev.get("pf_preempted", 0)
                dmb = (st["io_bytes"] - prev.get("io_bytes", 0)) / (1 << 20)
                self._last_io[lid] = st
                tot = dh + dm
                hit_pct = (100.0 * dh / tot) if tot else 0.0
                fill_pct = (
                    100.0 * st["cache_rows_used"] / st["cache_rows_cap"]
                    if st["cache_rows_cap"] > 0
                    else 0.0
                )
                io_parts.append(
                    f"L{lid}[hit={hit_pct:.1f}% dedup={dd} io={dio} pf={dpf}(pre={dpre}) "
                    f"read={dmb:.1f}MiB fill={fill_pct:.1f}%]"
                )
        io_str = (" | " + " ".join(io_parts)) if io_parts else ""
        self._logger.info(
            "engram prestage %d steps (cpu_hash=%d), mean tokens %.1f: hash+sync p50 %.2f p99 %.2f ms, "
            "row gather+stage p50 %.2f p99 %.2f ms, prefetched tokens %d, hash checks %d%s%s",
            len(self.rows),
            self.cpu_hashed_steps,
            _st.mean(r[0] for r in self.rows),
            ms(1, 0.5),
            ms(1, 0.99),
            ms(2, 0.5),
            ms(2, 0.99),
            sum(r[3] for r in self.rows),
            self.checked,
            waits,
            io_str,
        )
        self.rows.clear()
        self.waits.clear()
        self.cpu_hashed_steps = 0

def _patch_model(m) -> None:
    import torch
    import engram_ssd
    from vllm.models.deepseek_v41.common.engram import DEAD_ID

    m.DEAD_ID = DEAD_ID
    m.engram_ssd_enabled = engram_ssd.engram_ssd_enabled
    m.engram_ssd_check_enabled = engram_ssd.engram_ssd_check_enabled

    C = m.DeepseekV4Model
    orig_init = C.__init__
    init_sig = inspect.signature(orig_init)

    def _m_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        bound = init_sig.bind(self, *args, **kwargs)
        vllm_config = bound.arguments["vllm_config"]
        self.engram_prestage_enabled = (
            engram_ssd.engram_ssd_enabled() and self.engram_hash is not None
        )
        self.prestaged_hashes = None
        self.prestaged_tokens = -1
        if self.engram_prestage_enabled:
            assert self.engram_hash is not None
            if self.engram_hash.use_slot_cache:
                raise RuntimeError(
                    "DSV41_ENGRAM_SSD=1 needs the V2 model runner "
                    "(the V1 slot cache is written inside the forward)"
                )
            from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

            dev = self.engram_hash.multipliers.device
            n_layers, max_ngram = self.engram_hash.multipliers.shape
            n_heads = self.engram_hash.primes.shape[-1]
            n_hash_cols = (max_ngram - 1) * n_heads
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.prestaged_hashes = torch.full(
                (max_tokens, n_layers, n_hash_cols),
                DEAD_ID,
                dtype=torch.int32,
                device=dev,
            )
            self._hashes_cpu_buf = torch.empty(
                (max_tokens, n_layers, n_hash_cols),
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            self._pf_hashes_cpu_buf: torch.Tensor | None = None
            self._cpu_token_map = (
                self.engram_hash.token_map.detach().to("cpu", dtype=torch.int32).contiguous()
            )
            self._cpu_multipliers = (
                self.engram_hash.multipliers.detach().to("cpu", dtype=torch.int64).contiguous()
            )
            self._cpu_primes = (
                self.engram_hash.primes.detach().to("cpu", dtype=torch.int64).contiguous()
            )
            self._cpu_offsets = (
                self.engram_hash.offsets.detach().to("cpu", dtype=torch.int64).contiguous()
            )
            self._cpu_pad_id = int(self.engram_hash.pad_id)
            self._cpu_dead_id = int(DEAD_ID)
            self._cpu_image_sentinel_id = int(IMAGE_SENTINEL_BASE_ID)
            self._cpu_hash_enabled = (
                os.environ.get("DSV41_ENGRAM_SSD_CPU_HASH", "1") == "1"
                and engram_ssd.cpu_hash_available()
            )
            self._prestage_dummy_block_table = torch.zeros(
                (1, 1), dtype=torch.int32, device=dev
            )
            self._prestage_dummy_slot_mapping = torch.zeros(
                (1,), dtype=torch.int64, device=dev
            )
            self._prestage_stats = _PrestageStats(m.logger)
            self._defer_min_tokens = None
            if os.environ.get("DSV41_ENGRAM_SSD_DEFER", "0") == "1":
                graph_max = vllm_config.compilation_config.max_cudagraph_capture_size or 0
                self._defer_min_tokens = max(
                    int(os.environ.get("DSV41_ENGRAM_SSD_DEFER_MIN_TOKENS", "512")),
                    graph_max + 1,
                )
            self._prefetch_l1_only = (
                os.environ.get("DSV41_ENGRAM_SSD_PREFETCH_L1_ONLY", "1") == "1"
            )

    def cpu_hash_spans(
        self,
        spans: list[tuple[torch.Tensor, int, int]],
        out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total = sum(length for _, _, length in spans)
        n_layers, n_hash_cols = self.prestaged_hashes.shape[1], self.prestaged_hashes.shape[2]
        if out_buf is None or out_buf.shape[0] < total:
            out_buf = torch.empty((total, n_layers, n_hash_cols), dtype=torch.int32, device="cpu")
        arrays = [arr for arr, _, _ in spans]
        starts = [start for _, start, _ in spans]
        lengths = [length for _, _, length in spans]
        engram_ssd.hash_spans_cpu(
            arrays,
            starts,
            lengths,
            self._cpu_token_map,
            self._cpu_multipliers,
            self._cpu_primes,
            self._cpu_offsets,
            self._cpu_pad_id,
            self._cpu_dead_id,
            self._cpu_image_sentinel_id,
            out_buf,
        )
        return out_buf[:total]

    def engram_prestage(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        lookback_token_ids: torch.Tensor,
        prefetch: tuple[torch.Tensor, ...] | list[tuple[torch.Tensor, int, int]] | None = None,
        cpu_step_spans: list[tuple[torch.Tensor, int, int]] | None = None,
    ) -> None:
        assert self.engram_hash is not None and self.prestaged_hashes is not None
        num_tokens = input_ids.shape[0]
        if num_tokens > self.prestaged_hashes.shape[0]:
            raise RuntimeError(
                f"engram prestage: {num_tokens} tokens exceed the hash buffer "
                f"({self.prestaged_hashes.shape[0]})"
            )
        if not self.engram_hash.ensure_cache():
            self.engram_prestage_dummy(num_tokens)
            return
        check = engram_ssd.engram_ssd_check_enabled()
        t0 = time.perf_counter()
        cpu_hashed = False
        if cpu_step_spans is not None and self._cpu_hash_enabled:
            hashes_cpu = self.cpu_hash_spans(cpu_step_spans, self._hashes_cpu_buf)
            cpu_hashed = True
            if check:
                self.prestaged_hashes[:num_tokens].copy_(hashes_cpu)
        else:
            hashes = self.engram_hash(
                input_ids,
                positions,
                query_start_loc,
                m.image_sentinel_mask(input_ids),
                lookback_token_ids,
                m.image_sentinel_mask(lookback_token_ids),
                self._prestage_dummy_slot_mapping,
                self._prestage_dummy_block_table,
            )
            if check:
                self.prestaged_hashes[:num_tokens].copy_(hashes)
            hashes_cpu = self._hashes_cpu_buf[:num_tokens]
            hashes_cpu.copy_(hashes, non_blocking=False)
        t1 = time.perf_counter()
        engrams = [
            layer.engram
            for layer in islice(self.layers, self.start_layer, self.end_layer)
            if getattr(layer, "engram", None) is not None
        ]
        if any(e._pending is not None for e in engrams):
            raise RuntimeError(
                "engram prestage: the previous step's deferred rows were never staged"
            )
        defer = self._defer_min_tokens is not None and num_tokens >= self._defer_min_tokens
        states = [
            e.prestage_start(hashes_cpu[:, e.layer_hash_index], lazy=defer and i > 0)
            for i, e in enumerate(engrams)
        ]
        p_hashes = None
        if prefetch is not None:
            if isinstance(prefetch, list):
                pf_total = sum(length for _, _, length in prefetch)
                if self._pf_hashes_cpu_buf is None or self._pf_hashes_cpu_buf.shape[0] < pf_total:
                    self._pf_hashes_cpu_buf = torch.empty(
                        (pf_total, self.prestaged_hashes.shape[1], self.prestaged_hashes.shape[2]),
                        dtype=torch.int32,
                        device="cpu",
                    )
                p_hashes = self.cpu_hash_spans(prefetch, self._pf_hashes_cpu_buf)
            else:
                p_ids, p_positions, p_query_start_loc, p_lookback = prefetch
                p_hashes = self.engram_hash(
                    p_ids,
                    p_positions,
                    p_query_start_loc,
                    m.image_sentinel_mask(p_ids),
                    p_lookback,
                    m.image_sentinel_mask(p_lookback),
                    self._prestage_dummy_slot_mapping,
                    self._prestage_dummy_block_table,
                ).cpu()
        prefetched = 0 if p_hashes is None else p_hashes.shape[0]

        def submit_prefetch() -> None:
            if p_hashes is not None:
                targets = engrams[:1] if self._prefetch_l1_only else engrams
                for e in targets:
                    e.prestage_prefetch(p_hashes[:, e.layer_hash_index])
        if defer:
            stats = self._prestage_stats

            def staged(i: int):
                def then(wait_s: float) -> None:
                    stats.wait(engrams[i].ssd_table.layer_id, wait_s)
                    if i + 1 < len(engrams):
                        engrams[i + 1].prestage_begin(states[i + 1])
                    else:
                        submit_prefetch()

                return then

            for i, (e, state) in enumerate(zip(engrams, states)):
                e.prestage_defer(state, staged(i))
            t2 = time.perf_counter()
        else:
            for engram, state in zip(engrams, states):
                engram.prestage_finish(state)
            t2 = time.perf_counter()
            submit_prefetch()
        self.prestaged_tokens = num_tokens
        self._prestage_stats.record(
            num_tokens, t1 - t0, t2 - t1, prefetched, engrams=engrams, cpu_hashed=cpu_hashed
        )
    def engram_prestage_dummy(self, num_tokens: int) -> None:
        assert self.prestaged_hashes is not None
        self.prestaged_hashes[:num_tokens].fill_(DEAD_ID)
        self.prestaged_tokens = num_tokens

    def _check_engram_prestage(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None,
        prestaged: torch.Tensor,
    ) -> None:
        assert self.engram_hash is not None and self.engram_swa_prefix is not None
        if lookback_token_ids is None:
            raise RuntimeError("engram prestage check needs lookback_token_ids")
        attn_metadata = m.get_forward_context().attn_metadata
        if isinstance(attn_metadata, list):
            attn_metadata = attn_metadata[m.dbo_current_ubatch_id()]
        swa_metadata = typing.cast(
            "m.DeepseekSparseSWAMetadata", attn_metadata[self.engram_swa_prefix]
        )
        ref = self.engram_hash(
            input_ids,
            positions,
            swa_metadata.query_start_loc,
            m.image_sentinel_mask(input_ids),
            lookback_token_ids,
            m.image_sentinel_mask(lookback_token_ids),
            swa_metadata.slot_mapping,
            swa_metadata.block_table,
        )
        if not torch.equal(ref, prestaged):
            bad = int((ref != prestaged).any(dim=-1).any(dim=-1).sum())
            raise RuntimeError(
                f"engram prestage hash parity failed: {bad} of "
                f"{input_ids.shape[0]} tokens differ"
            )
        self._prestage_stats.checked += 1

    # Patch DeepseekV4Model.forward to consume prestaged hashes & skip in-forward lookup.
    src = textwrap.dedent(inspect.getsource(C.forward))
    anchor = (
        "    if (\n"
        "        self.engram_hash is not None\n"
        "        and input_ids is not None\n"
        "        and is_forward_context_available()\n"
        "    ):"
    )
    replacement = (
        "    if (\n"
        "        self.engram_prestage_enabled\n"
        "        and input_ids is not None\n"
        "        and is_forward_context_available()\n"
        "    ):\n"
        "        assert self.engram_hash is not None and self.prestaged_hashes is not None\n"
        "        if self.engram_hash.ensure_cache():\n"
        "            num_tokens = input_ids.shape[0]\n"
        "            if self.prestaged_tokens != num_tokens:\n"
        "                raise RuntimeError(\n"
        "                    f'engram prestage covered {self.prestaged_tokens} tokens '\n"
        "                    f'but the forward has {num_tokens}'\n"
        "                )\n"
        "            engram_hashes = self.prestaged_hashes[:num_tokens]\n"
        "            engram_mask = ~image_sentinel_mask(input_ids)\n"
        "            if (\n"
        "                engram_ssd_check_enabled()\n"
        "                and not torch.cuda.is_current_stream_capturing()\n"
        "            ):\n"
        "                self._check_engram_prestage(\n"
        "                    input_ids, positions, lookback_token_ids, engram_hashes\n"
        "                )\n"
        "    elif (\n"
        "        self.engram_hash is not None\n"
        "        and input_ids is not None\n"
        "        and is_forward_context_available()\n"
        "    ):"
    )
    if src.count(anchor) != 1:
        raise RuntimeError(
            f"engram-ssd: DeepseekV4Model.forward anchor found {src.count(anchor)} times, expected 1"
        )
    patched = src.replace(anchor, replacement, 1)
    ns: dict[str, typing.Any] = {}
    exec(
        compile(
            patched,
            f"{m.__file__}<engram_ssd>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        m.__dict__,
        ns,
    )

    C.__init__ = _m_init
    C.cpu_hash_spans = cpu_hash_spans
    C.engram_prestage = engram_prestage
    C.engram_prestage_dummy = engram_prestage_dummy
    C._check_engram_prestage = _check_engram_prestage
    C.forward = ns["forward"]
    _say("patched nvidia.model (prestage + forward branch)")


def _patch_model_state(m) -> None:
    import numpy as np
    import torch

    C = m.DeepseekV41ModelState
    orig_add_request = C.add_request
    orig_remove_request = C.remove_request
    orig_prepare_inputs = C.prepare_inputs
    orig_prepare_dummy = C.prepare_dummy_inputs

    def add_request(self, req_index: int, new_req_data) -> None:
        orig_add_request(self, req_index, new_req_data)
        ptoks = getattr(new_req_data, "prefill_token_ids", None)
        if ptoks is not None:
            bufs = self.__dict__.setdefault("_engram_prompt_tokens", {})
            req_map = self.__dict__.setdefault("_engram_req_id_to_idx", {})
            bufs[req_index] = torch.as_tensor(ptoks, dtype=torch.int32).contiguous()
            req_id = getattr(new_req_data, "req_id", None)
            if req_id is not None:
                req_map[req_id] = req_index

    def remove_request(self, req_id: str, *args, **kwargs):
        req_map = self.__dict__.get("_engram_req_id_to_idx")
        if req_map is not None:
            idx = req_map.pop(req_id, None)
            if idx is not None:
                bufs = self.__dict__.get("_engram_prompt_tokens")
                if bufs is not None:
                    bufs.pop(idx, None)
        return orig_remove_request(self, req_id, *args, **kwargs)

    def _engram_prestage_model(self):
        cached = self.__dict__.get("_prestage_model", False)
        if cached is not False:
            return cached
        obj, found = self.model, None
        for _ in range(4):
            if getattr(obj, "engram_prestage_enabled", False):
                found = obj
                break
            nxt = getattr(obj, "language_model", None)
            if nxt is None:
                nxt = getattr(obj, "model", None)
            if nxt is None or nxt is obj:
                break
            obj = nxt
        if found is None and os.environ.get("DSV41_ENGRAM_SSD", "0") == "1":
            raise RuntimeError(
                "DSV41_ENGRAM_SSD=1 but no engram-bearing model was found behind "
                f"{type(self.model).__name__}; the prestage hook would never run"
            )
        self._prestage_model = found
        return found

    def _engram_hash_inputs(self, spans, input_batch, req_states, window):
        lengths = np.array([b - a for _, a, b in spans], dtype=np.int64)
        rows = np.repeat(np.array([r for r, _, _ in spans], dtype=np.int64), lengths)
        cols = np.concatenate([np.arange(a, b, dtype=np.int64) for _, a, b in spans])
        query_start_loc = np.zeros(len(spans) + 1, dtype=np.int32)
        query_start_loc[1:] = np.cumsum(lengths)
        depth = window.shape[1]
        back = np.array(
            [[a - 1 - c for c in range(depth)] for _, a, _ in spans], dtype=np.int64
        )
        back_rows = np.repeat(
            np.array([[r] for r, _, _ in spans], dtype=np.int64), depth, axis=1
        )
        tokens = req_states.all_token_ids.gpu
        dev = window.device
        rows_t, cols_t = torch.from_numpy(rows).to(dev), torch.from_numpy(cols).to(dev)
        back_t = torch.from_numpy(back).to(dev)
        lookback = torch.where(
            back_t >= 0,
            tokens[torch.from_numpy(back_rows).to(dev), back_t.clamp(min=0)],
            torch.full((), -1, dtype=tokens.dtype, device=dev),
        ).to(window.dtype)
        return (
            tokens[rows_t, cols_t].to(input_batch.input_ids.dtype),
            cols_t.to(input_batch.positions.dtype),
            torch.from_numpy(query_start_loc).to(dev),
            lookback,
        )

    def _engram_cpu_step_spans(self, inner, input_batch):
        if not getattr(inner, "_cpu_hash_enabled", False):
            return None
        if (
            not input_batch.has_prefill
            or input_batch.num_reqs <= 0
            or input_batch.num_draft_tokens != 0
            or input_batch.num_tokens != input_batch.num_tokens_after_padding
        ):
            return None
        bufs = self.__dict__.get("_engram_prompt_tokens")
        if not bufs:
            return None
        qsl = input_batch.query_start_loc_np
        spans: list[tuple[torch.Tensor, int, int]] = []
        total = 0
        for i in range(input_batch.num_reqs):
            if not input_batch.is_prefilling_np[i]:
                return None
            a = int(input_batch.num_computed_prefill_tokens_np[i])
            n = int(input_batch.num_scheduled_tokens[i])
            if (
                int(input_batch.num_computed_tokens_np[i]) != a
                or int(qsl[i + 1] - qsl[i]) != n
                or a + n > int(input_batch.prefill_len_np[i])
            ):
                return None
            req_idx = int(input_batch.idx_mapping_np[i])
            arr = bufs.get(req_idx)
            if arr is None or a + n > arr.shape[0]:
                return None
            spans.append((arr, a, n))
            total += n
        if total != input_batch.num_tokens:
            return None
        return spans

    def _engram_prefetch_inputs(self, inner, input_batch, req_states, window):
        budget = self.__dict__.get("_engram_prefetch_budget")
        if budget is None:
            budget = int(os.environ.get("DSV41_ENGRAM_SSD_PREFETCH", "0"))
            self._engram_prefetch_budget = budget
            self._engram_prefetched = {}
        if budget <= 0 or not input_batch.has_prefill:
            self._engram_prefetched = {}
            return None
        done, spans, left, live = self._engram_prefetched, [], budget, {}
        for i in range(input_batch.num_reqs):
            if not input_batch.is_prefilling_np[i]:
                continue
            req_id = input_batch.req_ids[i]
            after = int(input_batch.num_computed_prefill_tokens_np[i]) + int(
                input_batch.num_scheduled_tokens[i]
            )
            start = max(after, done.get(req_id, 0))
            stop = min(int(input_batch.prefill_len_np[i]), after + budget, start + left)
            if stop > start:
                spans.append((int(input_batch.idx_mapping_np[i]), start, stop))
                left -= stop - start
            live[req_id] = max(stop, done.get(req_id, 0))
        self._engram_prefetched = live
        if not spans:
            return None
        if getattr(inner, "_cpu_hash_enabled", False):
            bufs = self.__dict__.get("_engram_prompt_tokens")
            if bufs:
                cpu_spans: list[tuple[torch.Tensor, int, int]] = []
                ok = True
                for req_idx, start, stop in spans:
                    arr = bufs.get(req_idx)
                    if arr is None or stop > arr.shape[0]:
                        ok = False
                        break
                    cpu_spans.append((arr, start, stop - start))
                if ok:
                    return cpu_spans
        return self._engram_hash_inputs(spans, input_batch, req_states, window)

    def _check_engram_prefetch(self, inner, input_batch, req_states, window) -> None:
        from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask

        qsl = input_batch.query_start_loc_np
        bufs = self.__dict__.get("_engram_prompt_tokens") or {}
        for i in range(input_batch.num_reqs):
            if not input_batch.is_prefilling_np[i]:
                continue
            a = int(input_batch.num_computed_prefill_tokens_np[i])
            n = int(input_batch.num_scheduled_tokens[i])
            req_idx = int(input_batch.idx_mapping_np[i])
            ref = inner.prestaged_hashes[int(qsl[i]) : int(qsl[i]) + n]
            ids, positions, query_start_loc, lookback = self._engram_hash_inputs(
                [(req_idx, a, a + n)],
                input_batch,
                req_states,
                window,
            )
            got = inner.engram_hash(
                ids,
                positions,
                query_start_loc,
                image_sentinel_mask(ids),
                lookback,
                image_sentinel_mask(lookback),
                inner._prestage_dummy_slot_mapping,
                inner._prestage_dummy_block_table,
            )
            if not torch.equal(got, ref):
                bad = int((got != ref).any(dim=-1).any(dim=-1).sum())
                raise RuntimeError(
                    f"engram prefetch builder: {bad} of {n} tokens hash differently from the step"
                )
            if getattr(inner, "_cpu_hash_enabled", False) and req_idx in bufs and a + n <= bufs[req_idx].shape[0]:
                got_cpu = inner.cpu_hash_spans([(bufs[req_idx], a, n)]).to(ref.device)
                if not torch.equal(got_cpu, ref):
                    bad = int((got_cpu != ref).any(dim=-1).any(dim=-1).sum())
                    raise RuntimeError(
                        f"engram CPU hash_spans check: {bad} of {n} tokens differ from GPU hash"
                    )
            checked = self.__dict__.get("_engram_prefetch_checked", 0) + 1
            self._engram_prefetch_checked = checked
            if checked == 1 or checked % 50 == 0:
                m.logger.info(
                    "engram prefetch builder check: %d prefill chunks match", checked
                )

    def prepare_inputs(self, input_batch, req_states):
        model_inputs = orig_prepare_inputs(self, input_batch, req_states)
        window = model_inputs.get("lookback_token_ids")
        if window is None:
            return model_inputs
        inner = self._engram_prestage_model()
        if inner is not None:
            num_reqs = input_batch.num_reqs_after_padding
            inner.engram_prestage(
                input_batch.input_ids,
                input_batch.positions,
                input_batch.query_start_loc[: num_reqs + 1],
                window,
                self._engram_prefetch_inputs(inner, input_batch, req_states, window),
                cpu_step_spans=self._engram_cpu_step_spans(inner, input_batch),
            )
            if (
                self.__dict__.get("_engram_prefetch_budget", 0) > 0
                and os.environ.get("DSV41_ENGRAM_SSD_CHECK", "0") == "1"
            ):
                self._check_engram_prefetch(inner, input_batch, req_states, window)
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
        model_inputs = orig_prepare_dummy(self, num_reqs, num_tokens)
        inner = self._engram_prestage_model()
        if inner is not None:
            inner.engram_prestage_dummy(num_tokens)
        return model_inputs

    C.add_request = add_request
    C.remove_request = remove_request
    C._engram_prestage_model = _engram_prestage_model
    C._engram_hash_inputs = _engram_hash_inputs
    C._engram_cpu_step_spans = _engram_cpu_step_spans
    C._engram_prefetch_inputs = _engram_prefetch_inputs
    C._check_engram_prefetch = _check_engram_prefetch
    C.prepare_inputs = prepare_inputs
    C.prepare_dummy_inputs = prepare_dummy_inputs
    _say(f"patched nvidia.model_state (REPLAY_SKIP={getattr(m, 'REPLAY_SKIP', None)})")


_TARGETS = {
    "vllm.models.deepseek_v41.common.engram": _patch_engram,
    "vllm.models.deepseek_v41.nvidia.model": _patch_model,
    "vllm.models.deepseek_v41.nvidia.model_state": _patch_model_state,
}


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS:
            return None
        patch = _TARGETS.pop(name)
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            sp = finder.find_spec(name, path, target)
            if sp is not None:
                break
        else:
            return None
        orig_exec = sp.loader.exec_module

        def exec_module(mod):
            orig_exec(mod)
            patch(mod)

        sp.loader.exec_module = exec_module
        return sp


if os.environ.get("DSV41_ENGRAM_SSD", "0") == "1":
    sys.meta_path.insert(0, _Hook())
