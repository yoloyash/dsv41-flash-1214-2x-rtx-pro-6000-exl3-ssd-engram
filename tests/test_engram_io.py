"""Unit & parity tests for overlay/engram_io.cpp (io_uring + O_DIRECT + CLOCK cache + dedup + C++ hash_spans).

Run inside the serving container (with --gpus device=0 --security-opt seccomp=unconfined):
    docker run --rm --gpus device=0 --security-opt seccomp=unconfined \
      -v $PWD/overlay:/engram_ssd:ro -v $PWD/tests:/t:ro -v $PWD/.cache:/root/.cache \
      --entrypoint python3 dsv41-flash-1017-exl3-3bpw-sm120 /t/test_engram_io.py
"""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np
import torch
from torch.utils.cpp_extension import load


def load_ext():
    src = "/engram_ssd/engram_io.cpp"
    if not os.path.exists(src):
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "overlay", "engram_io.cpp")
    return load("dsv41_engram_io", [src], extra_cflags=["-O3", "-march=native"])


def test_io_uring_cache_dedup_and_eof(ext) -> None:
    assert ext.probe_io_uring(), "io_uring_setup failed (pass --security-opt seccomp=unconfined)"

    # Create a synthetic shard file on disk with realistic misaligned offsets (mod 512 == 8 and 296)
    # so 25% of 128-byte weight rows straddle a 512-byte sector boundary, and the last row touches EOF.
    rng = np.random.default_rng(42)
    n_rows = 4096
    w_row_bytes, s_row_bytes = 128, 16
    w_data = rng.integers(0, 256, size=(n_rows, w_row_bytes), dtype=np.uint8)
    s_data = rng.integers(0, 256, size=(n_rows, s_row_bytes), dtype=np.uint8)

    # Put file under /root/.cache (ext4/xfs backed) to exercise real O_DIRECT if supported.
    tmp_dir = "/root/.cache" if os.path.isdir("/root/.cache") else tempfile.gettempdir()
    fd_tmp, shard_path = tempfile.mkstemp(prefix="engram_io_test_", suffix=".bin", dir=tmp_dir)
    os.close(fd_tmp)
    try:
        s_off = 136  # mod 512 == 136 (matches real checkpoint scale offset)
        w_off = s_off + n_rows * s_row_bytes + 160  # mod 512 == 296 (matches layer 14 weight offset)
        assert w_off % 512 == 296
        with open(shard_path, "wb") as fh:
            fh.write(b"\x00" * s_off)
            fh.write(s_data.tobytes())
            fh.write(b"\x00" * (w_off - (s_off + n_rows * s_row_bytes)))
            fh.write(w_data.tobytes())

        vs, ve = 1000, n_rows  # test non-zero vocab_start and EOF row (n_rows - 1)
        s_res = torch.from_numpy(s_data[vs:ve].copy())

        # Test both resident_scales=True and resident_scales=False, with tiny cache (triggers CLOCK eviction)
        for use_s_res in (True, False):
            # 128 KiB cache -> ~66 sets * 15 ways = ~990 rows (< 3096 local rows -> forces CLOCK evictions)
            h = ext.create_table(
                shard_path, w_off, w_row_bytes, n_rows,
                shard_path, s_off, s_row_bytes, n_rows,
                s_res if use_s_res else None,
                6, 8, 13,  # head_start=6, local_heads=8, total_heads=13 (1 padded tail head!)
                vs, ve,
                128 * 1024,  # tiny cache to exercise eviction
                32, 5000, 0, True,
            )
            st0 = ext.table_stats(h)
            print(f"[io] s_res={use_s_res} direct={st0['direct_io']} fixed_buf={st0['fixed_buf']} "
                  f"cap_rows={st0['cache_rows_cap']}", flush=True)

            # 1. Deduplication test: 128 tokens * 8 local_heads = 1024 slots, only 17 unique owned rows
            # including boundary rows vs, ve-1 (EOF), straddling rows, plus out-of-range & -1 rows.
            uniq_owned = [vs, vs + 1, vs + 2, vs + 3, vs + 7, vs + 123, ve - 4, ve - 3, ve - 2, ve - 1]
            # Build strided 3D tensor [T, 2, 13] and slice [:, 1] -> stride(0) == 26, stride(1) == 1
            T = 128
            h3 = torch.full((T, 2, 13), -1, dtype=torch.int32)
            for ti in range(T):
                for c in range(6, 13):
                    if (ti + c) % 5 == 0:
                        h3[ti, 1, c] = 500  # below vocab_start -> unowned
                    elif (ti + c) % 7 == 0:
                        h3[ti, 1, c] = -1   # DEAD_ID -> unowned
                    else:
                        h3[ti, 1, c] = uniq_owned[(ti * 7 + c) % len(uniq_owned)]
            hashes_2d = h3[:, 1]
            assert not hashes_2d.is_contiguous() and hashes_2d.stride(1) == 1

            w_host = torch.empty(T * 8, w_row_bytes, dtype=torch.uint8)
            s_host = torch.empty(T * 8, s_row_bytes, dtype=torch.uint8)
            ids_host = torch.empty(T * 8, dtype=torch.int32)

            seq = ext.start_gather(h, hashes_2d, w_host, s_host, ids_host)
            ext.wait_gather(h, seq)

            st1 = ext.table_stats(h)
            assert st1["io_reads"] == len(uniq_owned) * (1 if use_s_res else 2), st1
            assert st1["dedup_hits"] > 500, st1

            # Verify every single slot bit-for-bit!
            for ti in range(T):
                for lh_i in range(8):
                    slot = ti * 8 + lh_i
                    col = 6 + lh_i
                    r = int(hashes_2d[ti, col]) if col < 13 else -1
                    if vs <= r < ve:
                        assert int(ids_host[slot]) == slot
                        assert np.array_equal(w_host[slot].numpy(), w_data[r]), (slot, r)
                        assert np.array_equal(s_host[slot].numpy(), s_data[r]), (slot, r)
                    else:
                        assert int(ids_host[slot]) == -1, (slot, r, int(ids_host[slot]))

            # 2. Repeat same batch -> 100% cache hit (0 new weight io_reads!)
            prev_io = st1["io_reads"]
            seq = ext.start_gather(h, hashes_2d, w_host, s_host, ids_host)
            ext.wait_gather(h, seq)
            st2 = ext.table_stats(h)
            if use_s_res:
                assert st2["io_reads"] == prev_io, (st1, st2)
            assert st2["hits"] > 500, st2

            # 3. CLOCK eviction stress: stream all 3096 local rows (> 990 cache cap) and verify every byte!
            all_rows = torch.arange(vs, ve, dtype=torch.int32)
            batch_t = (len(all_rows) + 6) // 7
            h_ev = torch.full((batch_t, 13), -1, dtype=torch.int32)
            for idx_i, rv in enumerate(all_rows.tolist()):
                h_ev[idx_i // 7, 6 + (idx_i % 7)] = rv
            w_ev = torch.empty(batch_t * 8, w_row_bytes, dtype=torch.uint8)
            s_ev = torch.empty(batch_t * 8, s_row_bytes, dtype=torch.uint8)
            ids_ev = torch.empty(batch_t * 8, dtype=torch.int32)
            seq = ext.start_gather(h, h_ev, w_ev, s_ev, ids_ev)
            ext.wait_gather(h, seq)
            st3 = ext.table_stats(h)
            assert st3["evictions"] > 1000, st3
            for idx_i, rv in enumerate(all_rows.tolist()):
                slot = (idx_i // 7) * 8 + (idx_i % 7)
                assert int(ids_ev[slot]) == slot
                assert np.array_equal(w_ev[slot].numpy(), w_data[rv])
                assert np.array_equal(s_ev[slot].numpy(), s_data[rv])

            # 4. Prefetch + immediate demand preemption stress
            pf_h = h_ev.clone()
            for step in range(20):
                ext.start_prefetch(h, pf_h)
                seq = ext.start_gather(h, hashes_2d, w_host, s_host, ids_host)
                ext.wait_gather(h, seq)
                # Verify first valid slot still exact under preemption
                for ti in range(4):
                    for lh_i in range(7):
                        slot = ti * 8 + lh_i
                        r = int(hashes_2d[ti, 6 + lh_i])
                        if vs <= r < ve:
                            assert np.array_equal(w_host[slot].numpy(), w_data[r])

            ext.reset_stats(h)
            seq = ext.start_gather(h, hashes_2d[:4], w_host, s_host, ids_host)
            ext.wait_gather(h, seq)
            st_reset = ext.table_stats(h)
            assert st_reset["hits"] + st_reset["misses"] <= 32, st_reset

        print("PASS: io_uring + O_DIRECT + misaligned/EOF + 15-way CLOCK eviction + dedup + preemption", flush=True)
    finally:
        if os.path.exists(shard_path):
            os.unlink(shard_path)


def test_cpu_hash_parity_vs_triton(ext) -> None:
    if not torch.cuda.is_available():
        print("SKIP GPU Triton hash parity (no CUDA)")
        return
    from vllm.models.deepseek_v41.common.engram import (
        DEAD_ID,
        _hash_ids_kernel,
        compute_hash_multipliers,
        find_next_prime,
    )
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
    from vllm.triton_utils import triton

    dev = torch.device("cuda", 0)
    vocab_size = 129280
    compressed_vocab = 99092
    layer_ids = (1, 14)
    max_ngram = 4
    num_heads = 8
    n_hash_cols = (max_ngram - 1) * num_heads

    g = torch.Generator().manual_seed(123)
    token_map_cpu = torch.randint(0, compressed_vocab, (vocab_size,), generator=g, dtype=torch.int32)
    pad_id = int(token_map_cpu[2])
    multipliers_cpu = compute_hash_multipliers(layer_ids, max_ngram, compressed_vocab).contiguous()

    seen: set[int] = set()
    primes_list = []
    for _ in layer_ids:
        per_ng = []
        for _ in range(max_ngram - 1):
            cur = 16000000 - 1
            row = []
            for _ in range(num_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                row.append(cur)
            per_ng.append(row)
        primes_list.append(per_ng)
    primes_cpu = torch.tensor(primes_list, dtype=torch.int64).contiguous()
    flat = [[p for ng in layer for p in ng] for layer in primes_list]
    offsets_cpu = torch.tensor(np.array([np.cumsum([0, *sz[:-1]]) for sz in flat]), dtype=torch.int64).contiguous()

    # Build 4 realistic requests with image sentinels sprinkled inside & around chunk boundaries.
    prompts = []
    for rlen in (5, 37, 256, 4096):
        arr = torch.randint(0, vocab_size, (rlen,), generator=g, dtype=torch.int32)
        arr[arr == IMAGE_SENTINEL_BASE_ID] = 10
        if rlen >= 5:
            arr[0] = IMAGE_SENTINEL_BASE_ID
            arr[2] = IMAGE_SENTINEL_BASE_ID
        if rlen >= 30:
            arr[15] = IMAGE_SENTINEL_BASE_ID
            arr[16] = IMAGE_SENTINEL_BASE_ID
            arr[19] = IMAGE_SENTINEL_BASE_ID
        prompts.append(arr)

    # Test spans starting at 0 AND mid-prompt (exercising cross-chunk lookback!)
    spans = [
        (prompts[0], 0, 5),
        (prompts[1], 0, 17),
        (prompts[1], 17, 20),
        (prompts[2], 1, 100),
        (prompts[3], 512, 2048),
    ]
    total_tokens = sum(length for _, _, length in spans)

    # 1. C++ CPU hash
    out_cpu = torch.empty((total_tokens, len(layer_ids), n_hash_cols), dtype=torch.int32)
    ext.hash_spans(
        [s[0] for s in spans],
        [s[1] for s in spans],
        [s[2] for s in spans],
        token_map_cpu,
        multipliers_cpu,
        primes_cpu,
        offsets_cpu,
        pad_id,
        DEAD_ID,
        IMAGE_SENTINEL_BASE_ID,
        out_cpu,
    )

    # 2. GPU Triton _hash_ids_kernel reference
    input_ids_list, pos_list, lb_list = [], [], []
    qsl_list = [0]
    for arr, start, length in spans:
        input_ids_list.append(arr[start : start + length])
        pos_list.append(torch.arange(start, start + length, dtype=torch.int64))
        qsl_list.append(qsl_list[-1] + length)
        lb = [int(arr[start - 1 - c]) if start - 1 - c >= 0 else -1 for c in range(max_ngram - 1)]
        lb_list.append(lb)

    input_ids = torch.cat(input_ids_list).to(dev)
    positions = torch.cat(pos_list).to(dev)
    qsl = torch.tensor(qsl_list, dtype=torch.int32, device=dev)
    lookback = torch.tensor(lb_list, dtype=torch.int32, device=dev)
    dead_mask = input_ids == IMAGE_SENTINEL_BASE_ID
    lb_dead_mask = lookback == IMAGE_SENTINEL_BASE_ID
    dummy_bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    out_gpu = torch.empty((total_tokens, len(layer_ids), n_hash_cols), dtype=torch.int32, device=dev)

    _hash_ids_kernel[(triton.cdiv(total_tokens, 32), len(layer_ids))](
        input_ids,
        token_map_cpu.to(dev),
        dead_mask,
        positions,
        dummy_bt,
        qsl,
        multipliers_cpu.to(dev),
        primes_cpu.to(dev),
        offsets_cpu.to(dev),
        None,
        lookback,
        lb_dead_mask,
        out_gpu,
        total_tokens,
        0,
        pad_id,
        input_stride=input_ids.stride(0),
        mask_stride=dead_mask.stride(0),
        position_stride=positions.stride(0),
        table_stride=dummy_bt.stride(0),
        table_col_stride=dummy_bt.stride(1),
        query_stride=qsl.stride(0),
        num_query_rows=qsl.numel() - 1,
        num_table_rows=1,
        max_blocks=1,
        cache_block_size=64,
        MAX_NGRAM=max_ngram,
        num_heads=num_heads,
        BLOCK_T=32,
        BLOCK_H=triton.next_power_of_2(num_heads),
        dead_id=DEAD_ID,
        lookback_depth=max_ngram - 1,
        lookback_row_stride=lookback.stride(0),
        lookback_col_stride=lookback.stride(1),
        lookback_mask_row_stride=lb_dead_mask.stride(0),
        lookback_mask_col_stride=lb_dead_mask.stride(1),
        num_warps=4,
    )
    torch.cuda.synchronize()
    ref = out_gpu.cpu()
    assert torch.equal(out_cpu, ref), (
        f"CPU hash_spans mismatch: {(out_cpu != ref).any(dim=-1).any(dim=-1).sum().item()} tokens differ"
    )

    # 3. Microbenchmark 16,384 tokens on CPU
    big = torch.randint(0, vocab_size, (16384,), generator=g, dtype=torch.int32)
    big_out = torch.empty((16384, len(layer_ids), n_hash_cols), dtype=torch.int32)
    for _ in range(3):
        ext.hash_spans([big], [0], [16384], token_map_cpu, multipliers_cpu, primes_cpu, offsets_cpu,
                       pad_id, DEAD_ID, IMAGE_SENTINEL_BASE_ID, big_out)
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        ext.hash_spans([big], [0], [16384], token_map_cpu, multipliers_cpu, primes_cpu, offsets_cpu,
                       pad_id, DEAD_ID, IMAGE_SENTINEL_BASE_ID, big_out)
    dt_ms = (time.perf_counter() - t0) * 1e3 / iters
    print(f"PASS: C++ hash_spans bit-identical to GPU Triton ({total_tokens} tokens, 5 spans, image sentinels); "
          f"16,384 tokens CPU hash = {dt_ms:.2f} ms ({dt_ms*1e6/16384:.1f} ns/tok)", flush=True)


def test_cudagraph_async_decode_overlap(ext) -> None:
    """Stress-test zero-sync GPU-triggered CUDA-graph async decode (cuStreamWaitValue32_v2 +
    direct UVA _engram_lookup_int4_kernel + dead-row 0x88/0x00 neutrality for n133)."""
    if not torch.cuda.is_available():
        print("SKIP: CUDA unavailable for CUDA-graph async decode test")
        return

    import sys
    for cand in ("/engram_ssd", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "overlay")):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
    import engram_ssd
    from vllm.models.deepseek_v41.common.engram import (
        _engram_lookup_int4_kernel,
        get_accelerator_view_from_cpu_tensor,
    )
    from vllm.triton_utils import triton

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)

    n_rows, w_rb, s_rb = 4096, 128, 16
    vocab_start, vocab_end = 100, 3900
    local_heads, total_heads, head_start = 12, 24, 12
    dim, block = 256, 32
    T = 24  # 4-stream decode with DSpark k=5
    n = T * local_heads

    g = torch.Generator().manual_seed(2026)
    w_ref = torch.randint(0, 256, (n_rows, w_rb), generator=g, dtype=torch.uint8)
    s_f16 = (torch.randn(n_rows, s_rb // 2, generator=g) * 0.25).to(torch.float16)
    s_ref = s_f16.view(torch.uint8).contiguous()
    s_res = s_ref[vocab_start:vocab_end].contiguous()

    with tempfile.TemporaryDirectory(prefix="engram_cg_") as td:
        w_path = os.path.join(td, "w.bin")
        s_path = os.path.join(td, "s.bin")
        with open(w_path, "wb") as f:
            f.write(bytes(384))
            f.write(w_ref.numpy().tobytes())
        with open(s_path, "wb") as f:
            f.write(bytes(192))
            f.write(s_ref.numpy().tobytes())

        # Small cache (~1 MiB) so cold misses + evictions + warm hits all happen under graph replay!
        h = ext.create_table(
            w_path, 384, w_rb, n_rows,
            s_path, 192, s_rb, n_rows,
            s_res, head_start, local_heads, total_heads,
            vocab_start, vocab_end,
            256 * 1024, 64, 40000, 0, True,
        )

        w_host = torch.empty((n, w_rb), dtype=torch.uint8, pin_memory=True)
        s_host = torch.empty((n, s_rb), dtype=torch.uint8, pin_memory=True)
        ids_host = torch.empty((n,), dtype=torch.int32, pin_memory=True)
        w_uva = get_accelerator_view_from_cpu_tensor(w_host)
        s_uva = get_accelerator_view_from_cpu_tensor(s_host)
        ids_uva = get_accelerator_view_from_cpu_tensor(ids_host)

        ready_flag = torch.ones(1, dtype=torch.int32, pin_memory=True)
        done_flag = torch.ones(1, dtype=torch.int32, pin_memory=True)
        hash_seq_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        ready_dev = engram_ssd.host_flag_dev_ptr(ready_flag, dev)
        done_dev = engram_ssd.host_flag_dev_ptr(done_flag, dev)
        hash_seq_dev = engram_ssd.host_flag_dev_ptr(hash_seq_flag, dev)

        hashes_ring = torch.empty((8, T, total_heads), dtype=torch.int32, pin_memory=True)
        staged = torch.empty((T, local_heads, dim), dtype=torch.bfloat16, device=dev)
        grid = min(triton.cdiv(n, 16), 128)

        def emit_dequant():
            st_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            engram_ssd.stream_wait_u32_eq(st_ptr, ready_dev, 1)
            _engram_lookup_int4_kernel[(grid,)](
                w_uva, s_uva.view(torch.float16), ids_uva.view(T, local_heads), staged,
                0, n, n, local_heads, 1,
                HEAD_START=0, LOCAL_HEADS=local_heads, TOTAL_HEADS=local_heads,
                DIM=dim, QUANT_BLOCK=block, BLOCK_R=16, GRID=grid,
            )
            engram_ssd.stream_write_u32(st_ptr, ready_dev, 0)
            engram_ssd.stream_write_u32(st_ptr, done_dev, 1)

        # Warmup + capture FULL CUDA graph (matching ModelCudaGraphManager.capture)
        ids_host.fill_(-1)
        w_host.fill_(0x88)
        s_host.zero_()
        ext.set_flag_u32(done_flag, 1)
        ext.set_flag_u32(ready_flag, 1)
        emit_dequant()
        torch.cuda.synchronize()
        assert (staged == 0).all()

        ext.set_flag_u32(done_flag, 1)
        ext.set_flag_u32(ready_flag, 1)
        cg = torch.cuda.CUDAGraph()
        cap_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.graph(cg, stream=cap_stream):
            emit_dequant()
        torch.cuda.synchronize()

        # Run 250 back-to-back zero-sync GPU-triggered replays (mix of owned + dead rows)
        iters = 250
        prev_seq = None
        w_ref_i32 = w_ref.to(torch.int32)
        s_ref_f32 = s_f16.to(torch.float32)
        t0 = time.perf_counter()
        for step in range(1, iters + 1):
            # Generate hashes on GPU to mimic engram_hash -> async D2H -> writeValue(hash_seq)
            h_cpu = torch.randint(vocab_start - 10, vocab_end + 10, (T, total_heads), generator=g, dtype=torch.int32)
            h_cpu[0, head_start] = -1  # explicit dead row
            h_gpu = h_cpu.to(dev, non_blocking=True)

            slot = step & 7
            st_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            hashes_ring[slot].copy_(h_gpu, non_blocking=True)
            engram_ssd.stream_write_u32(st_ptr, ready_dev, 0)
            engram_ssd.stream_write_u32(st_ptr, done_dev, 0)
            prev_seq = ext.start_gather(h, hashes_ring[slot], w_host, s_host, ids_host, ready_flag, hash_seq_flag, step)
            engram_ssd.stream_write_u32(st_ptr, hash_seq_dev, step)
            cg.replay()

            # Verify exact bit-identity every 25 steps and on first/last steps (also verifies
            # dead-row 0x88/0x00 bytes when synced)
            if step in (1, 2, 3, iters) or step % 25 == 0:
                torch.cuda.synchronize()
                ext.wait_flag_eq(done_flag, 1, 5000)
                local = h_cpu[:, head_start : head_start + local_heads].reshape(-1).to(torch.int64)
                owned = (local >= vocab_start) & (local < vocab_end)
                safe = torch.where(owned, local, 0)
                packed = w_ref_i32[safe]
                nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(n, dim)
                sc = s_ref_f32[safe].repeat_interleave(block, dim=1)
                ref = ((nib - 8).to(torch.float32) * sc).to(torch.bfloat16)
                ref[~owned] = 0
                got = staged.reshape(n, dim).cpu()
                assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), f"mismatch at step {step}"
                # Also verify dead-row 0x88 / 0x00 neutrality for n133 unpack133!
                dead_idx = (~owned).nonzero(as_tuple=False).reshape(-1)
                assert dead_idx.numel() > 0
                assert (w_host[dead_idx] == 0x88).all(), "dead w_host not neutral 0x88"
                assert (s_host[dead_idx] == 0x00).all(), "dead s_host not zero 0x00"
        if prev_seq is not None:
            ext.wait_gather(h, prev_seq)
        torch.cuda.synchronize()
        ext.wait_flag_eq(done_flag, 1, 5000)
        dt_ms = (time.perf_counter() - t0) * 1e3 / iters
        print(f"PASS: CUDA-graph async decode overlap ({iters} zero-sync replays, bit-identical + 0x88/0x00 dead rows, {dt_ms:.2f} ms/step)", flush=True)


def test_radix_sort_and_cq_batch_parity(ext) -> None:
    """Verify >= 256 unique misses trigger 2-pass radix offset sort + batched CQ wait
    and scatter bit-identically into encounter-order output slots (including duplicates & dead rows)."""
    g = torch.Generator().manual_seed(2026)
    num_rows = 4096
    w_bytes, s_bytes = 128, 16
    head_start, local_heads, total_heads = 12, 12, 24
    vocab_start, vocab_end = 500, 3500
    w_ref = torch.randint(0, 256, (num_rows, w_bytes), generator=g, dtype=torch.uint8)
    s_ref = torch.randint(0, 256, (num_rows, s_bytes), generator=g, dtype=torch.uint8)
    with tempfile.TemporaryDirectory(prefix="engram_sort_") as td:
        w_path = os.path.join(td, "w.bin")
        s_path = os.path.join(td, "s.bin")
        w_off = 512 + 128  # misaligned within 512B sector
        with open(w_path, "wb") as f:
            f.write(b"\x00" * w_off)
            f.write(w_ref.numpy().tobytes())
        with open(s_path, "wb") as f:
            f.write(s_ref.numpy().tobytes())

        s_res = s_ref[vocab_start:vocab_end].contiguous()
        h = ext.create_table(
            w_path, w_off, w_bytes, num_rows,
            s_path, 0, s_bytes, num_rows,
            s_res,
            head_start, local_heads, total_heads,
            vocab_start, vocab_end,
            1 * 1024 * 1024,  # 1 MiB CLOCK cache
            64, 0, 0, True,
        )
        # 600 tokens x 12 heads = 7200 lookups across 3000 rows -> ~2500 unique misses (> 256 -> sort + cq_batch!)
        T = 600
        hashes = torch.randint(vocab_start - 50, vocab_end + 50, (T, total_heads), generator=g, dtype=torch.int32)
        # Inject reversed high-to-low rows + heavy duplicates + dead rows to stress radix sort scatter
        hashes[:100, head_start] = torch.arange(vocab_end - 1, vocab_end - 101, -1, dtype=torch.int32)
        hashes[100:200, head_start] = hashes[:100, head_start]
        hashes[0, head_start + 1] = -1
        n = T * local_heads
        w_out = torch.empty((n, w_bytes), dtype=torch.uint8)
        s_out = torch.empty((n, s_bytes), dtype=torch.uint8)
        ids_out = torch.empty((n,), dtype=torch.int32)

        seq = ext.start_gather(h, hashes, w_out, s_out, ids_out)
        ext.wait_gather(h, seq)

        local = hashes[:, head_start : head_start + local_heads].reshape(-1).to(torch.int64)
        owned = (local >= vocab_start) & (local < vocab_end)
        owned_idx = owned.nonzero(as_tuple=False).reshape(-1)
        dead_idx = (~owned).nonzero(as_tuple=False).reshape(-1)
        assert torch.equal(w_out[owned_idx], w_ref[local[owned_idx]]), "sorted io_uring weight mismatch"
        assert torch.equal(s_out[owned_idx], s_ref[local[owned_idx]]), "sorted io_uring scale mismatch"
        assert (w_out[dead_idx] == 0x88).all() and (s_out[dead_idx] == 0x00).all(), "dead-row neutrality mismatch"

        # Also exercise sorted prefetch on remaining uncached rows
        pf_hashes = torch.randint(vocab_start, vocab_end, (400, total_heads), generator=g, dtype=torch.int32)
        ext.start_prefetch(h, pf_hashes)
        seq2 = ext.start_gather(h, pf_hashes, w_out[: 400 * local_heads], s_out[: 400 * local_heads], ids_out[: 400 * local_heads])
        ext.wait_gather(h, seq2)
        plocal = pf_hashes[:, head_start : head_start + local_heads].reshape(-1).to(torch.int64)
        assert torch.equal(w_out[: 400 * local_heads], w_ref[plocal]), "sorted prefetch mismatch"
        print(f"PASS: radix-sorted io_uring + CQ batch parity ({owned_idx.numel()} owned, {dead_idx.numel()} dead)", flush=True)


if __name__ == "__main__":
    ext = load_ext()
    test_io_uring_cache_dedup_and_eof(ext)
    test_radix_sort_and_cq_batch_parity(ext)
    test_cpu_hash_parity_vs_triton(ext)
    test_cudagraph_async_decode_overlap(ext)
    print("ALL ENGRAM_IO TESTS OK")
