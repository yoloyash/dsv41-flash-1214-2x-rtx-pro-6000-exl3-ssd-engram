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


if __name__ == "__main__":
    ext = load_ext()
    test_io_uring_cache_dedup_and_eof(ext)
    test_cpu_hash_parity_vs_triton(ext)
    print("ALL ENGRAM_IO TESTS OK")
