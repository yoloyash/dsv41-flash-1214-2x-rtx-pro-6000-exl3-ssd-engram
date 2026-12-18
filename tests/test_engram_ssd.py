"""Unit test: SsdEngramTable.prestage == stock int4 lookup kernel over the same rows, and == CPU dequant of file bytes.
Run inside the serving image with overlay mounted, one GPU, no model load:
    docker run --rm --gpus device=0 -v $PACK:$PACK:ro -v $PWD/overlay:/engram_ssd:ro \
      -v $PWD/overlay/zz_engram_ssd.pth:/usr/local/lib/python3.12/dist-packages/zz_engram_ssd.pth:ro \
      -v $PWD/tests:/t:ro -v $PWD/.cache:/root/.cache -e DSV41_ENGRAM_INT4=1 -e DSV41_ENGRAM_SSD=1 \
      --entrypoint python3 dsv41-flash-1017-exl3-3bpw-sm120 /t/test_engram_ssd.py $PACK <layer 1|14> <tp rank 0|1>
"""
import json, os, sys, time, types, torch
import engram_ssd as S
from vllm.models.deepseek_v41.common.engram import _engram_lookup_int4_kernel

pack, layer_id, tp_rank = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
with open(os.path.join(pack, "model.safetensors.index.json")) as fh:
    shard = os.path.join(pack, json.load(fh)["weight_map"][f"layers.{layer_id}.engram.embed.weight"])
_, shape, _ = S._tensor_meta(shard, f"layers.{layer_id}.engram.embed.weight")
n_emb = shape[0]

heads, tp = 24, 2
lh = heads // tp
vs = 0 if tp_rank == 0 else n_emb // 2
ve = n_emb // 2 if tp_rank == 0 else n_emb
emb = types.SimpleNamespace(
    dim=256, block_size=32, part_n_hash_cols=lh, head_start=tp_rank * lh, n_hash_cols=heads,
    vocab_start_idx=vs, vocab_end_idx=ve,
    _num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
)
dev = torch.device("cuda", 0)
T = 4096
tab = S.SsdEngramTable(emb, layer_id, T, dev, model_dir=pack)
tab.check = True
ref_w = S._ShardView(tab.w.path, f"layers.{layer_id}.engram.embed.weight", tab.w.row_bytes, use_mmap=True)
ref_s = S._ShardView(tab.s.path, f"layers.{layer_id}.engram.embed.scale", tab.s.row_bytes, use_mmap=True)
staged = torch.empty(T, lh, 256, dtype=torch.bfloat16, device=dev)
g = torch.Generator().manual_seed(0)
for t in (1, 6, 48, 4096):
    # Strided 3D slice [T, 2, heads][:, 0] matches production engram_prestage layout.
    h3 = torch.randint(0, n_emb, (t, 2, heads), generator=g, dtype=torch.int32)
    h3[torch.rand(t, 2, heads, generator=g) < 0.05] = -1
    h = h3[:, 0]
    for pass_name in ("cold", "warm"):
        t0 = time.perf_counter()
        tab.prestage(h, staged)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        loc = h[:, emb.head_start:emb.head_start + lh].reshape(-1).long()
        own = (loc >= vs) & (loc < ve)
        uniq, inv = torch.unique(torch.where(own, loc, 0), return_inverse=True)
        w = ref_w.table[uniq].to(dev)
        sc = ref_s.table[uniq].to(dev).view(torch.float16)
        ids = torch.where(own, inv, -1).view(t, lh).to(torch.int32).to(dev)
        full = torch.full((t, heads), -1, dtype=torch.int32, device=dev)
        full[:, emb.head_start:emb.head_start + lh] = ids
        ref = torch.empty(t, lh, 256, dtype=torch.bfloat16, device=dev)
        _engram_lookup_int4_kernel[(64,)](
            w, sc, full, ref, 0, uniq.numel(), t * lh, full.stride(0), full.stride(1),
            HEAD_START=emb.head_start, LOCAL_HEADS=lh, TOTAL_HEADS=heads,
            DIM=256, QUANT_BLOCK=32, BLOCK_R=16, GRID=64,
        )
        torch.cuda.synchronize()
        same = torch.equal(ref.view(torch.int16), staged[:t].view(torch.int16))
        st = tab.io_stats()
        extra = f" hits={st['hits']} io={st['io_reads']} dedup={st['dedup_hits']}" if st else ""
        print(f"layer={layer_id} rank={tp_rank} T={t:5d} ({pass_name}) total {dt*1e3:8.2f} ms bit-identical: {same}{extra}", flush=True)
        assert same
print("OK")
