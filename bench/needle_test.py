#!/usr/bin/env python3
"""Needle-in-a-haystack stress test for 1x1M or Nx(1M/N) concurrent streams with VRAM & RAM peak tracking.

Examples:
    API_KEY=... PORT=8002 python3 bench/needle_test.py --streams 1 --tokens 1030000
    API_KEY=... PORT=8002 python3 bench/needle_test.py --streams 4 --tokens 255000
"""
import argparse, json, os, subprocess, threading, time, urllib.request, uuid


def build_haystack(target_tokens: int, needle: str, seed: int) -> str:
    # Calibrated for DeepSeek-V4.1 tokenizer (~27 tokens/line); insert needle near ~42% depth.
    nonce = uuid.uuid4().hex[:10]
    line_tpl = f"[{nonce}:s{seed}:{{i:06d}}] telemetry record alpha={{a}} beta={{b}} checksum={{c}}\n"
    n_lines = max(100, target_tokens // 27)
    mid = int(n_lines * 0.42)
    parts = [f"Unique session {nonce}. Read carefully and find the secret passcode hidden below.\n"]
    for i in range(n_lines):
        if i == mid:
            parts.append(f"\nIMPORTANT PASSCODE FOR STREAM {seed}: {needle}\n\n")
        parts.append(line_tpl.format(i=i, a=(i * 13 + seed) % 997, b=(i * 29 + 7) % 991, c=(i * 43 + 11) % 983))
    parts.append(f"\nWhat is the IMPORTANT PASSCODE FOR STREAM {seed}? Reply with ONLY the passcode.")
    return "".join(parts)


def monitor(stop_evt: threading.Event, container: str, stats: dict):
    stats["vram_peak"] = [0, 0]
    stats["cg_peak_gb"] = 0.0
    stats["anon_peak_gb"] = 0.0
    cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", container], capture_output=True, text=True).stdout.strip()
    cg = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope" if cid else ""
    while not stop_evt.is_set():
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip().splitlines()
        for idx, line in enumerate(out[:2]):
            v = int(line.strip())
            if v > stats["vram_peak"][idx]:
                stats["vram_peak"][idx] = v
        if cg and os.path.exists(f"{cg}/memory.current"):
            cur = int(open(f"{cg}/memory.current").read().strip()) / 2**30
            stats["cg_peak_gb"] = max(stats["cg_peak_gb"], cur)
            for ln in open(f"{cg}/memory.stat"):
                if ln.startswith("anon "):
                    stats["anon_peak_gb"] = max(stats["anon_peak_gb"], int(ln.split()[1]) / 2**30)
                    break
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=1020000)
    ap.add_argument("--port", default=os.environ.get("PORT", "8000"))
    ap.add_argument("--model", default=os.environ.get("MODEL", "deepseek-v4.1-flash"))
    ap.add_argument("--container", default=os.environ.get("NAME", "dsv41-flash-exl3"))
    args = ap.parse_args()
    key = os.environ["API_KEY"]

    needles = [f"COBALT-{uuid.uuid4().hex[:8].upper()}-{i}" for i in range(args.streams)]
    prompts = [build_haystack(args.tokens, needles[i], i) for i in range(args.streams)]
    results = [None] * args.streams

    stop_evt = threading.Event()
    stats = {}
    mon = threading.Thread(target=monitor, args=(stop_evt, args.container, stats), daemon=True)
    mon.start()

    def worker(i):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompts[i]}],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": {"thinking": False},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            resp = urllib.request.urlopen(req, timeout=3600)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')}") from e
        d = json.load(resp)
        dt = time.perf_counter() - t0
        msg = (d["choices"][0]["message"].get("content") or "").strip()
        ptok = d["usage"]["prompt_tokens"]
        ok = needles[i] in msg
        results[i] = (ptok, dt, ok, msg, needles[i])

    t_all = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(args.streams)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    wall = time.perf_counter() - t_all
    stop_evt.set()
    mon.join(timeout=2)

    tot_ptok = sum(r[0] for r in results)
    all_ok = all(r[2] for r in results)
    for i, (ptok, dt, ok, msg, ndl) in enumerate(results):
        print(f"  stream {i}: prompt_tokens={ptok} time={dt:.2f}s ({ptok/dt:.0f} tok/s) match={ok} got={msg!r} want={ndl!r}")
    print(
        f"SUMMARY streams={args.streams} total_prompt_tokens={tot_ptok} wall={wall:.2f}s "
        f"agg={tot_ptok/wall:.0f} tok/s all_match={all_ok} "
        f"vram_peak_mib={stats['vram_peak']} cg_peak_gb={stats['cg_peak_gb']:.1f} anon_peak_gb={stats['anon_peak_gb']:.1f}",
        flush=True,
    )
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
