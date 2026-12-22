"""Enable diffbot's n216 confidence-head dead-draft MoE skipping on sampled (T > 0) steps.

Why:
- Diffbot's n216 (`DS41_N216=forms`) already captures target FULL CUDA graphs with gated
  MoE routing prep (`ST.dead`) and already hooks `RejectionSampler.__call__` to pass
  `invalid_drafts = ST.inv` into probabilistic Leviathan verification.
- However, n216 only runs `_conf_store` inside the greedy `msc` drafter graph set (riding
  on `n219_hooks.ST.vp_step`, which is only True when `temperature == 0.0`), leaving
  dead-draft MoE skipping dormant for all real-world sampled requests (`T > 0`, e.g.
  DeepSeek's recommended `temperature = 1.0`).
- Calling `n216_hooks._conf_store` at the end of the existing `stock` drafter capture
  and marking `n216_hooks.ST.fresh` when `stock` replays enables n216 for every sampled
  request (`T > 0`, including `top_p < 1`, `top_k`, `min_p`, `logprobs`, and structured
  output) with 0 extra CUDA graphs, 0 extra VRAM, and exact target-distribution output.

Controlled via DSV41_SAMPLED_N216=1 (default 1; set 0 to disable for A/B).
"""

from __future__ import annotations

import os

import torch

_INSTALLED = False
_STOCK_HAS_CONF = False


def sampled_n216_enabled() -> bool:
    return os.environ.get("DSV41_SAMPLED_N216", "1") == "1"


def _say(msg: str) -> None:
    print(f"[sampled-n216] pid {os.getpid()} {msg}", flush=True)


def install_after_speculator_init(spec) -> None:
    global _INSTALLED, _STOCK_HAS_CONF
    if _INSTALLED or not sampled_n216_enabled():
        return
    _INSTALLED = True

    try:
        from vllm.v1.worker.gpu.spec_decode.dflash import cudagraph as dfc
        from vllm.v1.worker.gpu.spec_decode.dspark import n216_hooks as h216
        from vllm.v1.worker.gpu.spec_decode.dspark import n219_hooks as h219
        from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dss
    except Exception as ex:
        _say(f"skipped (diffbot n216/n219 hooks unavailable): {ex!r}")
        return

    if getattr(h216, "MODE", "") != "forms" or not h216.ST.enabled or not h216.ST.ready:
        _say("skipped (DS41_N216!=forms or n216 disabled)")
        return
    if getattr(h219, "MODE", "") != "forms":
        _say("skipped (DS41_N219!=forms)")
        return

    # 1. Run n216's _conf_store at the end of stock (probabilistic) drafter capture/run.
    prev_ss = dss.DSparkSpeculator._sample_sequential

    def _ss_with_conf(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        global _STOCK_HAS_CONF
        prev_ss(self, num_reqs, head_hidden)
        if (
            h219._F4["capturing"] is None
            and h216.ST.enabled
            and h216.ST.ready
            and h216.ST.surv is not None
            and not h216._msc_ok(self)
        ):
            h216._conf_store(self, num_reqs, head_hidden)
            _STOCK_HAS_CONF = True

    dss.DSparkSpeculator._sample_sequential = _ss_with_conf

    # 2. Mark n216 survival fresh when stock drafter replays (non-greedy steps).
    prev_dft = dfc.DFlashCudaGraphManager.run_fullgraph

    def _dft_with_conf(self, desc):
        out = prev_dft(self, desc)
        st = h216.ST.step
        if (
            _STOCK_HAS_CONF
            and st is not None
            and st.get("arm") != "N"
            and not h219.ST.vp_step
            and h216.ST.enabled
            and h216.ST.cur_slots is not None
        ):
            h216.ST.fresh[h216.ST.cur_slots] = True
        return out
    dfc.DFlashCudaGraphManager.run_fullgraph = _dft_with_conf
    _say("enabled n216 dead-draft MoE skipping for sampled (T > 0) decode (0 extra graphs/VRAM)")
