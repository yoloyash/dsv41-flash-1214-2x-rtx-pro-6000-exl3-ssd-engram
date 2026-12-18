# Attributions

This repository contains no model weights, no redistributed vLLM source files, and no copy of anyone's recipe. It runs diffbot's stock recipe from the user's own download of diffbot's 1214 pack and layers the runtime `.pth` overlay in `overlay/`.

| Component | Origin | Licence | Used how |
|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT | The model. Not included. |
| EXL3 3bpw pack, sm_120 vLLM overlay, prebuilt kernels, host-expert plans, `serve.sh`, `release.env`, benchmarks | [diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000) | MIT (recipe; `patches/vllm-exl3/` is AGPL-3.0-only) | Downloaded by the user; `serve/serve-ssd.sh` wraps its `recipe/serve/serve.sh` unmodified. Decode, tool-call, and vision numbers come from its `recipe/bench/` scripts. |
| Engram prestage design | [nktlabs/dsv41-flash-engram-disk-prestage](https://huggingface.co/nktlabs/dsv41-flash-engram-disk-prestage) | MIT | Prestage hook architecture (`prepare_inputs` hook, `engram_prestage` / `engram_prestage_dummy`, hash parity check, fail-loud guards, step timer). Adapted to int4 tables and runtime `.pth` patching. |
| Bounded NVMe prefetch, resident Engram scales | [local-inference-lab/b12x #360](https://github.com/local-inference-lab/b12x/pull/360), [local-inference-lab/vllm #736](https://github.com/local-inference-lab/vllm/pull/736) | Apache-2.0 | Ideas behind `ENGRAM_SSD_PREFETCH` and `ENGRAM_SSD_RESIDENT_SCALES`. No code copied. |
| Per-layer Engram wait | [mw00/project-maya](https://github.com/mw00/project-maya) (`ds4_engram_io.hpp`) | MIT | Idea behind `ENGRAM_SSD_DEFER` (layer 14 rows read during layers 1–13). No code copied. |
| Detached C++ gather cleanup deadlock fix | [dsv41-flash-1017-2x-rtx-pro-6000-ssd-engram PR #1](https://github.com/yoloyash/dsv41-flash-1017-2x-rtx-pro-6000-ssd-engram/pull/1) (`mtb-ninja`) | MIT | Carried into `overlay/engram_gather.cpp` and `tests/test_engram_pool.py`. |
| Engram-on-disk lineage | [sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark), tonyd2wild | MIT | Original `DSV41_ENGRAM_DISK` path that nktlabs built on. No code copied. |
| ExLlamaV3 / EXL3 | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | MIT | Built into diffbot's serving image. |
| Calibration method | [coolbho3k/DeepSeek-V4.1-Flash-EXL3-3bpw](https://huggingface.co/coolbho3k/DeepSeek-V4.1-Flash-EXL3-3bpw) | MIT | diffbot's quantization follows it. |
