# PS5 Hardware APR Turbo & Large MoE Streaming

PS5LM supports running large sparse Mixture-of-Experts (MoE) models — well beyond the
console's 12.19 GiB memory pool (11.4 GiB when this was written) — by streaming cold expert weights on demand directly from
the PlayStation 5 NVMe SSD through Sony's hardware AMPR/APR DMA engine (`libSceAmpr.prx`).

The stack is split into two opt-in layers:

- **Base streaming (`patches/0040-moe-stream.patch`, `patches/0041-ps5-apr-prefetch.patch`)**:
  On-demand MoE expert LRU cache (`--moe-stream`, `--moe-cache-mib <MiB>`) and non-blocking
  hardware APR prefetching for models packaged with [`tools/pprpack`](../tools/pprpack/README.md).
- **APR Turbo (`patches/0042-ps5-apr-turbo.patch`)**:
  Throughput and memory-efficiency optimizations for hardware APR streaming, long-context
  hybrid attention/MoE models, and speculative decoding (`draft-mtp` + `ngram-mod`).

For a manual launch, use `--moe-stream` or the environment variables below.
The PS5LM app first tries to fit the full model. For a sparse chat model with
at least eight experts and weights larger than the device budget, the planner
also tries streaming. It estimates the resident weights, reserves 512 MiB of
headroom and requires at least 1,536 MiB for the expert cache. The model
still needs to fit with its projector, KV cache, scratch and recurrent state.

Streamed launches default to `GGML_VK_PRERECORD=1`. Qwen4exp also defaults to
`LLAMA_STREAM_ROWS=1` and `LLAMA_STREAM_TOK_EMBD=1`. Explicit values in
`env.txt` take precedence. Resident weight estimates vary by architecture and
quantization, so check available memory on the console before increasing context.

## What APR Turbo adds

- **Zero-copy APR DMA & parallel `pread` loading**: Uses direct UMA host pointers and
  multi-threaded `pread` (`LLAMA_PREAD_THREADS`) for faster cold model loads and zero-staging
  expert transfers.
- **Per-layer / row-level streaming (`LLAMA_STREAM_ROWS=1`, `LLAMA_STREAM_TOK_EMBD=1`)**:
  Streams large vocabulary / per-layer embedding tables from SSD without pinning the entire
  table in VRAM.
- **Vulkan command-buffer pre-recording (`GGML_VK_PRERECORD=1`)**: Overlaps command-buffer
  recording for the next graph split while the GPU executes the current split, reducing CPU
  dispatch bubbles during streamed and hybrid-attention decode.
- **MTP speculative MoE cache support**: Enables `--moe-stream` alongside `draft-mtp` so
  multi-token prediction layers can share the APR streaming path.
- **Shadow router prefetching & zero-miss prefix skipping**: Speculatively prefetches next-layer
  experts (`LLAMA_APR_SHADOW_K`, `LLAMA_APR_PREFETCH_K`) and skips empty miss-prefix dispatches
  when all routed experts hit in cache (`LLAMA_APR_SKIP_ZERO_MISS=1`).
- **Model support**: Extends hardware APR streaming and hybrid indexed KV-cache support to
  Qwen 4 MoE (`qwen4exp`) and DeepSeek V4.1 (`deepseek41`).

## Key environment variables

| Variable | Purpose |
|---|---|
| `LLAMA_STREAM_ROWS=1` | Stream large row-indexed embedding / PLE tables instead of pinning them in VRAM |
| `LLAMA_STREAM_TOK_EMBD=1` | Stream `token_embd` rows on demand from SSD |
| `LLAMA_PREAD_THREADS=<N>` | Worker thread count for parallel `pread` model loading |
| `GGML_VK_PRERECORD=1` | Pre-record the next Vulkan graph split while the current split runs on GPU |
| `LLAMA_APR_DISABLE=1` | Disable hardware APR DMA and fall back to POSIX `pread` |
| `LLAMA_APR_PREFETCH_K=<N>` | Number of next-layer experts to prefetch asynchronously |
| `LLAMA_APR_SHADOW_K=<N>` | Shadow-router top-K speculative prefetch count |
| `LLAMA_APR_SKIP_ZERO_MISS=1` | Skip empty miss-path GPU dispatches when all active experts are cached |

## Measured console benchmarks (PS5 Slim, Qwen4-35B-A3B UD-IQ2_XXS, 23.4 GB GGUF)

All numbers below were measured directly on PS5 hardware over HTTP (`llama-server` on port 8081)
with the model mounted from a PPR package under `/app0/models/`:

| Mode | Context / KV | Prefill | Decode | Notes |
|---|---|---|---|---|
| 100% resident + MTP2 | `-c 8192`, `f16` KV | 115–191 tok/s | 83–86 tok/s | Cold/warm JSON, greedy |
| 100% resident + MTP2 + `ngram-mod` | `-c 8192`, `f16` KV | 191 tok/s | 200–216 tok/s | Multi-turn 550-tok surgical code edit |
| 100% resident + MTP2 + `ngram-mod` | `-c 8192`, `f16` KV | — | up to 246 tok/s | Warm structured JSON (98.9% draft accept) |
| 100% resident long-context NIAH | `-c 24576`, `q4_0` KV | 265.7 tok/s (20k) | 46.5–49.6 tok/s | Exact needle recall PASS |
| 100% resident long-context NIAH | `-c 32768`, `q4_0` KV | 225.1 tok/s (30k) | 42.7–53.0 tok/s | Exact needle recall PASS |
| APR `--moe-stream` (`--moe-cache-mib 6144`) | `-c 262144`, `q4_0` KV | 84.1 tok/s | 33.9–37.4 tok/s | Full 262k context window on 12 GiB PS5 |

## Long-context verification harness

`scripts/bench-longctx.py` benchmarks incremental context fill, prefix reuse, and
Needle-in-a-Haystack recall against a running PS5LM server:

```sh
PS5_HOST=<console-ip> python3 scripts/bench-longctx.py --help
```
