# Models

Models worth running on a PS5, from what is popular on Ollama in October 2026, with the GGUF sizes on Hugging Face. Every architecture below loads in the pinned llama.cpp (`d2bceda3d`, after `b12602`).

The console has 16 GB shared by everything. How much one PS5LM process can hold is what `probes/memprobe` measures. Until then: ProsperoAI already keeps a 6.37 GiB model resident on this console, so up to about 6 GiB is safe, and anything above 8 GiB waits for the probe.

## Fits for sure (up to 6 GiB)

| Model | Ollama name | Quant | Size | Architecture | Notes |
|---|---|---|---|---|---|
| Granite 4.2 3B | `granite4.2:3b` | Q4_K_M | 2.09 GiB | granite | the smoke test model: small and fast |
| Nemotron 3 Nano 4B | | Q4_K_M | 2.64 GiB | nemotron_h | hybrid Mamba, 1M context |
| Gemma 4 E4B | | Q4_0 | 4.28 GiB | gemma4 | |
| Granite 4.2 8B | `granite4.2:8b` | Q4_K_M | 4.98 GiB | granite | |
| Qwen3.5 9B | | Q4_K_M | 5.29 GiB | qwen35 | the model ProsperoAI runs: a direct comparison |
| Ornith 1.5 9B | `ornith-1.5:9b` | Q4_K_M | 5.38 GiB | qwen35 | among Ollama's most pulled |
| Gemma 4 12B | | Q3_K_M / IQ4_XS | 5.30 / 5.94 GiB | gemma4 | |

## Fits if the probe allows (6 to 11 GiB)

| Model | Ollama name | Quant | Size | Architecture | Notes |
|---|---|---|---|---|---|
| **Qwen 3.8 27B** | `qwen3.8` | UD-IQ2_XXS / UD-Q2_K_XL | 6.77 / 9.15 GiB | qwen35 | the headline target |
| Muse Glimmer 30B | `muse-glimmer` | IQ2_XXS | 8.31 GiB | muse-glimmer | |
| Qwen 3.6 27B | `qwen3.6:27b` | UD-IQ2_XXS | 8.74 GiB | qwen35 | Ollama's most pulled model |
| Bonsai 2 27B | | Q2_0 | 7.10 GiB | qwen35 | Qwen 3.8 27B in ternary weights (PrismML); 64k with a q8_0 cache in 10.3 GiB. PrismML's PQ2_0 converts losslessly with `scripts/bonsai-pq2-to-q2.py`; PTQ1_0 does not load |
| Qwen 3.6 35B-A3B | `qwen3.6:35b` | UD-IQ2_XXS | 10.02 GiB | qwen35moe | MoE, 3B active |
| gpt-oss 20B | `gpt-oss:20b` | MXFP4 | 10.7 GiB | gpt-oss | MoE, 3.6B active; every quant is about this size |

## Does not fit

- Nemotron 3.5 Lightning 30B-A3B: the smallest GGUF is 18 GiB.
- Ornith 1.5 35B-A3B: only a 20 GiB Q4_K_M is published.
- Qwen 3.8 Flash-Next (180B), and the cloud-only models (MiniMax M3, GLM 5.x, DeepSeek V4).

## Speed

Decoding reads the active weights once per token, so tokens per second ≈ memory bandwidth / active bytes per token. A dense 27B at 2 to 3 bits reads 7 to 9 GiB per token; a MoE with 3B active reads around 1 GiB. On the CPU the MoE models (Qwen 3.6 35B-A3B, gpt-oss 20B) should be several times faster than the dense 27Bs, at a similar quality. Real numbers come with `llama-bench` on the console.

## Community measurements

### PS5 Slim on firmware 10.01, PS5LM v0.12.0

[JFDishtim's report](https://github.com/cobanov/PS5LM/issues/6#issuecomment-7887297121)
compares initial decode with decode after filling about 30k tokens of q8 context.
A dash indicates a missing measurement.

| Model | Load | Prefill (tokens/s) | Initial decode (tokens/s) | At 30k (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5 2B Q5 KS | 21 s | ~1000 | 102 | 60 |
| K2 Horizon 3.7B Q5 KS | 40 s | 330 | 75 | 30 |
| Ministral 3 8B IQ4 XS | 53 s | — | 54 | — |
| Ornith 1.5 9B IQ4 XS | 61 s | 480 | 55 | 38 |

The reporter also saw a Ministral chat template error in OpenCode. The
template rejected the role order. To isolate this, first send a single user
turn to the same server and then try the client again. For a failing case,
report the ordered roles, tool-call positions, model filename and client
version. Omit message text, tool arguments and credentials.

### Qwen4-35B-A3B with expert streaming

In [edemir206's comparison](https://github.com/cobanov/PS5LM/issues/168#issuecomment-7756089980),
both runs used a PS5LM fork with a 6912 MiB expert cache, two draft tokens
and q8_0/q4_0 KV. Chat decode measured 37.4 tokens/s with IQ3_XXS and 30.9
with UD-Q4_K_M. Code decode measured 41.8 and 29.4 tokens/s respectively.

The runs used different engram formats and context limits. IQ3 ran at 96k.
Q4 loaded at 96k but ran out of device memory during decode, so the reporter
used 40k. These results describe those two configurations. They do not
isolate the effect of quantization or measure Q8_0 or BF16 performance.
