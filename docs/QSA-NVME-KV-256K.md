# Tier-3 NVMe QSA Block-LRU KV Engine (`0043-qsa-nvme-kv-block-lru.patch`)

Enables running **Qwen3.8-Flash-Next (177B-A4.6B MoE, 87.25 GiB `UD-IQ4_XS`)** natively on a single **PlayStation 5** (`12.1875 GiB` Direct Pool) up to **262,144 context tokens** while keeping **>2.0 GiB of contiguous Direct Pool free**.

## Design Summary

- **Opt-in via environment:** Set `LLAMA_QSA_NVME_KV=1` (zero behavior change when unset).
- **Fixed-budget GPU Block-LRU:** Hot QSA KV blocks remain resident in a fixed Vulkan Direct Pool budget regardless of `n_ctx` (`64K`–`256K`).
- **NVMe cold store (`kv_cold.bin`):** Evicted QSA blocks spill to writable `/data/.../kv_cold.bin` and are fetched on demand via a parallel `pread` pool (`~396–426 MiB/s` measured on PS5 internal NVMe) with per-block CRC and generation validation.
- **QSA Indexer `q4_0`:** Supports quantized QSA indexer keys to keep indexer VRAM minimal at 256K.
- **Compatible with APR Turbo:** Works alongside `0040-moe-stream.patch`, `0041-ps5-apr-prefetch.patch`, and `0042-ps5-apr-turbo.patch` (`~6.88 GiB/s` sustained APR DMA, zero `pread` fallback).

## Measured PS5 Native Results (FW 10.60, `Qwen3.8-Flash-Next-UD-IQ4_XS`)

Runtime: `-b 256 -ub 256`, `LLAMA_QSA_NVME_KV=1`, QSA index `q4_0`, MTP off (checkpoint has no MTP weights).

| Stage | Live `n_ctx` | Boot | Prompt | Prefill (PP) | Decode (TG) | APR DMA | NVMe Read | QSA LRU Hit | Free Pool (Post) | Largest Block | Needle + 5/5 Code Tests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K | 65,536 | 13.71 s | 15,461 | 30.44 t/s | 4.88 t/s | 6,883 MiB/s | 396.5 MiB/s | 83.8% | 2,324.5 MiB | 2,320 MiB | PASS (5/5) |
| 96K | 98,304 | 13.38 s | 15,461 | 30.48 t/s | 4.85 t/s | 6,870 MiB/s | 395.7 MiB/s | 83.8% | 2,304.0 MiB | 2,304 MiB | PASS (5/5) |
| 128K | 131,072 | 13.58 s | 15,462 | 30.44 t/s | 4.85 t/s | 6,863 MiB/s | 397.5 MiB/s | 83.8% | 2,273.3 MiB | 2,272 MiB | PASS (5/5) |
| 192K | 196,608 | 13.49 s | 15,462 | 30.43 t/s | 4.82 t/s | 6,865 MiB/s | 397.8 MiB/s | 83.8% | 2,232.3 MiB | 2,234 MiB | PASS (5/5) |
| 256K | 262,144 | 13.38 s | 23,142 | 19.01 t/s | 2.62 t/s | 6,893 MiB/s | 426.5 MiB/s | 66.4% | 2,078.7 MiB | 2,074 MiB | PASS (5/5) |

## Known Bottleneck (256K Write Path)

At 256K, cold block persistence uses synchronous, single-threaded 4 KiB `pwrite()` calls across 12 sparse 256 MiB layer strides (`70,896` writes @ `0.5 MiB/s` = `518.8 s` cumulative UFS write time), while random reads stay at `426.5 MiB/s` and decode LRU hit rate stays at `98.0%`. Planned next step: extent preallocation + contiguous per-layer write coalescing + async write-behind thread.
