# Tier-3 NVMe QSA Block-LRU KV Engine (`0096-qsa-nvme-kv-block-lru.patch`)

Enables running **Qwen3.8-Flash-Next (177B-A4.6B MoE, 87.25 GiB `UD-IQ4_XS`)** natively on a single **PlayStation 5** (`12.1875 GiB` Direct Pool) up to **262,144 context tokens** while keeping **>2.0 GiB of contiguous Direct Pool free**.

## Design Summary

- **Opt-in via environment:** Set `LLAMA_QSA_NVME_KV=1` (zero behavior change when unset). Optional: `LLAMA_QSA_NVME_KV_PATH`, `LLAMA_QSA_NVME_SLOTS`, `LLAMA_QSA_NVME_MAX_U`, `LLAMA_QSA_NVME_THREADS`, `LLAMA_QSA_NVME_KV_KEEP=1`.
- **Fixed-budget CPU/GPU split:** Hot Block-LRU slabs (`L.gpu_k`/`L.gpu_v`, `~78 MiB` at default `2048` slots × 12 layers) live in aligned CPU flexible heap, while Vulkan Direct Pool holds only the `~31.7 MiB` compact/scratch staging buffer regardless of `n_ctx` (`64K`–`256K`).
- **Write-back NVMe cold store + HW CRC32C:** Dirty LRU blocks flush to the backing store only upon CLOCK eviction (eliminating per-token decode `pwrite()`s and cutting prefill writes ~4×). Cold misses load in parallel via `ParallelPreadPool` (`~396–426 MiB/s` measured on PS5 internal NVMe) with SSE4.2 `_mm_crc32_u64` / `_mm_crc32_u8` header + payload integrity and generation validation.
- **Explicit scheduler ordering:** `set_k` / `set_v` views are passed directly as inputs (`stage_args[5..6]`) to `ggml_custom_4d`, ensuring `ggml_backend_sched` enforces GPU→CPU completion and cached CPU staging.
- **QSA Indexer `q4_0`:** Supports quantized QSA indexer keys (`LLAMA_QSA_IDX_TYPE=q4_0`) to keep indexer VRAM minimal at 256K.
- **Compatible with APR Turbo:** Works alongside `0040-moe-stream.patch`, `0041-ps5-apr-prefetch.patch`, and `0042-ps5-apr-turbo.patch` (`~6.88 GiB/s` sustained APR DMA, zero `pread` fallback).

## Measured PS5 Native Baseline (v1 write-through, FW 10.60, `Qwen3.8-Flash-Next-UD-IQ4_XS`)

Runtime: `-b 256 -ub 256`, `LLAMA_QSA_NVME_KV=1`, QSA index `q4_0`, MTP off (checkpoint has no MTP weights).

| Stage | Live `n_ctx` | Boot | Prompt | Prefill (PP) | Decode (TG) | APR DMA | NVMe Read | QSA LRU Hit | Free Pool (Post) | Largest Block | Needle + 5/5 Code Tests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 64K | 65,536 | 13.71 s | 15,461 | 30.44 t/s | 4.88 t/s | 6,883 MiB/s | 396.5 MiB/s | 83.8% | 2,324.5 MiB | 2,320 MiB | PASS (5/5) |
| 96K | 98,304 | 13.38 s | 15,461 | 30.48 t/s | 4.85 t/s | 6,870 MiB/s | 395.7 MiB/s | 83.8% | 2,304.0 MiB | 2,304 MiB | PASS (5/5) |
| 128K | 131,072 | 13.58 s | 15,462 | 30.44 t/s | 4.85 t/s | 6,863 MiB/s | 397.5 MiB/s | 83.8% | 2,273.3 MiB | 2,272 MiB | PASS (5/5) |
| 192K | 196,608 | 13.49 s | 15,462 | 30.43 t/s | 4.82 t/s | 6,865 MiB/s | 397.8 MiB/s | 83.8% | 2,232.3 MiB | 2,234 MiB | PASS (5/5) |
| 256K | 262,144 | 13.38 s | 23,142 | 19.01 t/s | 2.62 t/s | 6,893 MiB/s | 426.5 MiB/s | 66.4% | 2,078.7 MiB | 2,074 MiB | PASS (5/5) |

## Review Fixes Applied (v2)

Thanks to `@Banan412` for the thorough code review on PR `#161`:
- Renumbered patch `0043` → `0096` (avoids colliding with `#134`'s `0043`–`0045` and `#157`'s `0094`).
- Switched from per-token write-through to **write-back on dirty eviction** and added **SSE4.2 hardware CRC32C** (`_mm_crc32_u64`/`_mm_crc32_u8`).
- Clamped `n_ubatch <= nvme_scratch_cap` unconditionally in `init_batch()` (`-ub > 256` safe).
- Fixed `clear(false)` to always call `nvme_engine->invalidate_all()`.
- Added explicit `set_k`/`set_v` view inputs (`stage_args[5..6]`) to `ggml_custom_4d` for scheduler dependency + cached CPU staging.
- Guarded `state_write()`/`state_read_sinfo()` after the `PARTIAL_ONLY` early return when `skip_kv_alloc` is active.
- Replaced hardcoded backing path with portable default + automatic `unlink()` on destroy, batched `seq_rm()` cell invalidation with RMW `valid_mask` masking, dynamic decode `u_view`, per-instance `nvme_stage_uds`, and dropped leftover debug `fprintf`s in `ggml-backend.cpp`.
