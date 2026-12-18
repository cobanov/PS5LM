# pprpack & PS5 Hardware APR MoE Streaming

`pprpack` packs large GGUF models (and `eboot-ppr.bin`) into PlayStation 5 PPR packages
so PS5LM can read model shards directly from `/app0/` via Sony's hardware AMPR/APR DMA
engine (`libSceAmpr.prx`) instead of CPU-driven `/data/` POSIX `pread`.

## What this enables

- **On-demand MoE expert streaming (`--moe-stream`, `patches/0040-moe-stream.patch`)**:
  Streams cold Mixture-of-Experts weights directly from SSD on demand with an LRU cache
  (`--moe-cache-mib <MiB>`), allowing 35B–120B+ sparse MoE models to run on a 12 GiB PS5.
- **Non-blocking hardware APR prefetcher (`patches/0041-ps5-apr-prefetch.patch`)**:
  Batches expert DMA reads through PS5 hardware APR and overlaps prefetching with GPU compute.
- **Zero default overhead**: Normal resident models that do not pass `--moe-stream` follow
  the standard Vulkan path unchanged.

## Building `pprpack`

```sh
make -C tools/pprpack
```

`pprpack.c` compiles cleanly on both Linux (for host packaging) and PS5/FreeBSD (for
on-console packaging and in-place `patch-param` / `copy-file` updates).

## Basic workflow

1. Build PS5LM (`scripts/build-app.sh` produces both `title/<TITLE_ID>/eboot.bin` and
   `eboot-ppr.bin` signed for PPR packages).
2. Stage `eboot.bin` (`eboot-ppr.bin`), `sce_sys/`, and `models/*.gguf` into a directory.
3. Pack into a PPR PKG using `pprpack` and install on the console so the model is mounted
   under `/app0/models/`.
4. Launch `llama-server` with `-m /app0/models/<model>.gguf --moe-stream --moe-cache-mib <MiB>`.
