# Console facts

Measured on the project's test console. Payload numbers come from `probes/memprobe` and `probes/threadprobe`, run through shsrv.

## Setup

- PS5 Slim (CFI-2015), firmware 13.60
- Relapse through WebKit Autoloader v0.5.2 and Payload Manager (PLK)
- Autoload: kstuff-lite 1.11, ShadowMountPlus 1.7beta2, etaHEN 2.5B, ftpsrv 0.21.1, shsrv 0.20, klogsrv 0.9
- FTP upload from a Mac on the same network: about 61 MB/s

The Relapse kernel stage sometimes hangs and the console then shuts down, or sticks on "preparing to turn off" until the power button is held. That is the exploit's race, not anything PS5LM runs.

## Memory, for one payload process

| What | Value |
|---|---|
| Flexible memory configured / free | 8.00 / 7.97 GiB |
| malloc ceiling (256 MiB steps, pages touched) | 6.25 GiB |
| Largest single block (`posix_memalign`) | 6.00 GiB |
| Direct memory | none: size 0, allocation fails with `0x80020023` |

The flexible pool is shared with the system: holding about 6 GiB froze the home screen until the process ended. Plan on 4 to 5 GiB for model, context and buffers in a payload. Bigger models (Qwen 3.8 27B) need a process with direct memory, that is a native app.

Why a payload has no direct memory: elfldr starts every payload as a new process with budget 0 (`sys_budget_set(0)` before it executes SceSpZeroConf, `elfldr.c` in ps5-payload-dev/elfldr), the budget of a system app. `0x80020023` is `0x80020000 + EAGAIN`: the pool is empty, the call is not refused. etaHEN's jailbreak request changes a process's rights (uid, sandbox, authid), not its budget, and kstuff patches no budgets; every homebrew project using more than 6 GiB is a native app.

## CPU, for one payload process

- AVX, AVX2, FMA, F16C, BMI2; no AVX-512. 16 logical CPUs online.
- **Affinity mask `0xea00`: only CPUs 9, 11, 13, 14 and 15**, shared with system services. Sony priority 700 (normal) for the main thread and new threads.
- 1, 2 and 4 threads busy for a second each: fine.
- Busy-waiting on all five (llama.cpp's defaults: one thread per physical core, `--poll 50`) starved the system: services stopped answering and the console shut down twice. `patches/0001-ps5-safe-cpu-defaults.patch` makes the default thread count the allowed CPUs minus two and turns polling off.
- `--poll 0` only ends the spinning between graphs. ggml's barrier spins at every operation inside a graph whatever the poll value, so during generation every worker runs flat out: the thread count is the real load setting.
- Only CPUs 14 and 15 are the two halves of one core (SMT siblings are 2k and 2k+1, as PS5SX2 and PS5CEMU-HAR lay them out). 9, 11 and 13 share their cores with threads outside the payload.
- llama.cpp's `-C`, `--cpu-strict` and `--prio` did nothing here: ggml took the PS5 for an unsupported platform. `patches/0002-ps5-thread-affinity-and-priority.patch` maps them to `scePthreadSetaffinity` and `scePthreadSetprio`, only ever lowers priority, and leaves the main thread unpinned. Not measured yet (#7).

## llama.cpp

First run, Qwen3.5 0.8B Q4_K_M, `-t 2 --poll 0 -lm none`, 512 context:

| | |
|---|---|
| Load | 4.4 s |
| Prompt | 38.5 tok/s |
| Generation | 14.2 tok/s |

`llama-server` loads Granite 4.2 3B (2.1 GiB) with mmap, so mapping a model file works in a payload.

Chat through `llama-server` and `ps5/webui` in the PS5's browser (browser open, `-c 4096 -np 1 -lm none`, 3 threads from the safe defaults):

| Model | Prompt | Generation |
|---|---|---|
| Qwen3.5 0.8B Q4_K_M, thinking off | 67 tok/s | 13.1 tok/s |
| Granite 4.2 3B Q4_K_M | 0.6 tok/s | 0.2 tok/s |

llama.cpp's own web UI renders blank in the PS5 browser; `ps5/webui` (plain ES5) works.

## Payload memory gets paged out

Models over ~1 GB ran 10 to 65 times slower than their size suggests (Granite 4.2 3B at 0.2 tok/s, Qwen3.5 2B at 0.9 tok/s). The reason is paging, not the architecture: while the PS5 browser is in front, the system pages a background payload's memory out to disk. An idle ps5lm was found holding 6 MB of a 600 MB model; the next request paged it back in at 0.3 tok/s.

Locking the weights (`-lm mlock`) fixes it: Qwen3.5 2B went from 0.9 to **8.5 to 9.2 tok/s** and stayed at 1.4 GB resident. Locked pages come out of the pool the home screen needs, though: 1.4 GB locked was fine, **2.7 GB (Qwen3.5 4B) froze the console**. ps5lm locks every model and refuses files over 1.6 GB.

## Downloads

- Sony's `libSceHttp2` cannot send a request from a payload (`sceHttp2SendRequest` fails); plain sockets, DNS and TCP 443 work. ps5lm uses cpp-httplib over mbedTLS 3.6.7 with the Mozilla CA list.
- The kernel caps `SO_RCVBUF` at 64 KB, whatever is asked for. With the Hugging Face CDN ~150 ms away, one connection tops out at 0.9 MB/s.
- 16 connections fetching 8 MiB pieces in parallel: **about 12.5 MB/s** (Qwen3.5 4B, 2.6 GB, in 217 s).

### The title's writes slow down after about 2 GB (#41)

The app (a title) wrote downloads at 15 to 18 MB/s, then at about 1.2 MB/s after the first ~2.2 GB.
The limit is on the title's process, not the disk: in PS5SD's measurements, while the title's writes
were down to 1 to 2 MB/s, ftpsrv (a payload) wrote to `/data` at 78 to 89 MB/s in the same minute.

So `Market::fetch` has ftpsrv write the file (`ps5/app/ftp_writer.cpp`, ported from
[PS5SD](https://github.com/Darkatek7/PS5SD)). Each 32 MiB piece is held in memory until the ones
before it are written, then sent at its place with `REST <offset>` and `STOR <part path>` over one
loopback FTP connection. ftpsrv's `REST n` + `STOR` cuts the file at n and writes from there; a
`REST` past the end is refused (`551 Restart point beyond EOF`). A piece counts as done once ftpsrv
answers `226`, so `resume` only ever covers bytes in the file, and the first `STOR` of a resumed
download, at `resume`, cuts off whatever lies past it. For an ftpsrv without `EPSV` (up to 0.15, which
answers `502`) the data connection falls back to `PASV`. The SHA-256 check and the rename stay the
title's own; it can read, rename and unlink the files ftpsrv makes (uid 0, mode 0666).

Which ftpsrv:

- **2121**, the user's, once one test write of a byte to `/data/PS5LM/.ps5lm-ftp-check` through it
  worked (once per run of the app).
- Else **2123**, PS5LM's own copy (`/app0/payloads/ps5lm-ftpsrv.elf`, from `third_party/ftpsrv` at
  1.16-ng-stable with `patches/ftpsrv`). It listens on `127.0.0.1` only, for control and passive data
  connections, and runs as `ps5lm-ftpsrv`. Stock ftpsrv kills every process with its own name when it
  starts; with a name of its own this copy leaves the user's `ftpsrv.elf` on 2121 and PS5SD's
  `ps5sd-ftpsrv` on 2122 alone. When nothing listens on 2123, the app sends the ELF to elfldr on 9021,
  at most once per run, and waits up to 5 s for it. It shows "PS5LM: writing through ftpsrv on
  127.0.0.1:2123" and stays up until the console restarts. Something that listens on 2123 but does not
  answer is taken as busy and not started again.
- Else the app writes the file itself, as before, and the download line says "written without
  ftpsrv".

At exit, Sony's libc prints `[SceLibc] A heap error is detected` (SceLibcInternalHeap) after all work is done. After `main`, the SDK's start code unloads the modules the payload loaded and calls Sony's `exit()`, which runs the C++ static destructors while other threads may still run; the tools now leave through `_Exit` instead (`ps5/compat/exit.cpp`). Not yet checked on the console (#3).

## shsrv quirks

- Arguments are split on spaces with no quoting: put prompts in a file (`-f`).
- Programs need an absolute path; a relative one, and very long command lines, end with exit code 3 ("command not found").
- `kill` takes no `-9`; Payload Manager's `/process_kill?pid=N` works.
- `browse <URL>` opens the PS5's web browser.

## The native app on the GPU

PS5LM's app (`ps5/app`, PPSA99575) is a title, not a payload: it gets the console's direct memory and the GPU, through ggml-vulkan on PS5_Vulkan's RADV.

| What | Value |
|---|---|
| Direct memory for the title | 12.1875 GiB, 13.375 GiB on a PS5 Pro (11.4375 GiB up to v0.9.1); RADV reports it all as one device heap with `radv_enable_unified_heap_on_apu` (2/3 of it without) |
| Device | PlayStation 5 GPU (RADV NAVI21), Vulkan 1.4 |
| Qwen3.8-27B UD-IQ2_XXS, `-ngl 999 -lm none -c 4096 -ub 64` | loads in 82 s |
| Prompt | 35 to 50 tok/s |
| Generation | 21 tok/s on a short prompt, 9 tok/s after the web UI's 371-token prompt |

The pool is what `sceKernelGetDirectMemorySize()` returns, and `sce_sys/param.json` sets it. Up to v0.9.1 the app's file carried the `amm` block (`pagetableMemorySizeInMib` 256, 512 GiB address ranges) and the `kernel` block (256 MiB CPU and 256 MiB GPU page tables) of ps5-homebrew-ui's template, and the pool was 11.4375 GiB (12,280,922,112 bytes, from a user's log in #23). PS5_Vulkan's and PS5_RetroArch's titles declare no `amm` block and no page-table sizes and get 12 GiB (PS5_Vulkan measured on system software 6.02 to 12.70, PS5_RetroArch's probe on 12.09); that probe mapped an 11.875 GiB block from it and touched every word, so the default page tables hold a pool-sized mapping. Neither the GL stack nor RADV calls an AMM function (only `sceKernelAllocateDirectMemory` and `sceKernelMapDirectMemory`). The blocks are gone since; the app logs the pool and the flexible memory at start (`memory at start` in `app.log`). Not yet measured on 13.60. The flexible pool is the other part of the title's budget, 448 MiB by default: ProsperoEden declares 320 MiB in `kernel.flexibleMemorySize`, and its direct pool grows by the 128 MiB. PS5LM declares 256 MiB, and its direct pool is 12.1875 GiB instead of 12. The app's own CPU heap is in the direct pool; the flexible pool holds what libc and the system libraries take. On 11.60 (2026-11-11), 148 MiB of it was free at start, 132 MiB with a fleet worker running, and 111 MiB with the app serving a model with its screen (5.28 GiB of the direct pool still free). The pool follows `param.json` only when the title starts from the home screen: a restart for a model (LoadExec) keeps the pool the title started with.

What a title has to do differently from a payload, each found by a crash:

- **Never exit.** `exit()` and `_Exit` end in SIGSYS; the title waits for the shell to close it, as ps5-native-app-boilerplate's examples do. It hides the splash screen itself and posts notifications to show its state.
- **Imports that resolve to nothing.** Functions only `libScePosixForWebKit` or `libkernel_sys` define in the SDK's stubs are null in a title: `isatty` (llama.cpp's log setup jumped to address 0), `getnameinfo`, `mkstemp`, `readlink`, `link`, `symlink`, `pathconf`, `fork`. `ps5/app/compat_app.c` defines them, in an archive so the title exports nothing.
- **The SDK fork's `getaddrinfo` always fails**, and cpp-httplib resolves even the address it binds; `compat_app.c` has a numeric one. Its `accept4` is the title's own too, and logs `errno` when `accept` fails: with the payload's version the listener stopped 20 s into the first run.
- **No `HOME`**: llama.cpp throws looking for its cache directory without one.
- C++ exceptions and RTTI are off by default for the PS5 target and must be turned on for llama.cpp.

### Built-in MTP speculative decoding (`--spec-type draft-mtp`)

When a chat model's GGUF carries verified NextN/MTP tensors (checked in the tensor directory,
including the final shard of split GGUFs) on a supported architecture, and the single-layer MTP
draft context fits inside the remaining headroom without shrinking context length or KV precision,
the planner automatically adds `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-backend-sampling`.
With `#149` (`0029-server-seqrm-fallback.patch`) on `main`, multi-turn hybrid chats that cannot
rewind recurrent state fall back cleanly instead of aborting.

Measured on PS5 Slim (`Qwen3.8-27B UD-Q2_K_XL`, 64k `q4_0` KV, `-ub 256`, `--backend-sampling`):

| Workload | No MTP | Auto `draft-mtp` (`n_max=2`) | Delta |
|---|---|---|---|
| Stochastic preset (`temp=0.6`, `top_p=0.95`, `top_k=20`) | 21.16 tok/s | 22.85 tok/s (`65/118` accept) | +8.0% |
| Strict JSON schema grammar | 20.61 tok/s | 26.22 tok/s (`20/26` accept) | +27.2% |
| Multi-turn chat (Turn 2, prefix cached) | 21.12 tok/s | 23.61 tok/s (`34/58` accept) | +11.8% |

### Prompt batch

llama-server's `-ub` is how many prompt tokens go through the GPU at once. The planner first picks the
longest context and best KV cache at `kPromptUbatch` (64), then steps `-ub` up through `512`, `256`,
and `128` while the total still fits the device budget (`kPromptUbatchAuto` in `ps5/app/model_plan.hpp`).
That keeps context length and KV precision intact while giving roomy models faster prompt processing;
decision models and non-causal image encoders still get 2048. A larger batch needs larger compute
buffers, about 38 bytes a token per unit of feed-forward width (`0.28 GiB` extra at `-ub 512` on 27B,
`0.20 GiB` on 9B).

Measured on the console (12 GiB pool, flash attention on, 6,830-token prompt, 256 tokens generated):

| Model | Context / KV | `-ub` | Pool free when ready | Prompt | Generation |
|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q2_K_XL | 64k / `q4_0` | 64 | 1.26 GiB | 118.1 tok/s | 19.9 tok/s |
| Qwen3.8-27B UD-Q2_K_XL | 64k / `q4_0` | 128 | 1.22 GiB | 130.4 tok/s | 19.8 tok/s |
| Qwen3.8-27B UD-Q2_K_XL | 64k / `q4_0` | 256 | 1.14 GiB | 140.2 tok/s | 19.8 tok/s |
| Qwen3.8-27B UD-Q2_K_XL | 64k / `q4_0` | 512 | 0.98 GiB | 144.5 tok/s | 19.8 tok/s |
| Qwen3.8-27B UD-Q2_K_XL | 131k / `q4_0` | 128 | 0.06 GiB | 130.4 tok/s | 19.8 tok/s |
| Ornith-1.5-9B Q4_K_M | 64k / `q8_0` | 64 | 5.27 GiB | 402.8 tok/s | 50.4 tok/s |
| Ornith-1.5-9B Q4_K_M | 64k / `q8_0` | 256 | — | 484.3 tok/s | 50.4 tok/s |
| Ornith-1.5-9B Q4_K_M | 64k / `q8_0` | 512 | 5.04 GiB | 499.7 tok/s | 50.3 tok/s |
| Ornith-1.5-9B Q4_K_M | 262k / `q8_0` | 512 | 1.47 GiB | 497.3 tok/s | 50.3 tok/s |

At 131k on Qwen3.8-27B, `-ub 256` fails to allocate the context while `-ub 128` fits and runs at full
speed, which is why the console planner steps `-ub` down before touching context length. Fleet-managed
splits (`fleet/planner.py`) and single-console replicas (`fleet/devices.py`, which keep Fleet's 512 MiB
PS5 reserve) default to `-ub 256` (see `docs/FLEET.md`), with `replica_args(..., ubatch=...)` available
when a tighter context needs a smaller batch. `scripts/bench-ubatch.py` measures speed and memory on
the console, size by size.

### On-device sampling (`--backend-sampling`)

The model planner passes `--backend-sampling` by default for chat models (omitted for decision
models, which read raw logits off a single forward pass). With patches `0018`, `0035`, and `0036`,
sampling stays on the GPU across default stochastic presets, strict JSON grammars, lazy tool-call
grammars, and reasoning budgets, while automatically falling back to host logits for `logprobs`,
penalties, and `/v1/introspect` (`0009`).

Measured on PS5 Slim (`Ornith-1.5-9B Q4_K_M`, 16k `q8_0` KV, `-ub 256`):

| Workload | Host sampling | `--backend-sampling` | Delta |
|---|---|---|---|
| Stochastic preset (`temp=0.6`, `top_p=0.95`, `top_k=20`) | 53.35 tok/s | 54.24 tok/s | +1.7% |
| Strict JSON schema grammar | 47.11 tok/s | 49.45 tok/s | +5.0% |
| Tool call (lazy grammar) | 52.70 tok/s | 53.93 tok/s | +2.3% |
| Reasoning budget (`48` tokens) | 53.24 tok/s | 54.21 tok/s | +1.8% |
| `logprobs` + `repeat_penalty` (host fallback) | 41.91 tok/s | 41.85 tok/s | 0.0% |

### Probes

Measurements the app makes only when the PC asks, each on a thread of its own, with the results in
`app.log` (`ps5/app/probes.cpp`). They are for decisions not taken yet, such as reading MoE experts
from a drive instead of holding them in memory (Qwen3.8-Flash-Next on the roadmap).

| `scripts/ps5lm-app.sh` | Logs |
|---|---|
| `bench-read <model file>` | Sequential reads (8 MiB, up to 2 GiB), then three seconds each of random reads of 64 KiB, 256 KiB, 1 MiB and 4 MiB with one and four threads, through the cache and with `O_DIRECT`: MB/s, reads a second, median and p99 latency |
| `bench-memory` | The direct pool and what the system keeps of a nominal 12 GiB, its largest free block, the flexible pool; with no model loaded, also the largest block that allocates and maps, given back at once |
| `bench-write` | Write speed by method to the data folder and a USB drive |
| `bench-park [GiB]` | The write path of parked state ([FLEET.md](FLEET.md#parked-state)), sustained: that many GiB (4) in 8 MiB pieces through ftpsrv to the data folder, `/mnt/usb0` and `/mnt/ext0`, the speed of every GiB, then read back in 8 MiB reads and checked; on the two drives also the title's own writes. Works beside a running worker |
| `memory` | One `memory asked` line: pools, CPU heap and ggml's devices |
| `memory each` / `memory off` | A `memory after a request` line after every request, and `memory after the trim` after its heap trim; or no more |
| `trim` | Trims the heap now, between a `memory before trim` and a `memory after trim` line |
| `trim on` / `trim off` | The heap trim 0.25 s after each request and every 10 s (on by default) |

The memory line ends with exact figures, for example `[MiB: largest 1843, heap 973 in 412 segments, in use 920,
walk 2.1 ms, trim 0.4 ms, requests 12, in flight 0]`: the largest free block of the direct pool, the CPU heap's
mapped direct memory and in how many segments, what of it is in blocks handed out, and llama-server's POST requests
ended and in flight. The heap is the payload SDK's with [`patches/sdk`](../patches/sdk/README.md); its trim hands
segments with nothing left in them back to the pool the GPU shares.

Point `bench-read` at a model of several GiB on the drive in question (internal storage, the M.2
drive or USB), so the cache holds little of it; the `O_DIRECT` lines are the drive itself.

### Switching models

Unloading a model in the running app leaves part of its GPU memory held: with Qwen3.8-27B UD-IQ2_XXS at 64k, the pool went from 11.01 GiB free before loading to 5.77 GiB free after `llama_server` returned, and ggml's Vulkan figure fell the same way, so the next model could not get its KV cache. The app therefore changes model by restarting itself: it writes the choice to `/data/PS5LM/model.txt` (read once by the new process, then deleted, so a plain launch loads nothing and opens the library) and calls `sceSystemServiceLoadExec("/app0/eboot.bin", NULL)`. The system replaces the process (`Kill for LoadExec(0x11d) => 0`, then a new `EXEC`) without the crash reporter, and the new process starts from the whole pool (11.01 GiB free). Where the memory is held is still open.

### The dashboard on the console

ps5-homebrew-ui draws through ps5-opengl in the same title as RADV: the GL stack is linked as one object with only its GL/EGL API global (4,399 symbol names collide with RADV's Mesa otherwise), `sceAgcInit` runs once for both drivers (`--wrap`), and the GL runtime's thread-local initialiser `_ZTH23_mesa_glapi_tls_Context` is an empty function, as ProsperoAI has it. The screen costs about 0.35 GiB of the pool (11.38 to 11.03 GiB free). The app can be driven from a PC without a controller: `scripts/ps5lm-app.sh close|deploy|launch|screenshot|load|unload`.

ShadowMountPlus registers a title once and copies its icon and backgrounds then; replacing them later needs a re-registration. Uninstalling to force one hit "Register failed: TitleDir bridge unavailable" after ShadowMountPlus had logged `stale cave bridge detached`; reloading ShadowMountPlus fixed it.
