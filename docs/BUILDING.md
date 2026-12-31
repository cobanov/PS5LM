# Building PS5LM

The app is a PS5 title (`ps5/app`, PPSA99575): llama-server linked with ggml-vulkan against
[PS5_Vulkan](https://github.com/mihawk-99/PS5_Vulkan)'s RADV build, a dashboard drawn with
[ps5-homebrew-ui](https://github.com/blackbearreloaded/ps5-homebrew-ui), packed as a title folder for
ShadowMountPlus. The build runs on x86-64 Linux; PS5_Vulkan supports Arch (CachyOS), and Fedora 44
works too.

## How it works

- **A title, not a payload.** llama-server is linked into an fSELF `eboot.bin` with a clean-room
  `libc.prx` and registered through ShadowMountPlus. Titles may not `exit()`, some libc imports
  resolve to nothing, and `getaddrinfo`, `accept4`, `HOME` and `localeconv` need replacing
  (`ps5/app/compat_app.c`); each was found by a crash.
- **The GPU.** ggml-vulkan on RADV with no Vulkan loader, and RADV's unified heap for the whole direct-memory
  pool in one heap. A GPU submission is costly here (its words copied, a cache flush, a state reset); measured,
  fewer of them did not make generation faster.
- **The screen.** ps5-homebrew-ui through ps5-opengl, in the same process as RADV. The two Mesa builds
  share 4,399 symbol names, so the GL stack is linked with only its API visible.
- **Switching models.** Unloading in place leaves about 5 GiB of the pool held, so the app restarts
  itself (LoadExec) for each switch.
- **The requests on Home.** llama-server calls three weak hooks (`patches/0007`) with each POST's body,
  the answer as it is sent and the status; `ps5/app/activity.cpp` turns them into text.
- **HTTPS.** Downloads use the system's libSceHttp2 and libSceSsl, so the app carries no TLS library.
- **What a title cannot do.** Read sensors, see real free space, or start processes. ps5-exporter, a
  payload the app sends to elfldr, covers the first two.
- **Downloads write through ftpsrv.** A title's writes slow to about 1.2 MB/s after 2.2 GB, a
  payload's do not, so `Market::fetch` sends each piece to a loopback ftpsrv with `REST`/`STOR`
  (`ps5/app/ftp_writer.cpp`): the user's on 2121, else the app's own copy on 2123, which
  `build-app.sh` builds from `third_party/ftpsrv` with `patches/ftpsrv` and bundles as
  `payloads/ps5lm-ftpsrv.elf` ([CONSOLE.md](CONSOLE.md#the-titles-writes-slow-down-after-about-2-gb-41)).

## Build

For the automated, pinned-source Debian build and its validation limits, see
[CI validation](CI.md). `scripts/test-native-build.sh` builds and statically checks
the existing app without a console, model download, or proprietary firmware.

On Arch, the host packages (or run them in an `archlinux` container with the repository mounted):

```sh
pacman -S base-devel clang llvm lld cmake ninja meson glslang python-mako python-yaml python-packaging \
  python-setuptools spirv-tools spirv-headers spirv-llvm-translator libclc vulkan-headers shaderc \
  imagemagick ffmpeg rsync libxml2 elfutils xxd python-numpy python-fonttools python-brotli librsvg
```

PS5_Vulkan and its forks go in `.deps/src`, at the revisions PS5_Vulkan pins (its
`tools/setup-native-dependencies.sh` and `tools/build-radv.sh` name them); RADV gets the four
patches in [patches/mesa](../patches/mesa/README.md):

```sh
git clone --recursive https://github.com/cobanov/PS5LM && cd PS5LM
mkdir -p .deps/src && cd .deps/src
git clone https://github.com/mihawk-99/PS5_Vulkan
# PS5_Mesa and PS5_PayloadSDK at the pinned commits, then:
(cd PS5_Mesa && git am ../../../patches/mesa/*.patch)
(cd PS5_Vulkan && bash tools/setup-native-dependencies.sh &&
  PS5_MESA_REVISION=$(git -C ../PS5_Mesa rev-parse HEAD) bash tools/build-radv.sh release && make app)
cd ../..
scripts/build-app.sh        # build/app-ps5/title/PPSA99575
scripts/release-app.sh      # build/release/ps5lm-app-vX.Y.Z.zip and its .sha256
```

The updater reads ZIPs with [miniz 3.1.2](https://github.com/richgel999/miniz/releases/tag/3.1.2).
`scripts/prepare-miniz.sh` uses `curl`, `sha256sum` and `unzip` for both the app build and the
native updater tests. For an offline build, put the release's `miniz-3.1.2.zip` at
`.deps/miniz-3.1.2/miniz.zip` first. The script checks the pinned SHA-256 even for a cached ZIP.

BlackBearReloaded's repositories, ps5-homebrew-ui and ps5-opengl, are no longer on GitHub. The
submodule comes from a mirror at the same commit. `build-app.sh` gets the ps5-opengl SDK through
ps5-homebrew-ui's `tools/fetch-opengl-sdk.sh`, whose download now fails, and so does the mirror
this page used to name. The
[deps-ps5-opengl-1.0.0](https://github.com/cobanov/PS5LM/releases/tag/deps-ps5-opengl-1.0.0)
release holds the SDK as that script extracts it; unpack it into
`third_party/ps5-homebrew-ui/.deps/ps5-opengl/`:

```sh
mkdir -p third_party/ps5-homebrew-ui/.deps/ps5-opengl
curl -fL https://github.com/cobanov/PS5LM/releases/download/deps-ps5-opengl-1.0.0/ps5-opengl-sdk-1.0.0.tar.gz \
  | tar -xz -C third_party/ps5-homebrew-ui/.deps/ps5-opengl
```

The archive is a repack, so its own hash is not the original's; the script still checks the SDK
manifest against its pinned sha256 and every file against the manifest.

`make app` builds PS5_Vulkan's host tool and `libc.prx`, which `build-app.sh` uses; its own demo title
may fail to link at PS5_Vulkan's HEAD, which does not matter here.

## On the PC

```sh
scripts/preview-app-ui.sh                          # every screen to build/app-preview/*.png (Mesa, no console)
PS5_HOST=<console IP> scripts/ps5lm-app.sh cycle   # close, deploy, launch; also close|deploy|launch
PS5_HOST=<console IP> scripts/ps5lm-app.sh load /data/PS5LM/models/<file>.gguf
PS5_HOST=<console IP> scripts/ps5lm-app.sh screenshot out.bmp
```

- The app closes itself on request (`/data/PS5LM/quit`), so nothing is killed while it draws.
  Launching sends `build/app-ps5/launch-PPSA99575.elf` (`ps5/app/launch_app.c`, built by
  `build-app.sh`) to elfldr; it starts the title for the foreground user with `sceLncUtilLaunchApp`.
  A title started without a user (shsrv's `launch`) is ended by the system after about 20 seconds.
- `/data/PS5LM/app-args.txt` (one argument a line) overrides the planner. `/data/PS5LM/env.txt` (one
  `NAME=value` a line) sets `RADV_`, `MESA_`, `ACO_`, `GGML_`, `LLAMA_` and `PS5LM_` switches before the
  GPU opens. `PS5LM_SCREEN=off` there starts the app without its screen, leaving its memory to the model;
  remove the line and restart PS5LM (a `load` request restarts it too) to bring the screen back.
  `PS5LM_BUSY_FPS=10` draws the dashboard ten times a second instead of sixty while the model answers and
  nobody uses it. It is off unless set: what it gives is not measured on a console yet (docs/AUDIT.md).
- The artwork comes from SVG: `brand/build.py` draws the icon and the home screen background with
  their letters outlined (see `brand/README.md`), and `scripts/render-artwork.sh` renders them to PNG.
  `scripts/bake-fonts.sh` bakes Manrope for the dashboard.

| Path | What |
|---|---|
| `ps5/app` | the app: dashboard, planner, suggestions, downloads, the request feed, llama-server on the GPU |
| `third_party/llama.cpp` | upstream llama.cpp, pinned as a submodule |
| `third_party/ps5-homebrew-ui` | the UI toolkit |
| `third_party/ftpsrv` | drakmor's ftpsrv at 1.16-ng-stable, the app's loopback copy for downloads |
| `third_party/fonts` | Manrope (OFL) |
| `patches/` | PS5 changes to llama.cpp, kept small; `patches/mesa` the driver's, `patches/ftpsrv` ftpsrv's |
| `ps5/compat`, `probes/` | the payload build's libc additions and memory probes ([PAYLOAD.md](PAYLOAD.md)) |
| `scripts/` | build, release, artwork, deploy and console tools |

## Switches in `env.txt`

The patches read about 90 `LLAMA_` and `GGML_` names. The ones meant to be set are these; the rest tune one
kernel or one cache policy and are listed with a plan for each in [AUDIT.md](AUDIT.md). An argument in
`app-args.txt` wins over its `LLAMA_ARG_` name.

| Name | What |
|---|---|
| `LLAMA_ARG_CACHE_DISK`, `_MIB`, `_PRESAVE_MS` | the prompt cache on the drive: its folder, its size, and how long a chat is idle before it is saved (`--cache-disk`, `--cache-disk-mib`, `--cache-disk-presave-ms`) |
| `LLAMA_ARG_MOE_STREAM` | read the experts that are not in the GPU cache from the model file (`--moe-stream`, needs `--moe-cache-mib`) |
| `LLAMA_ARG_SYS_CACHE_DIR`, `_MIB`, `_ENTRIES`, `_ANCHORS` | keep the state of system prompts across restarts (`--sys-cache-dir` and the rest). The app does not set it |
| `LLAMA_SYS_CKPT_MIN` | the shortest system prompt, in tokens, that gets a checkpoint of its own (1024; 0 for none) |
| `LLAMA_ARG_SLOT_PARK_PATH` | where idle chats are parked (`--slot-park-path`, see FLEET.md) |
| `LLAMA_ARG_CORS_ORIGINS` | the websites that may use the server from a browser, comma separated (`--cors-origins`), such as `https://chat.example.com`. The app sets `localhost`: only the server's own page. `*` lets every website in. A host name in the list is also accepted as the console's own name |
| `LLAMA_API_KEY` | API keys, comma separated. They work beside the one in **Settings > Chat > API key**, which is the only one the screen shows |
| `LLAMA_TOOLS_ROOT` | the one folder the file tools see. The app sets its scratch folder |
| `GGML_RPC_PARK_DIR`, `_GB`, `_RESERVE_GB` | an RPC worker's own park folder, its size limit (128) and the room it leaves free (16) |
| `GGML_RPC_NO_GRAPH_FREE` | an RPC client does not tell its workers to free old graphs |

For finding a problem: `GGML_VK_CPU_PROF=1` (CPU time per step of the Vulkan backend; `GGML_VK_CPU_PROF_EVERY` sets how often it prints),
`GGML_VK_PRERECORD_MAX_FLOPS=0` (no pre-recorded command buffers), `GGML_VK_UMA_HOST_READ=0` (no direct reads of
GPU memory), `GGML_VK_FENCE_SPIN_ITERS`, `LLAMA_MOE_CACHE_TRACE=<file>`, `LLAMA_DISK_NT_COPY`, `LLAMA_APR_PIPELINE`,
`LLAMA_APR_PREFETCH_K` and `LLAMA_APR_SHADOW_K` (APR-TURBO.md). `LLAMA_PARK_DIE_AT`, `GGML_RPC_PARK_DIE_AT` and
`LLAMA_REPLY_AS_GENERATED_TEST_REJECT` are for tests only.
