# Audit, December 2026

This is a review of the whole project at `cb9c7e3`, with the fixes made after it on the branch
`audit/2026-12-hardening`. The audit itself was done on a PC. On 2026-12-24 the branch ran on a PS5 Slim
(software 13.60): see "Console tests". Other speeds on the PS5 are quoted only where the repository already
had a measurement, and the source is named.

Paths that start with `src/`, `common/`, `ggml/` or `tools/` are in `third_party/llama.cpp` with the
whole patch stack applied. Line numbers are from the audited commit.

- **confirmed**: reproduced by running the code.
- **suspected**: found by reading, not reproduced.
- Status: **fixed**, **open**, **needs a console**, **your call** (a question at the end), **rejected**.

## Findings

### High

| # | Finding | Evidence | Status |
|---|---|---|---|
| F1 | One file name that is not UTF-8 wipes all settings | confirmed | fixed, 8242df9 |
| F2 | A damaged `downloads.json` crashes the app at every start | confirmed | fixed, c7eea21 |
| F3 | An odd Hugging Face search answer crashes the app | confirmed | fixed, c7eea21 |
| F4 | A finished download is deleted when it cannot be read for the check | confirmed | fixed, 10e922b |
| F5 | The system prompt cache can restore the state of another model | confirmed | fixed, 3ec2b4b |
| F26 | The disk prompt cache restores the state of a model file that was replaced | confirmed | fixed, f9a3805 |
| F29 | Gemma 4 ends the app while it loads | confirmed on a PS5 | fixed, 95ce915 |
| F30 | The disk prompt cache is lost each time the app ends | confirmed on a PS5 | fixed, ad4d9cd |
| F6 | The system prompt cache ignores LoRA adapters | confirmed | fixed, 0712681 |
| F7 | A steered answer (interventions) stays in the caches and changes later answers | confirmed | fixed, 0712681 |
| F8 | One failed read of a MoE expert ends the app | suspected | open, needs a console |
| F9 | With file tools off, any website can use the console | confirmed | fixed, 31e9438 |
| F10 | With file tools on, DNS rebinding still gets through on the LAN address | confirmed | fixed, 4da5188 |
| F11 | Debug reports can leak part of a key or a password in a URL | confirmed | fixed, 8013b9b |
| F12 | `scripts/apply-patches.sh` deletes hand edits without a word | confirmed | fixed, 32319de |

**F1. `ps5/app/settings.cpp`, `save_settings`.** The file is truncated first and the JSON is made after
that. `dump()` throws on a `default_model` that is not UTF-8 (a file name from a USB drive is enough), so the
app aborts and `settings.json` stays at 0 bytes. The next start loads the defaults. Any crash or power
loss during the write has the same result. Fix: build the text first, replace bad bytes, write a new file, rename it.

**F2. `ps5/app/market.cpp:549-607`, `save_queue` and `load_queue`.** `load_queue` runs on the main thread
at start (`main.cpp:1315`) and trusts the types in the file. `[1]`, `[{"repo":null}]` and
`"bytes":"12"` each abort the app, so it can never start again until the file is removed by hand. The write is
not atomic either, and its `dump` can throw when a note was cut in the middle of a character.

**F3. `ps5/app/market.cpp:373-376`, `search`.** `[{"id":123}]`, `[{"id":null}]`,
`[{"id":"a/b","downloads":"many"}]` and `[5]` throw on the browse thread, which ends the app. It needs only one
changed field on the server side, or a proxy that answers with other JSON.

**F4. `ps5/app/market.cpp:1009-1037`.** When the full `.part` file cannot be opened for the SHA-256 check,
the hash of nothing is compared, the check fails, and the file (many GB) is deleted. A read error in the middle has
the same result. Fix: a file that cannot be read is an error of its own and stays on the disk.

**F5. `tools/server/server-context.cpp:2230-2276`, `sys_cache_fingerprint`.** The fingerprint covers the
shape of the model and not its weights. A second model of the same shape (a fine-tune, another quantization with the same
types) restored the first one's state and gave a different greedy answer. The app does not pass
`--sys-cache-dir`, so only people who start the server by hand are at risk.

**F6. Same file, save at 3476-3584, restore at 5218-5290.** The state is saved and restored without looking at the
LoRA adapters or their scale. A request with an adapter gets the state made without it, and the other way round.

**F7. Same file, 5687-5694, 1002-1031, 3196-3213.** A state made while an intervention was active is saved to the
system prompt cache. A cancelled request with an intervention also leaves its changed state in the slot, because only the
normal end of a request clears it. Later requests then give changed answers with no sign of it.
`docs/INTROSPECTION.md` promises the opposite. Introspection is off by default.

**F8. `src/llama-moe-cache.cpp:1528, 1879, 2207, 2235`.** A failed `pread` ends in `GGML_ABORT`. Pulling out the USB
drive with the model is enough. The abort is there because the slot map already counts on the data, so an error cannot
just be returned: the cache has to be emptied too. See "Left open".

**F26. `tools/server/server-context.cpp:2095`, `hash_file_identity`.** Found while fixing F5. The disk prompt cache knows a model
by its file's name, size and first 64 KiB, and in a real model those 64 KiB are all tokenizer. A new version of
a model saved under the old name (an updated quantization has the same size) got the old one's state: 268 cached tokens and a
different greedy answer. The app uses this cache when the user turns it on. The weights' hash of F5 is now kept in a small file beside
the entries (`ps5lm_model.id`), so the format and the existing caches stay as they are.

**F9. `common/arg.cpp:957-961`, `tools/server/server-http.cpp:147, 452-459`.** Turning tools on limits CORS to
localhost. Turning them off puts it back to `*`. A page on `http://evil.example` could then send chat requests, read the
answers and read `/props`. So the setting that sounds safer opens the console to every website the user visits.

**F10. `tools/server/server-http.cpp:121-124, 155-162`.** The guard against DNS rebinding checks the `Host` header only on
loopback connections. On the LAN address, a page whose name resolves to the console wrote a file through
`write_file`. The attacker needs to know or guess the console's address.

**F11. `ps5/app/report.cpp:67-79`, `value_end`.** `LLAMA_API_KEY=alpha,beta` becomes `[removed],beta`. The same
happens after `;`, for `--api-key alpha,beta`, and for the second entry of a JSON list. A password in
`https://user:password@host/` is not removed at all.

**F12. `scripts/apply-patches.sh:42-66`.** Run it, edit the submodule by hand, run it (it accepts the dirty tree and
stamps it), change a patch, run it again: `git reset --hard` and `git clean` delete the edit and new files.

**F29. `patches/0012` with `src/models/gemma4.cpp:643`.** Patch 0012 builds the attention mask on the GPU. Gemma 4's
graph drops the tokens without an output before its last layers and copies their mask rows on the host, with an assert
that the mask is in host memory. Load Gemma 4 E4B on the console: the app ends after about a minute, and only `app.log`
says why. The tests run on the CPU, where every buffer is host memory. v0.12.0 has the same llama.cpp and the same patch;
v0.11.0 has neither. A user of v0.12.0 can put `LLAMA_KQ_MASK_HOST=1` in `env.txt`.

**F30. `server-slot-sched.cpp:945`, `~server_prompt_cache`.** Only the destructor writes the list of saved prompts
(`ps5lm_ckpt_manifest.bin`), and a start removes every file the list does not name. On a PS5 the app ends without running
destructors, so no saved prompt ever outlived it. The tests stopped the server with a signal it handles. The list is now
also written when the server is idle and the saved prompts changed.

### Medium

| # | Finding | Evidence | Status |
|---|---|---|---|
| F13 | `X-Tool-Runtime: ssh:host` in a request leaves the tools folder (`server-tools.cpp:837-865, 2123-2138`). It started `ssh` on a PC. On the PS5 it should only fail, since a title has no `fork` | confirmed on a PC | fixed, e15621d |
| F14 | File tools follow a symlink out of the tools folder (`server-tools.cpp:306-343`). `..` and absolute paths are handled correctly. No tool can make a symlink, and a title cannot either | confirmed on a PC | fixed, e15621d |
| F15 | Chat bodies such as `"content":["hi"]` or `"role":5` throw inside the Home feed hook (`activity.cpp:62, 95, 152`). The request fails before llama-server sees it, and the "in flight" count stays one too high until a restart | confirmed | fixed, 64655b7 |
| F16 | A stream that begins with a keepalive line (a long prompt) is not seen as a stream (`activity.cpp:259`). Home shows no answer, and the whole buffer is parsed again for every chunk | confirmed | fixed, 64655b7 |
| F17 | A model search started while another one runs is dropped, and the first answer is thrown away too (`market.cpp:326`). The page stays on "Searching" | confirmed by its test | fixed, 400de51 |
| F18 | File names with a space, `#` or `?` are not encoded in download URLs (`market.cpp:405, 462, 771`) | confirmed by its test | fixed, 69e884b |
| F19 | Request files keep only the first word (`main.cpp:298`), so `ps5lm-app.sh load` fails for a path with a space and `search` looks for one word | suspected | fixed, 01b0b1b |
| F20 | On a full disk the prompt cache deletes every other entry before it finds out that there is still not enough room (`server-slot-sched.cpp:2110-2164, 2860-2889`). On the PS5 `statvfs` always answers 16 GiB, so this check does nothing there | confirmed by its test | fixed, a721ca7 |
| F21 | The system prompt cache checks its size limit only after writing the whole state (`server-slot-sched.cpp:6103-6118`), and never counts or removes files of other models (5764-5768) | suspected | size check fixed, bccab48; files of other models open |
| F22 | Two chat requests at once share the static buffer of `localtime` (`common/chat.cpp:40`). A template that prints the date can get a wrong one. This is an upstream bug | confirmed with TSan | fixed, c3cdb74 |
| F23 | Directory loops that throw when a folder disappears (`server-slot-sched.cpp:915, 931, 5744`) | suspected | fixed, b8e4263 |
| F24 | A redirect from `https` to plain `http` is followed (`fetch.cpp:159`). Downloads from the model page have a SHA-256 to catch a changed file, `fetch` from the PC does not | suspected | fixed, 77f5219 |
| F25 | The Fleet API without a key does not check `Host` on GET (`fleet/router.py:141-153`), so a rebinding page can read `/v1/models` and `/props`. POST is refused | confirmed by its test | fixed, 164fd9e |
| F27 | `--cors-origins` with two or more websites lets none of them in: the whole list goes into `Access-Control-Allow-Origin` (`server-http.cpp:481`), and a browser takes one name. This is an upstream bug | confirmed | fixed, c89c348 |
| F28 | The check of each request reads the settings while loading a model writes them (`server-http.cpp:459`, `server-context.cpp:2290`). The values do not change, so nothing was seen to go wrong. This is an upstream bug | confirmed with TSan | fixed, a7e4852 |
| F31 | The app can take a request file (`load`, `press`, ...) before its text has arrived (`ps5/app/main.cpp:299`, `scripts/ps5lm-app.sh`). A `load` then restarts the app with no model, a button press is lost | seen twice on a PS5; the cause is from reading | fixed in the script, a7819ab: 20 of 20 taken |

### Low

- **Retry after running out of memory** (`server-context.cpp:4535-4548, 5808-5822`): when the memory runs out after part of a
  batch was stored, the retry ends in "Invalid input batch" and the request fails. It fails safely: the slot is cleared and no wrong
  answer is given. Rolling the batch back first would save the request.
- **LoRA with the disk cache**: after a restart the saved entries load but never match (`are_lora_equal` compares a pointer), so
  they only take up space. Confirmed, no wrong answer.
- `ggml-vulkan.cpp`, `ggml_vk_record_graph_nodes`: patch 0042 dropped upstream's reset of its debug counters and many of its
  comments, which makes every rebase harder.
- `scripts/build-app.sh:209`: objects of the UI kit are rebuilt only when the `.cpp` is newer. A changed header or flag leaves an old
  object in the build. Fixed, 0117911.
- `market_test` is flaky: it counts HTTP calls while the download worker may make one. Failed once in four runs under TSan.
  Fixed, d7faceb.
- `fetch_worker` and other detached threads have no last `catch`. `read_text` does not check `tellg`.
- `server-context.cpp:1574`: `GGML_ABORT` when the model cannot be loaded again after sleeping. The app never sleeps.
- The prompt cache's fingerprint leaves out control vectors and the time of the model file. The app uses no control vectors.
- `src/llama-model.cpp:1981`: the APR engine's shutdown does not wait for reads left by an aborted decode.
- The Fleet page drops the connection without an answer when a POST body is not UTF-8.

### Rejected leads

| Lead | Why it does not hold |
|---|---|
| Restored state reaches the KV cache before its hash is checked | The hash is checked first, or the slot is cleared on a mismatch |
| `..` or absolute paths leave the tools folder | Both are mapped back into it; tested |
| Races or memory errors in the FTP writer, log sink and cache writer | Clean under ASan, UBSan and TSan |
| The pre-recorded command buffer can go stale after an aborted decode | Any other graph discards it; read and tested |
| Pre-recording skips the last submit when the last node is unflagged (patch 0042) | 4 slots, half without a backend sampler, 8 prompts, pre-recording on and off, one by one and together: the same greedy answers in all five runs on an RTX 3090 |
| State streaming and parking in `llama-context.cpp` | Failures return 0, offsets are checked, the caller waits for the GPU first |
| `activity.cpp` slows down generation | See the table below: 5 us per token |
| Fleet's config export shows keys | Keys are masked |
| The disk prompt cache restores the state of a LoRA adapter that was replaced under its name (like F26) | Entries made with an adapter are never restored after a restart (`are_lora_equal` compares the loaded adapter); tested |
| Tests that no script runs | All of them are run by `test-fleet.sh` or `test-native-build.sh` |

## Where the time goes

PS5 numbers are from `docs/CONSOLE.md` and `docs/APR-TURBO.md`. The rest was measured on a PC
(6 cores, RTX 3090) and says nothing about PS5 speed.

| Step | Cost | Source |
|---|---|---|
| Model load | 82 s for a 27B file | PS5 |
| Prompt processing, 27B at 64k | 118 tok/s at `-ub 64`, 145 at 512. A 6,830-token prompt takes 47 to 58 s | PS5 |
| Prompt processing, 9B at 64k | 403 to 500 tok/s | PS5 |
| Generation | 20 tok/s (27B), 50 tok/s (9B), so 20 to 50 ms for each token | PS5 |
| Home feed, each streamed chunk | 4.8 us, does not grow with the length of the answer | PC |
| Home feed, start of a request with a 512 KiB body | 9 ms, once | PC |

Prompt processing decides the time to first token, and the prompt caches already remove most of it for a chat that goes on. The
CPU work around it is small.

## Optimizations

| Idea | Gain | Memory | Risk | Decision |
|---|---|---|---|---|
| Draw the dashboard less often while a request runs | On a PS5, Qwen3.5 9B, 256 greedy tokens: 40.36 tok/s (40.07 to 40.57) at 10 frames, 40.54 (40.28 to 40.67) at 1 frame, 40.22 (39.89 to 40.33) at 60 | none | low, the page moves less smoothly | Stays off by default: below 1%, and the ranges overlap |
| Skip the JSON parse for each chunk in `activity.cpp` | At most 0.03% of a 20 ms token on the PC | none | low | Rejected, too small |
| Read the MoE experts again after a failed read, then fail the request and not the app | Stability, not speed | none | medium | Open, see below |
| Link time optimization | Unknown | none | high: two Mesa copies share 4,399 symbol names, and the link step checks archives by name | Rejected. Only app and llama.cpp objects could take part |
| Smaller fixed guesses in `model_plan.cpp` (0.25 GiB for an image encoder, 0.5 GiB for `-ub 2048`) | Up to 0.75 GiB for context | gives memory back | a load that fails | Rejected after a run on a PS5: MiniCPM-V 4.7 used 3.1 GiB of 3.7 planned and Clef Flash (`-ub 2048`) 7.7 of 8.4, but Gemma 4 E4B used 7.8 of 7.1 |
| Bigger `-ub` | Already done by the planner: +22% prompt speed on the 27B from 64 to 512 | 0.28 GiB | none | Nothing to do |

## Security notes

The app listens on every interface without a key, and the file tools are on. Everyone on the LAN can use the model and the
scratch folder. That is a choice, and the confinement of the folder holds on the console. The two real gaps were F9 and F10,
because there the attacker is a web page and not somebody on the LAN. Both are closed. What is left: a page can still make the browser
send a GET to the console's IP address, but it cannot read the answer, and no GET changes anything.

**An API key that keeps the first run simple (4fdefa9).** `api_key` in `settings.json` is empty by default, so nothing changes for
anyone. The row "API key" in Settings makes a random 24-character key and shows it with the address. The app hands it to the server through
the `LLAMA_API_KEY` environment variable and not as an argument, and keys are taken out of the log. Fleet reads the key from the
console (fb39c41), and the console scripts send `PS5LM_API_KEY` (cb51f93). The key does not stop somebody who can reach the
console's FTP server: `settings.json` is there to read.

## Patch stack

59 patches, 88 files, +24,273/-981 lines. The largest: `server-slot-sched.cpp` (+6,099), `server-disk-io.h` (+2,412),
`llama-moe-cache.cpp`, `server-context.cpp` (+1,506).

- **Fixes to earlier fixes:** 0043, 0044, 0045 and 0094 to 0107 all change the same cache code. 0042 alone holds the Vulkan pre-recording, the shader
  variants, the APR engine and the row streaming.
- **A better stack** (a proposal, not done): (1) platform and safety, (2) server hooks and tools, (3) Vulkan kernels, (4) Vulkan
  pre-recording, (5) MoE streaming and APR, (6) prompt disk cache as one patch, (7) system prompt cache as one patch, (8) model support,
  (9) fleet. Squash 6 and 7 first. That gives the biggest gain and touches the fewest other patches.
- **Could go upstream:** the listener that survives network drops (0005), the `localtime` fix (F22), the website list (F27), the RPC cache that writes to a temporary
  file and checks the hash, and splitting large RPC tensors.

## Environment switches

The patches read 91 names. 18 are in the docs, 73 are not.

| What to do | Switches |
|---|---|
| Document | `LLAMA_ARG_CACHE_DISK`, `_MIB`, `_PRESAVE_MS`, `LLAMA_ARG_MOE_STREAM`, `LLAMA_ARG_SLOT_PARK_PATH`, `LLAMA_ARG_SYS_CACHE_DIR`, `_MIB`, `_ENTRIES`, `_ANCHORS`, `LLAMA_SYS_CKPT_MIN`, `LLAMA_TOOLS_ROOT`, `GGML_RPC_PARK_DIR`, `_GB`, `_RESERVE_GB`, `GGML_RPC_NO_GRAPH_FREE` |
| Keep for debugging | `GGML_VK_CPU_PROF`, `_EVERY`, `GGML_VK_FENCE_SPIN_ITERS`, `GGML_VK_PRERECORD_MAX_FLOPS`, `GGML_VK_UMA_HOST_READ`, `LLAMA_MOE_CACHE_TRACE`, `LLAMA_DISK_NT_COPY`, `LLAMA_APR_PIPELINE`, `LLAMA_APR_PREFETCH_K`, `LLAMA_APR_SHADOW_K` |
| Test only, keep and say so | `GGML_RPC_PARK_DIE_AT`, `LLAMA_PARK_DIE_AT`, `LLAMA_REPLY_AS_GENERATED_TEST_REJECT` |
| Make the default a constant, then remove, after one console run each | `GGML_VK_RM_KQ`, `RM_STDQ`, `MMV_ID_MAX_BATCH_IQ`, `ALMOST_READY_MIN_NODES`, `DMMV_SMALL_M_LARGE_WG`, `MIN_FLOPS_FOR_SPLIT`, `Q2_0_ID_DOWN_ROWS`, `Q2_0_ID_ROWS`, `Q4_0_LARGE_WG_ROWS`, `Q4_0_ROWS`, `TOPK_MOE_WAVE64`, `TOPK_MOE_WIDE`; `LLAMA_APR_COPY_*`, `MERGE_GAP_KIB`, `OVERLAP_GPU`, `PF_*`, `PRIO`, `SHADOW_K2`, `SHADOW_MARGIN*`, `SHADOW_TOP_M*`, `SYNC_MIB`; `LLAMA_MOE_CRF_HALF_LIFE`, `DIRECT_VRAM`, `PREFILL_MIN_NTOK`, `PREFILL_PROTECT`, `STREAM_STAGING_KIB`; `LLAMA_COMPACT_KPOOL`, `LLAMA_ZERO_COPY_KPOOL`, `LLAMA_GATE_INP_QUANT`, `LLAMA_HC_QUANT`, `LLAMA_OUTPUT_QUANT`, `LLAMA_QWEN4_MERGE`, `LLAMA_SPLIT_FALLBACK_DIR`, `LLAMA_SPLIT_LAST_FILE` |

## CI and docs

- There was no sanitizer job. `scripts/test-app-host.sh` now runs ten host tests under ASan and UBSan, or under TSan, and CI runs
  both (8efb096). A patched llama-server under a sanitizer takes 20 minutes to build, so it is not in CI.
- The activity, settings and market tests ran only in the 45 minute native job, though they need no PS5 toolchain. The new job runs
  them too. The FTP writer, report, planner and cache writer tests still run in two or three jobs.
- `docs/PORTING.md` lists two source patches; there are 59. `docs/CI.md` names a different OpenGL SDK archive hash than
  `scripts/test-native-build.sh` checks. The memory of the title is given as 11.4, 11.4375, 12 and 12.1875 GiB in different places.
  12.1875 GiB is the current value (13.375 on a PS5 Pro). All corrected, and the switches people set are now listed in
  `docs/BUILDING.md` (eb1d64a).

## Checks

Before the fixes, at `cb9c7e3`:

| Check | Result |
|---|---|
| 171 Python tests | pass |
| 12 host C++ tests, plain | pass |
| 12 host C++ tests, ASan and UBSan | pass, no report |
| 12 host C++ tests, TSan | no report; `market_test` failed once on a flaky assertion, then passed 3 of 3 |
| 4 disk cache C++ tests, ASan and UBSan | pass, no report |
| Patch stack on a clean submodule | applies, 59 patches |
| `scripts/test-fleet.sh --rpc` | pass, 6 min |
| `scripts/test-native-build.sh` | pass, 25 min |
| `test-server-component`, ASan and UBSan, and TSan | pass, no report |
| llama-server under ASan: 4 clients, 35% cancelled, restarts, disk cache writing and restoring, tiny hybrid model | 271 answers, 130 cancelled, no report |
| The same under TSan | 167 answers, 75 cancelled, 14 reports, all F22 |
| `test-backend-ops -b Vulkan0` on an RTX 3090 | 11,434 ok, 0 failed, stopped by its 590 s limit before the end |

After the fixes, from a clean checkout of the branch:

| Check | Result |
|---|---|
| 177 Python tests | pass |
| `scripts/test-app-host.sh address` and `thread` (10 host C++ tests) | pass, no report |
| Patch stack on a clean submodule, after each patch commit and at the end | applies, 62 patches |
| `scripts/test-fleet.sh --rpc`, with the new server tests | pass |
| `scripts/test-native-build.sh` (in a build folder used before) | pass |
| Greedy answers, old and new server with the same build flags, Qwen3.5 0.8B on the CPU: 3 chats of 2 turns with a restart between the turns, both prompt caches on | 6 of 6 the same, the same number of cached tokens |
| `test-server-component`, ASan and UBSan, and TSan | pass, no report |
| 4 disk cache C++ tests, ASan and UBSan | pass, no report |
| llama-server under ASan, the same stress run, two rounds | 248 answers, 139 cancelled, no failed request, no report |
| The same under TSan | 242 answers, 133 cancelled, no failed request, no report (14 before, all F22), 65 chats restored from the drive after a restart |

21 of the 29 fixes have a test that fails without them. The others: F29 needs a GPU and F31 a console, F19 and F24 are in code that only builds for the console, and so is
the line that turns F9 on (the test starts the server with the same setting). F22 and F28 are
shown by the TSan run above, which is not in CI, and F23 needs a folder that disappears at the right moment. The size check of F21 has no test
either.

The stress runs never saved a system prompt cache entry, so that cache was tested only by the
single-client programs for F5 to F7. `src/llama-memory-hybrid-idx.cpp` (one model family) was read only in its state functions, and
`ps5/app/dashboard.cpp` only where it starts searches and draws.

## Left open

**Speed changes from one console start to the next.** Qwen3.5 9B made 56.58 tok/s (56.55 to 56.59) in the first start after
the PS5 was turned on, and 40.1 to 40.5 in the seven later loads, with the same answers. `cb9c7e3` gives 40.08 as well, so
this is not from the branch. Drawing is not the reason (see "Optimizations"). To check it: turn the console off and on, start
the app once, measure, close it, start it again and measure. If the first start is always the fast one, 40% is there to win.

**Gemma 4 needs more memory than planned**: 7.8 GiB used, 7.1 planned, with 4.1 GiB left at 64k. The planner's formula for
its layers should be checked before a longer context is offered.

**F8, a failed MoE read.** Suggested design: throw instead of abort, let `llama_decode` return an error, and mark the
MoE cache as empty so that the next request reads everything again. It needs a test that makes `pread` fail on purpose, and a run on
the console, because the GPU may still be reading the staging buffer.

## Console test plan

Save the user's files first and put them back at the end:

```sh
for f in app-args.txt env.txt settings.json; do curl -s "ftp://$PS5_HOST:2121/data/PS5LM/$f" -o "/tmp/$f"; done
```

| # | Test | Commands | Expected | Decides |
|---|---|---|---|---|
| 1 | Start and answer | `scripts/build-app.sh`, `scripts/ps5lm-app.sh cycle`, then one chat | Home page, an answer, no crash notice | Anything else: stop |
| 2 | Slower drawing during generation | Add `PS5LM_BUSY_FPS=10` to `env.txt`, `scripts/ps5lm-app.sh cycle`, same 256-token greedy prompt 5 times. Repeat without the line | More tok/s with the line | Keep and make it the default at +2% or more with ranges that do not overlap. Drop it below that |
| 3 | Settings survive | Change a setting, close the app with `scripts/ps5lm-app.sh close`, launch it | The setting is still there, no `settings.json.tmp` left | Any loss: revert the F1 fix |
| 4 | Damaged queue | Upload `[1]` as `downloads.json`, launch | The app starts with an empty queue | A crash: revert the F2 fix |
| 5 | File tools | Ask for `write_file` on `../../x.txt` and on `notes/x.txt` | Both land in the scratch folder | A refused normal write: revert the F14 fix |
| 6 | Memory guesses | `scripts/ps5lm-app.sh memory` after loading a model with an image encoder, and one at `-ub 2048` | Free pool larger than planned | Lower a guess only if at least 0.3 GiB stays free |
| 7 | Another website, tools off | Turn the file tools off, then `curl -si http://$PS5_HOST:8081/v1/models -H 'Origin: http://evil.example' \| grep -i allow-origin` | No line | A line: the F9 fix does not reach the server |
| 8 | Host names | `curl -s -o /dev/null -w '%{http_code}\n' http://$PS5_HOST:8081/props`, and again with `-H 'Host: evil.example'` | 200, then 403 | A refused IP address: revert the F10 fix |
| 9 | API key | Settings, Chat, API key, "Make a new key" twice, then restart the app. `/props` without and with `-H "Authorization: Bearer $KEY"`. Open the chat page | Two different keys, the last one still there after the restart, 401 then 200, the page asks for the key, and Home and the dashboard's figures work as before | Equal keys: do not ship the setting |
| 10 | No key in the log | `curl -s "ftp://$PS5_HOST:2121/data/PS5LM/app.log" \| grep -c "$KEY"` after test 9 | 0 | Anything else: do not ship the setting |
| 11 | Disk cache over an update | Turn the disk prompt cache on, chat, start the new build over the old one, send the same chat | Cached tokens as before the update | None: the F26 fix drops good caches |

## Console tests

Run on 2026-12-24 on a PS5 Slim, software 13.60. The first build was 5d6f33d, the last one a7819ab.

| # | Result |
|---|---|
| 1 | Pass. The app starts and Qwen3.5 9B answers |
| 2 | No gain, the default stays: see "Optimizations" |
| 3 | Pass. The setting is there after a restart, no `.tmp` file |
| 4 | Pass. The app starts with `[1]` as its queue |
| 5 | Pass. `../../x.txt`, `notes/x.txt` and `/data/PS5LM/x.txt` all land in the scratch folder |
| 6 | Guesses stay as they are: see "Optimizations". Gemma 4 did not load at all, which is F29. With the fix it loads, reads an image and makes 44 tok/s |
| 7 | Pass. No header for another website with the tools on or off, and its POST gets 403 |
| 8 | Pass. 200 for the IP address, `ps5` and `ps5.local`, 403 for a public name |
| 9 | Pass. Two different keys, the last one kept after a restart, 401 without it, 200 with it, the chat page asks for it, Home shows its figures |
| 10 | Pass. No key in `app.log`, `llama.log` or the debug report |
| 11 | Failed on `cb9c7e3` too: nothing outlived a restart, which is F30. With the fix 3 of 3 chats come back after a restart: 4 tokens read and not 2,847, in 32 ms and not 710 ms |

Test 11 cannot show the F26 fix over an update from an older build: an older build leaves no list, so there is nothing to keep.

## Questions

All four were answered on 2026-12-23: do as recommended.

1. **CORS without tools (F9).** Should the server answer other websites when the file tools are off? Recommendation: no, use the same
   localhost rule in both cases, and let people who run a web client elsewhere opt out with `--cors-origins`.
2. **Host names on the LAN (F10).** Should the server refuse a request whose `Host` is a public domain name? Recommendation: yes. Accept IP
   addresses, `localhost`, names without a dot, and `.local`, `.lan`, `.home.arpa` and `.ts.net` names.
3. **API key.** Should the app have one, as described under "Security notes"? Recommendation: add it, off by default.
4. **Fingerprint of the system prompt cache (F5).** The fix makes saved entries of the old kind useless; they are built again on the next
   request. Recommendation: do it. The app does not use this cache, so only manual setups notice.
