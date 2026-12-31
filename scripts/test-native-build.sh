#!/usr/bin/env bash
# Full native cross-build and static package validation, NOT console execution.
set -euo pipefail
export LC_ALL=C
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
output="$root/build/native-ci"
mkdir -p "$output/tools"
_ps5lm_timeout=""
if command -v timeout >/dev/null 2>&1 && timeout --kill-after=10 5 true 2>/dev/null; then
    _ps5lm_timeout="timeout --kill-after=10"
elif command -v gtimeout >/dev/null 2>&1; then
    _ps5lm_timeout="gtimeout --kill-after=10"
fi
run_with_timeout() {
    local secs=$1
    shift
    if [[ -n $_ps5lm_timeout ]]; then
        $_ps5lm_timeout "$secs" "$@"
    else
        python3 - "$secs" "$@" <<'PY_TIMEOUT'
import os, signal, subprocess, sys
secs = float(sys.argv[1])
p = subprocess.Popen(sys.argv[2:], start_new_session=True)
try:
    sys.exit(p.wait(timeout=secs))
except subprocess.TimeoutExpired:
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    sys.exit(124)
PY_TIMEOUT
    fi
}
# Clear stale success evidence even if a preflight check below fails.
rm -f "$output/result.json"
export PS5LM_NATIVE_SOURCES="${PS5LM_NATIVE_SOURCES:-$root/.deps/native-ci-src}"
export BUILD_JOBS="${BUILD_JOBS:-2}"
[[ $BUILD_JOBS =~ ^[1-9][0-9]*$ ]] || { echo 'BUILD_JOBS must be a positive integer' >&2; exit 2; }
export CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_JOBS"
# SDK archive wrappers resolve this as a path, not a PATH command name.
llvm_config=$(command -v "${LLVM_CONFIG:-llvm-config}") || {
    echo "title-check: missing LLVM_CONFIG tool: ${LLVM_CONFIG:-llvm-config}" >&2; exit 2;
}
export LLVM_CONFIG="$llvm_config"
for tool in git clang clang++ make wget unzip sha256sum timeout python3 cmake ninja meson rsync glslangValidator glslc pkg-config curl ffmpeg patch; do
    command -v "$tool" >/dev/null || { echo "title-check: missing $tool" >&2; exit 2; }
done
# Host checks, no console or server required.
clang++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread ps5/app/ftp_writer_test.cpp ps5/app/ftp_writer.cpp -o "$output/tools/ftp_writer_test"
run_with_timeout 60 "$output/tools/ftp_writer_test"
clang++ -std=c++17 -O1 ps5/app/report_test.cpp ps5/app/report.cpp -o "$output/tools/report_test"
run_with_timeout 60 "$output/tools/report_test"
clang++ -std=c++17 -O1 -Wall -Wextra -Werror ps5/app/model_plan_test.cpp ps5/app/model_plan.cpp -o "$output/tools/model_plan_test"
run_with_timeout 60 "$output/tools/model_plan_test"
log_wraps=-Wl,--wrap=printf,--wrap=fprintf,--wrap=vprintf,--wrap=vfprintf,--wrap=puts,--wrap=fputs,--wrap=fputc,--wrap=putc,--wrap=putchar,--wrap=fwrite,--wrap=abort
clang++ -std=c++17 -O1 -U_FORTIFY_SOURCE -pthread ps5/app/log_sink_test.cpp ps5/app/log_sink.cpp "$log_wraps" -o "$output/tools/log_sink_test"
run_with_timeout 60 "$output/tools/log_sink_test"
if [[ -f ps5/app/prompt_cache_writer_test.cpp ]]; then
    clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Dconnect_ftp_writer=real_connect_ftp_writer -c ps5/app/ftp_writer.cpp -o "$output/tools/ftp_w.o"
    clang++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread ps5/app/prompt_cache_writer_test.cpp ps5/app/prompt_cache_writer.cpp "$output/tools/ftp_w.o" -o "$output/tools/prompt_cache_writer_test"
    run_with_timeout 60 "$output/tools/prompt_cache_writer_test"
fi
ui="$root/third_party/ps5-homebrew-ui"
ui_revision=$(git ls-tree HEAD third_party/ps5-homebrew-ui | awk '{print $3}')
[[ -f "$ui/tools/fetch-opengl-sdk.sh" && $(git -C "$ui" rev-parse HEAD) == "$ui_revision" ]] || {
    echo 'title-check: initialize the pinned UI submodule first' >&2; exit 2;
}
# Host check, no console: USB keyboard/mouse/HDMI-CEC mapping and merge logic.
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$ui/src" -Ips5/app \
    ps5/app/usb_input_test.cpp ps5/app/usb_input.cpp "$ui/src/core/input.cpp" \
    -o "$output/tools/usb_input_test"
"$output/tools/usb_input_test"
llama="$root/third_party/llama.cpp"
llama_revision=$(git ls-tree HEAD third_party/llama.cpp | awk '{print $3}')
[[ -f "$llama/CMakeLists.txt" && $(git -C "$llama" rev-parse HEAD) == "$llama_revision" ]] || {
    echo 'title-check: initialize the pinned llama.cpp submodule first' >&2; exit 2;
}
clang++ -std=c++20 -O1 -I"$llama/vendor" ps5/app/activity_test.cpp ps5/app/activity.cpp \
    ps5/app/stats.cpp ps5/app/storage.cpp ps5/app/heap_info.cpp -pthread -o "$output/tools/activity_test"
run_with_timeout 60 "$output/tools/activity_test"
# Host checks, no console or server: settings JSON resilience and market split/replan logic.
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$llama/vendor" \
    ps5/app/settings_test.cpp ps5/app/settings.cpp -o "$output/tools/settings_test"
run_with_timeout 60 "$output/tools/settings_test"
clang -O2 -I"$llama/vendor/hash" -c "$llama/vendor/hash/sha256/sha256.c" -o "$output/tools/sha256.o"
source "$root/scripts/prepare-miniz.sh"
clang -O2 "${miniz_flags[@]}" -c "$miniz/miniz.c" -o "$output/tools/miniz.o"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$llama/vendor" "${miniz_flags[@]}" \
    ps5/app/update_test.cpp ps5/app/update.cpp "$output/tools/sha256.o" "$output/tools/miniz.o" \
    -pthread -Wl,--wrap=rename -o "$output/tools/update_test"
run_with_timeout 90 python3 tests/app_update_test.py "$output/tools/update_test"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Ips5/app -I"$llama/vendor" -I"$llama/vendor/hash" \
    ps5/app/market_test.cpp ps5/app/market.cpp ps5/app/model_plan.cpp ps5/app/settings.cpp \
    ps5/app/storage.cpp "$output/tools/sha256.o" \
    -pthread -o "$output/tools/market_test"
run_with_timeout 60 "$output/tools/market_test"
ftpsrv_revision=$(git ls-tree HEAD third_party/ftpsrv | awk '{print $3}')
[[ -f "$root/third_party/ftpsrv/Makefile.ps5" && $(git -C "$root/third_party/ftpsrv" rev-parse HEAD) == "$ftpsrv_revision" ]] || {
    echo 'title-check: initialize the pinned ftpsrv submodule first' >&2; exit 2;
}
# Host E2E check against the real patched ftpsrv (0001..0004).
ftpsrv_host="$output/ftpsrv-host-src"
rm -rf -- "$ftpsrv_host"
mkdir -p "$ftpsrv_host"
git -C "$root/third_party/ftpsrv" archive HEAD | tar -x -C "$ftpsrv_host"
for p in "$root"/patches/ftpsrv/*.patch; do
    patch -s -p1 --fuzz=0 --no-backup-if-mismatch -d "$ftpsrv_host" -i "$p"
done
ftpsrv_objs=()
for src in srv.c cmd.c io.c notify.c self.c sha256.c io-linux.c cmd-linux.c self-linux.c; do
    if [[ -f "$ftpsrv_host/$src" ]]; then
        clang -Wall -Werror -O2 -pthread -DVERSION_TAG=\"test\" -DPS5W_IDLE_TRIM_MS=500 -I"$ftpsrv_host" \
            -c "$ftpsrv_host/$src" -o "$ftpsrv_host/${src%.c}.o"
        ftpsrv_objs+=("$ftpsrv_host/${src%.c}.o")
    fi
done
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -DPS5W_IDLE_TRIM_MS=500 -I"$ftpsrv_host" -Ips5/app \
    ps5/app/ftpsrv_stor_test.cpp ps5/app/ftp_writer.cpp "${ftpsrv_objs[@]}" \
    -o "$output/tools/ftpsrv_stor_test"
run_with_timeout 60 "$output/tools/ftpsrv_stor_test"
vk="$PS5LM_NATIVE_SOURCES/PS5_Vulkan"
sdk_fork="$PS5LM_NATIVE_SOURCES/PS5_PayloadSDK"
vk_revision=f410e67a0241b3e8edcdbcd2a9b285dfc4a412ed
sdk_revision=b83202be73e930050e00de0f1b4d9ec46c0391bf
fetch_pinned() {
    local url=$1 directory=$2 revision=$3
    if [[ ! -d "$directory/.git" ]]; then
        [[ ! -e "$directory" ]] || { echo "native-check: refusing existing non-repo $directory" >&2; exit 2; }
        mkdir -p "$directory"
        git -C "$directory" init -q
        timeout 120 git -C "$directory" fetch --depth 1 "$url" "$revision"
        git -C "$directory" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$directory" rev-parse HEAD) == "$revision" ]] || {
        echo "native-check: unexpected revision in $directory" >&2; exit 2;
    }
    git -C "$directory" diff --quiet HEAD -- || {
        echo "native-check: tracked dependency source is modified: $directory" >&2; exit 2;
    }
}
fetch_pinned https://github.com/mihawk-99/PS5_Vulkan.git "$vk" "$vk_revision"
fetch_pinned https://github.com/mihawk-99/PS5_PayloadSDK.git "$sdk_fork" "$sdk_revision"

# The title heap with the SDK author's later fixes (patches/sdk, which
# scripts/build-app.sh links), checked first by the SDK's own host tests on a
# patched export of the pin. The pinned checkout itself stays unmodified.
if compgen -G "$root/patches/sdk/*.patch" > /dev/null; then
    [[ $(<"$root/patches/sdk/BASE") == "$sdk_revision" ]] || {
        echo "native-check: patches/sdk is not for SDK $sdk_revision" >&2; exit 2;
    }
    heap_test="$output/sdk-heap-test"
    rm -rf -- "$heap_test"
    mkdir -p "$heap_test"
    git -C "$sdk_fork" archive "$sdk_revision" Makefile.inc include platform | tar -x -C "$heap_test"
    for patch in "$root"/patches/sdk/*.patch; do
        patch -s -p1 --fuzz=0 --no-backup-if-mismatch -d "$heap_test" -i "$patch"
    done
    timeout 300 make -s -C "$heap_test/platform" test
fi

# Upstream scripts verify the v0.42 SDK release and zlib archive SHA-256s.
# These are public homebrew sources/tools, not proprietary firmware dumps.
# zlib.net sometimes answers the pinned archive with something else, which fails
# that check. The setup skips its download when the archive is already there with
# the right hash, so take it from zlib's GitHub release first; on any failure the
# setup downloads it from zlib.net as before.
zlib_archive="$vk/.deps/native/zlib/zlib-1.3.2.tar.gz"
zlib_sha=bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16
if [[ ! -f "$zlib_archive" ]]; then
    mkdir -p "$(dirname "$zlib_archive")"
    if wget -q --tries=3 -O "$zlib_archive.download" \
            https://github.com/madler/zlib/releases/download/v1.3.2/zlib-1.3.2.tar.gz &&
        printf '%s  %s\n' "$zlib_sha" "$zlib_archive.download" | sha256sum --check --strict --quiet; then
        mv "$zlib_archive.download" "$zlib_archive"
    else
        rm -f "$zlib_archive.download"
        echo "native-check: zlib from GitHub failed; the setup downloads it from zlib.net" >&2
    fi
fi
export PS5_PAYLOAD_SDK_FORK="$sdk_fork"
timeout 300 bash "$vk/tools/setup-native-dependencies.sh"
export PS5_VULKAN_ROOT="$vk"
export PS5_PAYLOAD_SDK="$vk/.deps/native/ps5-payload-sdk"
[[ $(cat "$PS5_PAYLOAD_SDK/.ps5-sdk-revision") == "$sdk_revision" ]]
# Rebuild twice and verify upstream's recorded clean-room runtime checksums.
# This also builds the host packaging tool without linking an unrelated demo.
timeout 180 make -C "$vk" libc

mesa="$PS5LM_NATIVE_SOURCES/PS5_Mesa"
mesa_base=1ba9874f478657ccf6da72ce55f0260164cc0bd0
mesa_patched=97859a72269931a8e03df0de999c6960dc21eed0
if [[ ! -d "$mesa/.git" ]]; then
    [[ ! -e "$mesa" ]] || { echo "title-check: refusing existing non-repo $mesa" >&2; exit 2; }
    mkdir -p "$mesa"
    git -C "$mesa" init -q
    timeout 180 git -C "$mesa" fetch --depth 1 https://github.com/mihawk-99/PS5_Mesa.git "$mesa_base"
    git -C "$mesa" checkout -q --detach FETCH_HEAD
fi
git -C "$mesa" diff --quiet HEAD -- || { echo 'title-check: modified Mesa sources' >&2; exit 2; }
if [[ $(git -C "$mesa" rev-parse HEAD) == "$mesa_base" ]]; then
    git -C "$mesa" -c user.name='PS5LM CI' -c user.email='ci@ps5lm.invalid' \
        -c commit.gpgsign=false am --committer-date-is-author-date "$root"/patches/mesa/*.patch
fi
[[ $(git -C "$mesa" rev-parse HEAD) == "$mesa_patched" ]] || {
    echo 'title-check: unexpected patched Mesa revision' >&2; exit 2;
}
for patch in "$root"/patches/mesa/*.patch; do
    git -C "$mesa" apply --reverse --check "$patch"
done
export PS5_MESA_FORK="$mesa" PS5_MESA_REVISION="$mesa_patched"
export PS5_VULKAN_ROOT="$vk" PS5_PAYLOAD_SDK="$vk/.deps/native/ps5-payload-sdk"
# Upstream build-radv invokes Ninja without a job limit; bound both host and target stages.
ninja_real="$(command -v ninja)"
printf '#!/bin/sh\nexec "%s" -j "%s" "$@"\n' "$ninja_real" "$BUILD_JOBS" > "$output/tools/ninja"
chmod +x "$output/tools/ninja"
export NINJA="$output/tools/ninja"
run_with_timeout 1800 bash "$vk/tools/build-radv.sh" release

# make libc already built this exact host tool, without the unrelated demo title.
mkdir -p "$vk/build/host"
cp "$vk/build/runtime-shim/ps5-native-tool" "$vk/build/host/ps5-native-tool"
# The original OpenGL release and its mirror were removed. PS5LM's deps-ps5-opengl-1.0.0
# release holds the extracted SDK, repacked (see BUILDING.md); the pinned UI fetcher
# below checks the SDK manifest's hash and every file against it.
glcache="$ui/.deps/ps5-opengl"
glarchive="$glcache/ps5-opengl-sdk-1.0.0-extracted.tar.gz"
if [[ ! -f "$glcache/ps5-opengl-sdk-1.0.0/sdk/manifest.sha256" ]]; then
    mkdir -p "$glcache"
    curl -fL --retry 2 --max-time 300 \
        https://github.com/cobanov/PS5LM/releases/download/deps-ps5-opengl-1.0.0/ps5-opengl-sdk-1.0.0.tar.gz \
        -o "$glarchive.part"
    echo "a3ce70a1d3278a2367c3135f034d4925dc85cc4bda30916f44aa474d37241053  $glarchive.part" | sha256sum --check --status
    tar -xzf "$glarchive.part" -C "$glcache"
    rm -f "$glarchive.part"
fi
glsdk=$(bash "$ui/tools/fetch-opengl-sdk.sh")
export PS5_OPENGL_SDK="$glsdk"
# Cross-build validation omits llama.cpp's optional browser UI (which otherwise
# falls back to a floating Hugging Face "latest" download). Keep the console UI.
[[ ! -e "$root/third_party/llama.cpp/ui/apps/chat/dist/index.html" && ! -e "$root/third_party/llama.cpp/tools/ui/dist/index.html" ]] || {
    echo 'title-check: remove custom source-tree browser assets or use a clean checkout' >&2; exit 2;
}
rm -rf -- "$root/build/app-ps5/llama/ui/apps/chat/dist" "$root/build/app-ps5/llama/tools/ui/dist"
# Release builds use the UI at the pinned llama.cpp commit and its lockfile.
# No floating prebuilt assets or fallback downloads are allowed.
export PS5LM_RELEASE_UI="${PS5LM_RELEASE_UI:-OFF}"
if [[ "$PS5LM_RELEASE_UI" == ON ]]; then
    chat="$llama/ui/apps/chat"
    (
        cd "$chat"
        npm ci --no-fund --no-audit
        LLAMA_UI_OUT_DIR="$chat/dist" npm run build
    )
    test -s "$chat/dist/index.html"
fi
export PS5LM_PREBUILT_UI=OFF
run_with_timeout 1800 bash scripts/build-app.sh
if [[ "$PS5LM_RELEASE_UI" == ON ]]; then
    grep -q 'LLAMA_UI_HAS_ASSETS 1' "$root/build/app-ps5/llama/ui/apps/chat/ui.h"
fi
if [[ -f tests/disk_cache_v2_test.cpp && -f "$llama/tools/server/server-disk-io.h" ]]; then
    clang++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$llama/tools/server" \
        tests/disk_cache_v2_test.cpp -o "$output/tools/disk_cache_v2_test"
    run_with_timeout 60 "$output/tools/disk_cache_v2_test"
fi
bash "$vk/tools/inspect.sh" "$root/build/app-ps5/eboot.elf"
title_id=$(python3 -c 'import json; print(json.load(open("ps5/app/sce_sys/param.json"))["titleId"])')
app="$root/build/app-ps5/title/$title_id"
bash "$vk/tools/inspect.sh" "$app/eboot.bin"
"$vk/build/host/ps5-native-tool" self --inspect --file "$app/eboot.bin"
python3 - "$output" "$app" "$mesa_base" "$mesa_patched" "$ui_revision" "$llama_revision" "$vk_revision" "$sdk_revision" "$root" <<'PY'
import hashlib
import os
import json
from pathlib import Path
import sys

output, app = map(Path, sys.argv[1:3])
sdk_patches = sorted((Path(sys.argv[9]) / 'patches/sdk').glob('*.patch'))
files = ('eboot.bin', 'payloads/ps5lm-ftpsrv.elf', 'sce_module/libc.prx', 'sce_sys/param.json', 'sce_sys/icon0.png', 'sce_sys/pic0.dds', 'sce_sys/pic1.dds')
result = {
    'status': 'passed',
    'scope': 'Complete native title cross-build and static ELF/FSELF validation; NOT console/Vulkan execution',
    'mesa_base_revision': sys.argv[3],
    'mesa_patched_revision': sys.argv[4],
    'ui_revision': sys.argv[5],
    'llama_revision': sys.argv[6],
    'ps5_vulkan_revision': sys.argv[7],
    'ps5_payload_sdk_revision': sys.argv[8],
    # The title heap is the pinned SDK's with these applied (patches/sdk).
    'ps5_payload_sdk_heap_patches_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sdk_patches},
    'optional_browser_ui': ('built from pinned llama.cpp' if os.environ.get('PS5LM_RELEASE_UI') == 'ON'
                            else 'omitted; native console dashboard is built'),
    'files_sha256': {name: hashlib.sha256((app / name).read_bytes()).hexdigest() for name in files},
}
(output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
PY
