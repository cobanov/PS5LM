#!/usr/bin/env bash
# Builds PS5LM's native app: llama-server with ggml-vulkan on RADV, as a title
# folder (eboot.bin, sce_sys/param.json, sce_module/libc.prx) for
# ShadowMountPlus, in build/app-ps5/title/<TITLE_ID>. The icon and the
# backgrounds come from ps5/app/sce_sys (sources in its source/ folder).
#
# Needs PS5_Vulkan next to its forks (.deps/src: PS5_Vulkan, PS5_Mesa,
# PS5_PayloadSDK), set up with its tools/setup-native-dependencies.sh,
# tools/build-radv.sh release and `make app` (for the host tool and libc.prx),
# and the payload SDK from scripts/setup-sdk.sh for the bundled payloads.
#
#   scripts/build-app.sh            configure, build and package
#   PS5LM_PREBUILT_UI=OFF ...       omit the optional downloaded browser UI
# CMAKE_BUILD_PARALLEL_LEVEL also bounds the native dashboard compilers.
set -euo pipefail
export LC_ALL=C

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vk=${PS5_VULKAN_ROOT:-$root/.deps/src/PS5_Vulkan}
sdk="$vk/.deps/native/ps5-payload-sdk"
payload_sdk="${PS5LM_PAYLOAD_SDK:-$root/.deps/ps5-payload-sdk}"
radv="$vk/.deps/native/radv-release"
archive="$radv/lib/libvulkan_radeon.ps5.a"
tool="$vk/build/host/ps5-native-tool"
llama="$root/third_party/llama.cpp"
ftpsrv="$root/third_party/ftpsrv"
out="$root/build/app-ps5"
headers="$root/.deps/ps5-vk-headers"
# ps5-opengl comes pinned and sha256-checked through the submodule's own script.
glsdk=${PS5_OPENGL_SDK:-$(bash "$root/third_party/ps5-homebrew-ui/tools/fetch-opengl-sdk.sh")}
sce_sys="$root/ps5/app/sce_sys"
param="$sce_sys/param.json"

for f in "$archive" "$tool" "$vk/runtime/libc.prx" "$sdk/bin/prospero-lld" "$payload_sdk/bin/prospero-lld" "$glsdk/lib/libPS5OpenGL.a"; do
    [ -e "$f" ] || { echo "build-app: missing $f (payload SDK: run scripts/setup-sdk.sh)" >&2; exit 2; }
done
# patches/mesa is applied by hand, not here. Without 0010 a blocked write of the
# driver's statistics line stops generation, so refuse an archive built without it.
if ! grep -aq RADV_PS5_SUBMIT_STATS "$archive"; then
    echo "build-app: $archive lacks patches/mesa/0010; rebuild RADV as patches/mesa/README.md says" >&2
    exit 2
fi
export PS5_PAYLOAD_SDK="$sdk" PS5_VULKAN_ROOT="$vk"

# radv-link.sh takes Clang's builtins from <resource dir>/lib/linux/, where
# Debian and Arch put them; Fedora keeps them under the target triple. A clang
# that reports a resource dir with that layout covers both.
host_clang=${PS5_CLANG:-clang}
builtins=$("$host_clang" --print-file-name=libclang_rt.builtins.a)
[ -f "$builtins" ] || builtins="$("$host_clang" --print-resource-dir)/lib/linux/libclang_rt.builtins-x86_64.a"
shim="$root/.deps/clang-shim"
mkdir -p "$shim/resource/lib/linux"
ln -sf "$builtins" "$shim/resource/lib/linux/libclang_rt.builtins-x86_64.a"
printf '#!/bin/sh\n[ "$1" = --print-resource-dir ] && { echo "%s"; exit 0; }\nexec "%s" "$@"\n' \
    "$shim/resource" "$host_clang" > "$shim/clang"
chmod +x "$shim/clang"

# The Vulkan and SPIR-V headers, copied out of the host's /usr/include so the
# cross build never sees the host's libc headers next to them.
if [ ! -f "$headers/include/vulkan/vulkan.hpp" ]; then
    mkdir -p "$headers/include" "$headers/cmake"
    cp -r /usr/include/vulkan /usr/include/vk_video /usr/include/spirv "$headers/include/"
    cat > "$headers/cmake/SPIRV-HeadersConfig.cmake" <<EOF
add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "$headers/include")
set(SPIRV-Headers_FOUND TRUE)
EOF
fi

# The PS5 changes to llama.cpp (patches/), as scripts/build-llama.sh applies them,
# then patches/fleet for the RPC worker (docs/FLEET.md), the same set the fleet
# host build applies.
"$root/scripts/apply-patches.sh" "$llama" "$root"/patches/*.patch "$root"/patches/fleet/*.patch

# ftpsrv (drakmor's 1.16-ng-stable), PS5LM's copy: a payload the app sends to
# elfldr when no ftpsrv answers (connect_ftp_writer in ps5/app/ftp_writer.hpp).
# Payloads write to /data at full speed, the title does not after 2.2 GB.
# patches/ftpsrv puts it on 127.0.0.1:2123 only, as ps5lm-ftpsrv. Built with
# the upstream payload SDK: the app's SDK fork starts only up to 13.60.
"$root/scripts/apply-patches.sh" "$ftpsrv" "$root"/patches/ftpsrv/*.patch
mkdir -p "$out/ftpsrv"
make -C "$ftpsrv" -f Makefile.ps5 PS5_PAYLOAD_SDK="$payload_sdk" ELF="$out/ftpsrv/ps5lm-ftpsrv.elf" > "$out/ftpsrv.build.log" 2>&1 ||
    { tail -30 "$out/ftpsrv.build.log" >&2; exit 1; }

# CI may omit the optional browser UI download; the console dashboard is unaffected.
flags="-DSUBPROCESS_HAVE_CWD=0 -I$headers/include"
# llama.cpp throws, catches and uses dynamic_cast; the PS5 target turns
# exceptions and RTTI off by default.
cxxflags="$flags -fexceptions -fcxx-exceptions -frtti"
mkdir -p "$out"
cmake -S "$llama" -B "$out/llama" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$root/ps5/app/toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$cxxflags" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
    -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF \
    -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DGGML_VULKAN=ON -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF \
    -DVulkan_INCLUDE_DIR="$headers/include" -DVulkan_LIBRARY="$archive" \
    -DVulkan_GLSLC_EXECUTABLE="$(command -v glslc)" -DSPIRV-Headers_DIR="$headers/cmake" \
    -DMATH_LIBRARY=SceLibcInternal \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
    -ULLAMA_BUILD_WEBUI -ULLAMA_USE_PREBUILT_WEBUI \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI="${PS5LM_PREBUILT_UI:-ON}" > "$out.configure.log" 2>&1 ||
    { tail -30 "$out.configure.log" >&2; exit 1; }
cmake --build "$out/llama" --target llama-server-impl

# The app's own objects, and the title's start code from PS5_Vulkan.
obj="$out/obj"
mkdir -p "$obj" "$out/stubs"

# The title heap with the SDK author's later fixes (patches/sdk, see its
# README.md): segments that never join, so a freed one goes back to the pool,
# and ps5_heap_trim. The pinned SDK is exported, patched and its two heap
# objects compiled here, into an archive linked ahead of libps5platform.a; the
# pinned checkout and the shared SDK cache stay as pinned.
heap_cflags=() heap_lib=() heap_link=()
sdk_patches=("$root"/patches/sdk/*.patch)
if [ -e "${sdk_patches[0]}" ]; then
    sdk_fork=${PS5_PAYLOAD_SDK_FORK:-$vk/../PS5_PayloadSDK}
    sdk_rev=$(<"$sdk/.ps5-sdk-revision")
    [ "$sdk_rev" = "$(<"$root/patches/sdk/BASE")" ] ||
        { echo "build-app: patches/sdk is for SDK $(<"$root/patches/sdk/BASE"), not $sdk_rev" >&2; exit 2; }
    git -C "$sdk_fork" cat-file -e "$sdk_rev^{commit}" 2>/dev/null ||
        { echo "build-app: patches/sdk needs the SDK fork at $sdk_rev (PS5_PAYLOAD_SDK_FORK)" >&2; exit 2; }
    heap="$out/sdk-heap"
    rm -rf -- "$heap"
    mkdir -p "$heap/src" "$heap/include/ps5platform"
    git -C "$sdk_fork" archive "$sdk_rev" Makefile.inc include platform | tar -x -C "$heap/src"
    for p in "${sdk_patches[@]}"; do
        patch -s -p1 --fuzz=0 --no-backup-if-mismatch -d "$heap/src" -i "$p"
    done
    # The SDK Makefile's own rules and flags, for these two objects only.
    make -s -C "$heap/src/platform" build/ps5/heap.o build/ps5/dlmalloc/mspace.o
    "$sdk/bin/llvm-ar" rcs "$heap/libps5lm_heap.a" "$heap/src/platform/build/ps5/heap.o" \
        "$heap/src/platform/build/ps5/dlmalloc/mspace.o"
    cp "$heap/src/platform/include/ps5platform/heap.h" "$heap/include/ps5platform/"
    heap_cflags=(-I "$heap/include" -DPS5LM_PATCHED_HEAP=1)
    heap_lib=("$heap/libps5lm_heap.a")
    heap_link=(--why-extract="$out/why-extract.txt")
fi
# -target x86_64-sie-ps5 already enables -target-cpu znver2 (AVX2/SSE4.2/CRC32/PCLMUL/BMI2).
cxx() { "$root/ps5/app/ps5cxx" -std=c++17 -O3 -ffunction-sections -fdata-sections "${heap_cflags[@]}" "$@"; }
cxx -std=c++20 -fexceptions -fcxx-exceptions -frtti -I "$headers/include" -I "$llama/ggml/include" -I "$root/third_party/ps5-homebrew-ui/src" \
    -I "$glsdk/include" -DGL_GLEXT_PROTOTYPES=1 \
    -c "$root/ps5/app/main.cpp" -o "$obj/main.o"
cxx -fexceptions -fcxx-exceptions -c "$root/ps5/app/model_plan.cpp" -o "$obj/model_plan.o"
cxx -fexceptions -fcxx-exceptions -I "$llama/ggml/include" \
    -c "$root/ps5/app/fleet_worker.cpp" -o "$obj/fleet_worker.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -I "$llama/vendor" -c "$root/ps5/app/settings.cpp" -o "$obj/settings.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/report.cpp" -o "$obj/report.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/storage.cpp" -o "$obj/storage.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/log_sink.cpp" -o "$obj/log_sink.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/probes.cpp" -o "$obj/probes.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/fetch.cpp" -o "$obj/fetch.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -I "$llama/vendor" -c "$root/ps5/app/market.cpp" -o "$obj/market.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/ftp_writer.cpp" -o "$obj/ftp_writer.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/rpc_cache_writer.cpp" -o "$obj/rpc_cache_writer.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/rpc_park_writer.cpp" -o "$obj/rpc_park_writer.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/heap_info.cpp" -o "$obj/heap_info.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/prompt_cache_writer.cpp" -o "$obj/prompt_cache_writer.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -I "$llama/vendor" -I "$root/ps5/app" -I "$root/third_party/ps5-homebrew-ui/src" -c "$root/ps5/app/activity.cpp" -o "$obj/activity.o"
"$root/ps5/app/ps5cc" -O3 -I "$llama/vendor/hash" -c "$llama/vendor/hash/sha256/sha256.c" -o "$obj/sha256.o"
"$root/ps5/app/ps5cc" -O2 -c "$root/ps5/app/compat_app.c" -o "$obj/compat_app.o"
# In an archive, so --exclude-libs keeps them local: a stub module defines some
# of the same names, and lld would otherwise export ours to interpose them,
# which the title converter refuses.
rm -f "$obj/libps5app_compat.a"
"$sdk/bin/llvm-ar" rcs "$obj/libps5app_compat.a" "$obj/compat_app.o"
cxx -std=c++20 -fno-exceptions -fno-rtti -c "$vk/tooling/native/app_crt.cpp" -o "$obj/app_crt.o"
cxx -std=c++20 -fexceptions -fcxx-exceptions -c "$root/ps5/app/cpp_runtime.cpp" -o "$obj/app_cpp_runtime.o"

# The screen: ps5-opengl (EGL, OpenGL 4.6) is a Mesa of its own, and shares
# thousands of symbol names with RADV's. Linked into one object with only the
# GL and EGL API left global, the two never meet. Rebuilt when the SDK changes.
gl="$out/gl/gl_api.o"
if [ ! -f "$gl" ] || [ "$glsdk/lib/libPS5OpenGL.a" -nt "$gl" ]; then
    mkdir -p "$out/gl"
    gllibs=()
    for l in $(sed -n '/GROUP (/,/)/p' "$glsdk/lib/libPS5OpenGL.a" | grep -oE 'lib[a-z0-9_.]+\.a'); do
        gllibs+=("$glsdk/lib/$l")
    done
    "$sdk/bin/llvm-nm" --defined-only -g "$glsdk/lib/libps5_opengl_core33.a" "$glsdk/lib/libglapi_bridge.a" \
        "$glsdk/lib/libglapi.a" 2>/dev/null | awk 'NF>=3 && $2 ~ /[TW]/ {print $3}' |
        grep -E '^(gl|egl)[A-Z]|^ps5_opengl' | sort -u > "$out/gl/api.txt"
    us=()
    while read -r name; do us+=(-u "$name"); done < "$out/gl/api.txt"
    "$sdk/bin/ld.lld" -r "${us[@]}" -u ps5_agc_gate2_run --start-group "${gllibs[@]}" --end-group \
        -o "$out/gl/gl_all.o"
    "$sdk/bin/llvm-objcopy" --keep-global-symbols="$out/gl/api.txt" "$out/gl/gl_all.o" "$gl"
    rm -f "$out/gl/gl_all.o" "$out/gl/libps5lm_gl.a"
    # In an archive, so --exclude-libs keeps the API local: SDK stub modules
    # define EGL names too, and lld would export ours to interpose them.
    "$sdk/bin/llvm-ar" rcs "$out/gl/libps5lm_gl.a" "$gl"
fi
# The dashboard: ps5-homebrew-ui's kit (gfx, ui, core, audio and its console
# platform layer, without its shell, designs or demo), drawn through ps5-opengl.
kit="$root/third_party/ps5-homebrew-ui"
kitflags=(-std=c++20 -O2 -ffunction-sections -fdata-sections -DGL_GLEXT_PROTOTYPES=1 -I "$kit/src" -I "$kit/third_party"
    -I "$glsdk/include" -I "$root/ps5/app")
mkdir -p "$obj/kit"
mapfile -t kit_sources < <(find "$kit/src/gfx" "$kit/src/ui" "$kit/src/core" "$kit/src/audio" "$kit/src/third_party" \
    "$kit/src/platform/ps5" -type f \( -name '*.cpp' -o -name '*.c' \) ! -name display_egl.cpp | sort)
# Other flags, or a header newer than an object, make it stale too.
if [ "$(cat "$obj/kit/flags" 2>/dev/null)" != "${kitflags[*]}" ]; then
    rm -f "$obj/kit/"*.o
    printf '%s\n' "${kitflags[*]}" > "$obj/kit/flags"
fi
kit_objects=()
kit_pending=()
jobs_limit=${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}
[[ $jobs_limit =~ ^[1-9][0-9]*$ ]] || { echo "build-app: invalid job limit" >&2; exit 2; }
for src in "${kit_sources[@]}"; do
    o="$obj/kit/$(echo "${src#"$kit/src/"}" | tr '/' '_').o"
    kit_objects+=("$o")
    [ -f "$o" ] && [ "$o" -nt "$src" ] &&
        [ -z "$(find "$kit/src" "$kit/third_party" "$glsdk/include" -name '*.h*' -newer "$o" -print -quit 2>/dev/null)" ] && continue
    if [[ $src == *.c ]]; then
        "$root/ps5/app/ps5cc" -std=c11 -O2 -w -I "$kit/src" -c "$src" -o "$o" &
    else
        cxx "${kitflags[@]}" -w -c "$src" -o "$o" &
    fi
    # Retain each PID: bare wait can hide an already-finished compiler failure.
    kit_pending+=("$!")
    if (( ${#kit_pending[@]} >= jobs_limit )); then
        wait "${kit_pending[0]}"
        kit_pending=("${kit_pending[@]:1}")
    fi
done
for pid in "${kit_pending[@]}"; do wait "$pid"; done
rm -f "$obj/libps5lm_kit.a"
"$sdk/bin/llvm-ar" rcs "$obj/libps5lm_kit.a" "${kit_objects[@]}"
for src in display dashboard stats usb_input; do
    cxx -fexceptions -fcxx-exceptions "${kitflags[@]}" -c "$root/ps5/app/$src.cpp" -o "$obj/$src.o"
done

# AGC comes from system modules; these stubs only name the imports, every
# one either driver (the GL object, RADV) makes.
agc_imports=$("$sdk/bin/llvm-nm" -u "$gl" "$archive" 2>/dev/null | awk '{print $NF}' | grep -E '^sceAgc' | sort -u)
for lib in libSceAgc libSceAgcDriver; do
    stub_c="$out/stubs/$lib.c"
    : > "$stub_c"
    for name in $agc_imports; do
        case $lib:$name in
            libSceAgcDriver:sceAgcDriver*) echo "void $name(void) {}" >> "$stub_c" ;;
            libSceAgc:sceAgcDriver*) ;;
            libSceAgc:*) echo "void $name(void) {}" >> "$stub_c" ;;
        esac
    done
    "$root/ps5/app/ps5cc" -O2 -fPIC -c "$stub_c" -o "$obj/${lib}_stub.o"
    "$sdk/bin/prospero-lld" --shared -soname "$lib.prx" -o "$out/stubs/$lib.so" "$obj/${lib}_stub.o"
done

# AMPR (hardware SSD APR DMA) comes from libSceAmpr.prx.
cat > "$out/stubs/libSceAmpr.c" <<'AMPR_EOF'
#include <stdint.h>
int sceAmprCommandBufferConstructor(void *cb) { (void)cb; return -1; }
int sceAmprCommandBufferReset(void *cb) { (void)cb; return -1; }
int sceAmprCommandBufferSetBuffer(void *cb, void *mem, uint32_t size) { (void)cb; (void)mem; (void)size; return -1; }
uint32_t sceAmprCommandBufferGetCurrentOffset(void *cb) { (void)cb; return 0; }
int sceAmprAprCommandBufferConstructor(void *cb, void *map, void *sg) { (void)cb; (void)map; (void)sg; return -1; }
int sceAmprAprCommandBufferReadFile(void *cb, void *map, void *sg, uint32_t id, void *dst, uint64_t size, uint64_t off) {
    (void)cb; (void)map; (void)sg; (void)id; (void)dst; (void)size; (void)off; return -1;
}
AMPR_EOF
"$root/ps5/app/ps5cc" -O2 -fPIC -c "$out/stubs/libSceAmpr.c" -o "$obj/libSceAmpr_stub.o"
"$sdk/bin/prospero-lld" --shared -soname "libSceAmpr.prx" -o "$out/stubs/libSceAmpr.so" "$obj/libSceAmpr_stub.o"

# libSceMouse is not shipped in the payload SDK's stub directory.
cat > "$out/stubs/libSceMouse.c" <<'EOF'
void sceMouseInit(void) {}
void sceMouseOpen(void) {}
void sceMouseClose(void) {}
void sceMouseRead(void) {}
EOF
"$root/ps5/app/ps5cc" -O2 -fPIC -c "$out/stubs/libSceMouse.c" -o "$obj/libSceMouse_stub.o"
"$sdk/bin/prospero-lld" --shared -soname "libSceMouse.prx" -o "$out/stubs/libSceMouse.so" "$obj/libSceMouse_stub.o"

# shellcheck source=/dev/null
source "$vk/tools/radv-link.sh"
PS5_CLANG="$shim/clang" radv_link_recipe "$vk" "$sdk" "$archive" || exit 2
# The platform's getaddrinfo always fails; ps5/app/compat_app.c has a numeric one.
flags=()
for f in "${radv_link_flags[@]}"; do
    case $f in --defsym=getaddrinfo=*|--defsym=freeaddrinfo=*) ;; *) flags+=("$f") ;; esac
done
# Prints to stdout and stderr go to ps5/app/log_sink.cpp, which never waits
# for storage (a title may not dup2 over its streams, and the console's libc
# has no funopen). abort() writes the ring out first, so a crash keeps its reason.
log_wraps=()
for f in printf fprintf vprintf vfprintf puts fputs fputc putc putchar fwrite abort; do log_wraps+=("--wrap=$f"); done
radv_link_flags=("${flags[@]}" --wrap=sceAgcInit "${log_wraps[@]}")
# llama.cpp moved the embedded UI from tools/ui to ui/apps/chat; drop any stale
# build archive from an older tree so it cannot shadow ui/apps/chat/libllama-ui.a.
[ -d "$llama/tools/ui" ] || rm -rf -- "$out/llama/tools/ui"
# Note: --gc-sections is omitted on prospero-lld so RADV's weak dispatch table
# (--whole-archive libvulkan_radeon.ps5.a) and ps5-pie.ld's unKEEPed tables stay intact.
mapfile -t libs < <(find "$out/llama" -name '*.a' | sort)
"$sdk/bin/prospero-lld" "${radv_linker_script[@]}" --eh-frame-hdr "${radv_link_flags[@]}" \
    --version-script "$vk/tooling/native/app-symbols.map" --exclude-libs=ALL "${heap_link[@]}" \
    -e _start -o "$out/llvm-pie.elf" \
    "$obj/app_crt.o" "$obj/app_cpp_runtime.o" "$obj/main.o" "$obj/display.o" "$obj/model_plan.o" "$obj/fleet_worker.o" "$obj/settings.o" "$obj/report.o" "$obj/storage.o" "$obj/log_sink.o" "$obj/probes.o" "$obj/fetch.o" "$obj/market.o" "$obj/ftp_writer.o" "$obj/rpc_cache_writer.o" "$obj/rpc_park_writer.o" "$obj/prompt_cache_writer.o" "$obj/heap_info.o" "$obj/activity.o" "$obj/sha256.o" "$obj/dashboard.o" "$obj/stats.o" "$obj/usb_input.o" \
    --start-group "${libs[@]}" "$obj/libps5lm_kit.a" "$obj/libps5app_compat.a" "${heap_lib[@]}" "$out/gl/libps5lm_gl.a" --end-group \
    "$out/stubs/libSceAgc.so" "$out/stubs/libSceAgcDriver.so" "$out/stubs/libSceAmpr.so" "$out/stubs/libSceMouse.so" \
    "${radv_link_inputs[@]}" \
    --as-needed "$sdk"/target/lib/*.so
# The heap came from patches/sdk, not the stock archive: lld takes the first
# archive that defines a name, and the patched one defines every name the stock
# heap.o and mspace.o do.
if [ ${#heap_lib[@]} -gt 0 ]; then
    for member in heap.o mspace.o; do
        grep -q "libps5lm_heap.a($member)" "$out/why-extract.txt" &&
            ! grep -q "libps5platform.a($member)" "$out/why-extract.txt" ||
            { echo "build-app: $member did not come from patches/sdk" >&2; exit 1; }
    done
    echo "build-app: title heap from patches/sdk ($(ls "$root"/patches/sdk/*.patch | wc -l) patches on SDK $sdk_rev)"
fi
"$tool" link --in "$out/llvm-pie.elf" --out "$out/eboot.elf" \
    --stub-dir "$sdk/target/lib" --stub "$out/stubs/libSceAgc.so" \
    --stub "$out/stubs/libSceAgcDriver.so" --stub "$out/stubs/libSceAmpr.so" \
    --stub "$out/stubs/libSceMouse.so" --module-sdk 0x02000009 \
    --companion-sdk 0x08050001 --file-name eboot.elf

title_id=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["titleId"])' "$param")
# The payload scripts/ps5lm-app.sh launch sends to elfldr to start the title.
PS5_PAYLOAD_SDK="$sdk" "$sdk/bin/prospero-clang" -Wall -Werror -O2 -DTITLE_ID="\"$title_id\"" \
    -o "$out/launch-$title_id.elf" "$root/ps5/app/launch_app.c" -lSceSystemService -lSceUserService
app="$out/title/$title_id"
rm -rf -- "$app"
mkdir -p "$app/sce_sys" "$app/sce_module"
"$tool" self --sign --in "$out/eboot.elf" --out "$app/eboot.bin" --magic "${PS5LM_SELF_MAGIC:-0x1D3D154F}"
"$tool" self --sign --in "$out/eboot.elf" --out "$out/eboot-ppr.bin" --magic 0xEEF51454
cp "$param" "$app/sce_sys/param.json"
# The home screen backgrounds (3840x2160 BC7 DDS) are made from source/background.png
# (scripts/render-artwork.sh renders it from the SVG) by PS5_Vulkan's asset tools,
# and only when it changes.
if [ ! -f "$sce_sys/pic0.dds" ] || [ "$sce_sys/source/background.png" -nt "$sce_sys/pic0.dds" ]; then
    mkdir -p "$out/assets"
    (cd "$vk" && bash tools/setup-asset-dependencies.sh > /dev/null &&
        bash tools/prepare-assets.sh --icon "$sce_sys/icon0.png" --background "$sce_sys/source/background.png" \
            --output-directory "$out/assets" > /dev/null)
    cp "$out/assets/pic0.dds" "$out/assets/pic1.dds" "$sce_sys/"
fi
cp "$sce_sys/icon0.png" "$sce_sys/pic0.dds" "$sce_sys/pic1.dds" "$app/sce_sys/"
cp "$vk/runtime/libc.prx" "$app/sce_module/libc.prx"
# Some installers preserve the ZIP's Unix modes on internal storage (#169).
chmod 755 "$app/eboot.bin" "$app/sce_module/libc.prx"
# The dashboard's fonts and interface sounds, with their licences.
mkdir -p "$app/assets/fonts" "$app/assets/audio"
# Manrope for the screen (scripts/bake-fonts.sh), the kit's DejaVu Sans Mono for logs and code.
cp "$root/ps5/app/assets/fonts/"manrope-* "$app/assets/fonts/"
cp "$root/third_party/ps5-homebrew-ui/assets/fonts/"{dejavu-sans-mono.huifont,DejaVu-LICENSE.txt} "$app/assets/fonts/"
# The interface sounds are PocketVibe's (ps5/app/assets/audio/sfx).
# shortcut: they take the kit's default set name (glass), so no kit change picks
# them; give them a set of their own if the kit ever lets an app add one.
mkdir -p "$app/assets/audio/sfx/glass"
cp "$root/ps5/app/assets/audio/sfx/"* "$app/assets/audio/sfx/glass/"
# ps5-exporter (Marice, GPL-3.0): a title may not read the temperature, fan or
# SoC power sensors, a payload may. The app sends it to elfldr when it is not
# running. Built from the pinned source with the payload SDK: the prebuilt
# v0.3.2 release starts only up to 13.60 (its __kernel_init has no 14.xx case).
exporter_ver=0.3.2
exporter_src="$root/.deps/ps5-exporter-$exporter_ver.tar.gz"
exporter_sha=d7640367c781927b579c0a6cb0eda90ae23bc8c4e65736370503c8e0c566ea4f
if [ ! -f "$exporter_src" ]; then
    curl -sSfL -o "$exporter_src.part" "https://github.com/Marice/ps5-exporter/archive/refs/tags/v$exporter_ver.tar.gz"
    mv "$exporter_src.part" "$exporter_src"
fi
echo "$exporter_sha  $exporter_src" | sha256sum -c --quiet || { echo "build-app: ps5-exporter source hash mismatch" >&2; exit 1; }
exporter_dir="$out/exporter-src"
rm -rf -- "$exporter_dir"
mkdir -p "$exporter_dir"
tar -xzf "$exporter_src" -C "$exporter_dir" --strip-components=1
make -C "$exporter_dir" PS5_PAYLOAD_SDK="$payload_sdk" > "$out/exporter.build.log" 2>&1 ||
    { tail -30 "$out/exporter.build.log" >&2; exit 1; }
mkdir -p "$app/payloads"
cp "$exporter_dir/ps5-exporter.elf" "$app/payloads/ps5-exporter.elf"
printf '%s\n' "ps5-exporter v$exporter_ver by Marice, GPL-3.0-or-later: https://github.com/Marice/ps5-exporter" \
    "Source: https://github.com/Marice/ps5-exporter/tree/v$exporter_ver, built from source with the payload SDK for firmware 14.xx." \
    > "$app/payloads/ps5-exporter-NOTICE.txt"
# ftpsrv (GPL-3.0-or-later), built above, with its licence and where its source is.
cp "$out/ftpsrv/ps5lm-ftpsrv.elf" "$app/payloads/ps5lm-ftpsrv.elf"
cp "$ftpsrv/LICENSE" "$app/payloads/ps5lm-ftpsrv-LICENSE.txt"
printf '%s\n' "ftpsrv by John Törnblom and drakmor, GPL-3.0-or-later: https://github.com/drakmor/ftpsrv" \
    "Source: https://github.com/drakmor/ftpsrv/tree/$(git -C "$ftpsrv" rev-parse HEAD) (1.16-ng-stable)," \
    "with PS5LM's patches/ftpsrv/ (0001: 127.0.0.1:2123 only; 0002: 4 MiB STOR coalesce; 0003: async 2x4 MiB STOR & sockbuf ladder; 0004: SITE PS5W stream)." \
    > "$app/payloads/ps5lm-ftpsrv-NOTICE.txt"
"$tool" self --inspect --file "$app/eboot.bin" > /dev/null
echo "build-app: $app ($(stat -c %s "$app/eboot.bin") bytes)"
