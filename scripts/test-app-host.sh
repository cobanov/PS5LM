#!/usr/bin/env bash
# The app's host C++ tests under a sanitizer. Needs g++ and the llama.cpp submodule (its
# JSON and SHA-256 sources, unpatched), no PS5 toolchain. A minute on six cores.
#
#   scripts/test-app-host.sh [address|thread|none]    # address, with UBSan, unless said
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
kind=${1:-address}
case $kind in
    address) san=(-fsanitize=address,undefined -fno-sanitize-recover=undefined) ;;
    thread)  san=(-fsanitize=thread) ;;
    none)    san=() ;;
    *) echo 'usage: scripts/test-app-host.sh [address|thread|none]' >&2; exit 2 ;;
esac
json=third_party/llama.cpp/vendor
if [ ! -d "$json/nlohmann" ]; then
    echo 'test-app-host: run git submodule update --init --depth 1 third_party/llama.cpp' >&2
    exit 2
fi
out="$root/build/app-host-$kind"
app=ps5/app
rm -rf -- "$out"
mkdir -p "$out"
# TSan cannot place its memory under the address randomization of newer kernels.
run=()
if [ "$kind" = thread ] && command -v setarch >/dev/null; then run=(setarch "$(uname -m)" -R); fi
one() {  # name, then the compiler's arguments
    local name=$1
    shift
    if ! "${CXX:-g++}" -O1 -g -pthread ${san[@]+"${san[@]}"} "$@" -o "$out/$name" >"$out/$name.log" 2>&1; then
        echo "FAIL $name (build)"
    elif ! (cd "$out" && timeout --kill-after=10 170 ${run[@]+"${run[@]}"} "./$name") >"$out/$name.log" 2>&1; then
        echo "FAIL $name"
    else
        echo "ok   $name"
        return
    fi
    tail -n 60 "$out/$name.log"
    touch "$out/failed"
}
gcc -O2 -I "$json/hash" -c "$json/hash/sha256/sha256.c" -o "$out/sha256.o"
"${CXX:-g++}" -std=c++20 -O1 -g ${san[@]+"${san[@]}"} -Dconnect_ftp_writer=real_connect_ftp_writer -c $app/ftp_writer.cpp -o "$out/ftp_w.o"
wraps=-Wl,--wrap=printf,--wrap=fprintf,--wrap=vprintf,--wrap=vfprintf,--wrap=puts,--wrap=fputs,--wrap=fputc,--wrap=putc,--wrap=putchar,--wrap=fwrite,--wrap=abort
one model_plan_test -std=c++17 $app/model_plan_test.cpp $app/model_plan.cpp &
one ftp_writer_test -std=c++17 $app/ftp_writer_test.cpp $app/ftp_writer.cpp &
one report_test -std=c++17 $app/report_test.cpp $app/report.cpp &
one settings_test -std=c++20 -I $json $app/settings_test.cpp $app/settings.cpp &
wait
one log_sink_test -std=c++17 -U_FORTIFY_SOURCE $app/log_sink_test.cpp $app/log_sink.cpp "$wraps" &
one activity_test -std=c++20 -I $json $app/activity_test.cpp $app/{activity,stats,storage,heap_info}.cpp &
one market_test -std=c++20 -I $json $app/market_test.cpp $app/{market,model_plan,settings,storage}.cpp "$out/sha256.o" &
wait
one prompt_cache_writer_test -std=c++20 $app/prompt_cache_writer_test.cpp $app/prompt_cache_writer.cpp "$out/ftp_w.o" &
one fleet_worker_config_test -std=c++17 -I $app tests/fleet_worker_config_test.cpp &
one fleet_worker_runtime_test -std=c++17 -I $app -I third_party/llama.cpp/ggml/include tests/fleet_worker_runtime_test.cpp $app/fleet_worker.cpp &
wait
[ ! -e "$out/failed" ]
