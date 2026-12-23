#!/usr/bin/env bash
# Fast offline checks by default; --rpc also builds and runs real CPU RPC inference.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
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
mkdir -p build/fleet-tests
run_with_timeout 120 python3 -m unittest discover -s tests -p 'test_fleet_*.py' -v
cxx=${CXX:-c++}
"$cxx" -std=c++17 -Wall -Wextra -Werror -I ps5/app \
    tests/fleet_worker_config_test.cpp -o build/fleet-tests/worker-config
run_with_timeout 60 build/fleet-tests/worker-config
"$cxx" -std=c++17 -Wall -Wextra -Werror -I ps5/app -I third_party/llama.cpp/ggml/include \
    tests/fleet_worker_runtime_test.cpp ps5/app/fleet_worker.cpp -o build/fleet-tests/worker-runtime
run_with_timeout 60 build/fleet-tests/worker-runtime
"$cxx" -std=c++17 -O1 ps5/app/model_plan_test.cpp ps5/app/model_plan.cpp -o build/fleet-tests/existing-model-plan
run_with_timeout 60 build/fleet-tests/existing-model-plan
"$cxx" -std=c++17 -O1 ps5/app/report_test.cpp ps5/app/report.cpp -o build/fleet-tests/report-test
run_with_timeout 60 build/fleet-tests/report-test
"$cxx" -std=c++17 -O1 -pthread ps5/app/ftp_writer_test.cpp ps5/app/ftp_writer.cpp -o build/fleet-tests/ftp-writer-test
run_with_timeout 60 build/fleet-tests/ftp-writer-test
if [[ -f ps5/app/prompt_cache_writer_test.cpp ]]; then
    "$cxx" -std=c++20 -O2 -Wall -Wextra -Werror -Dconnect_ftp_writer=real_connect_ftp_writer -c ps5/app/ftp_writer.cpp -o build/fleet-tests/ftp_w.o
    "$cxx" -std=c++20 -O2 -Wall -Wextra -Werror -pthread ps5/app/prompt_cache_writer_test.cpp ps5/app/prompt_cache_writer.cpp build/fleet-tests/ftp_w.o -o build/fleet-tests/prompt-cache-writer-test
    run_with_timeout 60 build/fleet-tests/prompt-cache-writer-test
fi
if [[ -f third_party/llama.cpp/vendor/nlohmann/json.hpp ]]; then
    "$cxx" -std=c++20 -O1 -I third_party/llama.cpp/vendor -pthread ps5/app/activity_test.cpp ps5/app/activity.cpp ps5/app/stats.cpp ps5/app/storage.cpp ps5/app/heap_info.cpp -o build/fleet-tests/activity-test
    run_with_timeout 60 build/fleet-tests/activity-test
fi
for script in scripts/*.sh ps5/app/ps5cc ps5/app/ps5cxx; do bash -n "$script"; done
if [[ ${1:-} == --rpc ]]; then
    # Fail fast on a clean runner, before the C++ build, if fixture imports
    # are missing. This uses the pinned submodule, never a separately installed gguf.
    PYTHONPATH="$root/third_party/llama.cpp/gguf-py${PYTHONPATH:+:$PYTHONPATH}" \
        python3 -c 'import numpy, yaml, gguf'
    run_with_timeout 1800 scripts/build-fleet-host.sh
    out="${PS5LM_FLEET_BUILD:-$root/build/fleet-host}"
    run_with_timeout 180 "${CMAKE:-cmake}" -E env CTEST_OUTPUT_ON_FAILURE=1 \
        "$(dirname "$(command -v "${CMAKE:-cmake}")")/ctest" --test-dir "$out" -R '^test-rpc-multi-server$'
    run_with_timeout 120 python3 tests/fleet_rpc_no_comm_test.py --binary "$out/bin/ggml-rpc-server"
    run_with_timeout 120 python3 tests/fleet_rpc_graph_free_test.py --binary "$out/bin/ggml-rpc-server"
    run_with_timeout 180 python3 tests/fleet_rpc_smoke.py --build "$out"
    run_with_timeout 180 python3 tests/fleet_rpc_cache_test.py --build "$out"
    run_with_timeout 180 python3 tests/fleet_rpc_chunk_test.py --build "$out"
    run_with_timeout 300 python3 tests/fleet_rpc_park_test.py --build "$out"
    # the same with a real model, when one is named: Qwen3.5-0.8B has the hybrid
    # layout (attention cells plus a recurrent state) that the consoles serve
    if [[ -n ${PS5LM_PARK_TEST_MODEL:-} ]]; then
        run_with_timeout 600 python3 tests/fleet_rpc_park_test.py --build "$out" --model "$PS5LM_PARK_TEST_MODEL" --output build/fleet-park-model
    fi
    run_with_timeout 180 python3 tests/server_system_messages_test.py --build "$out"
    run_with_timeout 180 python3 tests/server_media_marker_test.py --build "$out"
    run_with_timeout 180 python3 tests/server_stream_keepalive_test.py --build "$out"
    run_with_timeout 180 python3 tests/server_checkpoints_test.py --build "$out"
    run_with_timeout 240 python3 tests/server_reply_as_generated_test.py --build "$out"
    # the same on the named model, with its own tokens and <think> markers
    if [[ -n ${PS5LM_PARK_TEST_MODEL:-} ]]; then
        run_with_timeout 480 python3 tests/server_reply_as_generated_test.py --build "$out" --model "$PS5LM_PARK_TEST_MODEL" \
            --output build/server-reply-as-generated-model
    fi
    run_with_timeout 240 python3 tests/server_backend_sampling_test.py --build "$out"
    # the same as chat requests with a reasoning budget and a tool, on the named model
    if [[ -n ${PS5LM_PARK_TEST_MODEL:-} ]]; then
        run_with_timeout 480 python3 tests/server_backend_sampling_test.py --build "$out" --model "$PS5LM_PARK_TEST_MODEL" \
            --output build/server-backend-sampling-model
    fi
    run_with_timeout 180 python3 tests/server_kv_rotation_test.py --build "$out"
    run_with_timeout 180 python3 tests/server_kq_mask_test.py --build "$out"
    run_with_timeout 60 python3 tests/server_cache_state_test.py --build "$out"
    run_with_timeout 60 python3 tests/server_tools_root_test.py --build "$out"
    run_with_timeout 60 python3 tests/server_hosts_test.py --build "$out"
    run_with_timeout 300 python3 tests/server_vision_warmup_test.py --build "$out"
    if [[ -f tests/disk_cache_v2_test.cpp && -f third_party/llama.cpp/tools/server/server-disk-io.h ]]; then
        dc_v2_darwin=()
        if [[ $(uname -s) == Darwin ]]; then
            dc_v2_darwin=(-Wl,-U,_ps5lm_prompt_cache_write -Wl,-U,_ps5lm_prompt_cache_write_ex)
        fi
        "$cxx" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I third_party/llama.cpp/tools/server \
            tests/disk_cache_v2_test.cpp "${dc_v2_darwin[@]}" -o build/fleet-tests/disk-cache-v2-test
        run_with_timeout 60 build/fleet-tests/disk-cache-v2-test
    fi
    if [[ -f tests/disk_cache_v2_llama_io_test.cpp && -f third_party/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-uma.h ]]; then
        io_libs=("$out/src/libllama.a" "$out/ggml/src/libggml.a" "$out/ggml/src/libggml-cpu.a")
        [[ -f "$out/ggml/src/ggml-rpc/libggml-rpc.a" ]] && io_libs+=("$out/ggml/src/ggml-rpc/libggml-rpc.a")
        io_libs+=("$out/ggml/src/libggml-base.a")
        if [[ $(uname -s) == Darwin ]]; then
            io_link=("${io_libs[@]}" -Wl,-U,_ps5lm_rpc_cache_write -Wl,-U,_ps5lm_rpc_park_write -lpthread -ldl -lm)
        else
            io_link=(-Wl,--start-group "${io_libs[@]}" -Wl,--end-group -lpthread -ldl -lm)
        fi
        "$cxx" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
            -I third_party/llama.cpp -I third_party/llama.cpp/include -I third_party/llama.cpp/ggml/include \
            -I third_party/llama.cpp/ggml/src -I third_party/llama.cpp/ggml/src/ggml-vulkan \
            tests/disk_cache_v2_llama_io_test.cpp "${io_link[@]}" -o build/fleet-tests/disk-cache-v2-llama-io-test
        run_with_timeout 60 build/fleet-tests/disk-cache-v2-llama-io-test
    fi
    if [[ -f tests/server_disk_cache_incremental_test.py ]] && [[ -f tests/disk_cache_v2_incremental_test.cpp || -f tests/disk_cache_v2_presave_test.cpp ]]; then
        inc_flags=(-I third_party/llama.cpp/tools/server -I third_party/llama.cpp/common -I third_party/llama.cpp/include -I third_party/llama.cpp/ggml/include -I third_party/llama.cpp/vendor -I third_party/llama.cpp/tools/mtmd)
        dc_libs=(
            "$out/tools/server/libserver-context.a"
            "$out/common/libllama-common.a"
            "$out/common/libllama-common-base.a"
            "$out/tools/mtmd/libmtmd.a"
            "$out/src/libllama.a"
            "$out/ggml/src/libggml.a"
            "$out/ggml/src/libggml-cpu.a"
        )
        [[ -f "$out/ggml/src/ggml-rpc/libggml-rpc.a" ]] && dc_libs+=("$out/ggml/src/ggml-rpc/libggml-rpc.a")
        dc_libs+=(
            "$out/ggml/src/libggml-base.a"
            "$out/vendor/cpp-httplib/libcpp-httplib.a"
            "$out/vendor/hash/libvendor-hash.a"
        )
        dc_link_flags=()
        if [[ $(uname -s) == Darwin ]]; then
            dc_link_flags=("${dc_libs[@]}" -Wl,-U,_ps5lm_activity_begin -Wl,-U,_ps5lm_activity_data -Wl,-U,_ps5lm_activity_end -Wl,-U,_ps5lm_rpc_cache_write -Wl,-U,_ps5lm_rpc_park_write -Wl,-U,_ps5lm_prompt_cache_write -Wl,-U,_ps5lm_prompt_cache_write_ex -Wl,-U,_ps5lm_heap_trim -Wl,-U,_ps5lm_direct_free_bytes -lpthread -ldl -lm)
        else
            dc_link_flags=(-Wl,--start-group "${dc_libs[@]}" -Wl,--end-group -lpthread -ldl -lm)
        fi
        rm -rf build/fleet-tests/dc-fixtures
        run_with_timeout 60 python3 tests/server_disk_cache_incremental_test.py --make-fixtures build/fleet-tests/dc-fixtures
        if [[ -f tests/disk_cache_v2_incremental_test.cpp ]]; then
            "$cxx" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function -pthread "${inc_flags[@]}" \
                tests/disk_cache_v2_incremental_test.cpp "${dc_link_flags[@]}" \
                -o build/fleet-tests/disk-cache-v2-incremental-test
            run_with_timeout 180 build/fleet-tests/disk-cache-v2-incremental-test build/fleet-tests/dc-fixtures
        fi
        if [[ -f tests/disk_cache_v2_presave_test.cpp ]]; then
            "$cxx" -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-function -pthread "${inc_flags[@]}" \
                tests/disk_cache_v2_presave_test.cpp "${dc_link_flags[@]}" \
                -o build/fleet-tests/disk-cache-v2-presave-test
            run_with_timeout 180 build/fleet-tests/disk-cache-v2-presave-test build/fleet-tests/dc-fixtures
        fi
    fi
    if [[ -f tests/server_disk_cache_incremental_test.py ]]; then
        run_with_timeout 300 python3 tests/server_disk_cache_incremental_test.py --build "$out"
    fi
    if [[ -f tests/server_disk_cache_presave_test.py ]]; then
        run_with_timeout 300 python3 tests/server_disk_cache_presave_test.py --build "$out"
    fi
elif [[ $# != 0 ]]; then
    echo 'usage: scripts/test-fleet.sh [--rpc]' >&2
    exit 2
fi
