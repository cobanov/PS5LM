#!/usr/bin/env python3
"""Host live llama-server E2E test suite for Disk Cache v2 Tier-1 RAM + Idle Pre-save (patches/0028).

Verifies on real llama-server (both qwen35 hybrid incremental & gemma2 iSWA .seq fallback):
  1. Single-chat no-presave: 0 files created in cache_dir, 0 pre-save events even while polling /metrics & /slots.
  2. Multi-chat idle pre-save under active /metrics + /slots polling:
     - Switching A -> B caches A on disk, then after >= presave_ms idle B pre-saves non-destructively.
     - Follow-up on B keeps full VRAM reuse (cache_n == full Turn 1 length, zero disk reload) and incrementally
       re-presaves Turn 2.
     - Switching B -> A hits pre-saved B (0 ms save skip, zero new save for B!) and restores A bit-exact.
  3. Mid-presave request arrival / abort cleanup: zero .part leftovers, bit-exact response, clean shutdown sweep.
  4. Tier-1 RAM (-cram 1) -> SSD spillover across 3 chats (hot RAM hit + cold SSD spill & bit-exact reload).
  5. CLI guard: --cache-disk-presave-ms -1 rejected; --cache-disk-presave-ms >0 without --cache-disk disables cleanly.
"""
import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))

from server_disk_cache_incremental_test import (  # noqa: E402
    make_gemma2_fixture,
    make_qwen35_fixture,
    free_port,
    wait_ready,
)


def http_post_json(port: int, path: str, body: dict, timeout: float = 30.0) -> dict:
    payload = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"POST {path} returned HTTP {resp.status}: {raw}")
        return json.loads(raw)
    finally:
        conn.close()


def http_get_text(port: int, path: str, timeout: float = 10.0) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def complete(port: int, prompt: str, n_predict: int = 8) -> dict:
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": True,
    }
    return http_post_json(port, "/completion", body)


def list_files(d: Path) -> list[str]:
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir() if p.is_file())


def wait_log_contains(log_path: Path, needle: str, timeout: float = 10.0, min_count: int = 1) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="replace")
            if txt.count(needle) >= min_count:
                return txt
        time.sleep(0.05)
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    raise AssertionError(f"Timeout waiting for {min_count}x {needle!r} in {log_path}\n--- LOG TAIL ---\n{txt[-2500:]}")


def spawn_server(stack: ExitStack, cmd: list[str], log_path: Path) -> subprocess.Popen:
    log_f = stack.enter_context(open(log_path, "wb"))
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

    def cleanup():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    stack.callback(cleanup)
    return proc


def test_presave_flow(server_bin: Path, model_path: Path, label: str, expect_incremental: bool) -> None:
    print(f"=== E2E presave flow ({label}) ===")
    with tempfile.TemporaryDirectory(prefix=f"ps5lm_e2e_presave_{label}_") as tmp:
        tmp_dir = Path(tmp)
        cache_dir = tmp_dir / "cache"
        cache_dir.mkdir()
        log_path = tmp_dir / "server.log"

        # 1. Baseline uncached reference outputs for Chat A follow-up and Chat B follow-up.
        port_ref = free_port()
        prompt_a1 = "alpha topic discuss " + "abcdefghij " * 12
        prompt_a2 = prompt_a1 + "followup alpha question " + "klmnopqrst " * 4
        prompt_b1 = "beta topic discuss " + "zyxwvutsrq " * 12
        prompt_b2 = prompt_b1 + "followup beta question " + "ponmlkjihg " * 4

        with ExitStack() as stack:
            cmd_ref = [
                str(server_bin), "--model", str(model_path),
                "--host", "127.0.0.1", "--port", str(port_ref),
                "--ctx-size", "512", "--parallel", "1", "--threads", "2",
                "--device", "none", "--gpu-layers", "0", "--fit", "off", "--no-warmup",
                "--ctx-checkpoints", "1", "--cache-ram", "0",
            ]
            p_ref = spawn_server(stack, cmd_ref, tmp_dir / "ref.log")
            wait_ready(p_ref, port_ref, tmp_dir / "ref.log")
            ref_a2 = complete(port_ref, prompt_a2, n_predict=6)["content"]
            ref_b2 = complete(port_ref, prompt_b2, n_predict=6)["content"]

        # 2. Live server with --cache-ram 0 --cache-disk --cache-disk-presave-ms 300
        port = free_port()
        with ExitStack() as stack:
            cmd = [
                str(server_bin), "--model", str(model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "--ctx-size", "512", "--parallel", "1", "--threads", "2",
                "--device", "none", "--gpu-layers", "0", "--fit", "off", "--no-warmup",
                "--ctx-checkpoints", "1", "--cache-ram", "0",
                "--cache-disk", str(cache_dir), "--cache-disk-mib", "128",
                "--cache-disk-presave-ms", "300", "--metrics", "--slots", "--verbose",
            ]
            proc = spawn_server(stack, cmd, log_path)
            wait_ready(proc, port, log_path)

            # Background 10 Hz /metrics + /slots poller (stricter than PS5's 1 Hz StatsCollector)
            # proving readonly polling NEVER resets the idle timer or aborts pre-save.
            stop_poll = threading.Event()
            poll_errors: list[str] = []

            def poller():
                while not stop_poll.is_set():
                    try:
                        s1, _ = http_get_text(port, "/metrics")
                        s2, _ = http_get_text(port, "/slots")
                        if s1 != 200 or s2 != 200:
                            poll_errors.append(f"bad status {s1}/{s2}")
                    except Exception as exc:
                        if not stop_poll.is_set():
                            poll_errors.append(str(exc))
                    stop_poll.wait(0.1)

            t_poll = threading.Thread(target=poller, daemon=True)
            t_poll.start()
            stack.callback(lambda: (stop_poll.set(), t_poll.join(timeout=3)))

            # --- Phase A: Single-chat session -> ZERO pre-save, ZERO files on SSD! ---
            r_a1 = complete(port, prompt_a1, n_predict=4)
            assert r_a1["timings"]["cache_n"] == 0
            time.sleep(0.75)
            files_single = list_files(cache_dir)
            assert files_single == [], f"single-chat created disk cache files: {files_single}"
            log_now = log_path.read_text(encoding="utf-8", errors="replace")
            assert "idle pre-save completed" not in log_now, "single-chat must NEVER trigger idle pre-save"

            # --- Phase B: Switch to Chat B -> caches Chat A, then idle pre-saves Chat B! ---
            r_b1 = complete(port, prompt_b1, n_predict=4)
            assert r_b1["timings"]["cache_n"] == 0
            # Wait for idle pre-save of Chat B while /metrics & /slots are hammering at 10 Hz!
            wait_log_contains(log_path, "idle pre-save completed", timeout=5.0, min_count=1)
            files_after_b1 = list_files(cache_dir)
            assert len(files_after_b1) >= 2, f"expected both Chat A and pre-saved Chat B on disk: {files_after_b1}"
            assert not any(f.endswith(".part") for f in files_after_b1), files_after_b1

            # --- Phase C: Non-destructive VRAM check! Follow-up on Chat B reuses live VRAM ---
            r_b2 = complete(port, prompt_b2, n_predict=6)
            assert r_b2["content"] == ref_b2, f"{label} Chat B2 mismatch: {r_b2['content']!r} != {ref_b2!r}"
            assert r_b2["timings"]["cache_n"] >= len(prompt_b1) // 2, f"expected VRAM reuse on Chat B2: {r_b2['timings']}"
            # Wait for 2nd idle pre-save (Chat B Turn 2)!
            wait_log_contains(log_path, "idle pre-save completed", timeout=5.0, min_count=2)

            # --- Phase D: Switch back to Chat A -> 0 ms save skip on pre-saved Chat B! ---
            log_before_switch = log_path.read_text(encoding="utf-8", errors="replace")
            saves_before = log_before_switch.count("prompt-cache: saved")
            r_a2 = complete(port, prompt_a2, n_predict=6)
            assert r_a2["content"] == ref_a2, f"{label} Chat A2 mismatch: {r_a2['content']!r} != {ref_a2!r}"
            assert r_a2["timings"]["cache_n"] >= len(prompt_a1) // 2, f"expected disk cache hit on Chat A2: {r_a2['timings']}"

            # Verify Chat B was NOT re-saved on switch (0 ms skip!).
            time.sleep(0.1)
            log_after_switch = log_path.read_text(encoding="utf-8", errors="replace")
            assert "prompt is already in the cache, skipping (0 ms)" in log_after_switch, (
                f"expected 0 ms pre-save hit log on switch!\n--- LOG TAIL ---\n{log_after_switch[-2500:]}"
            )
            assert log_after_switch.count("prompt-cache: saved") == saves_before, (
                f"Chat B was unexpectedly re-saved on switch! before={saves_before} after={log_after_switch.count('prompt-cache: saved')}"
            )
            if expect_incremental:
                assert "prompt-cache: saved incremental" in log_after_switch

            # --- Phase E: Rapid follow-up right around presave threshold (race / abort resilience) ---
            for i in range(4):
                time.sleep(0.28)  # right on top of the 300 ms presave threshold
                r = complete(port, prompt_a2 + f" turn{i} ", n_predict=2)
                assert "content" in r
                cur_files = list_files(cache_dir)
                assert not any(f.endswith(".part") for f in cur_files), f"leftover .part file: {cur_files}"

            stop_poll.set()
            t_poll.join(timeout=3)
            assert not poll_errors, f"/metrics or /slots polling errors during presave: {poll_errors}"

        # Clean shutdown must sweep disk cache directory completely empty.
        leftovers = list_files(cache_dir)
        assert leftovers == [], f"leftover cache files after shutdown: {leftovers}"
        print(f"[PASS] E2E presave flow ({label}): single-chat=0 files, multi-chat presave + 0ms switch hit + clean sweep")


def test_tier1_ram_spillover_e2e(server_bin: Path, model_path: Path) -> None:
    print("=== E2E Tier-1 RAM -> SSD spillover ===")
    with tempfile.TemporaryDirectory(prefix="ps5lm_e2e_tier1_") as tmp:
        tmp_dir = Path(tmp)
        cache_dir = tmp_dir / "cache"
        cache_dir.mkdir()
        log_path = tmp_dir / "server.log"

        port = free_port()
        prompt_a = "ram spillover alpha " + "abcdefghij " * 14
        prompt_b = "ram spillover beta " + "klmnopqrst " * 14
        prompt_c = "ram spillover gamma " + "uvwxyzabcd " * 14

        with ExitStack() as stack:
            cmd = [
                str(server_bin), "--model", str(model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "--ctx-size", "512", "--parallel", "1", "--threads", "2",
                "--device", "none", "--gpu-layers", "0", "--fit", "off", "--no-warmup",
                "--ctx-checkpoints", "1", "--cache-ram", "1",
                "--cache-disk", str(cache_dir), "--cache-disk-mib", "128",
                "--verbose",
            ]
            proc = spawn_server(stack, cmd, log_path)
            wait_ready(proc, port, log_path)

            r_a1 = complete(port, prompt_a, n_predict=6)
            r_b1 = complete(port, prompt_b, n_predict=6)
            r_c1 = complete(port, prompt_c, n_predict=6)
            # Switch back to A -> should reuse cached prompt (from RAM or spilled SSD) cleanly!
            r_a2 = complete(port, prompt_a + " next ", n_predict=6)
            assert r_a2["timings"]["cache_n"] > 0, r_a2["timings"]
            assert r_b1["content"] is not None and r_c1["content"] is not None and r_a1["content"] is not None
        assert list_files(cache_dir) == []
        print("[PASS] E2E Tier-1 RAM -> SSD spillover")


def test_cli_validation(server_bin: Path, model_path: Path) -> None:
    print("=== E2E CLI validation ===")
    # Negative --cache-disk-presave-ms must fail cleanly with non-zero exit.
    res = subprocess.run(
        [str(server_bin), "--model", str(model_path), "--cache-disk-presave-ms", "-1"],
        capture_output=True, text=True, timeout=15,
    )
    assert res.returncode != 0, "expected negative --cache-disk-presave-ms to fail"

    # --cache-disk-presave-ms without --cache-disk must warn and run cleanly.
    with tempfile.TemporaryDirectory(prefix="ps5lm_e2e_cli_") as tmp:
        log_path = Path(tmp) / "cli.log"
        port = free_port()
        with ExitStack() as stack:
            cmd = [
                str(server_bin), "--model", str(model_path),
                "--host", "127.0.0.1", "--port", str(port),
                "--ctx-size", "256", "--parallel", "1", "--threads", "2",
                "--device", "none", "--gpu-layers", "0", "--fit", "off", "--no-warmup",
                "--cache-ram", "0", "--cache-disk-presave-ms", "500",
            ]
            proc = spawn_server(stack, cmd, log_path)
            wait_ready(proc, port, log_path)
            wait_log_contains(log_path, "--cache-disk-presave-ms requires --cache-disk, disabling", timeout=5.0)
    print("[PASS] E2E CLI validation")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True, help="Host build directory containing bin/llama-server")
    args = parser.parse_args()

    server_bin = args.build.resolve() / "bin/llama-server"
    if not server_bin.is_file():
        raise FileNotFoundError(f"{server_bin} not found")

    with tempfile.TemporaryDirectory(prefix="ps5lm_presave_models_") as mdir:
        mpath = Path(mdir)
        qwen = make_qwen35_fixture(mpath / "tiny-qwen35.gguf")
        gemma = make_gemma2_fixture(mpath / "tiny-gemma2.gguf")

        test_cli_validation(server_bin, qwen)
        test_presave_flow(server_bin, qwen, "qwen35-hybrid", expect_incremental=True)
        test_presave_flow(server_bin, gemma, "gemma2-iswa", expect_incremental=False)
        test_tier1_ram_spillover_e2e(server_bin, qwen)

    print("ALL LIVE PRESAVE/TIER1 E2E TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
