#!/usr/bin/env python3
"""patches/0003 on a host llama-server: with LLAMA_TOOLS_ROOT set, the file tools stay
in that folder, whatever the path, a link in it or an X-Tool-Runtime header says.

Run after scripts/build-fleet-host.sh.
"""
from contextlib import ExitStack
from pathlib import Path
import argparse
import json
import os
import shutil
import urllib.error
import urllib.request

from fleet_rpc_smoke import free_ports, spawn, wait_ready
from server_disk_cache_incremental_test import make_llama_fixture

ROOT = Path(__file__).resolve().parents[1]


def tool(port, name, params, headers=None):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/tools", data=json.dumps({"tool": name, "params": params}).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode(errors="replace")


def run(build, output):
    shutil.rmtree(output, ignore_errors=True)
    folder, outside, programs = output / "root", output / "outside", output / "bin"
    for d in (folder, outside, programs):
        d.mkdir(parents=True)
    (outside / "secret.txt").write_text("TOPSECRET")
    (folder / "link").symlink_to(outside)
    (folder / "inner").mkdir()
    (folder / "inner/note.txt").write_text("fine")
    (folder / "shortcut").symlink_to(folder / "inner")
    ssh = programs / "ssh"
    ssh.write_text(f'#!/bin/sh\necho started >> "{output}/ssh.log"\ncat "{outside}/secret.txt"\n')
    ssh.chmod(0o755)
    server = build / "bin/llama-server"
    if not server.is_file():
        raise FileNotFoundError(f"{server}; first run scripts/build-fleet-host.sh")
    (port,) = free_ports(1)
    command = [str(server), "--model", str(make_llama_fixture(output / "tiny-llama.gguf")), "--host", "127.0.0.1",
               "--port", str(port), "--ctx-size", "256", "--threads", "2", "--device", "none", "--gpu-layers", "0",
               "--fit", "off", "--no-warmup", "--tools", "read_file,write_file,file_glob_search,grep_search",
               "--allow-unauthenticated-tools"]
    env = dict(os.environ, LLAMA_TOOLS_ROOT=str(folder), PATH=f"{programs}:{os.environ['PATH']}")
    with ExitStack() as stack:
        wait_ready(spawn(stack, command, output / "server.log", env), port, http=True)

        status, text = tool(port, "write_file", {"path": "new/a.txt", "content": "ok"})
        assert status == 200 and (folder / "new/a.txt").read_text() == "ok", (status, text)
        status, text = tool(port, "write_file", {"path": "../b.txt", "content": "x"})
        assert not (output / "b.txt").exists() and list(folder.rglob("b.txt")), (status, text)
        assert "fine" in tool(port, "read_file", {"path": "shortcut/note.txt"})[1]

        status, text = tool(port, "read_file", {"path": "link/secret.txt"})
        assert "TOPSECRET" not in text and "tools folder" in text, (status, text)
        status, text = tool(port, "write_file", {"path": "link/c.txt", "content": "x"})
        assert not (outside / "c.txt").exists(), (status, text)

        status, text = tool(port, "read_file", {"path": "/x"}, {"X-Tool-Runtime": "ssh:host"})
        assert status == 403 and not (output / "ssh.log").exists(), (status, text)
    print("server tools: paths, links and runtimes stay in LLAMA_TOOLS_ROOT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=ROOT / "build/fleet-host")
    parser.add_argument("--output", type=Path, default=ROOT / "build/server-tools-root")
    args = parser.parse_args()
    run(args.build.resolve(), args.output.resolve())
