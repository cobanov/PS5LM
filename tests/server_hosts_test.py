#!/usr/bin/env python3
"""patches/0109 on a host llama-server set up as the app does (LLAMA_ARG_CORS_ORIGINS=localhost):
another website gets no answer, neither from its own origin nor under a public name that
points at this machine's address on the LAN. A key in LLAMA_API_KEY is asked for.

Run after scripts/build-fleet-host.sh. Needs an address that is not loopback.
"""
from contextlib import ExitStack
from pathlib import Path
import argparse
import http.client
import json
import os
import shutil
import socket

from fleet_rpc_smoke import free_ports, spawn, wait_ready
from server_disk_cache_incremental_test import make_llama_fixture

ROOT = Path(__file__).resolve().parents[1]
KEY = "k3y-of-this-test"


def lan_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # a route is looked up, nothing is sent
            return s.getsockname()[0]
        except OSError:
            return ""


def ask(address, port, host, headers=None, method="POST", path="/tokenize"):
    """The status of a request with this Host header, and the website that may read the answer."""
    connection = http.client.HTTPConnection(address, port, timeout=30)
    connection.putrequest(method, path, skip_host=True)
    body = json.dumps({"content": "hello"}).encode() if method == "POST" else b""
    for name, value in {"Host": host, "Content-Length": str(len(body)), **(headers or {})}.items():
        connection.putheader(name, value.replace("PORT", str(port)))
    connection.endheaders(body)
    response = connection.getresponse()
    response.read()
    connection.close()
    return response.status, response.getheader("Access-Control-Allow-Origin")


def run(build, output):
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    server = build / "bin/llama-server"
    if not server.is_file():
        raise FileNotFoundError(f"{server}; first run scripts/build-fleet-host.sh")
    lan = lan_address()
    if not lan or lan.startswith("127."):
        print("server hosts: skipped, this machine has no address on a network")
        return
    model = make_llama_fixture(output / "tiny-llama.gguf")
    failed = []

    def serve(name, extra, checks):
        """checks: (what, Host, headers, wanted status), each asked on the LAN address."""
        (port,) = free_ports(1)
        command = [str(server), "--model", str(model), "--host", "0.0.0.0", "--port", str(port), "--ctx-size", "256",
                   "--threads", "2", "--device", "none", "--gpu-layers", "0", "--fit", "off", "--no-warmup"]
        env = {k: v for k, v in os.environ.items() if k not in ("LLAMA_API_KEY", "LLAMA_ARG_CORS_ORIGINS")}
        with ExitStack() as stack:
            wait_ready(spawn(stack, command, output / f"{name}.log", dict(env, **extra)), port, http=True)
            for what, host, headers, want in checks:
                got, reader = ask(lan, port, host, headers)
                if got != want:
                    failed.append(f"{name}, {what}: {got}, want {want}")
                origin = (headers or {}).get("Origin", "").replace("PORT", str(port))
                if got == 200 and origin and not origin.endswith("//" + host.replace("PORT", str(port))) and reader not in (origin, "*"):
                    failed.append(f"{name}, {what}: only {reader} may read the answer, not {origin}")

    app = {"LLAMA_ARG_CORS_ORIGINS": "localhost"}
    evil = {"Origin": "http://evil.example:PORT"}
    local = [(host, host, None, 200) for host in (
        f"{lan}:PORT", "ps5:PORT", "ps5.local:PORT", "ps5.local.:PORT", "PS5.Home.Arpa", "ps5.lan", "ps5.fritz.box",
        "ps5.tail1234.ts.net:PORT", "[fe80::1]:PORT", "[::ffff:192.168.1.19]:PORT")]
    serve("app", app, [
        *local,
        ("the chat page itself", f"{lan}:PORT", {"Origin": f"http://{lan}:PORT"}, 200),
        ("another website", f"{lan}:PORT", evil, 403),
        ("a public name for this address", "evil.example:PORT", evil, 403),
        ("the same without Origin", "evil.example:PORT", None, 403),
        ("an address in a public name", "192.168.1.19.evil.example", None, 403),
        ("a local suffix in the middle", "ps5.local.evil.example", None, 403),
        ("a public name that ends like a local one", "evil-ts.net", None, 403),
    ])
    serve("key", {**app, "LLAMA_API_KEY": KEY}, [
        ("no key", f"{lan}:PORT", None, 401),
        ("a wrong key", f"{lan}:PORT", {"Authorization": "Bearer wrong"}, 401),
        ("the key", f"{lan}:PORT", {"Authorization": f"Bearer {KEY}"}, 200),
        ("a public name, no key", "evil.example:PORT", evil, 401),
        ("a proxy's public name, the key", "ai.example.com", {"Authorization": f"Bearer {KEY}"}, 200),
        ("another website, the key", f"{lan}:PORT", {**evil, "Authorization": f"Bearer {KEY}"}, 403),
    ])
    serve("listed", {"LLAMA_ARG_CORS_ORIGINS": "https://ai.example.com, https://chat.example.com"}, [
        ("a listed name", "ai.example.com", {"Origin": "https://ai.example.com"}, 200),
        ("a listed website", f"{lan}:PORT", {"Origin": "https://ai.example.com"}, 200),
        ("another listed website", f"{lan}:PORT", {"Origin": "https://chat.example.com"}, 200),
        ("one that is not", "evil.example:PORT", evil, 403),
    ])
    serve("open", {"LLAMA_ARG_CORS_ORIGINS": "*"}, [("any website, asked for", "evil.example:PORT", evil, 200)])
    assert not failed, "\n".join(failed)
    print("server hosts: other websites get no answer on the LAN address, the key is asked for")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=ROOT / "build/fleet-host")
    parser.add_argument("--output", type=Path, default=ROOT / "build/server-hosts")
    args = parser.parse_args()
    run(args.build.resolve(), args.output.resolve())
