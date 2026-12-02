#!/usr/bin/env python3
"""Host E2E & fixture generator for Disk Cache v2 Incremental (patches/0027).

Uses pure Python stdlib (no numpy/gguf-py required) to synthesize deterministic,
untrained tiny GGUF v3 models covering all four memory layouts:
  - qwen35 (hybrid ATTN+RECR, park_parts == 3)
  - llama  (pure ATTN,        park_parts == 1)
  - mamba  (pure RECR,        park_parts == 2)
  - gemma2 (iSWA,             park_parts == 0 -> PR A .seq/.chk fallback)

Modes:
  --make-fixtures DIR    Generate the 4 tiny GGUF models in DIR and exit.
  --build DIR            Run live llama-server E2E tests against DIR/bin/llama-server.
"""
import argparse
import http.client
import json
import math
import os
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

# ---- Minimal stdlib GGUF v3 writer ----

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class TinyGGUFWriter:
    def __init__(self, arch: str, name: str):
        self.kv = []
        self.tensors = []  # (name, ggml_dims_ne0_ne1, float_list)
        self.add_str("general.architecture", arch)
        self.add_str("general.name", name)
        self.add_u32("general.file_type", 0)  # ALL_F32

    def add_u32(self, key: str, val: int):
        self.kv.append((key, GGUF_TYPE_UINT32, struct.pack("<I", val)))

    def add_i32(self, key: str, val: int):
        self.kv.append((key, GGUF_TYPE_INT32, struct.pack("<i", val)))

    def add_f32(self, key: str, val: float):
        self.kv.append((key, GGUF_TYPE_FLOAT32, struct.pack("<f", val)))

    def add_bool(self, key: str, val: bool):
        self.kv.append((key, GGUF_TYPE_BOOL, struct.pack("<?", bool(val))))

    def add_str(self, key: str, val: str):
        self.kv.append((key, GGUF_TYPE_STRING, _pack_str(val)))

    def add_str_array(self, key: str, vals):
        payload = struct.pack("<IQ", GGUF_TYPE_STRING, len(vals)) + b"".join(_pack_str(v) for v in vals)
        self.kv.append((key, GGUF_TYPE_ARRAY, payload))

    def add_f32_array(self, key: str, vals):
        payload = struct.pack("<IQ", GGUF_TYPE_FLOAT32, len(vals)) + struct.pack(f"<{len(vals)}f", *vals)
        self.kv.append((key, GGUF_TYPE_ARRAY, payload))

    def add_i32_array(self, key: str, vals):
        payload = struct.pack("<IQ", GGUF_TYPE_INT32, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)
        self.kv.append((key, GGUF_TYPE_ARRAY, payload))

    def add_tensor_f32(self, name: str, ggml_dims, data):
        n = 1
        for d in ggml_dims:
            n *= d
        assert len(data) == n, f"{name}: len {len(data)} != {n} ({ggml_dims})"
        self.tensors.append((name, tuple(ggml_dims), struct.pack(f"<{n}f", *data)))

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))
        for k, vtype, payload in self.kv:
            buf += _pack_str(k)
            buf += struct.pack("<I", vtype)
            buf += payload

        offset = 0
        tensor_offsets = []
        for name, dims, raw in self.tensors:
            rem = offset % GGUF_ALIGN
            if rem:
                offset += GGUF_ALIGN - rem
            tensor_offsets.append(offset)
            buf += _pack_str(name)
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", GGML_TYPE_F32, offset)
            offset += len(raw)

        rem = len(buf) % GGUF_ALIGN
        if rem:
            buf += b"\x00" * (GGUF_ALIGN - rem)
        data_start = len(buf)

        for (name, dims, raw), rel_off in zip(self.tensors, tensor_offsets):
            want = data_start + rel_off
            if len(buf) < want:
                buf += b"\x00" * (want - len(buf))
            buf += raw

        path.write_bytes(bytes(buf))
        return path


def _add_tokenizer(w: TinyGGUFWriter):
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    tokens += [chr(i) for i in range(97, 123)] + ["\u2581"]
    scores = [0.0] * len(tokens)
    types = [2, 3, 3] + [6] * 256 + [1] * 27
    w.add_str("tokenizer.ggml.model", "llama")
    w.add_str_array("tokenizer.ggml.tokens", tokens)
    w.add_f32_array("tokenizer.ggml.scores", scores)
    w.add_i32_array("tokenizer.ggml.token_type", types)
    w.add_u32("tokenizer.ggml.bos_token_id", 1)
    w.add_u32("tokenizer.ggml.eos_token_id", 2)
    w.add_u32("tokenizer.ggml.unknown_token_id", 0)
    w.add_bool("tokenizer.ggml.add_bos_token", True)
    return len(tokens)


def _rand_f32(rng: random.Random, n: int, scale: float = 0.08):
    return [rng.gauss(0.0, scale) for _ in range(n)]


def make_llama_fixture(path: Path, context: int = 512) -> Path:
    rng = random.Random(20261021)
    w = TinyGGUFWriter("llama", "PS5LM tiny llama fixture")
    embd, kv, ff, n_layer = 32, 16, 64, 2
    w.add_u32("llama.context_length", context)
    w.add_u32("llama.embedding_length", embd)
    w.add_u32("llama.block_count", n_layer)
    w.add_u32("llama.feed_forward_length", ff)
    w.add_u32("llama.attention.head_count", 4)
    w.add_u32("llama.attention.head_count_kv", 2)
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_u32("llama.rope.dimension_count", 8)
    w.add_f32("llama.rope.freq_base", 10000.0)
    n_vocab = _add_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    w.add_tensor_f32("output_norm.weight", (embd,), [1.0] * embd)
    w.add_tensor_f32("output.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor_f32(p + "attn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "ffn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "attn_q.weight", (embd, embd), _rand_f32(rng, embd * embd))
        w.add_tensor_f32(p + "attn_k.weight", (embd, kv), _rand_f32(rng, embd * kv))
        w.add_tensor_f32(p + "attn_v.weight", (embd, kv), _rand_f32(rng, embd * kv))
        w.add_tensor_f32(p + "attn_output.weight", (embd, embd), _rand_f32(rng, embd * embd))
        w.add_tensor_f32(p + "ffn_gate.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_up.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_down.weight", (ff, embd), _rand_f32(rng, ff * embd))
    return w.write(path)


def make_mamba_fixture(path: Path, context: int = 1024) -> Path:
    rng = random.Random(20261112)
    w = TinyGGUFWriter("mamba", "PS5LM tiny mamba fixture")
    embd, d_inner, d_state, dt_rank, d_conv, n_layer = 32, 64, 16, 2, 4, 2
    w.add_u32("mamba.context_length", context)
    w.add_u32("mamba.embedding_length", embd)
    w.add_u32("mamba.block_count", n_layer)
    w.add_u32("mamba.feed_forward_length", 0)
    w.add_u32("mamba.attention.head_count", 0)
    w.add_u32("mamba.ssm.conv_kernel", d_conv)
    w.add_u32("mamba.ssm.inner_size", d_inner)
    w.add_u32("mamba.ssm.state_size", d_state)
    w.add_u32("mamba.ssm.time_step_rank", dt_rank)
    w.add_f32("mamba.attention.layer_norm_rms_epsilon", 1e-5)
    n_vocab = _add_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    w.add_tensor_f32("output_norm.weight", (embd,), [1.0] * embd)
    w.add_tensor_f32("output.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor_f32(p + "attn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "ssm_in.weight", (embd, 2 * d_inner), _rand_f32(rng, embd * 2 * d_inner))
        w.add_tensor_f32(p + "ssm_conv1d.weight", (d_conv, d_inner), _rand_f32(rng, d_conv * d_inner))
        w.add_tensor_f32(p + "ssm_conv1d.bias", (d_inner,), _rand_f32(rng, d_inner))
        w.add_tensor_f32(p + "ssm_x.weight", (d_inner, dt_rank + 2 * d_state), _rand_f32(rng, d_inner * (dt_rank + 2 * d_state)))
        w.add_tensor_f32(p + "ssm_dt.weight", (dt_rank, d_inner), _rand_f32(rng, dt_rank * d_inner))
        w.add_tensor_f32(p + "ssm_dt.bias", (d_inner,), _rand_f32(rng, d_inner))
        w.add_tensor_f32(p + "ssm_out.weight", (d_inner, embd), _rand_f32(rng, d_inner * embd))
        w.add_tensor_f32(p + "ssm_a", (d_state, d_inner), [-math.exp(rng.gauss(0.0, 0.1)) for _ in range(d_state * d_inner)])
        w.add_tensor_f32(p + "ssm_d", (d_inner,), [1.0] * d_inner)
    return w.write(path)


def make_qwen35_fixture(path: Path, context: int = 1024) -> Path:
    """2-block Qwen3.5 hybrid: blk.0 = Gated DeltaNet recurrent, blk.1 = Full Attention."""
    rng = random.Random(20261201)
    w = TinyGGUFWriter("qwen35", "PS5LM tiny qwen35 hybrid fixture")
    embd, n_head, n_head_kv, head_dim, ff = 32, 4, 2, 8, 64
    d_conv, d_state, n_group, dt_rank = 4, 8, 4, 4
    key_dim = d_state * n_group      # 32
    value_dim = d_state * dt_rank    # 32
    conv_dim = key_dim * 2 + value_dim  # 96
    n_layer = 2

    w.add_u32("qwen35.context_length", context)
    w.add_u32("qwen35.embedding_length", embd)
    w.add_u32("qwen35.block_count", n_layer)
    w.add_u32("qwen35.feed_forward_length", ff)
    w.add_u32("qwen35.attention.head_count", n_head)
    w.add_u32("qwen35.attention.head_count_kv", n_head_kv)
    w.add_u32("qwen35.attention.key_length", head_dim)
    w.add_u32("qwen35.attention.value_length", head_dim)
    w.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_u32("qwen35.rope.dimension_count", head_dim)
    w.add_f32("qwen35.rope.freq_base", 10000.0)
    w.add_i32_array("qwen35.rope.dimension_sections", [2, 2, 2, 2])
    w.add_u32("qwen35.full_attention_interval", 2)  # layer 0 recr, layer 1 attn
    w.add_u32("qwen35.ssm.conv_kernel", d_conv)
    w.add_u32("qwen35.ssm.inner_size", value_dim)
    w.add_u32("qwen35.ssm.state_size", d_state)
    w.add_u32("qwen35.ssm.time_step_rank", dt_rank)
    w.add_u32("qwen35.ssm.group_count", n_group)
    n_vocab = _add_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    w.add_tensor_f32("output_norm.weight", (embd,), [1.0] * embd)
    w.add_tensor_f32("output.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))

    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor_f32(p + "attn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "post_attention_norm.weight", (embd,), [1.0] * embd)
        if i == 0:
            # Recurrent Gated DeltaNet layer
            w.add_tensor_f32(p + "attn_qkv.weight", (embd, conv_dim), _rand_f32(rng, embd * conv_dim))
            w.add_tensor_f32(p + "attn_gate.weight", (embd, value_dim), _rand_f32(rng, embd * value_dim))
            w.add_tensor_f32(p + "ssm_conv1d.weight", (d_conv, conv_dim), _rand_f32(rng, d_conv * conv_dim))
            w.add_tensor_f32(p + "ssm_dt.bias", (dt_rank,), _rand_f32(rng, dt_rank))
            w.add_tensor_f32(p + "ssm_a", (dt_rank,), [-math.exp(rng.gauss(0.0, 0.1)) for _ in range(dt_rank)])
            w.add_tensor_f32(p + "ssm_beta.weight", (embd, dt_rank), _rand_f32(rng, embd * dt_rank))
            w.add_tensor_f32(p + "ssm_alpha.weight", (embd, dt_rank), _rand_f32(rng, embd * dt_rank))
            w.add_tensor_f32(p + "ssm_norm.weight", (d_state,), [1.0] * d_state)
            w.add_tensor_f32(p + "ssm_out.weight", (value_dim, embd), _rand_f32(rng, value_dim * embd))
        else:
            # Full Attention layer (Q+gate -> 2 * head_dim * n_head)
            w.add_tensor_f32(p + "attn_q.weight", (embd, head_dim * n_head * 2), _rand_f32(rng, embd * head_dim * n_head * 2))
            w.add_tensor_f32(p + "attn_k.weight", (embd, head_dim * n_head_kv), _rand_f32(rng, embd * head_dim * n_head_kv))
            w.add_tensor_f32(p + "attn_v.weight", (embd, head_dim * n_head_kv), _rand_f32(rng, embd * head_dim * n_head_kv))
            w.add_tensor_f32(p + "attn_output.weight", (head_dim * n_head, embd), _rand_f32(rng, head_dim * n_head * embd))
            w.add_tensor_f32(p + "attn_q_norm.weight", (head_dim,), [1.0] * head_dim)
            w.add_tensor_f32(p + "attn_k_norm.weight", (head_dim,), [1.0] * head_dim)
        w.add_tensor_f32(p + "ffn_gate.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_up.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_down.weight", (ff, embd), _rand_f32(rng, ff * embd))
    return w.write(path)


def make_gemma2_fixture(path: Path, context: int = 512) -> Path:
    """2-block Gemma2 iSWA fixture (blk.0 SWA, blk.1 full -> park_parts == 0)."""
    rng = random.Random(20261202)
    w = TinyGGUFWriter("gemma2", "PS5LM tiny gemma2 iSWA fixture")
    embd, n_head, n_head_kv, head_dim, ff, n_layer = 32, 4, 2, 8, 64, 2
    w.add_u32("gemma2.context_length", context)
    w.add_u32("gemma2.embedding_length", embd)
    w.add_u32("gemma2.block_count", n_layer)
    w.add_u32("gemma2.feed_forward_length", ff)
    w.add_u32("gemma2.attention.head_count", n_head)
    w.add_u32("gemma2.attention.head_count_kv", n_head_kv)
    w.add_u32("gemma2.attention.key_length", head_dim)
    w.add_u32("gemma2.attention.value_length", head_dim)
    w.add_f32("gemma2.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_u32("gemma2.attention.sliding_window", 64)
    w.add_f32("gemma2.attn_logit_softcapping", 50.0)
    w.add_f32("gemma2.final_logit_softcapping", 30.0)
    w.add_f32("gemma2.rope.freq_base", 10000.0)
    n_vocab = _add_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    w.add_tensor_f32("output_norm.weight", (embd,), [1.0] * embd)
    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor_f32(p + "attn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "attn_q.weight", (embd, head_dim * n_head), _rand_f32(rng, embd * head_dim * n_head))
        w.add_tensor_f32(p + "attn_k.weight", (embd, head_dim * n_head_kv), _rand_f32(rng, embd * head_dim * n_head_kv))
        w.add_tensor_f32(p + "attn_v.weight", (embd, head_dim * n_head_kv), _rand_f32(rng, embd * head_dim * n_head_kv))
        w.add_tensor_f32(p + "attn_output.weight", (head_dim * n_head, embd), _rand_f32(rng, head_dim * n_head * embd))
        w.add_tensor_f32(p + "post_attention_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "ffn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "ffn_gate.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_up.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_down.weight", (ff, embd), _rand_f32(rng, ff * embd))
        w.add_tensor_f32(p + "post_ffw_norm.weight", (embd,), [1.0] * embd)
    return w.write(path)


def make_all_fixtures(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "qwen35": make_qwen35_fixture(out_dir / "tiny-qwen35.gguf"),
        "llama": make_llama_fixture(out_dir / "tiny-llama.gguf"),
        "mamba": make_mamba_fixture(out_dir / "tiny-mamba.gguf"),
        "gemma2": make_gemma2_fixture(out_dir / "tiny-gemma2.gguf"),
    }


# ---- Live llama-server E2E helpers ----

TEMPLATE = (
    "{%- for m in messages -%}"
    "r{{ m['role'] }}:{{ m['content'] }}\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}rassistant:{%- endif -%}"
)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(proc: subprocess.Popen, port: int, log_path: Path, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read()
            conn.close()
            if resp.status == 200 and b"ok" in body:
                return
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError(f"llama-server on port {port} did not become ready")


def chat(port: int, messages, max_tokens: int = 8):
    payload = json.dumps({
        "model": "test",
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    body = resp.read().decode("utf-8")
    conn.close()
    assert resp.status == 200, f"HTTP {resp.status}: {body}"
    data = json.loads(body)
    return data["timings"], data["choices"][0]["message"]["content"]


def complete_tokens(port: int, tokens, n_predict: int = 0):
    payload = json.dumps({
        "prompt": tokens,
        "temperature": 0.0,
        "seed": 42,
        "n_predict": n_predict,
        "cache_prompt": True,
        "return_tokens": True,
    }).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    conn.request("POST", "/completion", payload, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    body = resp.read().decode("utf-8")
    conn.close()
    assert resp.status == 200, f"HTTP {resp.status}: {body}"
    data = json.loads(body)
    return data["timings"], data.get("tokens", []), data.get("content", "")


def start_server(stack: ExitStack, server_bin: Path, model_path: Path, template_path: Path,
                 cache_dir: Path, log_path: Path, extra_args=()):
    port = free_port()
    cmd = [
        str(server_bin),
        "--model", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", "512",
        "--parallel", "1",
        "--threads", "2",
        "--device", "none",
        "--gpu-layers", "0",
        "--fit", "off",
        "--no-warmup",
        "--jinja",
        "--chat-template-file", str(template_path),
        "--batch-size", "16",
        "--ubatch-size", "16",
        "--ctx-checkpoints", "1",
        "--cache-ram", "0",
        "--cache-disk", str(cache_dir),
        "--cache-disk-mib", "64",
    ] + list(extra_args)
    f = stack.enter_context(open(log_path, "w", encoding="utf-8"))
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)

    def _stop():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    stack.callback(_stop)
    wait_ready(proc, port, log_path)
    return proc, port


def run_hybrid_e2e(server_bin: Path, model_path: Path, template_path: Path, work_dir: Path):
    cache_dir = work_dir / "cache_qwen35"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Plant stale files to verify startup sweep
    (cache_dir / "ps5lm_ckpt_999_attn_0.bin").write_bytes(b"stale")
    (cache_dir / "ps5lm_ckpt_999_recr.bin").write_bytes(b"stale")
    (cache_dir / "ps5lm_ckpt_999_chk_0.bin").write_bytes(b"stale")
    (cache_dir / "ps5lm_ckpt_999_attn_0.bin.part").write_bytes(b"stale")

    log_path = work_dir / "qwen35.log"
    sys_a = {"role": "system", "content": "alpha topic system prompt " * 4}
    usr_a1 = {"role": "user", "content": "alpha question one " * 3}
    sys_b = {"role": "system", "content": "beta different system prompt " * 4}
    usr_b1 = {"role": "user", "content": "beta question one " * 3}

    # First capture deterministic baseline without disk cache for A2 (Case 1) and A2_rewind (Case 2)
    base_log = work_dir / "qwen35_base.log"
    with ExitStack() as stack:
        _, bport = start_server(stack, server_bin, model_path, template_path,
                                work_dir / "unused_base", base_log,
                                extra_args=["--cache-disk-mib", "-1"])
        t_a1_b, rep_a1_b = chat(bport, [sys_a, usr_a1], max_tokens=6)
        msgs_a2_full = [sys_a, usr_a1, {"role": "assistant", "content": rep_a1_b},
                        {"role": "user", "content": "alpha follow up two " * 2}]
        _, rep_a2_base = chat(bport, msgs_a2_full, max_tokens=6)
        alt_rep = "zz" if not rep_a1_b.startswith("z") else "qq"
        msgs_a2_rew = [sys_a, usr_a1, {"role": "assistant", "content": alt_rep},
                       {"role": "user", "content": "alpha rewound question " * 2}]
        _, rep_a2_rew_base = chat(bport, msgs_a2_rew, max_tokens=6)

    with ExitStack() as stack:
        _, port = start_server(stack, server_bin, model_path, template_path, cache_dir, log_path)
        assert list(cache_dir.glob("ps5lm_ckpt_*")) == [], "startup sweep missed stale files"

        # Turn A1
        t_a1, rep_a1 = chat(port, [sys_a, usr_a1], max_tokens=6)
        assert t_a1["cache_n"] == 0, t_a1
        assert rep_a1 == rep_a1_b, (rep_a1, rep_a1_b)

        # Switch to B1 -> saves A1 incrementally (attn_0 + recr + chk_0)
        t_b1, rep_b1 = chat(port, [sys_b, usr_b1], max_tokens=6)
        assert t_b1["cache_n"] == 0, t_b1
        files_after_b1 = sorted(p.name for p in cache_dir.glob("ps5lm_ckpt_*"))
        assert any("_attn_0.bin" in n for n in files_after_b1), f"expected incremental attn_0, got {files_after_b1}"
        assert any("_recr.bin" in n for n in files_after_b1), f"expected incremental recr, got {files_after_b1}"
        assert any("_chk_" in n for n in files_after_b1), f"expected incremental chk, got {files_after_b1}"
        a1_attn0 = [p for p in cache_dir.glob("ps5lm_ckpt_*_attn_0.bin")][0]
        a1_attn0_inode = a1_attn0.stat().st_ino

        # Switch back to A2 (Case 2 rewind on real hybrid chat switch -> skips recr_tail, 0 MiB chk ram, trims & retains attn_0!)
        t_a2, rep_a2 = chat(port, msgs_a2_full, max_tokens=6)
        assert t_a2["cache_n"] >= t_a1["prompt_n"] - 8 and t_a2["cache_n"] > 0, f"Case 2 expected ckpt reuse, got {t_a2}"
        assert rep_a2 == rep_a2_base, f"Case 2 output mismatch: {rep_a2!r} vs {rep_a2_base!r}"
        assert a1_attn0.exists(), "retained attn_0 should remain on disk via trim-and-reuse for append-only save"

        # Switch to B2 (Case 2 rewind on B1) -> saves A2 (reusing A1 attn_0 + appending attn_1!) & loads B1 via recr_ckpt!
        alt_b = "zz" if not rep_b1.startswith("z") else "qq"
        msgs_b2_rew = [sys_b, usr_b1, {"role": "assistant", "content": alt_b},
                       {"role": "user", "content": "beta rewound turn " * 2}]
        t_b2, _ = chat(port, msgs_b2_rew, max_tokens=6)
        assert t_b2["cache_n"] >= t_b1["prompt_n"] - 8 and t_b2["cache_n"] > 0, f"Case 2 rewind expected reuse, got {t_b2}"

        # Verify A2 reused a1_attn0 (same inode!) and added attn_1!
        assert a1_attn0.exists() and a1_attn0.stat().st_ino == a1_attn0_inode, "A2 must reuse A1 attn_0"
        files_after_b2 = sorted(p.name for p in cache_dir.glob("ps5lm_ckpt_*"))
        assert any("_attn_1.bin" in n for n in files_after_b2), f"expected append-only attn_1, got {files_after_b2}"

        # Now also exercise Case 1 (exact full-prefix token match -> skips .chk completely!) via /completion
        toks_c1 = [1] + [259 + (i % 26) for i in range(96)]
        toks_d1 = [1] + [259 + ((i + 13) % 26) for i in range(96)]
        toks_c2 = toks_c1 + [259 + ((i + 5) % 26) for i in range(32)]
        tc1, _, _ = complete_tokens(port, toks_c1, n_predict=0)
        assert tc1["cache_n"] == 0, tc1
        complete_tokens(port, toks_d1, n_predict=0)  # saves C1 (exact 97 tokens)
        tc2, c2_gen, _ = complete_tokens(port, toks_c2, n_predict=4)  # Case 1 full match on C1!
        assert tc2["cache_n"] == len(toks_c1), f"Case 1 expected exact full reuse {len(toks_c1)}, got {tc2}"
        # Verify Case 1 output matches fresh uncached decode!
        with ExitStack() as bstack:
            _, bport2 = start_server(bstack, server_bin, model_path, template_path,
                                     work_dir / "unused_base2", work_dir / "qwen35_base2.log",
                                     extra_args=["--cache-disk-mib", "-1"])
            _, c2_gen_base, _ = complete_tokens(bport2, toks_c2, n_predict=4)
            assert c2_gen == c2_gen_base, f"Case 1 token mismatch: {c2_gen} vs {c2_gen_base}"

        # Verify A3 Case 2 rewind on A2's 2-segment (trimmed attn_0 + attn_1) state!
        alt_a2 = "zz" if not rep_a2.startswith("z") else "qq"
        msgs_a3_rew = msgs_a2_full + [{"role": "assistant", "content": alt_a2},
                                      {"role": "user", "content": "alpha turn three rewound " * 2}]
        t_a3, _ = chat(port, msgs_a3_rew, max_tokens=6)
        assert t_a3["cache_n"] > t_a1["prompt_n"], f"A3 Case 2 rewind should reuse A2 checkpoint, got {t_a3}"

    # Verify clean shutdown sweep leaves zero ps5lm_ckpt_* files
    leftover = list(cache_dir.glob("ps5lm_ckpt_*"))
    assert leftover == [], f"shutdown sweep left files: {leftover}"

    log_text = log_path.read_text(errors="replace")
    assert "saved incremental" in log_text, "missing incremental save log"
    assert "skipped chk" in log_text, "missing Case 1 skip chk log"
    assert "skipped recr_tail, 0 MiB chk ram" in log_text, "missing Case 2 skip recr_tail log"
    assert "reused 1 segs" in log_text, "missing append-only reused seg log"
    print("  E2E qwen35 (hybrid): PASS (append-only attn_1, Case 1 skip chk, Case 2 skip recr_tail, bit-exact, clean sweep)")


def run_gemma2_fallback_e2e(server_bin: Path, model_path: Path, template_path: Path, work_dir: Path):
    cache_dir = work_dir / "cache_gemma2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "gemma2.log"
    sys_a = {"role": "system", "content": "gemma alpha prompt " * 4}
    usr_a = {"role": "user", "content": "gemma alpha question " * 3}
    sys_b = {"role": "system", "content": "gemma beta prompt " * 4}
    usr_b = {"role": "user", "content": "gemma beta question " * 3}

    with ExitStack() as stack:
        _, port = start_server(stack, server_bin, model_path, template_path, cache_dir, log_path)
        t_a1, rep_a1 = chat(port, [sys_a, usr_a], max_tokens=4)
        assert t_a1["cache_n"] == 0
        # Switch to B -> Gemma2 iSWA has park_parts == 0 -> must fall back to PR A .seq path!
        chat(port, [sys_b, usr_b], max_tokens=4)
        files = sorted(p.name for p in cache_dir.glob("ps5lm_ckpt_*"))
        assert any(n.endswith(".seq") for n in files), f"gemma2 iSWA must fallback to .seq, got {files}"
        assert not any("_attn_" in n for n in files), f"gemma2 iSWA must not create incremental files: {files}"
        # Switch back to A -> verify .seq restore works seamlessly!
        t_a2, _ = chat(port, [sys_a, usr_a, {"role": "assistant", "content": rep_a1},
                              {"role": "user", "content": "gemma follow up"}], max_tokens=4)
        assert t_a2["cache_n"] > 0, f"gemma2 fallback restore failed: {t_a2}"

    assert list(cache_dir.glob("ps5lm_ckpt_*")) == []
    print("  E2E gemma2 (iSWA park_parts==0): PASS (clean fallback to PR A .seq+.chk)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-fixtures", type=Path, default=None)
    parser.add_argument("--build", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.make_fixtures is not None:
        paths = make_all_fixtures(args.make_fixtures)
        for k, p in paths.items():
            print(f"{k}: {p} ({p.stat().st_size} bytes)")
        return

    if args.build is None:
        parser.error("pass either --make-fixtures DIR or --build BUILD_DIR")

    server_bin = (args.build / "bin/llama-server").resolve()
    if not server_bin.is_file():
        raise FileNotFoundError(f"missing {server_bin}")

    with ExitStack() as stack:
        if args.output is not None:
            work_dir = args.output.resolve()
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            work_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ps5lm_incr_e2e_")))
        fixtures = make_all_fixtures(work_dir / "fixtures")
        tpl = work_dir / "roles.jinja"
        tpl.write_text(TEMPLATE, encoding="utf-8")

        run_hybrid_e2e(server_bin, fixtures["qwen35"], tpl, work_dir)
        run_gemma2_fallback_e2e(server_bin, fixtures["gemma2"], tpl, work_dir)

    print("server_disk_cache_incremental_test: ALL PASSED")


if __name__ == "__main__":
    main()
