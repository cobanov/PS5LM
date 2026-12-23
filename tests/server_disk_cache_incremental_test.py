#!/usr/bin/env python3
"""Host E2E & fixture generator for Disk Cache v2 Incremental (patches/0044).

Uses pure Python stdlib (no numpy/gguf-py required) to synthesize deterministic,
untrained tiny GGUF v3 models covering all four memory layouts:
  - qwen35 (hybrid ATTN+RECR, park_parts == 3)
  - llama  (pure ATTN,        park_parts == 1)
  - mamba  (pure RECR,        park_parts == 2)
  - gemma2   (iSWA,           park_parts == 0 -> PR A .seq/.chk fallback)
  - kimi-k31 (hybrid_idx,     park_parts == ATTN|RECR|IDX lockstep incremental)
  - qwen4exp (hybrid_idx,     park_parts == ATTN|RECR|IDX compact_kpool CPK1)

Modes:
  --make-fixtures DIR    Generate tiny GGUF models in DIR and exit.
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

    def add_u32_array(self, key: str, vals):
        payload = struct.pack("<IQ", GGUF_TYPE_UINT32, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)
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


def make_qwen35_fixture(path: Path, context: int = 1024, seed: int = 20261201, description: str = "") -> Path:
    """2-block Qwen3.5 hybrid: blk.0 = Gated DeltaNet recurrent, blk.1 = Full Attention."""
    rng = random.Random(seed)
    w = TinyGGUFWriter("qwen35", "PS5LM tiny qwen35 hybrid fixture")
    embd, n_head, n_head_kv, head_dim, ff = 32, 4, 2, 8, 64
    d_conv, d_state, n_group, dt_rank = 4, 8, 4, 4
    key_dim = d_state * n_group      # 32
    value_dim = d_state * dt_rank    # 32
    conv_dim = key_dim * 2 + value_dim  # 96
    n_layer = 2

    if description:
        w.add_str("general.description", description)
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




def make_kimi_k31_fixture(path: Path, context: int = 512) -> Path:
    """2-block Kimi-K3.1 hybrid_idx: blk.0 = KDA recurrent, blk.1 = DSA MLA + indexer."""
    rng = random.Random(20261208)
    w = TinyGGUFWriter("kimi-k31", "PS5LM tiny kimi-k31 hybrid_idx fixture")
    embd, n_head, ff, n_layer = 32, 2, 64, 2
    d_conv, head_dim_kda = 4, 8
    d_inner = n_head * head_dim_kda  # 16
    q_lora, kv_lora = 16, 16
    qk_nope, qk_rope = 8, 8
    head_k_mla = qk_nope + qk_rope   # 16
    head_v_mla = 8
    idx_heads, idx_dim, idx_top_k = 2, 8, 4

    w.add_u32("kimi-k31.context_length", context)
    w.add_u32("kimi-k31.embedding_length", embd)
    w.add_u32("kimi-k31.block_count", n_layer)
    w.add_u32("kimi-k31.feed_forward_length", ff)
    w.add_u32("kimi-k31.attention.head_count", n_head)
    w.add_u32_array("kimi-k31.attention.head_count_kv", [0, 1])  # blk.0 KDA recr, blk.1 DSA MLA
    w.add_u32("kimi-k31.attention.key_length", kv_lora + qk_rope)
    w.add_u32("kimi-k31.attention.value_length", kv_lora)
    w.add_u32("kimi-k31.attention.key_length_mla", head_k_mla)
    w.add_u32("kimi-k31.attention.value_length_mla", head_v_mla)
    w.add_u32("kimi-k31.attention.q_lora_rank", q_lora)
    w.add_u32("kimi-k31.attention.kv_lora_rank", kv_lora)
    w.add_f32("kimi-k31.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_u32("kimi-k31.rope.dimension_count", qk_rope)
    w.add_u32("kimi-k31.ssm.conv_kernel", d_conv)
    w.add_u32("kimi-k31.kda.head_dim", head_dim_kda)
    w.add_u32("kimi-k31.expert_feed_forward_length", 16)
    w.add_u32("kimi-k31.expert_shared_count", 1)
    w.add_u32("kimi-k31.leading_dense_block_count", n_layer)  # all dense FFN
    w.add_u32("kimi-k31.expert_gating_func", 1)
    w.add_u32("kimi-k31.attn_res.block_size", 0)
    w.add_f32("kimi-k31.activation.situ_beta", 1.0)
    w.add_f32("kimi-k31.activation.situ_linear_beta", 1.0)
    w.add_u32("kimi-k31.attention.indexer.head_count", idx_heads)
    w.add_u32("kimi-k31.attention.indexer.key_length", idx_dim)
    w.add_u32("kimi-k31.attention.indexer.top_k", idx_top_k)
    n_vocab = _add_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))
    w.add_tensor_f32("output_norm.weight", (embd,), [1.0] * embd)
    w.add_tensor_f32("output.weight", (embd, n_vocab), _rand_f32(rng, embd * n_vocab))

    for i in range(n_layer):
        p = f"blk.{i}."
        w.add_tensor_f32(p + "attn_norm.weight", (embd,), [1.0] * embd)
        w.add_tensor_f32(p + "ffn_norm.weight", (embd,), [1.0] * embd)
        if i == 0:
            # KDA recurrent layer
            for tag in ("q", "k", "v"):
                w.add_tensor_f32(p + f"ssm_conv1d_{tag}.weight", (d_conv, 1, d_inner), _rand_f32(rng, d_conv * d_inner))
                w.add_tensor_f32(p + f"attn_{tag}.weight", (embd, d_inner), _rand_f32(rng, embd * d_inner))
            w.add_tensor_f32(p + "ssm_f_a.weight", (embd, head_dim_kda), _rand_f32(rng, embd * head_dim_kda))
            w.add_tensor_f32(p + "ssm_f_b.weight", (head_dim_kda, d_inner), _rand_f32(rng, head_dim_kda * d_inner))
            w.add_tensor_f32(p + "ssm_beta.weight", (embd, n_head), _rand_f32(rng, embd * n_head))
            w.add_tensor_f32(p + "ssm_a", (n_head,), [-math.exp(rng.gauss(0.0, 0.1)) for _ in range(n_head)])
            w.add_tensor_f32(p + "ssm_dt.bias", (d_inner,), _rand_f32(rng, d_inner))
            w.add_tensor_f32(p + "ssm_g.weight", (embd, d_inner), _rand_f32(rng, embd * d_inner))
            w.add_tensor_f32(p + "ssm_norm.weight", (head_dim_kda,), [1.0] * head_dim_kda)
            w.add_tensor_f32(p + "attn_output.weight", (d_inner, embd), _rand_f32(rng, d_inner * embd))
        else:
            # DSA MLA + indexer layer
            w.add_tensor_f32(p + "attn_q_a_norm.weight", (q_lora,), [1.0] * q_lora)
            w.add_tensor_f32(p + "attn_kv_a_norm.weight", (kv_lora,), [1.0] * kv_lora)
            w.add_tensor_f32(p + "attn_q_a.weight", (embd, q_lora), _rand_f32(rng, embd * q_lora))
            w.add_tensor_f32(p + "attn_q_b.weight", (q_lora, n_head * head_k_mla), _rand_f32(rng, q_lora * n_head * head_k_mla))
            w.add_tensor_f32(p + "attn_kv_a_mqa.weight", (embd, kv_lora + qk_rope), _rand_f32(rng, embd * (kv_lora + qk_rope)))
            w.add_tensor_f32(p + "attn_k_b.weight", (qk_nope, kv_lora, n_head), _rand_f32(rng, qk_nope * kv_lora * n_head))
            w.add_tensor_f32(p + "attn_v_b.weight", (kv_lora, head_v_mla, n_head), _rand_f32(rng, kv_lora * head_v_mla * n_head))
            w.add_tensor_f32(p + "indexer.attn_q_b.weight", (q_lora, idx_heads * idx_dim), _rand_f32(rng, q_lora * idx_heads * idx_dim))
            w.add_tensor_f32(p + "indexer.attn_k.weight", (embd, idx_dim), _rand_f32(rng, embd * idx_dim))
            w.add_tensor_f32(p + "indexer.k_norm.weight", (idx_dim,), [1.0] * idx_dim)
            w.add_tensor_f32(p + "indexer.k_norm.bias", (idx_dim,), [0.0] * idx_dim)
            w.add_tensor_f32(p + "indexer.proj.weight", (embd, idx_heads), _rand_f32(rng, embd * idx_heads))
            w.add_tensor_f32(p + "attn_output.weight", (n_head * head_v_mla, embd), _rand_f32(rng, n_head * head_v_mla * embd))
        w.add_tensor_f32(p + "ffn_gate.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_up.weight", (embd, ff), _rand_f32(rng, embd * ff))
        w.add_tensor_f32(p + "ffn_down.weight", (ff, embd), _rand_f32(rng, ff * embd))
    return w.write(path)


def make_llama_1layer_fixture(path: Path, context: int = 512) -> Path:
    rng = random.Random(20261211)
    w = TinyGGUFWriter("llama", "PS5LM tiny 1-layer llama draft fixture")
    embd, kv, ff, n_layer = 32, 16, 64, 1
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
    p = "blk.0."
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


def make_qwen4exp_fixture(path: Path, context: int = 512) -> Path:
    """2-block Qwen4exp hybrid_idx: blk.0 = GatedDeltaNet recurrent, blk.1 = QSA compact_kpool."""
    rng = random.Random(20261212)
    w = TinyGGUFWriter("qwen4exp", "PS5LM tiny qwen4exp compact_kpool fixture")
    n_embd, n_layer, n_head, n_head_kv = 64, 2, 2, 1
    head_k, head_v = 32, 32
    hc, hc_lr = 2, 32
    hc_dim = hc * n_embd
    idx_n_head, idx_dim, idx_top_k, kpool = 1, 32, 8, 4
    d_conv, ssm_inner, ssm_state, ssm_dt_rank, ssm_group = 2, 64, 32, 2, 1
    n_expert, n_expert_used, n_ff_exp, n_ff_shexp = 2, 1, 32, 32

    w.add_u32("qwen4exp.context_length", context)
    w.add_u32("qwen4exp.embedding_length", n_embd)
    w.add_u32("qwen4exp.feed_forward_length", 64)
    w.add_u32("qwen4exp.block_count", n_layer)
    w.add_u32("qwen4exp.attention.head_count", n_head)
    w.add_u32("qwen4exp.attention.head_count_kv", n_head_kv)
    w.add_u32("qwen4exp.attention.key_length", head_k)
    w.add_u32("qwen4exp.attention.value_length", head_v)
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_f32("qwen4exp.rope.freq_base", 10000.0)
    w.add_u32("qwen4exp.rope.dimension_count", head_k)
    w.add_i32_array("qwen4exp.rope.dimension_sections", [8, 4, 4, 0])
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv)
    w.add_u32("qwen4exp.ssm.inner_size", ssm_inner)
    w.add_u32("qwen4exp.ssm.state_size", ssm_state)
    w.add_u32("qwen4exp.ssm.time_step_rank", ssm_dt_rank)
    w.add_u32("qwen4exp.ssm.group_count", ssm_group)
    w.add_u32("qwen4exp.hyper_connection.count", hc)
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr)
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_n_head)
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_dim)
    w.add_u32("qwen4exp.attention.indexer.top_k", idx_top_k)
    w.add_u32_array("qwen4exp.attention.compress_ratios", [0, kpool])
    w.add_u32_array("qwen4exp.attention.recurrent_layers", [1, 0])
    w.add_u32("qwen4exp.expert_count", n_expert)
    w.add_u32("qwen4exp.expert_used_count", n_expert_used)
    w.add_u32("qwen4exp.expert_feed_forward_length", n_ff_exp)
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", n_ff_shexp)
    n_vocab = _add_tokenizer(w)

    w.add_tensor_f32("token_embd.weight", (n_embd, n_vocab), _rand_f32(rng, n_embd * n_vocab, 0.02))
    w.add_tensor_f32("output.weight", (n_embd, n_vocab), _rand_f32(rng, n_embd * n_vocab, 0.02))
    w.add_tensor_f32("output_hc_norm.weight", (n_embd, hc), [1.0] * (n_embd * hc))
    w.add_tensor_f32("output_hc_down.weight", (hc_dim, hc_lr), _rand_f32(rng, hc_dim * hc_lr, 0.02))
    w.add_tensor_f32("output_hc_up.weight", (hc_lr, hc_dim), _rand_f32(rng, hc_lr * hc_dim, 0.02))

    for il in range(n_layer):
        p = f"blk.{il}."
        w.add_tensor_f32(p + "hc_attn_norm.weight", (n_embd, hc), [1.0] * (n_embd * hc))
        w.add_tensor_f32(p + "hc_attn_up.weight", (hc_lr, hc_dim), _rand_f32(rng, hc_lr * hc_dim, 0.02))
        w.add_tensor_f32(p + "hc_attn_down.weight", (hc_dim, hc_lr), _rand_f32(rng, hc_dim * hc_lr, 0.02))
        w.add_tensor_f32(p + "hc_attn_inject.weight", (hc_dim, hc), _rand_f32(rng, hc_dim * hc, 0.02))
        w.add_tensor_f32(p + "hc_ffn_norm.weight", (n_embd, hc), [1.0] * (n_embd * hc))
        w.add_tensor_f32(p + "hc_ffn_up.weight", (hc_lr, hc_dim), _rand_f32(rng, hc_lr * hc_dim, 0.02))
        w.add_tensor_f32(p + "hc_ffn_down.weight", (hc_dim, hc_lr), _rand_f32(rng, hc_dim * hc_lr, 0.02))
        w.add_tensor_f32(p + "hc_ffn_inject.weight", (hc_dim, hc), _rand_f32(rng, hc_dim * hc, 0.02))
        if il == 0:
            key_dim = ssm_group * ssm_state
            value_dim = ssm_inner
            conv_dim = key_dim * 2 + value_dim
            w.add_tensor_f32(p + "attn_qkv.weight", (n_embd, conv_dim), _rand_f32(rng, n_embd * conv_dim, 0.02))
            w.add_tensor_f32(p + "attn_gate.weight", (n_embd, value_dim), _rand_f32(rng, n_embd * value_dim, 0.02))
            w.add_tensor_f32(p + "ssm_conv1d.weight", (d_conv, conv_dim), _rand_f32(rng, d_conv * conv_dim, 0.02))
            w.add_tensor_f32(p + "ssm_dt.bias", (ssm_dt_rank,), [1.0] * ssm_dt_rank)
            w.add_tensor_f32(p + "ssm_a", (ssm_dt_rank,), [-math.exp(rng.gauss(0.0, 0.1)) for _ in range(ssm_dt_rank)])
            w.add_tensor_f32(p + "ssm_beta.weight", (n_embd, ssm_dt_rank), _rand_f32(rng, n_embd * ssm_dt_rank, 0.02))
            w.add_tensor_f32(p + "ssm_alpha.weight", (n_embd, ssm_dt_rank), _rand_f32(rng, n_embd * ssm_dt_rank, 0.02))
            w.add_tensor_f32(p + "ssm_norm.weight", (value_dim // ssm_dt_rank,), [1.0] * (value_dim // ssm_dt_rank))
            w.add_tensor_f32(p + "ssm_out.weight", (value_dim, n_embd), _rand_f32(rng, value_dim * n_embd, 0.02))
        else:
            w.add_tensor_f32(p + "attn_q.weight", (n_embd, head_k * n_head * 2), _rand_f32(rng, n_embd * head_k * n_head * 2, 0.02))
            w.add_tensor_f32(p + "attn_k.weight", (n_embd, head_k * n_head_kv), _rand_f32(rng, n_embd * head_k * n_head_kv, 0.02))
            w.add_tensor_f32(p + "attn_v.weight", (n_embd, head_v * n_head_kv), _rand_f32(rng, n_embd * head_v * n_head_kv, 0.02))
            w.add_tensor_f32(p + "attn_output.weight", (head_k * n_head, n_embd), _rand_f32(rng, head_k * n_head * n_embd, 0.02))
            w.add_tensor_f32(p + "attn_q_norm.weight", (head_k,), [1.0] * head_k)
            w.add_tensor_f32(p + "attn_k_norm.weight", (head_k,), [1.0] * head_k)
            w.add_tensor_f32(p + "indexer.q_proj.weight", (n_embd, idx_n_head * idx_dim), _rand_f32(rng, n_embd * idx_n_head * idx_dim, 0.02))
            w.add_tensor_f32(p + "indexer.k_proj.weight", (n_embd, idx_dim), _rand_f32(rng, n_embd * idx_dim, 0.02))
            w.add_tensor_f32(p + "indexer.q_norm.weight", (idx_dim,), [1.0] * idx_dim)
            w.add_tensor_f32(p + "indexer.k_norm.weight", (idx_dim,), [1.0] * idx_dim)
        w.add_tensor_f32(p + "ffn_gate_inp.weight", (n_embd, n_expert), _rand_f32(rng, n_embd * n_expert, 0.02))
        w.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", (n_embd,), _rand_f32(rng, n_embd, 0.02))
        w.add_tensor_f32(p + "ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), _rand_f32(rng, n_ff_exp * n_embd * n_expert, 0.02))
        w.add_tensor_f32(p + "ffn_gate_exps.weight", (n_embd, n_ff_exp, n_expert), _rand_f32(rng, n_embd * n_ff_exp * n_expert, 0.02))
        w.add_tensor_f32(p + "ffn_up_exps.weight", (n_embd, n_ff_exp, n_expert), _rand_f32(rng, n_embd * n_ff_exp * n_expert, 0.02))
        w.add_tensor_f32(p + "ffn_gate_shexp.weight", (n_embd, n_ff_shexp), _rand_f32(rng, n_embd * n_ff_shexp, 0.02))
        w.add_tensor_f32(p + "ffn_up_shexp.weight", (n_embd, n_ff_shexp), _rand_f32(rng, n_embd * n_ff_shexp, 0.02))
        w.add_tensor_f32(p + "ffn_down_shexp.weight", (n_ff_shexp, n_embd), _rand_f32(rng, n_ff_shexp * n_embd, 0.02))
    return w.write(path)


def make_all_fixtures(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "qwen35": make_qwen35_fixture(out_dir / "tiny-qwen35.gguf"),
        "llama": make_llama_fixture(out_dir / "tiny-llama.gguf"),
        "llama_dft_1l": make_llama_1layer_fixture(out_dir / "tiny-llama-dft-1l.gguf"),
        "mamba": make_mamba_fixture(out_dir / "tiny-mamba.gguf"),
        "gemma2": make_gemma2_fixture(out_dir / "tiny-gemma2.gguf"),
        "kimi_k31": make_kimi_k31_fixture(out_dir / "tiny-kimi-k31.gguf"),
        "qwen4exp": make_qwen4exp_fixture(out_dir / "tiny-qwen4exp.gguf"),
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
                 cache_dir: Path, log_path: Path, extra_args=(), ctx_size: int = 512):
    port = free_port()
    cmd = [
        str(server_bin),
        "--model", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(ctx_size),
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
                proc.wait(timeout=5)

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
                                extra_args=["--cache-disk-mib", "-1"], ctx_size=1024)
        t_a1_b, rep_a1_b = chat(bport, [sys_a, usr_a1], max_tokens=6)
        msgs_a2_full = [sys_a, usr_a1, {"role": "assistant", "content": rep_a1_b},
                        {"role": "user", "content": "alpha follow up two " * 2}]
        _, rep_a2_base = chat(bport, msgs_a2_full, max_tokens=6)
        alt_rep = "zz" if not rep_a1_b.startswith("z") else "qq"
        msgs_a2_rew = [sys_a, usr_a1, {"role": "assistant", "content": alt_rep},
                       {"role": "user", "content": "alpha rewound question " * 2}]
        _, rep_a2_rew_base = chat(bport, msgs_a2_rew, max_tokens=6)

    with ExitStack() as stack:
        _, port = start_server(stack, server_bin, model_path, template_path, cache_dir, log_path, ctx_size=1024)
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
                                     extra_args=["--cache-disk-mib", "-1"], ctx_size=1024)
            _, c2_gen_base, _ = complete_tokens(bport2, toks_c2, n_predict=4)
            assert c2_gen == c2_gen_base, f"Case 1 token mismatch: {c2_gen} vs {c2_gen_base}"

        # Verify P1: short Turn A2 (gap < 256) reused A1's _chk_0.bin (0 MiB new chk!) and A3 rewinds via it.
        a1_chks = {p.name for p in cache_dir.glob("ps5lm_ckpt_*_chk_*.bin")}
        assert len(a1_chks) >= 1, f"expected retained chk files before A3 rewind, got {a1_chks}"
        alt_a2 = "zz" if not rep_a2.startswith("z") else "qq"
        msgs_a3_rew = msgs_a2_full + [{"role": "assistant", "content": alt_a2},
                                      {"role": "user", "content": "alpha turn three rewound " * 2}]
        t_a3, _ = chat(port, msgs_a3_rew, max_tokens=6)
        assert t_a3["cache_n"] >= t_a1["prompt_n"] - 8 and t_a3["cache_n"] > 0, f"A3 Case 2 rewind expected A1 ckpt reuse, got {t_a3}"

        # Establish fresh A2 state on disk, then decode >= 256 new tokens (> kIncrCkptStride) to force new .chk!
        _, rep_a2_re = chat(port, msgs_a2_full, max_tokens=6)
        chat(port, [sys_b, usr_b1], max_tokens=4)
        long_prompt = "omega " * 48  # 6 * 48 = 288 tokens (> kIncrCkptStride=256, cleanly inside 1024 ctx)
        msgs_a2_long = msgs_a2_full + [{"role": "assistant", "content": rep_a2_re},
                                       {"role": "user", "content": long_prompt}]
        t_a2l, rep_a2l = chat(port, msgs_a2_long, max_tokens=4)
        assert t_a2l["cache_n"] >= t_a1["prompt_n"] - 8 and t_a2l["cache_n"] > 0, f"A2_long should reuse A2 prefix, got {t_a2l}"
        chat(port, [sys_b, usr_b1], max_tokens=4)  # force A2_long save to disk
        after_long_chks = {p.name for p in cache_dir.glob("ps5lm_ckpt_*_chk_*.bin")}
        assert after_long_chks - a1_chks, f"expected new >256-stride chk file, before={a1_chks} after={after_long_chks}"
        msgs_a3l_rew = msgs_a2_long + [{"role": "assistant", "content": "zz" if not rep_a2l.startswith("z") else "qq"},
                                       {"role": "user", "content": "omega rewind"}]
        t_a3l, _ = chat(port, msgs_a3l_rew, max_tokens=4)
        assert t_a3l["cache_n"] > t_a2l["cache_n"] + 200, f"A3_long Case 2 should hit new >256-stride chk, got {t_a3l}"

    # Verify clean shutdown with PMF1 leaves 0 .part temps and writes ps5lm_ckpt_manifest.bin
    assert not list(cache_dir.glob("*.part")), f"leftover .part files: {list(cache_dir.glob('*.part'))}"
    assert (cache_dir / "ps5lm_ckpt_manifest.bin").is_file(), f"missing PMF1 manifest: {list(cache_dir.iterdir())}"

    log_text = log_path.read_text(errors="replace")
    assert "saved incremental" in log_text, "missing incremental save log"
    assert "skipped chk" in log_text, "missing Case 1 skip chk log"
    assert "skipped recr_tail, 0 MiB chk ram" in log_text, "missing Case 2 skip recr_tail log"
    assert "reused 1 segs" in log_text, "missing append-only reused seg log"
    assert "chk 0.0 MiB dedup" in log_text, "expected P1 short-turn chk reuse (0.0 MiB chk dedup)"
    print("  E2E qwen35 (hybrid): PASS (append-only attn_1, Case 1 skip chk, Case 2 skip recr_tail, bit-exact, clean sweep)")


def run_corrupt_recovery_e2e(server_bin: Path, model_path: Path, template_path: Path, work_dir: Path):
    cache_dir = work_dir / "cache_corrupt"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "corrupt.log"
    toks_a = [1] + [259 + (i % 26) for i in range(96)]
    toks_b = [1] + [259 + ((i + 13) % 26) for i in range(96)]
    toks_a_next = toks_a + [259 + ((i + 5) % 26) for i in range(16)]

    with ExitStack() as stack:
        _, port = start_server(stack, server_bin, model_path, template_path, cache_dir, log_path)
        t1, _, _ = complete_tokens(port, toks_a, n_predict=0)
        assert t1["cache_n"] == 0
        complete_tokens(port, toks_b, n_predict=0)  # evicts toks_a to disk
        attn_files = sorted(cache_dir.glob("ps5lm_ckpt_*_attn_0.bin"))
        assert len(attn_files) == 1, f"expected 1 attn_0 file, got {attn_files}"
        corrupt_path = attn_files[0]

        # Flip payload bytes to force CRC failure inside llama-server load_incremental
        raw = bytearray(corrupt_path.read_bytes())
        assert len(raw) > 64
        raw[48] ^= 0xFF
        corrupt_path.write_bytes(bytes(raw))

        # Request matching toks_a_next must recover cleanly (no HTTP 500/crash), purge corrupt file, and recompute
        t2, _, _ = complete_tokens(port, toks_a_next, n_predict=0)
        assert t2["cache_n"] == 0, f"corrupt cache should fall back to clean eval, got {t2}"
        assert not corrupt_path.exists(), f"corrupt file {corrupt_path} should be purged on integrity failure"

        # Verify cache works normally on subsequent turns after corrupt purge
        complete_tokens(port, toks_b + [270], n_predict=0)
        t3, _, _ = complete_tokens(port, toks_a_next + [271], n_predict=0)
        assert t3["cache_n"] == len(toks_a_next), f"post-recovery save/load failed: {t3}"

    assert not list(cache_dir.glob("*.part"))
    assert (cache_dir / "ps5lm_ckpt_manifest.bin").is_file()
    print("  E2E corrupt recovery: PASS (integrity failure detected, purged, clean recompute)")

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

    assert not list(cache_dir.glob("*.part"))
    assert (cache_dir / "ps5lm_ckpt_manifest.bin").is_file()
    print("  E2E gemma2 (iSWA park_parts==0): PASS (clean fallback to PR A .seq+.chk)")


def run_qwen4exp_e2e(server_bin: Path, model_path: Path, template_path: Path, work_dir: Path):
    cache_dir = work_dir / "cache_qwen4exp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "qwen4exp.log"
    toks_a = [1] + [259 + (i % 26) for i in range(47)]  # 48 tokens (% kpool=4 == 0)
    toks_b = [1] + [259 + ((i + 13) % 26) for i in range(47)]
    toks_a2 = toks_a + [259 + ((i + 5) % 26) for i in range(40)]
    toks_a3_rew = toks_a + [259 + ((i + 17) % 26) for i in range(20)]

    with ExitStack() as stack:
        _, port = start_server(
            stack, server_bin, model_path, template_path, cache_dir, log_path,
            extra_args=["--load-mode", "none", "--no-repack", "--verbose"], ctx_size=512)
        t_a1, _, _ = complete_tokens(port, toks_a, n_predict=2)
        assert t_a1["cache_n"] == 0, t_a1
        complete_tokens(port, toks_b, n_predict=2)  # saves T1 (attn_0 + recr + chk + CPK1 _idx.bin)
        idx_files = sorted(p.name for p in cache_dir.glob("*_idx.bin"))
        assert len(idx_files) == 1, f"expected CPK1 _idx.bin, got {sorted(p.name for p in cache_dir.glob('*'))}"

        # Switch back to toks_a2 -> loads T1 (Case 2 kpool-aligned checkpoint + CPK1), skips prefill ckpt
        t_a2, _, _ = complete_tokens(port, toks_a2, n_predict=2)
        assert t_a2["cache_n"] == 44, f"expected qwen4exp Case 2 reuse 44, got {t_a2}"

        # Turn-3 P1 in-slot rewind (without switching away) -> rewinds from disk ckpt + trims kpool
        t_a3, _, _ = complete_tokens(port, toks_a3_rew, n_predict=2)
        assert t_a3["cache_n"] == 44, f"expected qwen4exp P1 rewind cache_n==44, got {t_a3}"

    assert not list(cache_dir.glob("*.part"))
    assert (cache_dir / "ps5lm_ckpt_manifest.bin").is_file()
    log_text = log_path.read_text(errors="replace")
    assert "prompt-cache: saved incremental" in log_text
    assert "prompt-cache: loaded incremental" in log_text
    assert "rewound active slot from disk checkpoint" in log_text
    print("  E2E qwen4exp (compact_kpool CPK1 + P1 rewind): PASS")


def run_kimi_k31_e2e(server_bin: Path, model_path: Path, template_path: Path, work_dir: Path):
    cache_dir = work_dir / "cache_kimi_k31"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "kimi_k31.log"
    toks_a = [1] + [259 + (i % 26) for i in range(64)]
    toks_b = [1] + [259 + ((i + 13) % 26) for i in range(64)]
    toks_a2 = toks_a + [259 + ((i + 5) % 26) for i in range(16)]
    toks_a_rew = toks_a[:-1] + [270, 271, 272]

    with ExitStack() as stack:
        _, port = start_server(
            stack, server_bin, model_path, template_path, cache_dir, log_path,
            extra_args=["--load-mode", "none", "--no-repack", "--verbose"], ctx_size=512)
        complete_tokens(port, toks_a, n_predict=0)
        complete_tokens(port, toks_b, n_predict=0)
        assert len(list(cache_dir.glob("*_idx_0.bin"))) == 1, "expected lockstep _idx_0.bin"
        t2, _, _ = complete_tokens(port, toks_a2, n_predict=2)
        assert t2["cache_n"] == len(toks_a), t2
        complete_tokens(port, toks_b + [275], n_predict=2)
        assert len(list(cache_dir.glob("*_idx_1.bin"))) >= 1, "expected append-only _idx_1.bin"
        t3, _, _ = complete_tokens(port, toks_a_rew, n_predict=2)
        assert t3["cache_n"] > 0, t3
        t4, _, _ = complete_tokens(port, toks_a_rew[:63] + [280, 281], n_predict=2)
        assert t4["cache_n"] > 0, t4

    assert not list(cache_dir.glob("*.part"))
    assert (cache_dir / "ps5lm_ckpt_manifest.bin").is_file()
    log_text = log_path.read_text(errors="replace")
    assert "rewound active slot from disk checkpoint" in log_text
    print("  E2E kimi-k31 (lockstep IDX + Case 1/2 + P1 rewind): PASS")


def run_dft_e2e(server_bin: Path, tgt_path: Path, dft_path: Path, template_path: Path, work_dir: Path):
    cache_dir = work_dir / "cache_dft"
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "dft_1l.log"
    toks_a = [1] + [259 + (i % 26) for i in range(64)]
    toks_b = [1] + [259 + ((i + 13) % 26) for i in range(64)]
    toks_a2 = toks_a + [259 + ((i + 5) % 26) for i in range(16)]
    toks_a_rew = toks_a[:-1] + [270, 271, 272]

    with ExitStack() as stack:
        _, port = start_server(
            stack, server_bin, tgt_path, template_path, cache_dir, log_path,
            extra_args=[
                "-md", str(dft_path),
                "--spec-type", "draft-simple",
                "--spec-draft-n-max", "4",
                "--spec-draft-n-min", "1",
                "--device-draft", "none",
                "--gpu-layers-draft", "0",
                "--verbose",
            ],
            ctx_size=512)
        complete_tokens(port, toks_a, n_predict=0)
        complete_tokens(port, toks_b, n_predict=0)
        assert len(list(cache_dir.glob("*_dft.seq"))) >= 1, "expected incremental _dft.seq"
        t2, _, _ = complete_tokens(port, toks_a2, n_predict=3)
        assert t2["cache_n"] == len(toks_a), t2
        complete_tokens(port, toks_b + [275], n_predict=2)
        t3, _, _ = complete_tokens(port, toks_a_rew, n_predict=3)
        assert t3["cache_n"] > 0 and t3["cache_n"] < len(toks_a_rew), t3
        t4, _, _ = complete_tokens(port, toks_a_rew[:63] + [280, 281], n_predict=3)
        assert t4["cache_n"] > 0, t4

    assert not list(cache_dir.glob("*.part"))
    assert (cache_dir / "ps5lm_ckpt_manifest.bin").is_file()
    log_text = log_path.read_text(errors="replace")
    assert "prompt-cache: saved incremental" in log_text
    assert "prompt-cache: loaded incremental" in log_text
    assert "rewound active slot from disk checkpoint" in log_text
    print("  E2E ctx_dft 1-layer (_dft.seq + ckpt v2 data_dft + P1 rewind): PASS")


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
        run_qwen4exp_e2e(server_bin, fixtures["qwen4exp"], tpl, work_dir)
        run_kimi_k31_e2e(server_bin, fixtures["kimi_k31"], tpl, work_dir)
        run_dft_e2e(server_bin, fixtures["qwen35"], fixtures["llama_dft_1l"], tpl, work_dir)
        run_gemma2_fallback_e2e(server_bin, fixtures["gemma2"], tpl, work_dir)
        run_corrupt_recovery_e2e(server_bin, fixtures["qwen35"], tpl, work_dir)

    print("server_disk_cache_incremental_test: ALL PASSED")


if __name__ == "__main__":
    main()
