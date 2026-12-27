#!/usr/bin/env python3
"""Host regression tests for patches/0047-0050 (MTP, MoE streaming, Vulkan & parallel direct load).

Uses deterministic untrained synthetic GGUFs (qwen35+MTP and qwen4exp+MTP+QSA+MoE),
CPU and Lavapipe Vulkan backends, plus CPU RPC verify mode. Zero external weights needed.
"""
from contextlib import ExitStack
from pathlib import Path
import argparse
import os
import re
import shutil
import struct
import sys
import urllib.request
import json

from fleet_rpc_smoke import free_ports, spawn, wait_ready
from make_fleet_fixture import ROOT, add_tokenizer

STATS_RE = re.compile(
    r"backend sampling with host checks: (\d+) tokens from the backend's top-k, (\d+) from the full logits "
    r"\((\d+) forced by the reasoning budget, (\d+) for the grammar, (\d+) equal logits, (\d+) other\)"
)
VERIFIED_RE = re.compile(
    r"backend sampling with host checks: (\d+) of those tokens chosen again on the full logits, (\d+) differed"
)
DISABLING = "backend sampling is not compatible with"


def make_qwen35_mtp_fixture(path: Path, markers=("<think>", "</think>")) -> Path:
    """Minimal 3-layer qwen35 + 1-layer NextN MTP GGUF:
    blk.0 = GDN recurrent, blk.1 = full attention, blk.2 = NextN MTP full attention.
    """
    import gguf
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(path, "qwen35")
    writer.add_name("PS5LM deterministic qwen35+MTP fixture; untrained")
    writer.add_context_length(512)
    writer.add_embedding_length(128)
    writer.add_block_count(3)
    writer.add_nextn_predict_layers(1)
    writer.add_feed_forward_length(256)
    writer.add_head_count(4)
    writer.add_head_count_kv(2)
    writer.add_key_length(32)
    writer.add_value_length(32)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(32)
    writer.add_rope_freq_base(10000.0)
    writer.add_rope_dimension_sections([8, 4, 4, 0])
    writer.add_full_attention_interval(2)
    writer.add_ssm_conv_kernel(4)
    writer.add_ssm_inner_size(128)
    writer.add_ssm_state_size(16)
    writer.add_ssm_time_step_rank(8)
    writer.add_ssm_group_count(2)
    tokens = add_tokenizer(writer, markers=markers)

    rng = np.random.default_rng(20261211)

    def wt(name: str, shape):
        writer.add_tensor(name, (rng.standard_normal(shape) * 0.08).astype(np.float32))

    def ones(name: str, shape):
        writer.add_tensor(name, np.ones(shape, dtype=np.float32))

    wt("token_embd.weight", (len(tokens), 128))
    ones("output_norm.weight", (128,))
    wt("output.weight", (len(tokens), 128))

    # blk.0: GDN recurrent trunk layer (key_dim=32, value_dim=128, conv_dim=192)
    ones("blk.0.attn_norm.weight", (128,))
    ones("blk.0.post_attention_norm.weight", (128,))
    wt("blk.0.attn_qkv.weight", (192, 128))
    wt("blk.0.attn_gate.weight", (128, 128))
    wt("blk.0.ssm_conv1d.weight", (192, 4))
    wt("blk.0.ssm_dt.bias", (8,))
    writer.add_tensor("blk.0.ssm_a", -np.exp(rng.standard_normal((8,)) * 0.1).astype(np.float32))
    wt("blk.0.ssm_beta.weight", (8, 128))
    wt("blk.0.ssm_alpha.weight", (8, 128))
    ones("blk.0.ssm_norm.weight", (16,))
    wt("blk.0.ssm_out.weight", (128, 128))
    wt("blk.0.ffn_gate.weight", (256, 128))
    wt("blk.0.ffn_up.weight", (256, 128))
    wt("blk.0.ffn_down.weight", (128, 256))

    # blk.1 (trunk full attention) and blk.2 (NextN MTP full attention)
    for il in (1, 2):
        ones(f"blk.{il}.attn_norm.weight", (128,))
        ones(f"blk.{il}.post_attention_norm.weight", (128,))
        wt(f"blk.{il}.attn_q.weight", (256, 128))
        wt(f"blk.{il}.attn_k.weight", (64, 128))
        wt(f"blk.{il}.attn_v.weight", (64, 128))
        wt(f"blk.{il}.attn_output.weight", (128, 128))
        ones(f"blk.{il}.attn_q_norm.weight", (32,))
        ones(f"blk.{il}.attn_k_norm.weight", (32,))
        wt(f"blk.{il}.ffn_gate.weight", (256, 128))
        wt(f"blk.{il}.ffn_up.weight", (256, 128))
        wt(f"blk.{il}.ffn_down.weight", (128, 256))

    wt("blk.2.nextn.eh_proj.weight", (128, 256))
    ones("blk.2.nextn.enorm.weight", (128,))
    ones("blk.2.nextn.hnorm.weight", (128,))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def make_qwen4exp_mtp_moe_fixture(path: Path, markers=()) -> Path:
    """Minimal 3-layer qwen4exp + 1-layer MTP + QSA + Q4_K MoE GGUF (~2.5 MiB):
    blk.0 = GDN recurrent, blk.1 = full attention + QSA, blk.2 = NextN MTP + QSA.
    """
    import gguf
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_name("PS5LM deterministic qwen4exp+MTP+MoE fixture; untrained")
    n_embd = 256
    hc = 2
    hc_dim = hc * n_embd
    hc_lr = 32
    n_head = 8
    n_head_kv = 2
    head_dim = 32
    idx_dim = 32
    n_idx_head = 2
    n_expert = 12
    n_expert_used = 2
    n_ff_exp = 256
    n_ff_shexp = 64

    writer.add_context_length(512)
    writer.add_embedding_length(n_embd)
    writer.add_block_count(3)
    writer.add_nextn_predict_layers(1)
    writer.add_feed_forward_length(128)
    writer.add_uint32("qwen4exp.expert_feed_forward_length", n_ff_exp)
    writer.add_uint32("qwen4exp.expert_shared_feed_forward_length", n_ff_shexp)
    writer.add_uint32("qwen4exp.expert_count", n_expert)
    writer.add_uint32("qwen4exp.expert_used_count", n_expert_used)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(10000.0)
    writer.add_rope_dimension_sections([8, 4, 4, 0])
    writer.add_full_attention_interval(2)
    writer.add_ssm_conv_kernel(4)
    writer.add_ssm_inner_size(n_embd)
    writer.add_ssm_state_size(16)
    writer.add_ssm_time_step_rank(16)
    writer.add_ssm_group_count(4)
    writer.add_uint32("qwen4exp.hyper_connection.count", hc)
    writer.add_uint32("qwen4exp.hyper_connection.low_rank", hc_lr)
    writer.add_uint32("qwen4exp.attention.indexer.head_count", n_idx_head)
    writer.add_uint32("qwen4exp.attention.indexer.key_length", idx_dim)
    writer.add_uint32("qwen4exp.attention.indexer.top_k", 8)
    writer.add_array("qwen4exp.attention.compress_ratios", [0, 4, 4])
    tokens = add_tokenizer(writer, markers=markers)

    rng = np.random.default_rng(20261212)

    def wt(name: str, shape):
        writer.add_tensor(name, (rng.standard_normal(shape) * 0.05).astype(np.float32))

    def wt_q8_0(name: str, shape):
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def ones(name: str, shape):
        writer.add_tensor(name, np.ones(shape, dtype=np.float32))

    wt("token_embd.weight", (len(tokens), n_embd))
    wt("output.weight", (len(tokens), n_embd))
    ones("output_hc_norm.weight", (hc, n_embd))
    wt("output_hc_down.weight", (hc_lr, hc_dim))
    wt("output_hc_up.weight", (hc_dim, hc_lr))

    for il in range(3):
        for kind in ("attn", "ffn"):
            ones(f"blk.{il}.hc_{kind}_norm.weight", (hc, n_embd))
            wt(f"blk.{il}.hc_{kind}_down.weight", (hc_lr, hc_dim))
            wt(f"blk.{il}.hc_{kind}_up.weight", (hc_dim, hc_lr))
            wt(f"blk.{il}.hc_{kind}_inject.weight", (hc, hc_dim))

        if il == 0:
            # GDN recurrent layer: key_dim = 4*16 = 64, value_dim = 16*16 = 256, conv_dim = 384
            wt(f"blk.{il}.attn_qkv.weight", (384, n_embd))
            wt(f"blk.{il}.attn_gate.weight", (256, n_embd))
            wt(f"blk.{il}.ssm_conv1d.weight", (384, 4))
            wt(f"blk.{il}.ssm_dt.bias", (16,))
            writer.add_tensor(f"blk.{il}.ssm_a", -np.exp(rng.standard_normal((16,)) * 0.1).astype(np.float32))
            wt(f"blk.{il}.ssm_beta.weight", (16, n_embd))
            wt(f"blk.{il}.ssm_alpha.weight", (16, n_embd))
            ones(f"blk.{il}.ssm_norm.weight", (16,))
            wt(f"blk.{il}.ssm_out.weight", (n_embd, 256))
        else:
            # Full attention + QSA indexer
            wt(f"blk.{il}.attn_q.weight", (head_dim * n_head * 2, n_embd))
            wt(f"blk.{il}.attn_k.weight", (head_dim * n_head_kv, n_embd))
            wt(f"blk.{il}.attn_v.weight", (head_dim * n_head_kv, n_embd))
            wt(f"blk.{il}.attn_output.weight", (head_dim * n_head, n_embd))
            ones(f"blk.{il}.attn_q_norm.weight", (head_dim,))
            ones(f"blk.{il}.attn_k_norm.weight", (head_dim,))
            wt(f"blk.{il}.indexer.q_proj.weight", (n_idx_head * idx_dim, n_embd))
            wt(f"blk.{il}.indexer.k_proj.weight", (idx_dim, n_embd))
            ones(f"blk.{il}.indexer.q_norm.weight", (idx_dim,))
            ones(f"blk.{il}.indexer.k_norm.weight", (idx_dim,))

        # MoE + shared expert (quantized Q8_0 experts to exercise streaming + eviction)
        wt(f"blk.{il}.ffn_gate_inp.weight", (n_expert, n_embd))
        wt(f"blk.{il}.ffn_gate_inp_shexp.weight", (n_embd,))
        wt_q8_0(f"blk.{il}.ffn_down_exps.weight", (n_expert, n_embd, n_ff_exp))
        wt_q8_0(f"blk.{il}.ffn_gate_exps.weight", (n_expert, n_ff_exp, n_embd))
        wt_q8_0(f"blk.{il}.ffn_up_exps.weight", (n_expert, n_ff_exp, n_embd))
        wt(f"blk.{il}.ffn_gate_shexp.weight", (n_ff_shexp, n_embd))
        wt(f"blk.{il}.ffn_up_shexp.weight", (n_ff_shexp, n_embd))
        wt(f"blk.{il}.ffn_down_shexp.weight", (n_embd, n_ff_shexp))

    wt("blk.2.nextn.eh_proj.weight", (n_embd, 2 * n_embd))
    ones("blk.2.nextn.enorm.weight", (n_embd,))
    ones("blk.2.nextn.hnorm.weight", (hc, n_embd))
    ones("blk.2.nextn.hc_head_norm.weight", (hc, n_embd))
    wt("blk.2.nextn.hc_head_down.weight", (hc_lr, hc_dim))
    wt("blk.2.nextn.hc_head_up.weight", (hc_dim, hc_lr))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def post_json(port: int, path: str, body: dict):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def complete_tokens(port: int, prompt, n_predict: int = 36, slot: int = 0, cache_prompt: bool = False, min_tokens: int = 0, **kwargs):
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "seed": 42,
        "id_slot": slot,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
        "return_tokens": True,
    }
    body.update(kwargs)
    res = post_json(port, "/completion", body)
    toks = res.get("tokens", [])
    if body.get("ignore_eos", True):
        assert len(toks) == n_predict, (len(toks), res)
    else:
        assert len(toks) >= max(1, min_tokens), (len(toks), res)
    return toks, res.get("timings", {})


def common_server_args(binary: Path, model: Path, port: int, slots: int = 1, load_mode: str = "none"):
    return [
        str(binary),
        "--model", str(model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(512 * slots),
        "--batch-size", "64",
        "--ubatch-size", "16",
        "--parallel", str(slots),
        "--threads", "2",
        "--threads-batch", "2",
        "--fit", "off",
        "--no-warmup",
        "--no-op-offload",
        "--no-context-shift",
        "--cache-ram", "0",
        "--ctx-checkpoints", "2",
        "--slots",
        "--load-mode", load_mode,
        "--lazy-mode", "off",
        "--log-verbosity", "5",
    ]


def check_qwen35_mtp_suite(label: str, server_bin: Path, fixture: Path, out: Path, extra_args, env: dict):
    print(f"\n=== [qwen35+MTP:{label}] parity + probabilistic + parallel-load ===")
    p_init = "alpha beta gamma delta epsilon "
    p_shared = "alpha beta gamma delta epsilon zeta eta "
    p_other = "completely different prompt string "

    def run_cfg(tag: str, args_extra: list, cfg_env: dict, requests: list):
        (port,) = free_ports(1)
        log = out / f"q35_{label}_{tag}.log"
        cmd = common_server_args(server_bin, fixture, port) + extra_args + args_extra
        with ExitStack() as stack:
            srv = spawn(stack, cmd, log, cfg_env)
            wait_ready(srv, port, http=True)
            results = []
            for r in requests:
                results.append(complete_tokens(port, **r))
        return results, log.read_text(errors="replace")

    # 1. No-MTP baseline vs MTP greedy (backend-sampling + inherited -ctk/-ctv)
    reqs_greedy = [
        {"prompt": p_init, "n_predict": 36, "temperature": 0.0, "cache_prompt": True},
        {"prompt": p_shared, "n_predict": 36, "temperature": 0.0, "cache_prompt": True},
        {"prompt": p_other, "n_predict": 36, "temperature": 0.0, "cache_prompt": True},
    ]
    base_args = ["-ctk", "q8_0", "-ctv", "q8_0", "--backend-sampling"]
    mtp_args = base_args + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-backend-sampling", "--spec-draft-sampling", "greedy"]

    base_res, base_log = run_cfg("no_mtp", base_args, env, reqs_greedy)
    mtp_res, mtp_log = run_cfg("mtp_greedy", mtp_args, env, reqs_greedy)
    for idx, ((btok, _), (mtok, _)) in enumerate(zip(base_res, mtp_res)):
        assert btok == mtok, f"[{label}] greedy mismatch on request {idx}:\n  base={btok}\n  mtp ={mtok}"
    assert "greedy_argmax=1" in mtp_log, f"[{label}] missing greedy_argmax=1 in log"
    assert "cache_k=same as target" in mtp_log and "cache_v=same as target" in mtp_log, f"[{label}] missing inherited -ctkd/-ctvd log"
    print(f"  [PASS] qwen35+{label} greedy MTP parity across 3 sequential prompts (cache reuse + slot reset)")

    # 2. Probabilistic MTP + temp=0.6
    mtp_prob_args = base_args + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-backend-sampling", "--spec-draft-sampling", "probabilistic"]
    prob_res, _ = run_cfg("mtp_prob", mtp_prob_args, env, [{"prompt": p_init, "n_predict": 32, "temperature": 0.6, "top_k": 20, "top_p": 0.95}])
    assert len(prob_res[0][0]) == 32
    print(f"  [PASS] qwen35+{label} probabilistic MTP completed 32 tokens")

    # 3. 0050 LLAMA_PARALLEL_LOAD=1 vs 0 parity under MTP + --load-mode none
    par_env = dict(env, LLAMA_PARALLEL_LOAD="1")
    ser_env = dict(env, LLAMA_PARALLEL_LOAD="0")
    par_res, _ = run_cfg("par1", mtp_args, par_env, [reqs_greedy[0]])
    ser_res, _ = run_cfg("par0", mtp_args, ser_env, [reqs_greedy[0]])
    assert par_res[0][0] == ser_res[0][0], f"[{label}] LLAMA_PARALLEL_LOAD=1 vs 0 mismatch"
    print(f"  [PASS] qwen35+{label} LLAMA_PARALLEL_LOAD=1 vs 0 parity")


def check_mtp_backend_sampling_verify(build: Path, fixture: Path, out: Path, env_base: dict):
    print("\n=== [qwen35+MTP:B2] LLAMA_BACKEND_SAMPLING_CHECKS=verify under RPC+MTP ===")
    rpc_bin = build / "bin/ggml-rpc-server"
    srv_bin = build / "bin/llama-server"
    rpc_port, api_port = free_ports(2)
    env = dict(env_base, GGML_RPC_NO_RDMA="1", GGML_RPC_NO_COMM="1", LLAMA_BACKEND_SAMPLING_CHECKS="verify")
    srv_log = out / "q35_b2_verify.log"
    wrk_log = out / "q35_b2_worker.log"
    cmd_worker = [str(rpc_bin), "--host", "127.0.0.1", "--port", str(rpc_port), "--device", "CPU", "--threads", "2"]
    cmd_srv = (
        common_server_args(srv_bin, fixture, api_port)
        + [
            "--rpc", f"127.0.0.1:{rpc_port}",
            "--device", "RPC0",
            "--gpu-layers", "all",
            "--backend-sampling",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "3",
            "--spec-draft-backend-sampling",
            "--spec-draft-sampling", "greedy",
        ]
    )
    budget = {"reasoning_budget_start_tag": "<think>", "reasoning_budget_end_tags": ["</think>"], "reasoning_budget_message": ""}
    hot = {"temperature": 2.5, "top_k": 20, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "ignore_eos": False}
    warm = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "repeat_penalty": 1.0, "ignore_eos": False}
    with ExitStack() as stack:
        w = spawn(stack, cmd_worker, wrk_log, env)
        wait_ready(w, rpc_port)
        s = spawn(stack, cmd_srv, srv_log, env)
        wait_ready(s, api_port, http=True)
        tok_think = post_json(api_port, "/tokenize", {"content": "what is a ledger <think>", "add_special": False, "parse_special": True})["tokens"]
        tok_plain = post_json(api_port, "/tokenize", {"content": "name a colour ", "add_special": False, "parse_special": True})["tokens"]
        requests = [
            {"prompt": tok_think, "n_predict": 40, "min_tokens": 10, "reasoning_budget_tokens": 5, **warm, **budget},
            {"prompt": tok_plain, "n_predict": 32, "min_tokens": 10, "grammar": "root ::= [a-j]+", **hot},
        ]
        for req in requests:
            complete_tokens(api_port, **req)

    # Wait briefly for per-request verify stats to flush to log
    import time
    deadline = time.monotonic() + 10.0
    txt = ""
    while time.monotonic() < deadline:
        txt = srv_log.read_text(errors="replace")
        if len(VERIFIED_RE.findall(txt)) >= len(requests) and len(STATS_RE.findall(txt)) >= len(requests):
            break
        time.sleep(0.1)

    assert DISABLING not in txt, f"B2 disabled backend sampling under MTP!\n{txt}"
    stats = STATS_RE.findall(txt)
    verified = VERIFIED_RE.findall(txt)
    assert len(stats) == len(requests), (len(stats), txt)
    assert len(verified) == len(requests), (len(verified), txt)
    n_topk = sum(int(x[0]) for x in stats)
    n_ver = sum(int(x[0]) for x in verified)
    n_diff = sum(int(x[1]) for x in verified)
    assert n_topk > 0 and n_ver > 0 and n_diff == 0, (stats, verified)
    print(f"  [PASS] B2 MTP verify: topk={n_topk}, verified={n_ver}, differed={n_diff}, disabling=0")


def check_qwen4exp_suite(label: str, server_bin: Path, fixture: Path, out: Path, extra_args, env: dict, use_moe_stream: bool = True):
    print(f"\n=== [qwen4exp+MTP+MoE:{label}] compact_kpool + moe-stream={use_moe_stream} + MTP + 0050 ===")
    prompts = [
        {"prompt": "alpha beta gamma delta ", "n_predict": 24, "temperature": 0.0, "cache_prompt": True},
        {"prompt": "alpha beta gamma delta epsilon ", "n_predict": 24, "temperature": 0.0, "cache_prompt": True},
        {"prompt": "epsilon zeta eta theta ", "n_predict": 24, "temperature": 0.0, "cache_prompt": False},
    ]
    moe_env = dict(env, LLAMA_STREAM_ROWS="1", LLAMA_STREAM_TOK_EMBD="1", LLAMA_PARALLEL_LOAD="1")
    nokpool_env = dict(moe_env, LLAMA_COMPACT_KPOOL="0")
    zck0_env = dict(moe_env, LLAMA_ZERO_COPY_KPOOL="0")

    def run_cfg(tag: str, args_extra: list, cfg_env: dict, reqs: list):
        (port,) = free_ports(1)
        log = out / f"q4_{label}_{tag}.log"
        base_args = common_server_args(server_bin, fixture, port) + extra_args + ["--backend-sampling"]
        if use_moe_stream:
            base_args += ["--ubatch-size", "8", "--moe-stream", "--moe-cache-mib", "6"]
        cmd = base_args + args_extra
        with ExitStack() as stack:
            srv = spawn(stack, cmd, log, cfg_env)
            wait_ready(srv, port, http=True)
            res = [complete_tokens(port, **r)[0] for r in reqs]
        return res, log.read_text(errors="replace")

    base_res, base_log = run_cfg("no_mtp", [], moe_env, prompts)
    nokpool_res, _ = run_cfg("no_kpool", [], nokpool_env, prompts)
    zck0_res, _ = run_cfg("zck0", [], zck0_env, prompts)
    mtp_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-backend-sampling", "--spec-draft-sampling", "greedy"]
    mtp_res, mtp_log = run_cfg("mtp_greedy", mtp_args, moe_env, prompts)

    for idx, (bt, nt, zt, mt) in enumerate(zip(base_res, nokpool_res, zck0_res, mtp_res)):
        assert bt == nt == zt == mt, (
            f"[qwen4exp:{label}] compact_kpool / MTP parity mismatch on prompt {idx}:\n"
            f"  base   ={bt}\n  nokpool={nt}\n  zck0   ={zt}\n  mtp    ={mt}"
        )

    # 0047 compact_kpool under MTP: confirm draft context created compact QSA indexer cache (>0 layers)
    assert "compact_kpool" in mtp_log, f"[qwen4exp:{label}] expected compact_kpool in log"
    assert "compact QSA indexer cache: 0 layers" not in mtp_log, f"[qwen4exp:{label}] regression: 0-layer QSA cache under MTP!"

    # Also test LLAMA_PARALLEL_LOAD=0 parity on qwen4exp+MTP
    ser_env = dict(moe_env, LLAMA_PARALLEL_LOAD="0")
    ser_res, _ = run_cfg("mtp_par0", mtp_args, ser_env, [prompts[0]])
    assert mtp_res[0] == ser_res[0], f"[qwen4exp:{label}] LLAMA_PARALLEL_LOAD=1 vs 0 mismatch"
    print(f"  [PASS] qwen4exp+{label} compact_kpool + zck0 + MTP parity, compact_kpool>0, and LLAMA_PARALLEL_LOAD parity")




def complete_full(port: int, prompt, n_predict: int = 20, slot: int = 0, cache_prompt: bool = True, **kwargs):
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "seed": 42,
        "id_slot": slot,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
        "return_tokens": True,
    }
    body.update(kwargs)
    res = post_json(port, "/completion", body)
    toks = res.get("tokens", [])
    assert len(toks) == n_predict, (len(toks), res)
    return toks, res.get("timings", {}), res


def check_qwen4exp_mtp_roundtrip(label: str, server_bin: Path, fixture: Path, out: Path, extra_args, env: dict, use_moe_stream: bool = True):
    """Qwen4exp + MTP + compact_kpool save/clear/restore round-trip tests:
    1. Monolithic 0094 state_write / state_read (/slots/0?action=save|erase|restore)
       covering both ctx_tgt and ctx_dft CPK1 payloads, inc_valid invalidation,
       bit-exact next-token logprobs & MTP draft parity, and compact_raw_valid_from trim guard.
    2. Incremental 0044 PARK_IDX (_idx.bin CPK1) + 0094 _dft.seq (CPK1) + data_spec
       via --cache-disk, covering eviction, inc_valid invalidation, bit-exact parity,
       and non-kpool-aligned prefix rewind safety.
    """
    print(f"\n=== [qwen4exp+MTP round-trip:{label}] 0094 monolithic + 0044 incremental PARK_IDX/_dft.seq ===")
    CPK1_LE = b"1KPC"  # 0x43504B31 little-endian
    mtp_args = [
        "--backend-sampling",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "3",
        "--spec-draft-backend-sampling",
        "--spec-draft-sampling", "greedy",
    ]
    if use_moe_stream:
        mtp_args += ["--ubatch-size", "8", "--moe-stream", "--moe-cache-mib", "6"]
    rt_env = dict(env, LLAMA_STREAM_ROWS="1", LLAMA_STREAM_TOK_EMBD="1", LLAMA_PARALLEL_LOAD="1")

    # Tokenize deterministic prompts so we control exact token lengths vs kpool=4.
    # Base prompt has >= 18 tokens (4 full pools of 4 + >= 2 raw tail tokens).
    p_base_str = "alpha beta gamma delta epsilon zeta eta theta alpha beta gamma delta epsilon zeta eta "
    p_ext_suffix = " alpha beta gamma "
    p_noise_str = "completely unrelated noise prompt to overwrite compact kpool slots and raw ring buffers "
    p_mid_suffix = " zeta theta "

    # ------------------------------------------------------------------
    # 0. Uninterrupted baseline (MTP enabled, no save/restore)
    # ------------------------------------------------------------------
    (port,) = free_ports(1)
    base_log = out / f"q4_rt_{label}_baseline.log"
    base_cmd = common_server_args(server_bin, fixture, port) + extra_args + mtp_args
    with ExitStack() as stack:
        srv = spawn(stack, base_cmd, base_log, rt_env)
        wait_ready(srv, port, http=True)

        p_base_toks = post_json(port, "/tokenize", {"content": p_base_str, "add_special": True})["tokens"]
        p_ext_toks = post_json(port, "/tokenize", {"content": p_ext_suffix, "add_special": False})["tokens"]
        p_mid_toks = post_json(port, "/tokenize", {"content": p_mid_suffix, "add_special": False})["tokens"]
        assert len(p_base_toks) >= 16, f"need >= 4 pools (kpool=4), got {len(p_base_toks)}"

        # Warm slot 0 (populate pools + tail + inc_valid=true during single-token decode)
        gen1, t_g1, _ = complete_full(port, p_base_toks, n_predict=16, temperature=0.0, cache_prompt=True)
        assert t_g1.get("draft_n", 0) > 0, f"[{label}] baseline did not run MTP drafts: {t_g1}"

        # Continuation on live slot (exact token + MTP draft parity reference)
        cont_prompt = p_base_toks + gen1 + p_ext_toks
        base_cont_toks, base_cont_timings, _ = complete_full(
            port, cont_prompt, n_predict=20, temperature=0.0, cache_prompt=True
        )
        assert base_cont_timings.get("cache_n", 0) > 0, base_cont_timings
        assert base_cont_timings.get("draft_n", 0) > 0, base_cont_timings

        # Next-token logit/logprob reference (n_probs=8 on 1-step greedy decode)
        base_lp_prompt = cont_prompt + base_cont_toks
        base_lp_toks, _, base_lp_res = complete_full(
            port, base_lp_prompt, n_predict=4, temperature=0.0, cache_prompt=True, n_probs=8, post_sampling_probs=False
        )
        base_probs = base_lp_res.get("completion_probabilities", [])
        assert len(base_probs) >= 2 and len(base_probs[0].get("top_logprobs", base_probs[0].get("probs", []))) >= 4, base_lp_res

        # Fresh no-cache reference for non-kpool-aligned mid-pool prefix (6 tokens: 6 % 4 == 2 != 0)
        mid_prompt = p_base_toks[:6] + p_mid_toks
        mid_ref_toks, _, _ = complete_full(port, mid_prompt, n_predict=16, temperature=0.0, cache_prompt=False)

    def extract_top_probs(comp_probs):
        out_list = []
        for entry in comp_probs:
            items = entry.get("top_logprobs") or entry.get("probs") or []
            out_list.append([(it["id"], float(it.get("logprob", it.get("prob", 0.0)))) for it in items])
        return out_list

    base_top_probs = extract_top_probs(base_probs)
    prob_tol = 1e-6 if label == "cpu" else 1e-4

    def assert_probs_match(got_res, tag: str):
        got_probs = extract_top_probs(got_res.get("completion_probabilities", []))
        assert len(got_probs) == len(base_top_probs), f"[{label}:{tag}] prob count mismatch"
        for step, (ref_row, got_row) in enumerate(zip(base_top_probs, got_probs)):
            assert len(ref_row) == len(got_row), f"[{label}:{tag}] step {step} top-k len mismatch"
            for (rid, rval), (gid, gval) in zip(ref_row, got_row):
                assert rid == gid, f"[{label}:{tag}] step {step} top-k token id mismatch: {ref_row} vs {got_row}"
                assert abs(rval - gval) <= prob_tol, (
                    f"[{label}:{tag}] step {step} logprob/prob mismatch for id={rid}: {rval} vs {gval}"
                )

    # ------------------------------------------------------------------
    # 1. Monolithic 0094 CPK1 Save -> Clear -> Clobber -> Restore Round-Trip
    # ------------------------------------------------------------------
    slot_dir = out / f"q4_rt_{label}_slots"
    shutil.rmtree(slot_dir, ignore_errors=True)
    slot_dir.mkdir(parents=True, exist_ok=True)
    (port,) = free_ports(1)
    mono_log = out / f"q4_rt_{label}_mono.log"
    mono_cmd = (
        common_server_args(server_bin, fixture, port)
        + extra_args
        + mtp_args
        + ["--slot-save-path", str(slot_dir)]
    )
    with ExitStack() as stack:
        srv = spawn(stack, mono_cmd, mono_log, rt_env)
        wait_ready(srv, port, http=True)

        g1_mono, _, _ = complete_full(port, p_base_toks, n_predict=16, temperature=0.0, cache_prompt=True)
        assert g1_mono == gen1, f"[{label}:mono] gen1 mismatch"

        save_res = post_json(port, "/slots/0?action=save", {"filename": "q4_mtp_mono.bin"})
        assert save_res.get("n_saved", 0) > 0, save_res
        saved_bytes = (slot_dir / "q4_mtp_mono.bin").read_bytes()
        cpk1_count = saved_bytes.count(CPK1_LE)
        assert cpk1_count >= 2, (
            f"[{label}:mono] expected >= 2 CPK1 headers (ctx_tgt + ctx_dft) in saved slot, got {cpk1_count}"
        )

        # Erase and actively clobber live compact_pool_k, compact_raw_k, and inc_valid with noise prompt
        post_json(port, "/slots/0?action=erase", {})
        complete_full(port, p_noise_str, n_predict=16, temperature=0.0, cache_prompt=True)

        # Restore directly over active noise slot (tests 0094 state_read + inc_valid=false invalidation)
        rest_res = post_json(port, "/slots/0?action=restore", {"filename": "q4_mtp_mono.bin"})
        assert rest_res["n_restored"] == save_res["n_saved"], (rest_res, save_res)
        assert rest_res["n_read"] == save_res["n_written"], (rest_res, save_res)

        mono_cont_toks, mono_cont_timings, _ = complete_full(
            port, cont_prompt, n_predict=20, temperature=0.0, cache_prompt=True
        )
        assert mono_cont_timings.get("cache_n", 0) >= len(p_base_toks), mono_cont_timings
        assert mono_cont_toks == base_cont_toks, (
            f"[{label}:mono] token mismatch after 0094 restore:\n  ref={base_cont_toks}\n  got={mono_cont_toks}"
        )
        assert mono_cont_timings.get("draft_n", 0) == base_cont_timings.get("draft_n", 0), (
            f"[{label}:mono] MTP draft_n mismatch: {mono_cont_timings} vs {base_cont_timings}"
        )
        assert mono_cont_timings.get("draft_n_accepted", 0) == base_cont_timings.get("draft_n_accepted", 0), (
            f"[{label}:mono] MTP draft_n_accepted mismatch: {mono_cont_timings} vs {base_cont_timings}"
        )

        # Check bit-exact next-token logprob/logit parity right after restored continuation
        mono_lp_toks, _, mono_lp_res = complete_full(
            port, base_lp_prompt, n_predict=4, temperature=0.0, cache_prompt=True, n_probs=8, post_sampling_probs=False
        )
        assert mono_lp_toks == base_lp_toks, f"[{label}:mono] lp token mismatch"
        assert_probs_match(mono_lp_res, "mono")

        # Restore again and verify non-kpool-aligned mid-pool prefix trim protection (compact_raw_valid_from)
        post_json(port, "/slots/0?action=erase", {})
        post_json(port, "/slots/0?action=restore", {"filename": "q4_mtp_mono.bin"})
        mono_mid_toks, _, _ = complete_full(port, mid_prompt, n_predict=16, temperature=0.0, cache_prompt=True)
        assert mono_mid_toks == mid_ref_toks, (
            f"[{label}:mono] mid-pool prefix trim mismatch after 0094 restore:\n  ref={mid_ref_toks}\n  got={mono_mid_toks}"
        )

    print(
        f"  [PASS] qwen4exp+MTP:{label} 0094 monolithic save/clear/restore: "
        f"CPK1={cpk1_count}, cache_n={mono_cont_timings.get('cache_n')}, "
        f"draft_n={mono_cont_timings.get('draft_n')}, accepted={mono_cont_timings.get('draft_n_accepted')}, "
        f"logits+tokens+mid-pool-trim bit-exact"
    )

    # ------------------------------------------------------------------
    # 2. Incremental 0044 PARK_IDX (CPK1) + 0094 _dft.seq (CPK1) via --cache-disk
    # ------------------------------------------------------------------
    disk_dir = out / f"q4_rt_{label}_disk"
    shutil.rmtree(disk_dir, ignore_errors=True)
    disk_dir.mkdir(parents=True, exist_ok=True)
    (port,) = free_ports(1)
    disk_log = out / f"q4_rt_{label}_disk.log"
    disk_cmd = (
        common_server_args(server_bin, fixture, port)
        + extra_args
        + mtp_args
        + ["--cache-disk", str(disk_dir), "--cache-disk-mib", "64"]
    )
    with ExitStack() as stack:
        srv = spawn(stack, disk_cmd, disk_log, rt_env)
        wait_ready(srv, port, http=True)

        g1_disk, _, _ = complete_full(port, p_base_toks, n_predict=16, temperature=0.0, cache_prompt=True)
        assert g1_disk == gen1, f"[{label}:disk] gen1 mismatch"

        # Evict slot 0 with unrelated noise prompt: triggers prompt_save -> common_speculative_flush
        # -> 0044 PARK_IDX (_idx.bin CPK1) + 0094 _dft.seq (CPK1) + data_spec, and clobbers inc_valid
        complete_full(port, p_noise_str, n_predict=16, temperature=0.0, cache_prompt=True)

        idx_files = sorted(disk_dir.glob("*_idx.bin"))
        dft_files = sorted(disk_dir.glob("*_dft.seq"))
        assert len(idx_files) >= 1, f"[{label}:disk] missing 0044 CPK1 _idx.bin: {sorted(p.name for p in disk_dir.iterdir())}"
        assert len(dft_files) >= 1, f"[{label}:disk] missing 0094 CPK1 _dft.seq: {sorted(p.name for p in disk_dir.iterdir())}"
        assert CPK1_LE in idx_files[0].read_bytes(), f"[{label}:disk] _idx.bin missing CPK1 magic"
        assert CPK1_LE in dft_files[0].read_bytes(), f"[{label}:disk] _dft.seq missing CPK1 magic"

        # Switch back to cont_prompt: triggers prompt_load -> common_speculative_clear ->
        # 0044 state_park_read_idx + 0094 state_read on ctx_dft + inc_valid=false
        disk_cont_toks, disk_cont_timings, _ = complete_full(
            port, cont_prompt, n_predict=20, temperature=0.0, cache_prompt=True
        )
        assert disk_cont_timings.get("cache_n", 0) >= len(p_base_toks), disk_cont_timings
        assert disk_cont_toks == base_cont_toks, (
            f"[{label}:disk] token mismatch after 0044+0094 disk restore:\n  ref={base_cont_toks}\n  got={disk_cont_toks}"
        )
        assert disk_cont_timings.get("draft_n", 0) == base_cont_timings.get("draft_n", 0), (
            f"[{label}:disk] MTP draft_n mismatch: {disk_cont_timings} vs {base_cont_timings}"
        )
        assert disk_cont_timings.get("draft_n_accepted", 0) == base_cont_timings.get("draft_n_accepted", 0), (
            f"[{label}:disk] MTP draft_n_accepted mismatch: {disk_cont_timings} vs {base_cont_timings}"
        )

        # Bit-exact next-token logprob/logit parity after disk restore
        disk_lp_toks, _, disk_lp_res = complete_full(
            port, base_lp_prompt, n_predict=4, temperature=0.0, cache_prompt=True, n_probs=8, post_sampling_probs=False
        )
        assert disk_lp_toks == base_lp_toks, f"[{label}:disk] lp token mismatch"
        assert_probs_match(disk_lp_res, "disk")

        # Non-kpool-aligned prefix after disk restore (tests compact_raw_valid_from + rewind safety)
        disk_mid_toks, _, _ = complete_full(port, mid_prompt, n_predict=16, temperature=0.0, cache_prompt=True)
        assert disk_mid_toks == mid_ref_toks, (
            f"[{label}:disk] mid-pool prefix mismatch after disk restore:\n  ref={mid_ref_toks}\n  got={disk_mid_toks}"
        )

    disk_log_txt = disk_log.read_text(errors="replace")
    assert "prompt-cache: saved incremental" in disk_log_txt, f"[{label}:disk] missing saved incremental log"
    assert "prompt-cache: loaded incremental" in disk_log_txt, f"[{label}:disk] missing loaded incremental log"
    assert not list(disk_dir.glob("*.part")), f"[{label}:disk] leftover .part files"
    print(
        f"  [PASS] qwen4exp+MTP:{label} 0044 PARK_IDX + 0094 _dft.seq disk round-trip: "
        f"idx={idx_files[0].name}, dft={dft_files[0].name}, cache_n={disk_cont_timings.get('cache_n')}, "
        f"draft_n={disk_cont_timings.get('draft_n')}, accepted={disk_cont_timings.get('draft_n_accepted')}, "
        f"logits+tokens+mid-pool-trim bit-exact"
    )


def check_qwen4_system_cache(label, server_bin, fixture, out, extra_args, env, with_mtp=True):
    """Distinguish a persisted system prefix from a longer, explicitly restored compact slot."""
    tag = f"q4_sys_{label}_{'mtp' if with_mtp else 'plain'}"
    cache = out / tag
    cache.mkdir()
    slots = cache / "slots"
    slots.mkdir()
    # The tiny fixture has a 512-token window. Exercise the same boundary at a smaller scale.
    rt_env = dict(env, LLAMA_SYS_CKPT_MIN="64", LLAMA_STREAM_ROWS="1", LLAMA_STREAM_TOK_EMBD="1")
    flags = ["--jinja", "--chat-template", "chatml", "--slot-save-path", str(slots),
             "--sys-cache-dir", str(cache), "--sys-cache-anchors", "0"]
    if with_mtp:
        flags += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    system = "alpha beta gamma delta " * 7
    restored = re.compile(r"system cache: restored (\d+) tokens of system/tools prefix")

    def start(stack, name):
        (port,) = free_ports(1)
        log = out / f"{tag}_{name}.log"
        cmd = common_server_args(server_bin, fixture, port, slots=2) + extra_args + flags
        proc = spawn(stack, cmd, log, rt_env)
        wait_ready(proc, port, http=True)
        return port, log

    def chat(port, user, slot, prefix=system):
        result = post_json(port, "/v1/chat/completions", {
            "id_slot": slot, "cache_prompt": True, "temperature": 0.0, "seed": 42,
            "ignore_eos": True, "max_tokens": 12,
            "messages": [{"role": "system", "content": prefix}, {"role": "user", "content": user}],
        })
        assert result["choices"], result
        return result

    with ExitStack() as stack:
        port, log = start(stack, "seed")
        reference = chat(port, "beta", 0)
        assert not restored.search(log.read_text(errors="replace"))
        assert list(cache.glob("*.seq")), log
        if with_mtp:
            assert list(cache.glob("*.spec")), log
        saved = post_json(port, "/slots/0?action=save", {"filename": "compact.bin"})
        assert saved["n_saved"] > 0
        assert b"1KPC" in (slots / "compact.bin").read_bytes()
        post_json(port, "/slots/0?action=erase", {})
        complete_full(port, "unrelated noise " * 3, n_predict=8)
        result = post_json(port, "/slots/0?action=restore", {"filename": "compact.bin"})
        assert result["n_restored"] == saved["n_saved"], (result, saved)
        assert result["n_read"] == saved["n_written"], (result, saved)
        # Append to the exact saved IDs. Decoding the generated bytes as text can
        # change token boundaries on an untrained model. The slot starts with
        # three file fields, then the packed server_tokens vector header.
        data = (slots / "compact.bin").read_bytes()
        marker, version, n_ids = struct.unpack_from("<iII", data, 12)
        assert (marker, version, n_ids) == (-1, 1, saved["n_saved"])
        ids = list(struct.unpack_from(f"<{n_ids}i", data, 24))
        extended = ids + ids[10:18]
        continuation, timings, _ = complete_full(port, extended, n_predict=8, temperature=0.0)
        assert timings["cache_n"] == saved["n_saved"], timings
        assert not restored.search(log.read_text(errors="replace")), log
        post_json(port, "/slots/0?action=restore", {"filename": "compact.bin"})
        # Editing the user suffix can force a rewind inside a compact pool.
        shared = chat(port, "beta extended", 0)
        fallback = restored.search(log.read_text(errors="replace"))
        assert fallback, log

    with ExitStack() as stack:
        port, log = start(stack, "restart")
        # No live slot or automatic disk cache survives. The user suffix differs.
        hit = chat(port, "beta extended", 1)
        match = restored.search(log.read_text(errors="replace"))
        assert match, log
        count = int(match.group(1))
        assert 0 < count < result["n_restored"]
        assert int(fallback.group(1)) == count
        assert shared["timings"]["cache_n"] == count, shared["timings"]
        assert hit["timings"]["cache_n"] == count, hit["timings"]
        assert hit["choices"][0]["message"] == shared["choices"][0]["message"]
        if with_mtp:
            assert hit["timings"]["draft_n"] > 0
        chat(port, "alpha", 0, "different " * 16)
        assert len(restored.findall(log.read_text(errors="replace"))) == 1, log

    # A missing sidecar or interrupted write must never restore a partial snapshot.
    for path in cache.glob("*.spec" if with_mtp else "*.seq"):
        path.unlink()
    with ExitStack() as stack:
        port, log = start(stack, "incomplete")
        cold = chat(port, "beta", 0)
        assert not restored.search(log.read_text(errors="replace")), log
        control, _, _ = complete_full(port, extended, n_predict=8, temperature=0.0, cache_prompt=False)
        assert continuation == control, (continuation, control)
        assert cold["choices"][0]["message"] == reference["choices"][0]["message"]
    print(f"  [PASS] {tag}: n_saved={saved['n_saved']}, n_restored={result['n_restored']}, "
          f"n_read={result['n_read']}, system prefix={count}, longer slot={timings['cache_n']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build/fleet-host")
    parser.add_argument("--vk-build", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "build/test-mtp-moe")
    args = parser.parse_args()

    shutil.rmtree(args.output, ignore_errors=True)
    args.output.mkdir(parents=True, exist_ok=True)

    q35_gguf = make_qwen35_mtp_fixture(args.output / "tiny-qwen35-mtp.gguf")
    q4_gguf = make_qwen4exp_mtp_moe_fixture(args.output / "tiny-qwen4exp-mtp-moe.gguf")
    print(f"Generated fixtures: {q35_gguf} ({q35_gguf.stat().st_size} B), {q4_gguf} ({q4_gguf.stat().st_size} B)")

    cpu_env = dict(os.environ, GGML_RPC_NO_RDMA="1", GGML_RPC_NO_COMM="1", CUDA_VISIBLE_DEVICES="-1")
    cpu_srv = args.build / "bin/llama-server"
    assert cpu_srv.is_file(), f"Missing {cpu_srv}"

    check_qwen35_mtp_suite("cpu", cpu_srv, q35_gguf, args.output, ["--device", "none", "--gpu-layers", "0"], cpu_env)
    check_mtp_backend_sampling_verify(args.build, q35_gguf, args.output, cpu_env)
    check_qwen4exp_suite("cpu", cpu_srv, q4_gguf, args.output, ["--device", "none", "--gpu-layers", "0", "--no-repack"], cpu_env, use_moe_stream=False)
    check_qwen4exp_mtp_roundtrip("cpu", cpu_srv, q4_gguf, args.output, ["--device", "none", "--gpu-layers", "0", "--no-repack"], cpu_env, use_moe_stream=False)

    chat_gguf = make_qwen4exp_mtp_moe_fixture(
        args.output / "tiny-qwen4exp-chat.gguf", markers=("<|im_start|>", "<|im_end|>"))
    for with_mtp in (False, True):
        check_qwen4_system_cache("cpu", cpu_srv, chat_gguf, args.output,
                                 ["--device", "none", "--gpu-layers", "0", "--no-repack"], cpu_env, with_mtp)

    if args.vk_build is not None:
        vk_srv = args.vk_build / "bin/llama-server"
        assert vk_srv.is_file(), f"Missing {vk_srv}"
        vk_env = dict(
            cpu_env,
            VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/lvp_icd.json",
            GGML_VK_VISIBLE_DEVICES="0",
        )
        check_qwen35_mtp_suite("vk", vk_srv, q35_gguf, args.output, ["-ngl", "999", "--device", "Vulkan0"], vk_env)
        check_qwen4exp_suite("vk", vk_srv, q4_gguf, args.output, ["-ngl", "999", "--device", "Vulkan0"], vk_env, use_moe_stream=True)
        check_qwen4exp_mtp_roundtrip("vk", vk_srv, q4_gguf, args.output, ["-ngl", "999", "--device", "Vulkan0"], vk_env, use_moe_stream=True)

        check_qwen4_system_cache("vk", vk_srv, chat_gguf, args.output,
                                 ["-ngl", "999", "--device", "Vulkan0", "--moe-stream", "--moe-cache-mib", "6",
                                  "--ubatch-size", "8"], vk_env)

    print("\nALL_MTP_MOE_ENHANCEMENT_TESTS_PASSED")


if __name__ == "__main__":
    main()
