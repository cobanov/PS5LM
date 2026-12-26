#!/usr/bin/env python3
"""
Full-context incremental fill + depth-scaling + Needle-in-a-Haystack harness for PS5LM.
Uses exact token-ID prompts + return_tokens=True on /completion in Qwen3 ChatML format
(with empty <think> block) for 100.00% monotonic prefix reuse even with -ctxcp 0 on
hybrid GatedDeltaNet + Full-Attention models.
"""
import argparse, ftplib, io, json, os, socket, sys, time, urllib.request

PS5 = os.environ.get("PS5_HOST", "")
FTP_PORT = int(os.environ.get("PS5_FTP_PORT", "2121"))
PAYLOAD_PORT = int(os.environ.get("PS5_PAYLOAD_PORT", "9021"))
API = f"http://{PS5}:8081"
LAUNCH_ELF = os.environ.get("PS5_LAUNCH_ELF", "")
MODEL = os.environ.get("PS5_MODEL", "/app0/models/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf")

TOPICS = [
    ("Distributed Consensus & Raft",
     "replicated state machines, leader election timers, log compaction snapshots, Raft term monotonicity, "
     "Paxos acceptor quorums, Byzantine fault tolerance, linearizable reads via ReadIndex, network partition "
     "recovery, commit index advancement, and fsync write-ahead log durability across NVMe SSD clusters"),
    ("Modern GPU Microarchitecture",
     "RDNA2 compute units, wave32 SIMT scheduling, infinity cache hit rates, GDDR6 unified memory controllers, "
     "async compute queues, matrix register file banking, FlashAttention tiled softmax accumulation, warp-level "
     "reductions, shared LDS bank conflict avoidance, and Vulkan descriptor set binding latency"),
    ("Compiler Optimization & LLVM",
     "static single assignment form, dominator tree construction, loop invariant code motion, polyhedral loop "
     "tiling, register allocation via graph coloring, scalar replacement of aggregates, vectorization legality "
     "checks, profile-guided branch layout, link-time inlining heuristics, and instruction scheduling"),
    ("Storage & NVMe Internals",
     "PCIe Gen4 lane arbitration, NVMe submission and completion queues, scatter-gather list descriptors, "
     "flash translation layer wear leveling, SLC write cache exhaustion, 4 KiB page alignment, hardware DMA "
     "ring buffers, command coalescing, read disturb mitigation, and direct-to-VRAM asynchronous I/O"),
    ("Cryptography & Zero-Knowledge Proofs",
     "elliptic curve pairings, Poseidon hash arithmetization, KZG polynomial commitments, PlonK permutation "
     "arguments, Fiat-Shamir transcript hashing, Montgomery modular multiplication, constant-time scalar "
     "ladders, post-quantum lattice key encapsulation, and Merkle inclusion verification"),
    ("Networking & Kernel Bypass",
     "RDMA verbs, DPDK poll-mode drivers, io_uring registered fixed buffers, TCP BBR congestion control, "
     "QUIC connection migration, RSS receive side scaling, zero-copy splice pipelines, eBPF XDP packet "
     "filtering, tail-latency hedging, and pacing wheel timer accuracy"),
    ("Database Internals & LSM Trees",
     "write-ahead logging, MVCC snapshot isolation, B+ tree latch crabbing, leveled LSM compaction, Bloom "
     "filter false-positive rates, zone maps, vectorized columnar execution, SIMD predicate pushdown, "
     "buffer pool clock-sweep eviction, and adaptive radix index lookups"),
    ("Astrophysics & Orbital Mechanics",
     "Keplerian orbital perturbations, Lagrange point halo stability, gravitational wave interferometry, "
     "accretion disk magnetohydrodynamics, exoplanet transit spectroscopy, cosmic microwave background "
     "anisotropy, dark matter halo profiles, pulsar timing arrays, and relativistic frame dragging"),
    ("Molecular Biology & Protein Folding",
     "alpha-helix hydrogen bonding, beta-sheet antiparallel packing, cryo-electron microscopy density maps, "
     "allosteric enzyme regulation, CRISPR-Cas9 guide RNA specificity, mRNA ribosome translation kinetics, "
     "chaperone-assisted folding pathways, disulfide bridge stabilization, and transmembrane ion channels"),
    ("Operating Systems & Virtual Memory",
     "multi-level radix page tables, TLB shootdown IPIs, hugepage promotion, copy-on-write fork faults, "
     "completely fair scheduler vruntime trees, lock-free RCU grace periods, slab allocator magazine caches, "
     "NUMA-aware page placement, direct memory pools, and interrupt coalescing"),
]

CODENAMES = [
    "ORION-4821", "COBALT-7741", "ZENITH-3194", "VALKYRIE-6052",
    "MERIDIAN-9183", "SOLSTICE-2467", "HYPERION-8305", "QUARTZ-5519",
    "TEMPEST-1940", "POLARIS-6728", "TITAN-4093", "ECLIPSE-8864",
    "NEXUS-3572", "AETHER-7216", "VORTEX-5908", "CYGNUS-1635",
    "HELIOS-9450", "STRATOS-2817", "AURORA-6349", "KRONOS-4176",
]

def ftp_put(path, text):
    with ftplib.FTP() as f:
        f.connect(PS5, FTP_PORT, timeout=15)
        f.login()
        f.storbinary(f"STOR {path}", io.BytesIO(text.encode("utf-8")))

def ftp_del(path):
    with ftplib.FTP() as f:
        f.connect(PS5, FTP_PORT, timeout=15)
        f.login()
        try: f.delete(path)
        except Exception: pass

def ftp_get(path):
    buf = io.BytesIO()
    with ftplib.FTP() as f:
        f.connect(PS5, FTP_PORT, timeout=15)
        f.login()
        f.retrbinary(f"RETR {path}", buf.write)
    return buf.getvalue().decode("utf-8", errors="replace")

def send_payload(path):
    with open(path, "rb") as f:
        data = f.read()
    with socket.create_connection((PS5, PAYLOAD_PORT), timeout=10) as s:
        s.sendall(data)

def stop_app():
    try: ftp_put("/data/PS5LM/quit", "1\n")
    except Exception: pass
    for _ in range(30):
        try:
            urllib.request.urlopen(f"{API}/health", timeout=1)
            time.sleep(0.5)
        except Exception:
            break
    time.sleep(2.5)

def wait_ready(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = urllib.request.urlopen(f"{API}/health", timeout=2)
            if r.status == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(1.0)
    return None

HEADERS = {"Content-Type": "application/json"}
if os.environ.get("PS5LM_API_KEY"):  # the key in the app's Settings, when one is set
    HEADERS["Authorization"] = "Bearer " + os.environ["PS5LM_API_KEY"]


def post_json(endpoint, payload, timeout=3600):
    req = urllib.request.Request(
        f"{API}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers=HEADERS,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def tokenize(text, add_special=False, parse_special=True):
    res = post_json("/tokenize", {
        "content": text,
        "add_special": add_special,
        "parse_special": parse_special,
    }, timeout=60)
    return res["tokens"]

def build_chunk_text(chunk_idx, target_chars, needle_code):
    """Build rich, non-repetitive technical archive prose with one embedded passkey needle at ~30%."""
    parts = [f"=== ARCHIVE VOLUME {chunk_idx:02d} ===\n"]
    needle_line = (
        f"[ARCHIVE-RECORD-{chunk_idx:02d}: secret_codename={needle_code}, "
        f"clearance_sector=SEC-{chunk_idx:02d}X, verified=TRUE]\n"
    )
    inserted_needle = False
    para = 0
    while sum(len(p) for p in parts) < target_chars:
        t_idx = (chunk_idx * 3 + para) % len(TOPICS)
        title, keywords = TOPICS[t_idx]
        seed_val = ((chunk_idx + 1) * 1315423911 + para * 2654435761) & 0xFFFFFF
        lat_ms = 0.4 + ((seed_val % 97) * 0.13)
        bw_gb = 12.5 + ((seed_val >> 7) % 83) * 0.45
        eff = 61.2 + ((seed_val >> 13) % 37) * 0.95
        block = (
            f"Note {chunk_idx:02d}.{para:03d} [{title}]: Engineering audit #{seed_val:06x} examined "
            f"{keywords}. Empirical telemetry at revision r{chunk_idx}.{para} recorded median stage "
            f"latency of {lat_ms:.2f} ms, sustained transfer bandwidth of {bw_gb:.1f} GB/s, and "
            f"pipeline utilization of {eff:.1f}%. Cross-checking variance across batch sizes revealed "
            f"that keeping hardware queues saturated while avoiding cache-line thrashing prevented "
            f"tail-latency spikes during heavy multi-stage workloads.\n"
        )
        parts.append(block)
        if not inserted_needle and sum(len(p) for p in parts) >= target_chars // 3:
            parts.append(needle_line)
            inserted_needle = True
        para += 1
    if not inserted_needle:
        parts.append(needle_line)
    return "".join(parts)

def build_exact_chunk_tokens(chunk_idx, target_tokens, needle_code):
    """Generate a chunk tokenized to exact target_tokens (needle safely in first ~35%)."""
    est_chars = int(target_tokens * 4.4)
    text = build_chunk_text(chunk_idx, est_chars, needle_code)
    toks = tokenize(text, add_special=False, parse_special=False)
    while len(toks) < target_tokens:
        extra = build_chunk_text(chunk_idx, int((target_tokens - len(toks)) * 4.8) + 1024, needle_code)
        extra = "\n".join(l for l in extra.splitlines() if "ARCHIVE-RECORD-" not in l) + "\n"
        toks.extend(tokenize(extra, add_special=False, parse_special=False))
    return toks[:target_tokens]

def get_ps5_mem_line():
    try:
        lines = ftp_get("/data/PS5LM/app.log").splitlines()
        for l in reversed(lines):
            if "pool free" in l:
                return l.strip()
    except Exception:
        pass
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True, help="Context size (131072 or 262144)")
    ap.add_argument("--cache-mib", type=int, required=True, help="MoE cache size in MiB")
    ap.add_argument("--ub", type=int, default=256, help="Micro-batch size (-ub)")
    ap.add_argument("--chunk-tokens", type=int, default=16384, help="Tokens per incremental fill chunk")
    ap.add_argument("--gen-tokens", type=int, default=128, help="Decode tokens per depth checkpoint")
    ap.add_argument("--final-gen", type=int, default=256, help="Decode tokens at max context")
    ap.add_argument("--output", type=str, required=True, help="JSON results path")
    ap.add_argument("--host", type=str, default="", help="PS5 IP/hostname (or set PS5_HOST)")
    ap.add_argument("--model", type=str, default="", help="Model path on PS5 (or set PS5_MODEL)")
    ap.add_argument("--launch-elf", type=str, default="", help="Optional launcher ELF to send over port 9021 (or set PS5_LAUNCH_ELF)")
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VAL env overrides")
    args = ap.parse_args()
    global PS5, API, LAUNCH_ELF, MODEL
    if args.host:
        PS5 = args.host
        API = f"http://{PS5}:8081"
    if not PS5:
        sys.exit("bench-longctx: pass --host or set PS5_HOST")
    if args.model:
        MODEL = args.model
    if args.launch_elf:
        LAUNCH_ELF = args.launch_elf
    if not LAUNCH_ELF:
        sys.exit("bench-longctx: pass --launch-elf or set PS5_LAUNCH_ELF")

    print(f"=== LONG-CONTEXT BENCHMARK: n_ctx={args.ctx}, cache={args.cache_mib} MiB, ub={args.ub} ===", flush=True)
    stop_app()
    ftp_del("/data/PS5LM/quit")
    env_lines = ["PS5LM_SCREEN=off"] + args.extra_env
    ftp_put("/data/PS5LM/env.txt", "\n".join(env_lines) + "\n")
    cli = [
        "-m", MODEL, "--host", "0.0.0.0", "--port", "8081",
        "--moe-stream", "--moe-cache-mib", str(args.cache_mib),
        "-np", "1", "-c", str(args.ctx),
        "-b", str(args.ub), "-ub", str(args.ub),
        "-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on", "-ctxcp", "0",
        "--temp", "0", "--seed", "42",
    ]
    ftp_put("/data/PS5LM/app-args.txt", "\n".join(cli) + "\n")
    send_payload(LAUNCH_ELF)
    boot_s = wait_ready(120)
    if boot_s is None:
        print("FATAL: PS5LM failed to boot!", flush=True)
        for l in ftp_get("/data/PS5LM/app.log").splitlines()[-25:]:
            print("  APP:", l, flush=True)
        sys.exit(1)

    mem_ready = get_ps5_mem_line()
    print(f"Booted in {boot_s:.1f}s | {mem_ready}", flush=True)

    target_fill = args.ctx - args.final_gen - 256
    all_tokens = []
    needles = {}
    records = []

    sys_hdr = (
        "<|im_start|>system\n"
        "You are an archival engineering analyst reading a sequential multi-volume technical archive. "
        "Each volume contains an [ARCHIVE-RECORD-XX: secret_codename=..., clearance_sector=..., verified=TRUE] entry. "
        "Answer each checkpoint concisely, always citing exact secret_codename strings verbatim.<|im_end|>\n"
    )
    all_tokens.extend(tokenize(sys_hdr, add_special=False, parse_special=True))
    im_end_toks = tokenize("<|im_end|>\n", add_special=False, parse_special=True)
    user_open_toks = tokenize("<|im_start|>user\n", add_special=False, parse_special=True)

    chunk_idx = 0
    while len(all_tokens) < target_fill:
        chunk_idx += 1
        remaining = target_fill - len(all_tokens)
        is_final = remaining <= args.chunk_tokens + 2048
        code = CODENAMES[(chunk_idx - 1) % len(CODENAMES)]
        needles[chunk_idx] = code

        if is_final:
            early_i = 1
            mid_i = max(1, chunk_idx // 2)
            late_i = chunk_idx
            q_text = (
                f"\nFINAL FULL-CONTEXT CHECKPOINT:\n"
                f"1. State the exact secret_codename from ARCHIVE-RECORD-{early_i:02d}.\n"
                f"2. State the exact secret_codename from ARCHIVE-RECORD-{mid_i:02d}.\n"
                f"3. State the exact secret_codename from ARCHIVE-RECORD-{late_i:02d}.\n"
                f"4. Write a concise 150-word technical synthesis of the systems themes across Volumes 01..{chunk_idx:02d}."
                f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            q_toks = tokenize(q_text, add_special=False, parse_special=True)
            chunk_budget = max(512, remaining - len(user_open_toks) - len(q_toks))
            n_gen = args.final_gen
        else:
            q_text = (
                f"\nCheckpoint {chunk_idx:02d}: State the exact secret_codename from ARCHIVE-RECORD-{chunk_idx:02d} "
                f"and write a detailed one-paragraph technical summary of Volume {chunk_idx:02d}."
                f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            )
            q_toks = tokenize(q_text, add_special=False, parse_special=True)
            chunk_budget = max(
                512,
                min(args.chunk_tokens, remaining) - len(user_open_toks) - len(q_toks) - args.gen_tokens - len(im_end_toks),
            )
            n_gen = args.gen_tokens

        c_toks = build_exact_chunk_tokens(chunk_idx, chunk_budget, code)
        all_tokens.extend(user_open_toks)
        all_tokens.extend(c_toks)
        all_tokens.extend(q_toks)

        t0 = time.time()
        res = post_json("/completion", {
            "prompt": all_tokens,
            "n_predict": n_gen,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": True,
            "return_tokens": True,
            "ignore_eos": True,
            "stop": [],
        }, timeout=3600)
        wall_s = time.time() - t0
        tm = res.get("timings", {})
        gen_toks = res.get("tokens", [])
        reply = res.get("content", "")

        # Append exact generated tokens + turn terminator for 100% monotonic prefix reuse
        all_tokens.extend(gen_toks)
        if not is_final:
            all_tokens.extend(im_end_toks)

        if is_final:
            hits = {
                f"early({early_i:02d})": needles[early_i] in reply,
                f"mid({mid_i:02d})": needles[mid_i] in reply,
                f"late({late_i:02d})": needles[late_i] in reply,
            }
        else:
            hits = {f"cur({chunk_idx:02d})": code in reply}

        rec = {
            "step": chunk_idx,
            "is_final": is_final,
            "ctx_tokens_end": len(all_tokens),
            "ctx_pct": round(100.0 * len(all_tokens) / args.ctx, 2),
            "cache_n": tm.get("cache_n", 0),
            "prompt_n": tm.get("prompt_n", 0),
            "prompt_ms": round(tm.get("prompt_ms", 0.0), 1),
            "pp_tps": round(tm.get("prompt_per_second", 0.0), 2),
            "predicted_n": tm.get("predicted_n", 0),
            "predicted_ms": round(tm.get("predicted_ms", 0.0), 1),
            "tg_tps": round(tm.get("predicted_per_second", 0.0), 2),
            "wall_s": round(wall_s, 2),
            "needle_hits": hits,
            "reply_preview": reply[:320],
        }
        records.append(rec)
        print(
            f"Step {chunk_idx:02d} {'[FINAL]' if is_final else '       '} | "
            f"ctx={rec['ctx_tokens_end']:7d}/{args.ctx} ({rec['ctx_pct']:5.1f}%) | "
            f"cache={rec['cache_n']:7d} pp={rec['prompt_n']:5d} @ {rec['pp_tps']:5.2f} t/s ({rec['prompt_ms']/1000:5.1f}s) | "
            f"tg={rec['predicted_n']:3d} @ {rec['tg_tps']:5.2f} t/s | needles={hits}",
            flush=True,
        )
        with open(args.output, "w") as fp:
            json.dump({
                "ctx": args.ctx, "cache_mib": args.cache_mib, "ub": args.ub,
                "boot_s": round(boot_s, 2), "mem_ready": mem_ready,
                "needles": needles, "steps": records,
            }, fp, indent=2)
        if is_final:
            break

    mem_end = get_ps5_mem_line()
    stop_app()
    log = ftp_get("/data/PS5LM/llama.log")
    apr_lines = [l.strip() for l in log.splitlines() if "PS5 APR" in l]
    prof_lines = [l.strip() for l in log.splitlines() if "llama_moe_cache: profile" in l]
    print("\n=== FINAL SUMMARY ===", flush=True)
    print(f"End mem: {mem_end}", flush=True)
    for l in apr_lines:
        print(" ", l, flush=True)
    for l in prof_lines[-4:]:
        print(" ", l, flush=True)
    with open(args.output, "w") as fp:
        json.dump({
            "ctx": args.ctx, "cache_mib": args.cache_mib, "ub": args.ub,
            "boot_s": round(boot_s, 2), "mem_ready": mem_ready, "mem_end": mem_end,
            "apr_lines": apr_lines, "prof_lines": prof_lines[-6:],
            "needles": needles, "steps": records,
        }, fp, indent=2)
    print(f"Saved full results -> {args.output}", flush=True)

if __name__ == "__main__":
    main()
