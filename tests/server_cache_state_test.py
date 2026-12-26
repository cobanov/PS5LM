#!/usr/bin/env python3
"""A prompt's state computed with a LoRA adapter on, or changed by an intervention
(patches/0009), must not answer a later request of the plain model, and the other way
round: neither from the slot nor from the system prompt cache (--sys-cache-dir). Nor may
that cache answer for another model of the same shape, or the disk cache (--cache-disk) for
a new version of the model under the old name.

Run after scripts/build-fleet-host.sh. The model is an untrained hybrid fixture, so
the probabilities of the first tokens are compared, not the words.
"""
from contextlib import ExitStack
from pathlib import Path
import argparse
import json
import os
import random
import shutil
import urllib.request

from fleet_rpc_smoke import free_ports, spawn, wait_ready
from server_disk_cache_incremental_test import TinyGGUFWriter, _rand_f32, make_qwen35_fixture

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (
    "{%- for m in messages -%}<{{ m.role }}>{{ m.content }}{%- endfor -%}"
    "{%- if add_generation_prompt -%}<assistant>{%- endif -%}"
)
MESSAGES = [{"role": "system", "content": "answer in one word and never in two " * 6},
            {"role": "user", "content": "name a colour that is not red or blue"}]
LORA_ON, LORA_OFF = {"lora": [{"id": 0, "scale": 1.0}]}, {"lora": [{"id": 0, "scale": 0.0}]}
OTHER_CHAT = [{"role": "user", "content": "which bird sings at night in the trees " * 6}]
CHANGED = {"introspect": {"interventions": [{"tensor": "ffn_out", "op": "scale", "value": 40.0}]}}


def make_lora(path):
    """An adapter on the first block of make_qwen35_fixture's model: the second block's state
    then depends on it, and the answer on that state more than on the adapter itself."""
    rng, rank = random.Random(7), 4
    w = TinyGGUFWriter("qwen35", "PS5LM tiny adapter")
    w.add_str("general.type", "adapter")
    w.add_str("adapter.type", "lora")
    w.add_f32("adapter.lora.alpha", float(rank))
    w.add_tensor_f32("blk.0.ffn_down.weight.lora_a", (64, rank), _rand_f32(rng, 64 * rank, 0.5))
    w.add_tensor_f32("blk.0.ffn_down.weight.lora_b", (rank, 32), _rand_f32(rng, rank * 32, 0.5))
    return w.write(path)


def ask(port, extra, messages=MESSAGES):
    """The first tokens with their probabilities, and how many prompt tokens came from a cache."""
    body = {"messages": messages, "max_tokens": 4, "temperature": 0, "logprobs": True, "top_logprobs": 5, **extra}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.load(response)
    logprobs = (body["choices"][0].get("logprobs") or {}).get("content") or []
    return [(t["token"], round(t["logprob"], 4)) for t in logprobs], body["timings"]["cache_n"]


def same(a, b):
    return len(a) == len(b) > 0 and all(x[0] == y[0] and abs(x[1] - y[1]) < 0.005 for x, y in zip(a, b))


def run(build, output):
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    model, lora = make_qwen35_fixture(output / "tiny-qwen35.gguf"), make_lora(output / "tiny-lora.gguf")
    tuned = make_qwen35_fixture(output / "tuned-qwen35.gguf", seed=5)  # the same metadata, other weights
    template = output / "roles.jinja"
    template.write_text(TEMPLATE)
    server = build / "bin/llama-server"
    if not server.is_file():
        raise FileNotFoundError(f"{server}; first run scripts/build-fleet-host.sh")
    env = dict(os.environ, LLAMA_SYS_CKPT_MIN="16", LLAMA_INTROSPECT="1")
    runs = 0

    def serve(requests, cache=None, model=model, disk=None, adapter=True):
        """The answers of one server, started for them, to `requests` in turn."""
        nonlocal runs
        runs += 1
        (port,) = free_ports(1)
        command = [str(server), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
                   "--ctx-size", "1024", "--parallel", "1", "--threads", "2", "--device", "none",
                   "--gpu-layers", "0", "--fit", "off", "--no-warmup", "--jinja",
                   "--chat-template-file", str(template), "--batch-size", "64", "--ubatch-size", "64"]
        if adapter:
            command += ["--lora", str(lora)]
        if cache:
            command += ["--sys-cache-dir", str(output / cache)]
        if disk:
            command += ["--cache-disk", str(output / disk), "--cache-disk-mib", "256", "--cache-ram", "0"]
        with ExitStack() as stack:
            wait_ready(spawn(stack, command, output / f"server-{runs}.log", env), port, http=True)
            answers = [ask(port, r) for r in requests]
            if disk:
                ask(port, {}, OTHER_CHAT)  # sends the first chat to the disk
            return answers

    ((plain, _),), ((adapted, _),) = serve([LORA_OFF]), serve([LORA_ON])
    assert plain and not same(plain, adapted), f"the adapter changes nothing: {plain}"
    failed = []

    def check(what, got, want, cached=False):
        answer, cache_n = got
        if not same(answer, want) or (cached and cache_n == 0):
            failed.append(f"{what}: {answer} with {cache_n} cached tokens, want {want}")

    serve([LORA_OFF], "plain")
    check("the plain model's own prefix", serve([LORA_OFF], "plain")[0], plain, cached=True)
    check("adapter on, a prefix saved without it", serve([LORA_ON], "plain")[0], adapted)
    ((other, _),) = serve([LORA_OFF], model=tuned)
    assert not same(plain, other), f"the two models answer alike: {plain}"
    check("another model, a prefix saved by the first", serve([LORA_OFF], "plain", tuned)[0], other)
    check("the first model again", serve([LORA_OFF], "plain")[0], plain, cached=True)
    serve([LORA_ON], "adapted")
    check("adapter off, a prefix saved with it", serve([LORA_OFF], "adapted")[0], plain)
    check("after an intervention, the same slot", serve([{**LORA_OFF, **CHANGED}, LORA_OFF], "changed")[1], plain)
    serve([{**LORA_OFF, **CHANGED}], "changed-2")
    check("after an intervention, a new server", serve([LORA_OFF], "changed-2")[0], plain)

    # A real model's first 64 KiB are all tokenizer; here a long text stands in for it.
    long = "x" * 70000
    old = make_qwen35_fixture(output / "old.gguf", seed=1, description=long)
    new = make_qwen35_fixture(output / "new.gguf", seed=2, description=long)
    ((old_answer, _),), ((new_answer, _),) = serve([{}], model=old, adapter=False), serve([{}], model=new, adapter=False)
    assert not same(old_answer, new_answer) and old.stat().st_size == new.stat().st_size
    replaced = output / "replaced.gguf"

    def serve_disk():
        return serve([{}], model=replaced, disk="disk", adapter=False)[0]

    shutil.copyfile(old, replaced)
    serve_disk()
    (output / "disk/ps5lm_model.id").unlink(missing_ok=True)  # entries of a version that had no such file
    check("the disk cache, the same file", serve_disk(), old_answer, cached=True)
    check("the same once more", serve_disk(), old_answer, cached=True)
    shutil.copyfile(new, replaced)
    check("the disk cache, a new file under the same name", serve_disk(), new_answer)
    check("the new file again", serve_disk(), new_answer, cached=True)
    assert not failed, "\n".join(failed)
    print("server cache state: adapters, interventions and other models stay out of a model's answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=ROOT / "build/fleet-host")
    parser.add_argument("--output", type=Path, default=ROOT / "build/server-cache-state")
    args = parser.parse_args()
    run(args.build.resolve(), args.output.resolve())
