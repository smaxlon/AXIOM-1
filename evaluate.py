"""Reproduce the frozen AXIOM-1 holdout benchmark without training."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.nn.functional import cross_entropy

from batching import IGNORE_INDEX, make_batch
from dataset import read_verified_dataset
from model import AxiomTransformer, ModelConfig
from serve_training import read_events
from tokenizer import Tokenizer
from train import assess, audit_loss_mask, greedy_generate


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/seed42"
CHECKPOINT = RUN / "best.pt"
MODEL_KEYS = ("untrained", "trained")
HOLDOUTS = ("test_id", "test_ood")
BATCH = 64
THREADS = 1
WARMUP = 10


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_carries(left: int, right: int) -> int:
    carry = total = 0
    while left or right:
        left, a = divmod(left, 10)
        right, b = divmod(right, 10)
        carry = (a + b + carry) // 10
        total += carry
    return total


def describe(row, tokenizer):
    left, right = row["prompt"][:-1].split("+")
    return {
        **row, "operands": f"{len(left)}+{len(right)}",
        "answer_digits": len(row["answer"]), "carries": count_carries(int(left), int(right)),
        "prompt_tokens": len(tokenizer.encode(row["prompt"], end=False)),
    }


def classify(result):
    if result["outcome"] != "wrong_sum":
        return result["outcome"]
    generated, target = result["generated"], result["answer"]
    if len(generated) != len(target):
        return "wrong_length"
    difference = abs(int(generated) - int(target))
    if difference in (1, 10, 100, 1000):
        return f"delta_{difference}"
    return "other_wrong_sum"


def position_exposure(rows, tokenizer, context_size):
    inputs, targets = [0] * context_size, [0] * context_size
    for row in rows:
        prompt = len(tokenizer.encode(row["prompt"], end=False))
        end = prompt + len(row["answer"])
        for index in range(end):
            inputs[index] += 1
        for index in range(prompt - 1, end):
            targets[index] += 1
    return inputs, targets


def position_audit(initial, trained, checkpoint, train_rows, tokenizer):
    named = list(trained.named_parameters())
    position_name = "position_embedding.weight"
    index = [name for name, _ in named].index(position_name)
    group, = checkpoint["optimizer"]["param_groups"]
    moment = checkpoint["optimizer"]["state"][group["params"][index]]
    actual = trained.position_embedding.weight
    start = initial.position_embedding.weight
    decay_only = start.clone()
    steps = [e for e in read_events(RUN) if e["kind"] == "step" and e["step"] <= checkpoint["step"]]
    if [e["step"] for e in steps] != list(range(1, checkpoint["step"] + 1)):
        raise ValueError("Incomplete optimizer-step history for decay comparison")
    for step in steps:
        decay_only.mul_(1 - step["lr"] * group["weight_decay"])
    inputs, targets = position_exposure(train_rows, tokenizer, trained.config.context_size)
    return [{
        "position": pos, "train_inputs": inputs[pos], "train_targets": targets[pos],
        "drift_l2": (actual[pos] - start[pos]).norm().item(),
        "decay_residual_l2": (actual[pos] - decay_only[pos]).norm().item(),
        "moment1_l2": moment["exp_avg"][pos].norm().item(),
        "moment2_l2": moment["exp_avg_sq"][pos].norm().item(),
    } for pos in range(trained.config.context_size)]


def check_context(model, tokenizer):
    limit = model.config.context_size
    ids = torch.full((1, limit + 1), tokenizer.token_to_id["1"])
    ids[0, 0] = tokenizer.bos_id
    accepted = list(model(ids[:, :limit]).shape)
    try:
        model(ids)
    except ValueError as error:
        return {"limit": limit, "accepted_shape": accepted, "rejected": limit + 1, "message": str(error)}
    raise AssertionError("Model did not reject an input beyond its context")


def teacher_forced(model, rows, tokenizer):
    examples = []
    positions = [{"tokens": 0, "hits": 0, "nll": 0.0} for _ in range(model.config.context_size)]
    for first in range(0, len(rows), BATCH):
        inputs, targets = make_batch(rows[first:first + BATCH], model.config.context_size, tokenizer)
        logits = model(inputs)
        active = targets != IGNORE_INDEX
        hits = (logits.argmax(dim=-1) == targets) & active
        nll = cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE_INDEX, reduction="none")
        for count, hit, loss in zip(active.sum(1), hits.sum(1), nll.sum(1), strict=True):
            examples.append({"target_tokens": count.item(), "target_hits": hit.item(), "nll": loss.item()})
        for index, (count, hit, loss) in enumerate(zip(active.sum(0), hits.sum(0), nll.sum(0), strict=True)):
            positions[index]["tokens"] += count.item()
            positions[index]["hits"] += hit.item()
            positions[index]["nll"] += loss.item()
    return examples, positions


def measure(times, generated_tokens):
    ordered = sorted(times)
    return {
        "requests": len(times), "p50_ms": statistics.median(times) * 1000,
        "p95_ms": ordered[math.ceil(0.95 * len(times)) - 1] * 1000,
        "tokens": generated_tokens, "tokens_per_second": generated_tokens / sum(times),
        "seconds": sum(times),
    }


def summarize(rows, key):
    results = [row["models"][key] for row in rows]
    correct = sum(result["outcome"] == "correct" for result in results)
    tokens = sum(result["target_tokens"] for result in results)
    hits = sum(result["target_hits"] for result in results)
    return {"size": len(rows), "exact": correct, "token_hits": hits, "target_tokens": tokens,
            "loss": math.fsum(result["nll"] for result in results) / tokens}


def evaluate_split(name, models, rows, tokenizer, cap, emit):
    scored = [dict(describe(row, tokenizer), models={}) for row in rows]
    positions = {}
    for key, model in models.items():
        teacher, positions[key] = teacher_forced(model, rows, tokenizer)
        for row, metrics in zip(scored, teacher, strict=True):
            row["models"][key] = metrics
        emit("teacher", split=name, model=key, prompts=len(rows))

    times = {key: [] for key in MODEL_KEYS}
    for index, (source, row) in enumerate(zip(rows, scored, strict=True)):
        ids = torch.tensor([tokenizer.encode(source["prompt"], end=False)])
        for key in MODEL_KEYS if index % 2 == 0 else MODEL_KEYS[::-1]:
            start = time.perf_counter_ns()
            output, = greedy_generate(models[key], ids, cap, tokenizer.eos_id)
            times[key].append((time.perf_counter_ns() - start) / 1e9)
            result = assess(source, output, tokenizer)
            used = output[:output.index(tokenizer.eos_id) + 1] if result["ended"] else output
            row["models"][key].update(
                generated=result["generated"], ended=result["ended"], outcome=result["outcome"],
                error=classify(result), generated_ids=used,
            )
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            emit("progress", split=name, case=index + 1, total=len(rows))

    groups = {}
    for axis in ("operands", "answer_digits", "carries"):
        groups[axis] = [{
            "group": group,
            "models": {key: summarize([r for r in scored if r[axis] == group], key) for key in MODEL_KEYS},
        } for group in sorted({row[axis] for row in scored})]
    summary = {}
    for key in MODEL_KEYS:
        results = [r["models"][key] for r in scored]
        summary[key] = {
            **summarize(scored, key),
            "errors": dict(Counter(r["error"] for r in results if r["outcome"] != "correct")),
            "speed": measure(times[key], sum(len(r["generated_ids"]) for r in results)),
        }
    return {
        "summary": summary, "groups": groups, "positions": positions, "responses": scored,
        "context": {
            "max_prompt": max(row["prompt_tokens"] for row in scored),
            "max_teacher_input": max(row["prompt_tokens"] + row["answer_digits"] for row in scored),
            "max_requested_prefix": max(row["prompt_tokens"] + cap - 1 for row in scored),
            "context_limited": sum(row["prompt_tokens"] + cap > models["trained"].config.context_size for row in scored),
        },
    }


@torch.inference_mode()
def benchmark(emit):
    frozen = [CHECKPOINT, RUN / "last.pt", RUN / "events.jsonl", ROOT / "data/manifest.json"]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in frozen}
    manifest, splits = read_verified_dataset(ROOT / "data")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["dataset"] != manifest or checkpoint["epoch"] != 17 or checkpoint["step"] != 1088:
        raise ValueError("Checkpoint or dataset differs from the declared frozen benchmark")
    tokenizer = Tokenizer()
    config = ModelConfig(**checkpoint["model_config"])
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(checkpoint["config"]["seed"])
    initial = AxiomTransformer(config).eval()
    trained = AxiomTransformer(config).eval()
    trained.load_state_dict(checkpoint["model"])
    models = dict(zip(MODEL_KEYS, (initial, trained), strict=True))
    parameters = sum(parameter.numel() for parameter in trained.parameters())
    originals = {key: [p.clone() for p in model.parameters()] for key, model in models.items()}
    if parameters != 103055:
        raise ValueError("Unexpected parameter count")
    cap = checkpoint["config"]["max_new_tokens"]
    emit("start", parameters=parameters, cap=cap, sizes={name: len(splits[name]) for name in HOLDOUTS})
    for row in splits["validation"][:WARMUP]:
        ids = torch.tensor([tokenizer.encode(row["prompt"], end=False)])
        for model in models.values():
            greedy_generate(model, ids, cap, tokenizer.eos_id)
    position = position_audit(initial, trained, checkpoint, splits["train"], tokenizer)
    if sum(p["train_targets"] for p in position) != audit_loss_mask(splits["train"], tokenizer, config.context_size, BATCH):
        raise AssertionError("Position counts do not match the loss mask")
    context = check_context(trained, tokenizer)

    result = {}
    for name in HOLDOUTS:
        data = evaluate_split(name, models, splits[name], tokenizer, cap, emit)
        result[name] = data
        emit("split_done", split=name, summary=data["summary"])
    for key, model in models.items():
        if any(p.grad is not None or not torch.equal(p, old)
               for p, old in zip(model.parameters(), originals[key], strict=True)):
            raise AssertionError(f"Model {key} has gradients or changed weights")
    if hashes != {str(path.relative_to(ROOT)): sha256(path) for path in frozen}:
        raise AssertionError("Frozen experiment artifacts changed on disk")

    return {
        "schema": 1, "parameters": parameters, "device": "CPU", "torch": str(torch.__version__),
        "python": platform.python_version(), "system": platform.platform(),
        "threads": THREADS, "teacher_batch": BATCH, "inference_batch": 1, "warmup": WARMUP,
        "max_new_tokens": cap, "model_config": asdict(config), "seed": checkpoint["config"]["seed"],
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_step": checkpoint["step"],
        "context": context, "positions": position, "dataset": manifest, "hashes": hashes,
        "source_hashes": {name: sha256(ROOT / name) for name in (
            "evaluate.py", "model.py", "batching.py", "tokenizer.py", "train.py",
            "verifier.py", "dataset.py", "BENCHMARK-PROTOCOL.md",
        )},
        "splits": result,
    }


def main(folder):
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with (folder / "progress.jsonl").open("x", encoding="utf-8", newline="\n", buffering=1) as log:
        def emit(kind, **fields):
            log.write(json.dumps({"kind": kind, "seconds": time.perf_counter() - started, **fields},
                                 allow_nan=False) + "\n")
            if kind == "progress":
                print(f"{fields['split']} | {fields['case']:3}/{fields['total']} prompts × 2 models", flush=True)
            elif kind == "split_done":
                print(fields["split"], {k: v["exact"] for k, v in fields["summary"].items()}, flush=True)
            else:
                print(kind, fields, flush=True)
        try:
            result = benchmark(emit)
            result["seconds"] = time.perf_counter() - started
            temporary = folder / "results.tmp"
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(folder / "results.json")
            emit("done")
        except BaseException as error:
            emit("error", message=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New benchmark directory")
    main(parser.parse_args().out.resolve())
