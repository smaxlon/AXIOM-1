"""Paired absolute-position versus RoPE experiment on the frozen AXIOM-1 data."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import time

import torch

from ablation_model import RotaryTransformer
from batching import make_batch
from dataset import read_verified_dataset
from evaluate import describe, sha256
from model import AxiomTransformer
from tokenizer import Tokenizer
from train import TrainConfig, assess, audit_loss_mask, greedy_generate, save_checkpoint, train_step, validate
from verifier import ANSWER


ROOT = Path(__file__).resolve().parent
ARMS = ("absolute", "rope")
POINTS = {0, 5, 10, 15, 20}


def protected_hashes():
    paths = [ROOT / f for f in (
        "lab.html", "training.html", "architecture.html", "benchmark.html", "README.md",
        "TRAINING-REPORT.md", "BENCHMARK-REPORT.md", "BENCHMARK-PROTOCOL.md",
        "model.py", "train.py", "evaluate.py", "tokenizer.py", "batching.py", "verifier.py", "dataset.py",
    )]
    for folder in ("data", "runs/seed42", "runs/holdout-v1"):
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.is_file())
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(paths)}


def carry_places(a: int, b: int) -> list[int]:
    carry, place = 0, 1
    places = []
    while a or b:
        a, digit_a = divmod(a, 10)
        b, digit_b = divmod(b, 10)
        carry = (digit_a + digit_b + carry) // 10
        place *= 10
        if carry:
            places.append(place)
    return places


def compare_answer(row, output, tokenizer, input_prompt):
    detail = describe(row, tokenizer)
    result = assess(row, output, tokenizer)
    text = result["generated"]
    numeric = ANSWER.fullmatch(text) is not None
    a, b = map(int, row["prompt"][:-1].split("+"))
    places = carry_places(a, b)
    missed = int(row["answer"]) - int(text) if numeric and result["ended"] else None
    return {
        **detail, "input_prompt": input_prompt, "generated": text, "ended": result["ended"],
        "outcome": result["outcome"], "empty_eos": result["ended"] and not text,
        "too_short": result["ended"] and numeric and len(text) < len(row["answer"]),
        "first_digit": text.startswith(row["answer"][0]),
        "carry_places": places, "compatible_missed_carry": missed in places,
        "reached_position_10": len(tokenizer.encode(input_prompt, end=False)) - 1
        + (output.index(tokenizer.eos_id) if result["ended"] else len(output) - 1) >= 10,
    }


def summarized(rows):
    return {"size": len(rows), "exact": sum(r["outcome"] == "correct" for r in rows),
            **{name: sum(r[name] for r in rows) for name in (
                "empty_eos", "too_short", "first_digit", "compatible_missed_carry", "reached_position_10"
            )}, "outcomes": dict(Counter(r["outcome"] for r in rows))}


@torch.inference_mode()
def diagnose(model, rows, tokenizer, config, padded=False):
    model.eval()
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        prompt = row["prompt"]
        if padded:
            a, b = map(int, prompt[:-1].split("+"))
            prompt = f"{a:03}+{b:03}="
        ids = tokenizer.encode(prompt, end=False)
        groups[len(ids)].append((index, row, ids, prompt))
    answers = [None] * len(rows)
    for examples in groups.values():
        for start in range(0, len(examples), config.batch_size):
            batch = examples[start:start + config.batch_size]
            inputs = torch.tensor([ids for _, _, ids, _ in batch])
            output = greedy_generate(model, inputs, config.max_new_tokens, tokenizer.eos_id)
            for (index, row, _, prompt), ids in zip(batch, output, strict=True):
                answers[index] = compare_answer(row, ids, tokenizer, prompt)
    carry_groups = {n: [] for n in sorted({row["carries"] for row in answers})}
    for row in answers:
        carry_groups[row["carries"]].append(row)
    return {"summary": summarized(answers), "carries": {n: summarized(rows) for n, rows in carry_groups.items()},
            "answers": answers}


def execute(out, smoke, emit):
    config = TrainConfig()
    protected = protected_hashes()
    past = json.loads((ROOT / "runs/holdout-v1/results.json").read_bytes())
    for name in ("best.pt", "last.pt"):
        relative = f"runs/seed42/{name}"
        old = next(value for path, value in past["hashes"].items() if path.replace("\\", "/") == relative)
        if protected[relative] != old:
            raise ValueError(f"Original checkpoint changed: {name}")
    manifest, splits = read_verified_dataset(ROOT / "data")
    train_rows, validation_rows = splits["train"], splits["validation"]
    tokenizer = Tokenizer()
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)
    absolute = AxiomTransformer()
    models = {"absolute": absolute, "rope": RotaryTransformer(absolute)}
    original_parameters = dict(absolute.named_parameters())
    if not all(torch.equal(value, original_parameters[name])
               for name, value in models["rope"].named_parameters()):
        raise AssertionError("Paired initialization failed")
    optimizers = {key: torch.optim.AdamW(model.parameters(), lr=config.lr,
                                        weight_decay=config.weight_decay) for key, model in models.items()}
    generator = torch.Generator().manual_seed(config.seed)
    validation = {}
    epochs = 1 if smoke else config.epochs
    steps = 3 if smoke else math.ceil(len(train_rows) / config.batch_size) * epochs
    timings = dict.fromkeys(ARMS, 0.0)
    clipped = dict.fromkeys(ARMS, 0)
    mask = {name: audit_loss_mask(rows, tokenizer, absolute.config.context_size, config.batch_size)
            for name, rows in (("train", train_rows), ("validation", validation_rows))}
    historical = {split: past["splits"][split]["summary"]["trained"]["exact"]
                  for split in ("test_id", "test_ood")}
    params = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    emit("start", device="CPU", torch=str(torch.__version__), python=platform.python_version(),
         config=asdict(config), steps=steps, epochs=epochs, parameters=params, mask_tokens=mask,
         historical=historical, smoke=smoke, dataset=manifest, source_hashes={
             name: sha256(ROOT / name) for name in (
                 "experiment_a.py", "ablation_model.py", "ABLATION-PROTOCOL.md"
             )
         })

    def diagnostic(epoch, step):
        if smoke or epoch not in POINTS:
            return
        details = {}
        for arm, model in models.items():
            details[arm] = {
                name: diagnose(model, splits[split], tokenizer, config, padded)
                for name, split, padded in (
                    ("test_id", "test_id", False), ("test_ood", "test_ood", False),
                    ("id_zero_padded", "test_id", True),
                )
            }
        emit("diagnostic", epoch=epoch, step=step, arms={
            arm: {name: {"summary": benchmark["summary"], "carries": benchmark["carries"]}
                  for name, benchmark in runs.items()} for arm, runs in details.items()
        })
        if epoch == epochs:
            (out / "responses.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    def check_validation(epoch, step, losses):
        for arm, model in models.items():
            validation[arm] = validate(model, validation_rows, tokenizer, config)
        emit("epoch", epoch=epoch, step=step, arms={
            arm: {"train_loss": losses[arm], "val_loss": validation[arm]["loss"],
                  "val_exact": validation[arm]["correct"], "val_total": validation[arm]["total"],
                  "train_seconds": timings[arm], "clipped": clipped[arm]} for arm in ARMS
        })
        diagnostic(epoch, step)

    check_validation(0, 0, dict.fromkeys(ARMS))
    step = inputs_seen = targets_seen = 0
    for epoch in range(1, epochs + 1):
        for model in models.values():
            model.train()
        indices = torch.randperm(len(train_rows), generator=generator).tolist()
        loss_total = dict.fromkeys(ARMS, 0.0)
        epoch_tokens = 0
        for first in range(0, len(indices), config.batch_size):
            rows = [train_rows[index] for index in indices[first:first + config.batch_size]]
            inputs, targets = make_batch(rows, absolute.config.context_size, tokenizer)
            inputs_seen += (inputs != tokenizer.pad_id).sum().item()
            step += 1
            batch_loss = {}
            for arm in ARMS if step % 2 else ARMS[::-1]:
                start = time.perf_counter()
                loss, tokens, grad_norm = train_step(models[arm], optimizers[arm], inputs, targets, config.clip)
                timings[arm] += time.perf_counter() - start
                clipped[arm] += grad_norm > config.clip
                batch_loss[arm] = loss
                loss_total[arm] += loss * tokens
            targets_seen += tokens
            epoch_tokens += tokens
            if step % 8 == 0 or step == steps:
                emit("step", epoch=epoch, step=step, batch_loss=batch_loss)
            if step == steps:
                break
        check_validation(epoch, step, {arm: loss_total[arm] / epoch_tokens for arm in ARMS})

    for arm, model in models.items():
        save_checkpoint(out / f"{arm}.pt", model, optimizers[arm], config, manifest, generator,
                        epochs, step, validation[arm])
    matches_original = None
    if not smoke:
        old_last = torch.load(ROOT / "runs/seed42/last.pt", weights_only=True)["model"]
        matches_original = all(torch.equal(tensor, old_last[name])
                               for name, tensor in absolute.state_dict().items())
    if protected != protected_hashes():
        raise AssertionError("Frozen original artifacts changed")
    (out / "protected.sha256.json").write_text(json.dumps(protected, indent=2), encoding="utf-8")
    emit("done", step=step, inputs_seen=inputs_seen, targets_seen=targets_seen,
         train_seconds=timings, absolute_matches_original_epoch20=matches_original,
         protected=len(protected))


def main(out, smoke):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with (out / "events.jsonl").open("x", encoding="utf-8", newline="\n", buffering=1) as log:
        def emit(kind, **fields):
            log.write(json.dumps({"kind": kind, "seconds": time.perf_counter() - start, **fields},
                                 allow_nan=False) + "\n")
            if kind == "epoch":
                print(f"Epoch {fields['epoch']:02} | " + " | ".join(
                    f"{arm}: val {values['val_loss']:.4f}, exact {values['val_exact']}/{values['val_total']}"
                    for arm, values in fields["arms"].items()), flush=True)
            elif kind == "diagnostic":
                print(f"Diagnostic {fields['epoch']:02} | " + " | ".join(
                    f"{arm}: ID {values['test_id']['summary']['exact']}/505, OOD {values['test_ood']['summary']['exact']}/505"
                    for arm, values in fields["arms"].items()), flush=True)
            elif kind in ("start", "done", "error"):
                print(kind, fields if kind != "start" else fields["parameters"], flush=True)
        try:
            execute(out, smoke, emit)
        except BaseException as error:
            emit("error", message=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.out.resolve(), args.smoke)
