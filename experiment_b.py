"""Paired normal versus reversed-answer training on unchanged AXIOM-1 inputs."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import time

import torch

from answer_order import normalize_generation, score_decimal_places, target_rows
from batching import make_batch
from dataset import read_verified_dataset
from evaluate import sha256, teacher_forced
from experiment_a import POINTS, compare_answer, protected_hashes
from model import AxiomTransformer
from tokenizer import Tokenizer
from train import TrainConfig, audit_loss_mask, greedy_generate, save_checkpoint, train_step


ROOT = Path(__file__).resolve().parent
ARMS = ("normal", "reversed")


def freeze_prior():
    frozen = protected_hashes()
    for name in (
        "experiment-a.html", "ABLATION-REPORT.md", "ABLATION-PROTOCOL.md",
        "experiment_a.py", "ablation_model.py", "ablation.template.html", "serve_ablation.py",
        "reserve_final_holdout.py", "serve_training.py", "serve_benchmark.py",
    ):
        frozen[name] = sha256(ROOT / name)
    for path in sorted((ROOT / "runs/ablation-a-v1").iterdir()):
        if path.is_file():
            frozen[path.relative_to(ROOT).as_posix()] = sha256(path)
    return frozen


def score_output(row, raw_ids, tokenizer, prompt, reverse):
    emitted, canonical, ended = normalize_generation(raw_ids, tokenizer.eos_id, reverse)
    result = compare_answer(row, canonical, tokenizer, prompt)
    intended_first = row["answer"][-1 if reverse else 0]
    return {
        **result,
        "raw_output": "".join(tokenizer.tokens[token] for token in emitted),
        "output_length": len(emitted),
        "premature_eos": ended and len(emitted) < len(row["answer"]),
        "first_emitted_hit": bool(emitted and tokenizer.tokens[emitted[0]] == intended_first),
        **score_decimal_places(row["answer"], result["generated"], ended, result["carry_places"]),
    }


def summarize(rows):
    fields = ("empty_eos", "premature_eos", "first_emitted_hit", "units_hit",
              "carry_hits", "carry_targets", "plain_hits", "plain_targets", "compatible_missed_carry")
    return {
        "size": len(rows), "exact": sum(row["outcome"] == "correct" for row in rows),
        **{field: sum(row[field] for row in rows) for field in fields},
        "lengths": dict(sorted(Counter(row["output_length"] for row in rows).items())),
        "required_lengths": dict(sorted(Counter(row["answer_digits"] for row in rows).items())),
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
    }


@torch.inference_mode()
def decode(model, rows, tokenizer, config, reverse, padded=False):
    model.eval()
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        prompt = row["prompt"]
        if padded:
            a, b = map(int, prompt[:-1].split("+"))
            prompt = f"{a:03}+{b:03}="
        ids = tokenizer.encode(prompt, end=False)
        buckets[len(ids)].append((index, row, ids, prompt))
    answers = [None] * len(rows)
    for examples in buckets.values():
        for start in range(0, len(examples), config.batch_size):
            batch = examples[start:start + config.batch_size]
            inputs = torch.tensor([ids for _, _, ids, _ in batch])
            output = greedy_generate(model, inputs, config.max_new_tokens, tokenizer.eos_id)
            for (index, row, _, prompt), ids in zip(batch, output, strict=True):
                answers[index] = score_output(row, ids, tokenizer, prompt, reverse)
    return answers


def diagnose(model, rows, tokenizer, config, reverse, padded=False):
    answers = decode(model, rows, tokenizer, config, reverse, padded)
    grouped = defaultdict(list)
    for row in answers:
        grouped[row["carries"]].append(row)
    return {"summary": summarize(answers),
            "carries": {n: summarize(rows) for n, rows in sorted(grouped.items())},
            "answers": answers}


@torch.inference_mode()
def validation_loss(model, rows, tokenizer):
    model.eval()
    losses, _ = teacher_forced(model, rows, tokenizer)
    return math.fsum(item["nll"] for item in losses) / sum(item["target_tokens"] for item in losses)


def execute(out, smoke, emit):
    frozen = freeze_prior()
    original_hashes = json.loads((ROOT / "runs/ablation-a-v1/protected.sha256.json").read_bytes())
    if any(frozen[path] != digest for path, digest in original_hashes.items()):
        raise ValueError("An artifact protected in Experiment A has changed")
    config = TrainConfig()
    manifest, splits = read_verified_dataset(ROOT / "data")
    tokenizer = Tokenizer()
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)
    normal = AxiomTransformer()
    models = {"normal": normal, "reversed": deepcopy(normal)}
    params = sum(p.numel() for p in normal.parameters())
    optimizers = {key: torch.optim.AdamW(model.parameters(), lr=config.lr,
                                        weight_decay=config.weight_decay) for key, model in models.items()}
    generator = torch.Generator().manual_seed(config.seed)
    labels = {arm: {split: target_rows(splits[split], arm == "reversed")
                    for split in ("train", "validation")} for arm in ARMS}
    masks = {arm: {split: audit_loss_mask(rows, tokenizer, normal.config.context_size, config.batch_size)
                   for split, rows in sets.items()} for arm, sets in labels.items()}
    if masks["normal"] != masks["reversed"]:
        raise AssertionError("The supervised token budgets differ")
    epochs = 1 if smoke else config.epochs
    steps = 3 if smoke else math.ceil(len(splits["train"]) / config.batch_size) * epochs
    clocks = dict.fromkeys(ARMS, 0.0)
    current_validation = {}
    emit("start", device="CPU", torch=str(torch.__version__), python=platform.python_version(),
         config=asdict(config), steps=steps, epochs=epochs, parameters=dict.fromkeys(ARMS, params),
         mask_tokens=masks, smoke=smoke, dataset=manifest, source_hashes={
             name: sha256(ROOT / name) for name in ("answer_order.py", "experiment_b.py", "ABLATION-B-PROTOCOL.md")
         })

    def evaluate(epoch, step, losses):
        for arm, model in models.items():
            val_loss = validation_loss(model, labels[arm]["validation"], tokenizer)
            answers = decode(model, splits["validation"], tokenizer, config, arm == "reversed")
            correct = sum(row["outcome"] == "correct" for row in answers)
            current_validation[arm] = {"loss": val_loss, "correct": correct, "total": len(answers)}
        emit("epoch", epoch=epoch, step=step, arms={
            arm: {"train_loss": losses[arm], "val_loss": result["loss"], "val_exact": result["correct"],
                  "val_total": result["total"], "update_seconds": clocks[arm]}
            for arm, result in current_validation.items()
        })
        if smoke or epoch not in POINTS:
            return
        details = {arm: {name: diagnose(model, splits[split], tokenizer, config, arm == "reversed", padded)
                         for name, split, padded in (
                             ("test_id", "test_id", False), ("test_ood", "test_ood", False),
                             ("id_zero_padded", "test_id", True),
                         )} for arm, model in models.items()}
        emit("diagnostic", epoch=epoch, step=step, arms={
            arm: {name: {k: v for k, v in data.items() if k != "answers"} for name, data in values.items()}
            for arm, values in details.items()
        })
        if epoch == epochs:
            (out / "responses.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    evaluate(0, 0, dict.fromkeys(ARMS))
    step = inputs_seen = targets_seen = 0
    for epoch in range(1, epochs + 1):
        for model in models.values():
            model.train()
        indices = torch.randperm(len(splits["train"]), generator=generator).tolist()
        loss_total = dict.fromkeys(ARMS, 0.0)
        epoch_tokens = 0
        for first in range(0, len(indices), config.batch_size):
            batch_indices = indices[first:first + config.batch_size]
            step += 1
            batch_loss = {}
            for arm in ARMS if step % 2 else ARMS[::-1]:
                rows = [labels[arm]["train"][index] for index in batch_indices]
                inputs, targets = make_batch(rows, normal.config.context_size, tokenizer)
                start = time.perf_counter()
                loss, tokens, _ = train_step(models[arm], optimizers[arm], inputs, targets, config.clip)
                clocks[arm] += time.perf_counter() - start
                batch_loss[arm] = loss
                loss_total[arm] += loss * tokens
                if arm == "normal":
                    inputs_seen += (inputs != tokenizer.pad_id).sum().item()
                    targets_seen += tokens
                    epoch_tokens += tokens
            if step % 8 == 0 or step == steps:
                emit("step", epoch=epoch, step=step, batch_loss=batch_loss)
            if step == steps:
                break
        evaluate(epoch, step, {arm: loss_total[arm] / epoch_tokens for arm in ARMS})

    for arm, model in models.items():
        save_checkpoint(out / f"{arm}.pt", model, optimizers[arm], config, manifest, generator,
                        epochs, step, current_validation[arm])
    same = None
    if not smoke:
        old = torch.load(ROOT / "runs/ablation-a-v1/absolute.pt", weights_only=True)["model"]
        same = old.keys() == normal.state_dict().keys() and all(
            torch.equal(tensor, old[key]) for key, tensor in normal.state_dict().items())
    if freeze_prior() != frozen:
        raise AssertionError("A prior artifact changed during Experiment B")
    (out / "protected.sha256.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    emit("done", step=step, inputs_seen=inputs_seen, targets_seen=targets_seen, update_seconds=clocks,
         normal_matches_experiment_a=same, protected=len(frozen))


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
