"""Paired AXIOM-1 experiment with a fixed place feature on operand digits."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import time

import torch

from batching import IGNORE_INDEX, make_batch
from dataset import read_verified_dataset
from evaluate import sha256
from experiment_a import POINTS
from experiment_b import freeze_prior as prior_b, score_output, summarize
from model import AxiomTransformer
from place_value import PlaceValueTransformer, place_tensor, prompt_places
from tokenizer import Tokenizer
from train import TrainConfig, answer_loss_sum, audit_loss_mask, greedy_generate, save_checkpoint, train_step
from verifier import ANSWER


ROOT = Path(__file__).resolve().parent
ARMS = ("normal", "place")


def freeze_prior():
    frozen = prior_b()
    for name in (
        "experiment-b.html", "ABLATION-B-REPORT.md", "ABLATION-B-PROTOCOL.md",
        "experiment_b.py", "answer_order.py", "experiment-b.template.html", "serve_experiment_b.py",
    ):
        frozen[name] = sha256(ROOT / name)
    for path in sorted((ROOT / "runs/ablation-b-v1").iterdir()):
        if path.is_file():
            frozen[path.relative_to(ROOT).as_posix()] = sha256(path)
    return frozen


def greedy_with_places(model, ids, annotations, eos, cap):
    """Same greedy policy as the baseline, with zero codes for generated tokens."""
    prefix_size = ids.size(1)
    finished = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
    for _ in range(min(cap, model.config.context_size - prefix_size)):
        features = annotations[:, :ids.size(1)]
        next_token = model((ids, features))[:, -1].argmax(dim=-1)
        finished |= next_token == eos
        ids = torch.cat((ids, next_token[:, None]), dim=1)
        if finished.all():
            break
    return ids[:, prefix_size:].tolist()


def score_places(row, ids, tokenizer, prompt):
    scored = score_output(row, ids, tokenizer, prompt, False)
    output = scored["generated"]
    digits = output[::-1] if scored["ended"] and ANSWER.fullmatch(output) else ""
    scored["place_hits"] = [
        column < len(digits) and digits[column] == gold
        for column, gold in enumerate(reversed(row["answer"]))
    ]
    return scored


@torch.inference_mode()
def decode(model, rows, tokenizer, config, *, padded=False, swapped=False):
    model.eval()
    use_places = isinstance(model, PlaceValueTransformer)
    if swapped and not use_places:
        raise ValueError("Swapping codes requires the place-value model")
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
            if use_places:
                places = place_tensor([prompt_places(prompt, swapped=swapped) for _, _, _, prompt in batch],
                                      model.config.context_size)
                generated = greedy_with_places(model, inputs, places, tokenizer.eos_id, config.max_new_tokens)
            else:
                generated = greedy_generate(model, inputs, config.max_new_tokens, tokenizer.eos_id)
            for (index, row, _, prompt), ids in zip(batch, generated, strict=True):
                answers[index] = score_places(row, ids, tokenizer, prompt)
    return answers


def diagnose(model, rows, tokenizer, config, *, padded=False, swapped=False):
    answers = decode(model, rows, tokenizer, config, padded=padded, swapped=swapped)
    groups = defaultdict(list)
    places = defaultdict(Counter)
    for answer in answers:
        groups[answer["carries"]].append(answer)
        for column, hit in enumerate(answer["place_hits"]):
            places[column]["size"] += 1
            places[column]["hits"] += hit
    return {"summary": summarize(answers),
            "carries": {n: summarize(rows) for n, rows in sorted(groups.items())},
            "places": dict(sorted(places.items())), "answers": answers}


@torch.inference_mode()
def validation_loss(model, rows, tokenizer, batch_size):
    model.eval()
    use_places = isinstance(model, PlaceValueTransformer)
    loss_total = 0.0
    targets_total = 0
    for start in range(0, len(rows), batch_size):
        examples = rows[start:start + batch_size]
        inputs, targets = make_batch(examples, model.config.context_size, tokenizer)
        if use_places:
            places = place_tensor([prompt_places(row["prompt"]) for row in examples], inputs.size(1))
            logits = model((inputs, places))
        else:
            logits = model(inputs)
        loss_total += answer_loss_sum(logits, targets).item()
        targets_total += (targets != IGNORE_INDEX).sum().item()
    return loss_total / targets_total


def diagnostic_view(results):
    return {name: {key: value for key, value in data.items() if key != "answers"}
            for name, data in results.items()}


def execute(out, smoke, emit):
    frozen = freeze_prior()
    prior_hashes = json.loads((ROOT / "runs/ablation-b-v1/protected.sha256.json").read_bytes())
    if any(frozen[path] != digest for path, digest in prior_hashes.items()):
        raise ValueError("An artifact protected in Experiment B has changed")
    config = TrainConfig()
    manifest, splits = read_verified_dataset(ROOT / "data")
    train_rows, validation_rows = splits["train"], splits["validation"]
    tokenizer = Tokenizer()
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)
    normal = AxiomTransformer()
    models = {"normal": normal, "place": PlaceValueTransformer(normal)}
    params = {arm: sum(p.numel() for p in model.parameters()) for arm, model in models.items()}
    if params["normal"] != params["place"] or not all(
        torch.equal(weight, models["place"].state_dict()[name]) for name, weight in normal.state_dict().items()
    ):
        raise AssertionError("The initial learnable tensors or parameter counts differ")
    optimizers = {key: torch.optim.AdamW(model.parameters(), lr=config.lr,
                                        weight_decay=config.weight_decay) for key, model in models.items()}
    generator = torch.Generator().manual_seed(config.seed)
    epochs = 1 if smoke else config.epochs
    steps = 3 if smoke else math.ceil(len(train_rows) / config.batch_size) * epochs
    clocks = dict.fromkeys(ARMS, 0.0)
    current_validation = {}
    annotations = [prompt_places(row["prompt"]) for row in train_rows]
    contexts = {name: {"prompt_max": max(len(tokenizer.encode(row["prompt"], end=False)) for row in rows),
                       "teacher_max": max(len(tokenizer.encode(row["prompt"], end=False)) + len(row["answer"])
                                          for row in rows)}
                for name, rows in splits.items()}
    emit("start", device="CPU", torch=str(torch.__version__), python=platform.python_version(),
         config=asdict(config), steps=steps, epochs=epochs, parameters=params, smoke=smoke,
         context_limit=normal.config.context_size, contexts=contexts, dataset=manifest,
         train_exponents=dict(Counter(place for row in annotations for place in row if place >= 0)),
         target_tokens=audit_loss_mask(train_rows, tokenizer, normal.config.context_size, config.batch_size),
         source_hashes={name: sha256(ROOT / name) for name in (
             "place_value.py", "experiment_c.py", "ABLATION-C-PROTOCOL.md"
         )})

    def evaluate(epoch, step, losses):
        for arm, model in models.items():
            loss = validation_loss(model, validation_rows, tokenizer, config.batch_size)
            answers = decode(model, validation_rows, tokenizer, config)
            current_validation[arm] = {"loss": loss, "correct": sum(a["outcome"] == "correct" for a in answers),
                                       "total": len(answers)}
        emit("epoch", epoch=epoch, step=step, arms={
            arm: {"train_loss": losses[arm], "val_loss": result["loss"], "val_exact": result["correct"],
                  "val_total": result["total"], "update_seconds": clocks[arm]}
            for arm, result in current_validation.items()
        })
        if smoke or epoch not in POINTS:
            return
        details = {arm: {name: diagnose(model, splits[split], tokenizer, config, padded=padded)
                         for name, split, padded in (
                             ("test_id", "test_id", False), ("test_ood", "test_ood", False),
                             ("id_zero_padded", "test_id", True),
                         )} for arm, model in models.items()}
        emit("diagnostic", epoch=epoch, step=step, arms={
            arm: diagnostic_view(values) for arm, values in details.items()
        })
        if epoch == epochs:
            probe = {split: diagnose(models["place"], splits[split], tokenizer, config, swapped=True)
                     for split in ("test_id", "test_ood")}
            emit("probe", epoch=epoch, step=step, swapped=diagnostic_view(probe))
            details["swapped"] = probe
            (out / "responses.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    evaluate(0, 0, dict.fromkeys(ARMS))
    step = inputs_seen = targets_seen = additions = 0
    place_preparation = 0.0
    for epoch in range(1, epochs + 1):
        for model in models.values():
            model.train()
        indices = torch.randperm(len(train_rows), generator=generator).tolist()
        loss_total = dict.fromkeys(ARMS, 0.0)
        epoch_tokens = 0
        for first in range(0, len(indices), config.batch_size):
            batch_indices = indices[first:first + config.batch_size]
            inputs, targets = make_batch([train_rows[index] for index in batch_indices],
                                         normal.config.context_size, tokenizer)
            start = time.perf_counter()
            places = place_tensor([annotations[index] for index in batch_indices], inputs.size(1))
            place_preparation += time.perf_counter() - start
            batch_inputs = {"normal": inputs, "place": (inputs, places)}
            inputs_seen += (inputs != tokenizer.pad_id).sum().item()
            additions += inputs.numel() * normal.config.width
            step += 1
            batch_loss = {}
            for arm in ARMS if step % 2 else ARMS[::-1]:
                start = time.perf_counter()
                loss, tokens, _ = train_step(models[arm], optimizers[arm], batch_inputs[arm], targets, config.clip)
                clocks[arm] += time.perf_counter() - start
                batch_loss[arm] = loss
                loss_total[arm] += loss * tokens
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
        old = torch.load(ROOT / "runs/ablation-b-v1/normal.pt", weights_only=True)["model"]
        same = old.keys() == normal.state_dict().keys() and all(
            torch.equal(tensor, old[key]) for key, tensor in normal.state_dict().items())
    if freeze_prior() != frozen:
        raise AssertionError("A prior artifact changed during Experiment C")
    (out / "protected.sha256.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    emit("done", step=step, inputs_seen=inputs_seen, targets_seen=targets_seen, update_seconds=clocks,
         extra_train_forward_additions=additions, per_batch_place_preparation_seconds=place_preparation,
         normal_matches_experiment_b=same, protected=len(frozen))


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
