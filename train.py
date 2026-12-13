"""Train AXIOM-1 on the training split and measure greedy validation accuracy."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy
from torch.nn.utils import clip_grad_norm_, parameters_to_vector

from batching import IGNORE_INDEX, make_batch
from dataset import read_verified_dataset
from hardware import HardwareSampler
from model import AxiomTransformer
from tokenizer import Tokenizer
from verifier import ANSWER, verify


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    lr: float = 0.001
    epochs: int = 20
    seed: int = 42
    threads: int = 4
    clip: float = 1.0
    weight_decay: float = 0.01
    max_new_tokens: int = 5


def answer_loss_sum(logits: Tensor, targets: Tensor) -> Tensor:
    return cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX, reduction="sum"
    )


def audit_loss_mask(rows, tokenizer, context_size, batch_size):
    """Check every real answer and EOS against the input/target alignment."""
    supervised = 0
    for start in range(0, len(rows), batch_size):
        examples = rows[start:start + batch_size]
        inputs, targets = make_batch(examples, context_size, tokenizer)
        for row, x, y in zip(examples, inputs.tolist(), targets.tolist(), strict=True):
            prefix = tokenizer.encode(row["prompt"], end=False)
            answer = tokenizer.encode(row["answer"])[1:]
            start_label = len(prefix) - 1
            end_label = start_label + len(answer)
            if (x != prefix + answer[:-1] + [tokenizer.pad_id] * (len(x) - end_label)
                or y != [IGNORE_INDEX] * start_label + answer + [IGNORE_INDEX] * (len(y) - end_label)):
                raise ValueError(f"Incorrect loss mask for {row['prompt']}")
            supervised += len(answer)
    return supervised


def train_step(model, optimizer, inputs, targets, clip):
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    token_count = (targets != IGNORE_INDEX).sum().item()
    loss = answer_loss_sum(logits, targets) / token_count
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    raw_norm = clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True).item()
    optimizer.step()
    return loss.item(), token_count, raw_norm


def assess(row, ids, tokenizer):
    ended = tokenizer.eos_id in ids
    before_eos = ids[:ids.index(tokenizer.eos_id)] if ended else ids
    response = "".join(tokenizer.tokens[token] for token in before_eos)
    if not ended:
        outcome = "missing_eos"
    elif verify(row["prompt"], response):
        outcome = "correct"
    elif ANSWER.fullmatch(response):
        outcome = "wrong_sum"
    else:
        outcome = "invalid_format"
    return {**row, "generated": response, "ended": ended, "outcome": outcome}


def greedy_generate(model, inputs: Tensor, max_tokens: int, eos: int) -> list[list[int]]:
    prefix_size = inputs.size(1)
    finished = torch.zeros(inputs.size(0), dtype=torch.bool)
    for _ in range(min(max_tokens, model.config.context_size - prefix_size)):
        next_token = model(inputs)[:, -1].argmax(dim=-1)
        finished |= next_token == eos
        inputs = torch.cat((inputs, next_token[:, None]), dim=1)
        if finished.all():
            break
    return inputs[:, prefix_size:].tolist()


@torch.inference_mode()
def validate(model, rows, tokenizer, config):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for start in range(0, len(rows), config.batch_size):
        inputs, targets = make_batch(rows[start:start + config.batch_size], model.config.context_size, tokenizer)
        loss_sum += answer_loss_sum(model(inputs), targets).item()
        token_count += (targets != IGNORE_INDEX).sum().item()
    if not math.isfinite(loss_sum):
        raise FloatingPointError("Non-finite validation loss")

    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        ids = tokenizer.encode(row["prompt"], end=False)
        buckets[len(ids)].append((index, row, ids))
    predictions = {}
    for bucket in buckets.values():
        for start in range(0, len(bucket), config.batch_size):
            group = bucket[start:start + config.batch_size]
            inputs = torch.tensor([ids for _, _, ids in group])
            generated = greedy_generate(model, inputs, config.max_new_tokens, tokenizer.eos_id)
            for (index, row, _), ids in zip(group, generated, strict=True):
                predictions[index] = assess(row, ids, tokenizer)

    ordered = [predictions[index] for index in range(len(rows))]
    results = Counter(item["outcome"] for item in ordered)
    return {
        "loss": loss_sum / token_count,
        "accuracy": results["correct"] / len(rows),
        "correct": results["correct"], "total": len(rows),
        "outcomes": dict(results), "samples": ordered[:6],
        "first_errors": [item for item in ordered if item["outcome"] != "correct"][:8],
    }


def save_checkpoint(path, model, optimizer, config, manifest, generator, epoch, step, metric):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "model_config": asdict(model.config), "config": asdict(config), "dataset": manifest,
        "torch_version": str(torch.__version__),
        "epoch": epoch, "step": step, "validation": metric,
        "torch_rng": torch.get_rng_state(), "shuffle_rng": generator.get_state(),
    }, temporary)
    temporary.replace(path)


def run(config: TrainConfig, run_dir: Path, smoke: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with (run_dir / "events.jsonl").open("x", encoding="utf-8", newline="\n", buffering=1) as log:
        def emit(kind, **fields):
            event = {"kind": kind, "seconds": time.perf_counter() - started, **fields}
            log.write(json.dumps(event, allow_nan=False) + "\n")

        try:
            execute(config, run_dir, smoke, emit)
        except BaseException as error:
            emit("error", message=f"{type(error).__name__}: {error}")
            raise


def execute(config, run_dir, smoke, emit):
    manifest, splits = read_verified_dataset(ROOT / "data")
    train_rows, validation_rows = splits["train"], splits["validation"]
    tokenizer = Tokenizer()
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.seed)
    model = AxiomTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    shuffle = torch.Generator().manual_seed(config.seed)
    masks = {
        name: audit_loss_mask(rows, tokenizer, model.config.context_size, config.batch_size)
        for name, rows in (("train", train_rows), ("validation", validation_rows))
    }
    initial = parameters_to_vector(model.parameters()).detach().clone()
    initial_norm = initial.norm().item()
    steps_per_epoch = math.ceil(len(train_rows) / config.batch_size)
    epochs = 1 if smoke else config.epochs
    total_steps = min(3, steps_per_epoch) if smoke else epochs * steps_per_epoch
    sources = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("train.py", "batching.py", "model.py", "tokenizer.py", "dataset.py", "verifier.py", "hardware.py")
    }
    emit("start", run=run_dir.name, smoke=smoke, config=asdict(config),
         parameters=initial.numel(), device="CPU", torch=str(torch.__version__),
         python=platform.python_version(), system=platform.platform(), epochs=epochs,
         total_steps=total_steps, dataset=manifest, mask_tokens=masks, sources=sources)
    print(f"AXIOM-1 | {'smoke' if smoke else 'training'} | {initial.numel():,} parameters | CPU / {config.threads} threads", flush=True)
    print(f"Data audit passed: {len(train_rows)} train + {len(validation_rows)} validation | {masks} supervised tokens", flush=True)

    sampler = HardwareSampler()
    metric = validate(model, validation_rows, tokenizer, config)
    emit("epoch", epoch=0, step=0, train_loss=None, weight_drift=0.0,
         relative_drift=0.0, hardware=sampler.sample(), validation=metric)
    print(f"Epoch 00 | val loss {metric['loss']:.4f} | exact {metric['correct']}/{metric['total']}", flush=True)
    best = None
    last_step = 0
    clipped_steps = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_rows), generator=shuffle).tolist()
        loss_total, count = 0.0, 0
        for start in range(0, len(order), config.batch_size):
            batch = [train_rows[index] for index in order[start:start + config.batch_size]]
            inputs, targets = make_batch(batch, model.config.context_size, tokenizer)
            loss, tokens, grad_norm = train_step(model, optimizer, inputs, targets, config.clip)
            loss_total += loss * tokens
            count += tokens
            last_step += 1
            clipped_steps += grad_norm > config.clip
            with torch.no_grad():
                weight_drift = (parameters_to_vector(model.parameters()) - initial).norm().item()
            if not math.isfinite(weight_drift):
                raise FloatingPointError("Non-finite model weight drift")
            emit("step", step=last_step, epoch=epoch, loss=loss, grad_norm=grad_norm,
                 clipped=grad_norm > config.clip, lr=optimizer.param_groups[0]["lr"],
                 weight_drift=weight_drift, relative_drift=weight_drift / initial_norm,
                 hardware=sampler.sample() if last_step % 16 == 0 else None)
            if last_step % 16 == 0 or smoke:
                print(f"Step {last_step:4d}/{total_steps} | batch loss {loss:.4f} | grad {grad_norm:.3f} | drift {weight_drift:.4f}", flush=True)
            if last_step == total_steps:
                break

        metric = validate(model, validation_rows, tokenizer, config)
        checkpoint = (model, optimizer, config, manifest, shuffle, epoch, last_step, metric)
        save_checkpoint(run_dir / "last.pt", *checkpoint)
        rank = (metric["correct"], -metric["loss"])
        if best is None or rank > best:
            best = rank
            save_checkpoint(run_dir / "best.pt", *checkpoint)
        emit("epoch", epoch=epoch, step=last_step, train_loss=loss_total / count,
             validation=metric, weight_drift=weight_drift, relative_drift=weight_drift / initial_norm,
             hardware=sampler.sample(), best_correct=best[0])
        print(f"Epoch {epoch:02d}/{epochs} | train {loss_total / count:.4f} | val {metric['loss']:.4f} | exact {metric['correct']}/{metric['total']}", flush=True)
    emit("done", step=last_step, epochs=epochs, clipped_steps=clipped_steps, best_correct=best[0])
    print(f"Done | {last_step} steps | checkpoints: {run_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="New run directory")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run at most three optimizer steps")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Batch size, epochs, threads and learning rate must be positive")
    run(TrainConfig(args.batch_size, args.lr, args.epochs, args.seed, args.threads),
        args.run.resolve(), args.smoke)
