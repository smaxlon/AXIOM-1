"""Export an interactive snapshot from actual CPU forwards at initialization."""

from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from batching import IGNORE_INDEX, make_batch
from dataset import read_verified_dataset
from model import AxiomTransformer
from tokenizer import Tokenizer


ROOT = Path(__file__).resolve().parent
SEED = 42


def report() -> dict:
    manifest, splits = read_verified_dataset(ROOT / "data")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = AxiomTransformer().eval()
    tokenizer = Tokenizer()
    cases = []
    with torch.inference_mode():
        for split, rows in (("train", splits["train"][:2]), ("validation", splits["validation"][:2])):
            for row in rows:
                trace = {}
                ids = tokenizer.encode(row["prompt"], end=False)
                logits = model(torch.tensor([ids]), trace=trace)[0]
                for block in trace["blocks"]:
                    block["allowed"] = block["allowed"].tolist()
                    block["attention"] = block["attention"][0].tolist()
                inputs, targets = make_batch([row], model.config.context_size, tokenizer)
                cases.append({
                    "split": split, "prompt": row["prompt"], "ids": ids, "trace": trace,
                    "probabilities": logits.softmax(dim=-1).tolist(),
                    "shift": {"input": inputs[0].tolist(), "target": targets[0].tolist()},
                })

        sample = cases[0]
        original = sample["ids"]
        prefix_length = sample["prompt"].index("+") + 2
        edited = original.copy()
        position = prefix_length
        edited[position] = tokenizer.token_to_id[str((int(tokenizer.tokens[edited[position]]) + 1) % 10)]
        original_logits, edited_logits = model(torch.tensor([original, edited])).unbind()
        difference = (original_logits - edited_logits).abs()
        batch, targets = make_batch(splits["train"][:3], model.config.context_size, tokenizer)
        batch_logits = model(batch)
        loss = cross_entropy(batch_logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX)

    groups = {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()}
    return {
        "status": "Untrainiert", "optimizer_steps": 0, "seed": SEED, "device": "CPU",
        "torch": torch.__version__, "config": asdict(model.config), "tokens": tokenizer.tokens,
        "data": {"seed": manifest["seed"], "rows": sum(map(len, splits.values())), "overlap": 0},
        "parameters": sum(p.numel() for p in model.parameters()), "parameter_groups": groups,
        "embeddings": {
            "token": model.token_embedding.weight.detach().tolist(),
            "position": model.position_embedding.weight.detach().tolist(),
        },
        "cases": cases,
        "causality": {
            "before": sample["prompt"], "after": "".join(tokenizer.tokens[i] for i in edited[1:]),
            "prefix_tokens": prefix_length,
            "prefix_max": difference[:prefix_length].max().item(),
            "suffix_max": difference[prefix_length:].max().item(),
            "masked_max": max(
                weight
                for case in cases
                for block in case["trace"]["blocks"]
                for head in block["attention"]
                for i, row in enumerate(head)
                for weight in row[i + 1:]
            ),
        },
        "forward_batch": {
            "inputs": list(batch.shape), "logits": list(batch_logits.shape),
            "answer_loss": loss.item(),
        },
    }


if __name__ == "__main__":
    snapshot = report()
    payload = json.dumps(snapshot, allow_nan=False).replace("<", r"\u003c")
    template = (ROOT / "architecture.template.html").read_text(encoding="utf-8")
    (ROOT / "architecture.html").write_text(
        template.replace("__PAYLOAD__", payload), encoding="utf-8"
    )
    print(json.dumps({key: snapshot[key] for key in
                     ("status", "torch", "parameters", "data", "forward_batch", "causality")}, indent=2))
