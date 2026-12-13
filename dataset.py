"""Generate deterministic, auditable addition splits with Python 3.11."""

import argparse
import hashlib
import json
import random
from itertools import combinations_with_replacement
from pathlib import Path

from verifier import verify


def make_splits(seed: int = 42) -> dict[str, list[tuple[int, int]]]:
    pairs = list(combinations_with_replacement(range(100), 2))
    random.Random(seed).shuffle(pairs)

    ood_rng = random.Random(seed + 1)
    ood = {}
    while len(ood) < 505:
        left, right = sorted(ood_rng.sample(range(100, 1000), 2))
        ood[left, right] = None

    return {
        "train": pairs[:4040],
        "validation": pairs[4040:4545],
        "test_id": pairs[4545:],
        "test_ood": list(ood),
    }


def write_dataset(path: Path, seed: int) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "seed": seed, "splits": {}}
    for split, pairs in make_splits(seed).items():
        records = []
        for left, right in pairs:
            prompt = f"{left}+{right}="
            answer = str(left + right)
            if not verify(prompt, answer):
                raise ValueError(f"Verifier rejected generated record: {prompt}{answer}")
            records.append({"prompt": prompt, "answer": answer})
        content = "".join(json.dumps(row) + "\n" for row in records).encode("utf-8")
        filename = f"{split}.jsonl"
        (path / filename).write_bytes(content)
        manifest["splits"][split] = {
            "file": filename,
            "rows": len(records),
            "verified": len(records),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    (path / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    )
    return manifest


def read_verified_dataset(path: Path) -> tuple[dict, dict[str, list[dict[str, str]]]]:
    """Audit the stored files, including pair leakage across the actual splits."""
    manifest = json.loads((path / "manifest.json").read_bytes())
    if manifest["schema"] != 1:
        raise ValueError("Unsupported dataset schema")
    expected = make_splits(manifest["seed"])
    if manifest["splits"].keys() != expected.keys():
        raise ValueError("Unexpected dataset splits")

    seen = set()
    splits = {}
    for name, entry in manifest["splits"].items():
        if entry["file"] != f"{name}.jsonl":
            raise ValueError(f"{name}: unexpected filename")
        raw = (path / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name}: file hash differs from manifest")

        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != entry["rows"] or len(rows) != entry["verified"]:
            raise ValueError(f"{name}: row count differs from manifest")
        actual = []
        for row in rows:
            prompt, answer = row["prompt"], row["answer"]
            if not verify(prompt, answer):
                raise ValueError(f"{name}: invalid equation {prompt}{answer}")
            pair = tuple(map(int, prompt[:-1].split("+")))
            canonical = tuple(sorted(pair))
            if canonical in seen:
                raise ValueError(f"{name}: repeated operand pair {canonical}")
            seen.add(canonical)
            actual.append(pair)
        if actual != expected[name]:
            raise ValueError(f"{name}: operand order or membership differs from the seeded split")
        splits[name] = rows
    return manifest, splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.out, args.seed), indent=2))
