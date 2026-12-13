"""Reserve disjoint transfer tasks for a future, sealed final evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from dataset import read_verified_dataset
from verifier import verify


ROOT = Path(__file__).resolve().parent
SEED = 5017
SIZE = 505


def reserve(out: Path, source: Path):
    prior, splits = read_verified_dataset(source)
    seen = {tuple(map(int, row["prompt"][:-1].split("+"))) for rows in splits.values() for row in rows}
    rng = random.Random(SEED)
    files = {}
    manifest = {"schema": 1, "seed": SEED, "purpose": "reserved final transfer evaluation",
                "source_splits": {name: entry["sha256"] for name, entry in prior["splits"].items()},
                "splits": {}}
    for label in ("final_3x3", "final_2x3"):
        rows = []
        while len(rows) < SIZE:
            if label == "final_3x3":
                pair = tuple(sorted(rng.sample(range(100, 1000), 2)))
            else:
                pair = rng.randrange(10, 100), rng.randrange(100, 1000)
            if pair in seen:
                continue
            seen.add(pair)
            a, b = pair
            row = {"prompt": f"{a}+{b}=", "answer": str(a + b)}
            if not verify(row["prompt"], row["answer"]):
                raise ValueError("Failed final holdout arithmetic verification")
            rows.append(row)
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
        file = f"{label}.jsonl"
        files[file] = raw
        manifest["splits"][label] = {"file": file, "rows": len(rows),
                                     "sha256": hashlib.sha256(raw).hexdigest()}
    out.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        (out / name).write_bytes(raw)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "heldout/final-v1")
    args = parser.parse_args()
    print(json.dumps(reserve(args.out, ROOT / "data"), indent=2))
