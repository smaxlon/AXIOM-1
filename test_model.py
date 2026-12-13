import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn.functional import cross_entropy

from batching import IGNORE_INDEX, make_batch
from dataset import read_verified_dataset, write_dataset
from model import AxiomTransformer, ModelConfig
from tokenizer import Tokenizer


ROOT = Path(__file__).resolve().parent


class StoredDataTests(unittest.TestCase):
    def test_existing_files_pass_split_audit(self):
        manifest, splits = read_verified_dataset(ROOT / "data")
        self.assertEqual(sum(map(len, splits.values())), 5555)
        self.assertEqual(sum(entry["verified"] for entry in manifest["splits"].values()), 5555)

    def test_audit_catches_commuted_pair_even_with_matching_hash(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            manifest = write_dataset(path, 42)
            sample = json.loads((path / "train.jsonl").read_bytes().splitlines()[0])
            left, right = sample["prompt"][:-1].split("+")
            sample["prompt"] = f"{right}+{left}="
            validation = path / "validation.jsonl"
            rows = validation.read_bytes().splitlines(keepends=True)
            rows[0] = (json.dumps(sample) + "\n").encode()
            raw = b"".join(rows)
            validation.write_bytes(raw)
            manifest["splits"]["validation"]["sha256"] = hashlib.sha256(raw).hexdigest()
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repeated operand pair"):
                read_verified_dataset(path)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model = AxiomTransformer().eval()
        cls.tokenizer = Tokenizer()

    def test_shift_supervises_answer_eos_and_ignores_padding(self):
        rows = [{"prompt": "3+8=", "answer": "11"}, {"prompt": "0+0=", "answer": "0"}]
        inputs, targets = make_batch(rows, 16, self.tokenizer)
        self.assertEqual(inputs.tolist(), [[1, 6, 13, 11, 14, 4, 4], [1, 3, 13, 3, 14, 3, 0]])
        self.assertEqual(targets.tolist(), [
            [IGNORE_INDEX] * 4 + [4, 4, 2],
            [IGNORE_INDEX] * 4 + [3, 2, IGNORE_INDEX],
        ])

    def test_forward_and_answer_only_loss_on_real_batch(self):
        _, splits = read_verified_dataset(ROOT / "data")
        rows = splits["train"][:3]
        inputs, targets = make_batch(rows, self.model.config.context_size, self.tokenizer)
        with torch.inference_mode():
            logits = self.model(inputs)
            loss = cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX)
        self.assertEqual(logits.shape, (*inputs.shape, len(Tokenizer.tokens)))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(loss) and loss > 0)
        torch.testing.assert_close(logits.softmax(-1).sum(-1), torch.ones_like(inputs, dtype=torch.float))

    def test_each_attention_head_masks_future_and_normalizes(self):
        ids = torch.tensor([self.tokenizer.encode("41+69=", end=False)])
        trace = {}
        with torch.inference_mode():
            self.model(ids, trace=trace)
        future = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).triu(diagonal=1)
        for block in trace["blocks"]:
            weights = block["attention"]
            self.assertTrue(torch.equal(~block["allowed"], future))
            self.assertEqual(torch.count_nonzero(weights[..., future]).item(), 0)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))

    def test_changing_future_tokens_preserves_prefix_logits(self):
        before = self.tokenizer.encode("41+69=", end=False)
        after = self.tokenizer.encode("41+12=", end=False)
        prefix = len(self.tokenizer.encode("41+", end=False))
        with torch.inference_mode():
            original, changed = self.model(torch.tensor([before, after])).unbind()
        torch.testing.assert_close(original[:prefix], changed[:prefix], rtol=0, atol=1e-6)
        self.assertGreater((original[prefix:] - changed[prefix:]).abs().max().item(), 1e-5)

    def test_shorter_prompt_agrees_with_same_prefix_in_full_prompt(self):
        prefix = torch.tensor([self.tokenizer.encode("41+", end=False)])
        full = torch.tensor([self.tokenizer.encode("41+69=", end=False)])
        with torch.inference_mode():
            torch.testing.assert_close(self.model(prefix), self.model(full)[:, :prefix.size(1)])

    def test_context_limit_and_invalid_head_sizes(self):
        with self.assertRaises(ValueError):
            self.model(torch.zeros(1, 17, dtype=torch.long))
        with self.assertRaises(ValueError):
            ModelConfig(width=65)


if __name__ == "__main__":
    unittest.main()
