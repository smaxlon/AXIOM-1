import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from ablation_model import RotaryTransformer, rotate_pairs
from dataset import read_verified_dataset
from experiment_a import carry_places, compare_answer
from model import AxiomTransformer
from reserve_final_holdout import reserve
from tokenizer import Tokenizer


ROOT = Path(__file__).resolve().parent


class AblationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_paired_initialization_and_exact_parameter_difference(self):
        absolute = AxiomTransformer()
        rope = RotaryTransformer(absolute)
        params = dict(absolute.named_parameters())
        self.assertEqual(set(params) - dict(rope.named_parameters()).keys(), {"position_embedding.weight"})
        for name, value in rope.named_parameters():
            torch.testing.assert_close(value, params[name], rtol=0, atol=0)
            self.assertNotEqual(value.data_ptr(), params[name].data_ptr())
        self.assertEqual(sum(p.numel() for p in absolute.parameters()), 103055)
        self.assertEqual(sum(p.numel() for p in rope.parameters()), 102031)

    def test_rotary_dot_product_depends_on_relative_offset(self):
        query = torch.randn(4, dtype=torch.float64)
        key = torch.randn(4, dtype=torch.float64)
        freq = torch.tensor([1, 0.01], dtype=torch.float64)

        def at(x, pos):
            return rotate_pairs(x, (pos * freq).cos(), (pos * freq).sin())

        torch.testing.assert_close(at(query, 7) @ at(key, 10), at(query, 0) @ at(key, 3))

    def test_rotary_attention_is_causal_at_unseen_positions(self):
        model = RotaryTransformer(AxiomTransformer()).eval()
        ids = torch.arange(16)[None, :] % 15
        edited = ids.clone()
        edited[0, 12] = 8
        with torch.inference_mode():
            first = model(ids)
            second = model(edited)
        torch.testing.assert_close(first[:, :12], second[:, :12], rtol=0, atol=1e-6)
        self.assertGreater((first[:, 12:] - second[:, 12:]).abs().max().item(), 1e-5)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 17, dtype=torch.long))

    def test_diagnostic_carry_and_eos_examples(self):
        self.assertEqual(carry_places(48, 67), [10, 100])
        tokenizer = Tokenizer()
        row = {"prompt": "48+67=", "answer": "115"}
        missing_carry = compare_answer(row, tokenizer.encode("105")[1:], tokenizer, "048+067=")
        self.assertTrue(missing_carry["compatible_missed_carry"])
        self.assertFalse(missing_carry["too_short"])
        stopped = compare_answer(row, [tokenizer.eos_id], tokenizer, "048+067=")
        self.assertTrue(stopped["empty_eos"])
        self.assertFalse(stopped["reached_position_10"])

    def test_new_final_holdout_is_disjoint_and_deterministic(self):
        _, splits = read_verified_dataset(ROOT / "data")
        previous = {row["prompt"] for rows in splits.values() for row in rows}
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            manifest = reserve(path / "a", ROOT / "data")
            self.assertEqual(manifest, reserve(path / "b", ROOT / "data"))
            for entry in manifest["splits"].values():
                raw = (path / "a" / entry["file"]).read_bytes()
                self.assertEqual(raw, (path / "b" / entry["file"]).read_bytes())
                tasks = [json.loads(line)["prompt"] for line in raw.splitlines()]
                self.assertEqual(len(set(tasks)), 505)
                self.assertTrue(previous.isdisjoint(tasks))
                previous.update(tasks)
