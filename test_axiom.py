import hashlib
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dataset import make_splits, write_dataset
from tokenizer import Tokenizer
from verifier import verify


class DataTests(unittest.TestCase):
    def test_splits_are_disjoint_by_unordered_pair(self):
        splits = make_splits()
        self.assertEqual([len(s) for s in splits.values()], [4040, 505, 505, 505])
        for records in splits.values():
            self.assertTrue(all(a <= b for a, b in records))
            self.assertEqual(len(records), len(set(records)))
        for left, right in combinations(splits.values(), 2):
            self.assertTrue(set(left).isdisjoint(right))

    def test_length_distribution(self):
        for name, pairs in make_splits().items():
            if name == "test_ood":
                self.assertTrue(all(100 <= a < b <= 999 for a, b in pairs))
            else:
                self.assertTrue(all(0 <= a <= b <= 99 for a, b in pairs))

    def test_reproducibility_and_manifest(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            manifest = write_dataset(Path(first), 42)
            self.assertEqual(manifest, write_dataset(Path(second), 42))
            self.assertNotEqual(make_splits(42)["train"], make_splits(43)["train"])
            for entry in manifest["splits"].values():
                raw = (Path(first) / entry["file"]).read_bytes()
                self.assertEqual(raw, (Path(second) / entry["file"]).read_bytes())
                self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
                rows = [json.loads(line) for line in raw.splitlines()]
                self.assertEqual(len(rows), entry["rows"])
                for row in rows:
                    self.assertTrue(verify(row["prompt"], row["answer"]))


class VerifierTests(unittest.TestCase):
    def test_known_answers_and_carry_chains(self):
        for prompt, answer in [("0+0=", "0"), ("9+1=", "10"), ("999+1=", "1000")]:
            with self.subTest(prompt=prompt):
                self.assertTrue(verify(prompt, answer))

    def test_rejects_bad_answers_and_invalid_syntax(self):
        for prompt, answer in [
            ("99+1=", "90"), ("9+1=", "010"), ("9+1=", "10\n"),
            ("09+1=", "10"), ("9+1", "10"), ("9*1=", "9"), ("９+1=", "10"),
        ]:
            with self.subTest(prompt=prompt, answer=answer):
                self.assertFalse(verify(prompt, answer))


class TokenizerTests(unittest.TestCase):
    def test_round_trip_and_prompt_prefix(self):
        tokenizer = Tokenizer()
        sequence = tokenizer.encode("97+8=105")
        prefix = tokenizer.encode("97+8=", end=False)
        self.assertEqual(sequence[:len(prefix)], prefix)
        self.assertEqual(tokenizer.decode(sequence), "97+8=105")
        self.assertEqual(sequence[0], tokenizer.bos_id)
        self.assertEqual(sequence[-1], tokenizer.eos_id)

    def test_rejects_unknown_characters_and_invalid_ids(self):
        tokenizer = Tokenizer()
        with self.assertRaises(ValueError):
            tokenizer.encode("8 * 8")
        for ids in ([1, 0, 2], [1, -1, 2], [1, 15, 2], [1, 3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                tokenizer.decode(ids)


if __name__ == "__main__":
    unittest.main()
