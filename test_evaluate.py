import math
import unittest

import torch
from torch import nn

from evaluate import check_context, classify, count_carries, position_exposure, summarize, teacher_forced
from model import AxiomTransformer, ModelConfig
from tokenizer import Tokenizer


class BenchmarkTests(unittest.TestCase):
    def test_carries_include_propagation_and_leading_carry(self):
        self.assertEqual(count_carries(0, 0), 0)
        self.assertEqual(count_carries(11, 22), 0)
        self.assertEqual(count_carries(95, 8), 2)
        self.assertEqual(count_carries(999, 1), 3)

    def test_shifted_position_exposure_counts_prompt_and_eos_correctly(self):
        inputs, targets = position_exposure([{"prompt":"9+99=", "answer":"108"}], Tokenizer(), 16)
        self.assertEqual(inputs, [1] * 9 + [0] * 7)
        self.assertEqual(targets, [0] * 5 + [1] * 4 + [0] * 7)

    def test_teacher_metrics_exclude_prompt_and_padding(self):
        class UniformHead(nn.Module):
            config = ModelConfig()

            def forward(self, inputs):
                return torch.zeros(*inputs.shape, self.config.vocab_size)

        with torch.inference_mode():
            rows, positions = teacher_forced(UniformHead(), [
                {"prompt":"9+99=", "answer":"108"}, {"prompt":"0+0=", "answer":"0"},
            ], Tokenizer())
        self.assertEqual([row["target_tokens"] for row in rows], [4, 2])
        self.assertEqual(sum(p["tokens"] for p in positions), 6)
        self.assertAlmostEqual(sum(row["nll"] for row in rows) / 6, math.log(15), places=6)

    def test_group_mean_weights_by_target_count(self):
        rows = [{"models": {"m": {"target_tokens": count, "target_hits": 1, "nll": loss, "outcome": "correct"}}}
                for count, loss in [(2, 4), (6, 6)]]
        result = summarize(rows, "m")
        self.assertEqual(result["target_tokens"], 8)
        self.assertEqual(result["token_hits"], 2)
        self.assertEqual(result["loss"], 1.25)

    def test_error_buckets_are_disjoint_and_context_boundary_is_real(self):
        self.assertEqual(classify({"outcome":"missing_eos"}), "missing_eos")
        self.assertEqual(classify({"outcome":"wrong_sum", "generated":"99", "answer":"100"}), "wrong_length")
        self.assertEqual(classify({"outcome":"wrong_sum", "generated":"110", "answer":"100"}), "delta_10")
        with torch.inference_mode():
            result = check_context(AxiomTransformer().eval(), Tokenizer())
        self.assertEqual(result["accepted_shape"], [1, 16, 15])
        self.assertEqual(result["rejected"], 17)
