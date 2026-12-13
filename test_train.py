import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from batching import IGNORE_INDEX, make_batch
from model import AxiomTransformer
from serve_training import read_events
from tokenizer import Tokenizer
from train import answer_loss_sum, assess, audit_loss_mask, greedy_generate, train_step


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.tokenizer = Tokenizer()
        self.rows = [{"prompt": "3+8=", "answer": "11"}, {"prompt": "0+0=", "answer": "0"}]

    def test_loss_mask_zeroes_prompt_and_padding_gradients(self):
        _, labels = make_batch(self.rows, 16, self.tokenizer)
        self.assertEqual(audit_loss_mask(self.rows, self.tokenizer, 16, 2), 5)
        logits = torch.zeros(*labels.shape, len(Tokenizer.tokens), requires_grad=True)
        loss = answer_loss_sum(logits, labels)
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[labels == IGNORE_INDEX]).item(), 0)
        self.assertTrue(torch.all(logits.grad[labels != IGNORE_INDEX].abs().sum(dim=-1) > 0))

    def test_adamw_changes_weights_with_clipped_gradients(self):
        model = AxiomTransformer()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        before = parameters_to_vector(model.parameters()).detach().clone()
        inputs, labels = make_batch(self.rows, model.config.context_size, self.tokenizer)
        loss, count, raw_norm = train_step(model, optimizer, inputs, labels, 0.1)
        self.assertEqual(count, 5)
        self.assertGreater(loss, 0)
        self.assertGreater(raw_norm, 0.1)
        gradients = parameters_to_vector([p.grad for p in model.parameters()])
        self.assertLessEqual(gradients.norm().item(), 0.100001)
        self.assertGreater((parameters_to_vector(model.parameters()) - before).norm().item(), 0)
        self.assertTrue(all(state["step"].item() == 1 for state in optimizer.state.values()))

    def test_greedy_pass_appends_its_own_tokens_and_requires_eos(self):
        tokenizer = self.tokenizer
        prefix = tokenizer.encode("3+8=", end=False)
        one = tokenizer.token_to_id["1"]

        class Fixture(nn.Module):
            config = AxiomTransformer().config

            def forward(self, inputs):
                length = inputs.size(1)
                expected = prefix + [one, one][:length - len(prefix)]
                torch.testing.assert_close(inputs[0], torch.tensor(expected))
                logits = torch.zeros(1, length, len(Tokenizer.tokens))
                token = one if length < len(prefix) + 2 else tokenizer.eos_id
                logits[0, -1, token] = 4
                return logits

        with torch.inference_mode():
            generated = greedy_generate(Fixture(), torch.tensor([prefix]), 5, tokenizer.eos_id)
        self.assertEqual(generated[0], [one, one, tokenizer.eos_id])
        self.assertEqual(assess(self.rows[0], generated[0], tokenizer)["outcome"], "correct")
        self.assertEqual(assess(self.rows[0], generated[0][:-1], tokenizer)["outcome"], "missing_eos")

    def test_dashboard_reader_ignores_only_incomplete_last_line(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            event = {"kind": "start"}
            (path / "events.jsonl").write_bytes(json.dumps(event).encode() + b'\n{"kind":')
            self.assertEqual(read_events(path), [event])


if __name__ == "__main__":
    unittest.main()
