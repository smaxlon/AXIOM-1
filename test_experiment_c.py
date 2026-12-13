import unittest

import torch

from experiment_c import greedy_with_places, score_places
from model import AxiomTransformer
from place_value import NO_PLACE, PlaceValueTransformer, place_tensor, prompt_places
from tokenizer import Tokenizer
from train import greedy_generate


class PlaceValueTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.tokenizer = Tokenizer()

    def test_right_alignment_and_zero_codes_after_prompt(self):
        places = prompt_places("7+139=")
        self.assertEqual(places, [-1, 0, -1, 2, 1, 0, -1])
        self.assertEqual(place_tensor([places], 10).tolist(), [places + [NO_PLACE] * 3])
        self.assertEqual(prompt_places("7+139=", swapped=True), [-1, 0, -1, 0, 1, 2, -1])
        self.assertEqual(prompt_places("007+139="), [-1, 2, 1, 0, -1, 2, 1, 0, -1])

    def test_fixed_table_has_a_distinct_unseen_hundreds_code(self):
        model = PlaceValueTransformer(AxiomTransformer())
        self.assertFalse(model.place_table.requires_grad)
        self.assertNotIn("place_table", model.state_dict())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 103055)
        self.assertEqual(torch.count_nonzero(model.place_table[0]).item(), 0)
        self.assertFalse(torch.equal(model.place_table[1], model.place_table[3]))

    def test_null_features_match_baseline_logits_and_greedy(self):
        original = AxiomTransformer().eval()
        model = PlaceValueTransformer(original).eval()
        inputs = torch.tensor([self.tokenizer.encode("7+139=", end=False)])
        codes = place_tensor([[]], model.config.context_size)
        with torch.inference_mode():
            torch.testing.assert_close(original(inputs), model((inputs, codes[:, :inputs.size(1)])),
                                       atol=0, rtol=0)
            self.assertEqual(greedy_generate(original, inputs, 5, self.tokenizer.eos_id),
                             greedy_with_places(model, inputs, codes, self.tokenizer.eos_id, 5))

    def test_conditioned_decoder_is_causal_at_same_prompt_and_features(self):
        model = PlaceValueTransformer(AxiomTransformer()).eval()
        first = torch.tensor([self.tokenizer.encode("7+139=146", end=False)])
        second = first.clone()
        second[0, -1] = self.tokenizer.token_to_id["7"]
        codes = place_tensor([prompt_places("7+139=")], first.size(1))
        with torch.inference_mode():
            original = model((first, codes))
            changed = model((second, codes))
        torch.testing.assert_close(original[:, :-1], changed[:, :-1], atol=1e-6, rtol=0)
        self.assertGreater((original[:, -1] - changed[:, -1]).abs().max().item(), 1e-5)

    def test_digit_scores_right_align_and_penalize_missing_eos(self):
        row = {"prompt": "123+987=", "answer": "1110"}
        score = score_places(row, self.tokenizer.encode("10")[1:], self.tokenizer, row["prompt"])
        self.assertEqual(score["place_hits"], [True, True, False, False])
        score = score_places(row, self.tokenizer.encode("1110", end=False)[1:], self.tokenizer, row["prompt"])
        self.assertEqual(score["place_hits"], [False, False, False, False])
