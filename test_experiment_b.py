import unittest

from answer_order import normalize_generation, score_decimal_places, target_rows
from batching import IGNORE_INDEX, make_batch
from experiment_b import score_output
from tokenizer import Tokenizer


class AnswerOrderTests(unittest.TestCase):
    def test_reverse_labels_preserve_prompt_count_and_valid_eos(self):
        rows = [{"prompt": "95+25=", "answer": "120"}, {"prompt": "0+0=", "answer": "0"}]
        tokenizer = Tokenizer()
        ordered = target_rows(rows, True)
        self.assertEqual(ordered[0], {"prompt": "95+25=", "answer": "021"})
        self.assertEqual(rows[0]["answer"], "120")
        x, y = make_batch(rows, 16, tokenizer)
        xr, yr = make_batch(ordered, 16, tokenizer)
        self.assertEqual(x.shape, xr.shape)
        self.assertEqual((y != IGNORE_INDEX).tolist(), (yr != IGNORE_INDEX).tolist())
        self.assertEqual((y == tokenizer.eos_id).tolist(), (yr == tokenizer.eos_id).tolist())
        self.assertEqual(x[0, :7].tolist(), xr[0, :7].tolist())
        self.assertEqual(yr[0, 6:].tolist(), tokenizer.encode("021")[1:])

    def test_reversed_scoring_keeps_leading_zero_in_raw_form(self):
        tokenizer = Tokenizer()
        result = score_output({"prompt": "25+95=", "answer": "120"},
                              tokenizer.encode("021")[1:], tokenizer, "25+95=", True)
        self.assertEqual((result["raw_output"], result["generated"]), ("021", "120"))
        self.assertEqual(result["outcome"], "correct")
        self.assertEqual((result["carry_hits"], result["carry_targets"]), (2, 2))
        self.assertTrue(result["units_hit"])

    def test_missing_eos_remains_missing_after_reversal(self):
        tokenizer = Tokenizer()
        original = tokenizer.encode("021", end=False)[1:]
        content, normalized, ended = normalize_generation(original, tokenizer.eos_id, True)
        self.assertEqual(content, original)
        self.assertEqual(normalized, tokenizer.encode("120", end=False)[1:])
        self.assertFalse(ended)
        result = score_output({"prompt": "25+95=", "answer": "120"},
                              original, tokenizer, "25+95=", True)
        self.assertEqual(result["outcome"], "missing_eos")
        self.assertEqual(result["carry_hits"], 0)

    def test_premature_eos_and_carry_place_accuracy(self):
        tokenizer = Tokenizer()
        result = score_output({"prompt": "25+95=", "answer": "120"},
                              tokenizer.encode("0")[1:], tokenizer, "25+95=", True)
        self.assertTrue(result["premature_eos"])
        self.assertTrue(result["units_hit"])
        self.assertEqual(result["carry_hits"], 0)
        score = score_decimal_places("120", "130", True, [10, 100])
        self.assertEqual((score["carry_hits"], score["carry_targets"]), (1, 2))
        self.assertEqual((score["plain_hits"], score["plain_targets"]), (1, 1))
