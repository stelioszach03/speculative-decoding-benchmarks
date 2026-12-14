import unittest
from unittest.mock import patch
from types import SimpleNamespace
from functools import partial
import diagnose_study1 as audit
try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    raise unittest.SkipTest("Install the pinned study environment for CPU diagnostics") from exc
from diagnose_study1 import (
    observed_generation,
    score_summary,
    compare,
    frozen,
    ORIGINAL_GENERATE,
)


class Checks(unittest.TestCase):
    def test_ties(self):
        scores = torch.tensor([2.0, 1.0, 1.0, 2.0, 0.0])
        x = score_summary(scores, 3, 1)
        self.assertEqual((x["top_two_margin"], x["vanilla_minus_assisted"]), (0, 1))
        self.assertEqual(
            x["vanilla"], dict(argmax=False, best_rank=1, worst_rank=2, gap_to_top=0.0)
        )
        self.assertEqual(
            x["assisted"], dict(argmax=False, best_rank=3, worst_rank=4, gap_to_top=1.0)
        )

    def test_real_direct_observation(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

        def model(width):
            return Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=width,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=256,
                    tie_word_embeddings=True,
                    eos_token_id=1,
                    bos_token_id=2,
                )
            ).eval()

        t, d = model(108), model(100)
        with torch.no_grad():
            for m in (t, d):
                m.get_input_embeddings().weight.zero_()
                m.get_input_embeddings().weight[1].fill_(1.0)
                m.get_input_embeddings().weight[90].fill_(100.0)
                m.get_input_embeddings().weight[3].fill_(0.5)
        frozen.align_draft(t, d, width=108, previous=100, vocab=89)
        frozen.configure(t, d, pad=2)
        prefix = torch.tensor([[6, 7, 8, 3]])
        a, _, van = observed_generation(t, None, prefix, gpu=False, vocab=89)
        for reject in (False, True):
            if reject:
                with torch.no_grad():
                    d.get_input_embeddings().weight[4].fill_(5.0)
            ids, m = ORIGINAL_GENERATE(t, d, prefix, gpu=False, vocab=89)
            b, stat, assisted = observed_generation(t, d, prefix, gpu=False, vocab=89)
            self.assertEqual(ids, b)
            self.assertEqual(m["rounds"], stat["rounds"])
            self.assertEqual(
                (stat["verification_rounds"], stat["accepted"]),
                (64, 0) if reject else (8, 56),
            )
            self.assertIsNone(
                compare(
                    t,
                    prefix,
                    {"vanilla": (a, van), "assisted": (b, assisted)},
                    vocab=89,
                )
            )
        # Construct an explicit test mismatch on a copied vector to exercise
        # the fresh-prefix branch. The model and the real reruns are unchanged.
        alternative = list(b)
        alternative[4] = 2
        scores = assisted.clone()
        scores[4, 2] = scores[4].max() + 1
        x = compare(
            t,
            prefix,
            {"vanilla": (a, van), "assisted": (alternative, scores)},
            vocab=89,
        )
        self.assertEqual(x["position"], 4)
        self.assertTrue(x["fresh_no_cache"]["vanilla"]["argmax"])
        self.assertGreater(x["vanilla_assisted_linf"], 0)

    def test_all_repeats_and_content_free_output(self):
        # Independently exercise the orchestration code with tiny CPU inference.
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = Qwen2Config(
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            tie_word_embeddings=True,
        )
        t, d = (Qwen2ForCausalLM(config).eval() for _ in range(2))
        frozen.configure(t, d, pad=2)
        tokens = torch.tensor([[9, 8, 7, 2]])
        item = {
            "input_ids": tokens.tolist()[0],
            "input_sha256": audit.token_sha(tokens.tolist()[0]),
        }
        tokenizer = SimpleNamespace(
            eos_token_id=1, decode=lambda ids, **kw: "unpublished fixture"
        )
        args = t, d, tokenizer, item, tokens, "measured", 1, "AB"
        with patch.object(
            frozen, "generate_one", partial(ORIGINAL_GENERATE, gpu=False, vocab=89)
        ):
            reference_rows = audit.ORIGINAL_PAIR(*args)
        reference = {
            (item["input_sha256"], r["condition"], k): dict(r)
            for k in range(1, 5)
            for r in reference_rows
        }
        reference[(item["input_sha256"], "assisted", 3)]["text_sha256"] = "0" * 64
        with patch.object(
            audit,
            "observed_generation",
            partial(observed_generation, gpu=False, vocab=89),
        ):
            row = audit.inspect_pair(*args, reference)
        self.assertEqual(row["reproduced_by_repeat"], [True, True, False, True])
        for excluded in (
            b"input_ids",
            b"output_ids",
            b"unpublished fixture",
            b"latency_s",
            b"wall_ns",
        ):
            self.assertNotIn(excluded, audit.encoded(row))


if __name__ == "__main__":
    unittest.main()
