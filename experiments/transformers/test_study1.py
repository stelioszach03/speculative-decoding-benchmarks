"""Offline structural checks. Optional tiny random-model test runs only on CPU."""

from pathlib import Path
import copy
import json
import tempfile
import unittest

import analyze_study1 as analysis
from prepare_study1 import HERE, LOCK, encoded, file_sha, prompt, sha
from study1 import (
    LENGTH,
    PROTOCOL,
    align_draft,
    configure,
    generate_one,
    parity,
    schedule,
)


def fixture():
    rows = []
    for phase, repeat, index, order in schedule():
        for pos, arm in enumerate(order, 1):
            base = arm == "A"
            digest = sha(bytes([index]))
            ns = (
                (10 + index)
                * (100 if phase == "warmup" else 1)
                * (1 if base else 2)
                * 10**6
            )
            rows.append(
                dict(
                    phase=phase,
                    repeat=repeat,
                    order=order,
                    position=pos,
                    condition="vanilla" if base else "assisted",
                    prompt_id=str(index),
                    example_index=index,
                    input_sha256=digest,
                    input_tokens=100 + index,
                    input_bytes=400,
                    prompt_sha256=digest,
                    context_sha256=sha(b"same"),
                    output_sha256=digest,
                    text_sha256=digest,
                    wall_ns=ns,
                    latency_s=ns / 1e9,
                    cuda_ms=ns / 1e6,
                    peak_allocated_bytes=10,
                    output_tokens=LENGTH,
                    output_bytes=120,
                    eos_count=0,
                    split=PROTOCOL["split"],
                    token_match=True,
                    byte_match=True,
                    first_mismatch=None,
                    proposed=0 if base else 48,
                    accepted=0 if base else 32,
                    verification_rounds=0 if base else 32,
                    rounds=[] if base else [[2, 1], [1, 1]] * 16,
                )
            )
    return rows


class StudyChecks(unittest.TestCase):
    def test_counterbalanced_pairs_and_decomposition(self):
        pairs = analysis.validate(fixture())
        self.assertEqual(len(pairs), 96)
        for i in range(12):
            self.assertEqual(
                [
                    x["order"]
                    for x in pairs
                    if x["example_index"] == i and x["position"] == 1
                ],
                ["AB", "BA", "BA", "AB"],
            )
        stats, observations = analysis.analyze(pairs)
        self.assertEqual(len(observations), 48)
        self.assertAlmostEqual(stats["wall_speed_ratio"], 0.5)
        self.assertAlmostEqual(stats["accepted_per_proposed"], 2 / 3)
        self.assertEqual(stats["arms"]["vanilla"]["tokens"], 48 * 64)
        self.assertAlmostEqual(stats["output_tokens_per_round"], 2)
        self.assertAlmostEqual(stats["effective_round_cost_in_baseline_tokens"], 4)
        self.assertAlmostEqual(stats["question_resampling_sensitivity"]["p975"], 0.5)

    def test_no_unpaired_or_incomplete_runs(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            analysis.validate(rows[:-1])
        for key, wrong in [
            ("wall_ns", 0),
            ("repeat", 4),
            ("position", 2),
            ("input_tokens", 999),
            ("cuda_ms", float("nan")),
            ("output_tokens", 63),
            ("token_match", False),
            ("verification_rounds", 5),
            ("input_sha256", "0" * 64),
        ]:
            sample = copy.deepcopy(rows)
            sample[2][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                analysis.validate(sample)

    def test_keep_mismatches_even_when_rendered_text_matches(self):
        rows = fixture()
        rows[3]["output_sha256"] = sha(b"other")
        for row in rows[2:4]:
            row.update(token_match=False, first_mismatch=4)
        stats, _ = analysis.analyze(analysis.validate(rows))
        self.assertEqual(stats["pairs"], 48)
        self.assertEqual(stats["token_match_pairs"], 47)
        self.assertEqual(stats["byte_match_pairs"], 48)
        self.assertEqual(stats["nonrepeatable_questions"]["assisted"], 1)
        self.assertEqual(parity([1, 2, 3], [1, 4, 3]), 1)
        self.assertIsNone(parity([1, 2], [1, 2]))

    def test_source_and_output_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = folder / "rows.jsonl"
            rows.write_bytes(b"".join(map(encoded, fixture())))
            manifest = folder / "manifest.json"
            manifest.write_bytes(
                encoded(
                    dict(
                        protocol=PROTOCOL,
                        assets=LOCK,
                        source_sha256=file_sha(HERE / "study1.py"),
                        preparation_sha256=file_sha(HERE / "prepare_study1.py"),
                        lock_sha256=file_sha(HERE / "study1_lock.json"),
                    )
                )
            )
            done = folder / "complete.json"
            done.write_bytes(
                encoded(
                    dict(rows_sha256=file_sha(rows), manifest_sha256=file_sha(manifest))
                )
            )
            self.assertEqual(len(analysis.load(folder)), 96)
            rows.write_bytes(rows.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "digest"):
                analysis.load(folder)

    def test_template_and_id_counter(self):
        built = prompt({"context": "x" * 1420, "question": "  question  "})
        self.assertEqual(
            built,
            "Return ONLY the exact answer span from the context. No explanation.\n"
            "Context:\n" + "x" * 1400 + "\n\nQuestion: question\nAnswer:",
        )
        self.assertEqual(sum(1 for x in schedule() if x[0] == "warmup"), 1)
        self.assertEqual(len(json.loads(encoded(PROTOCOL))["inputs_sha256"]), 64)

    def test_tiny_cpu_direct_greedy_and_tail_mask(self):
        try:
            import torch
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("Install pinned torch and transformers to check generation")
        torch.set_num_threads(1)
        torch.manual_seed(42)

        def create(n):
            return Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=n,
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

        target, draft = create(108), create(100)
        original = target.get_input_embeddings().weight.clone()
        with self.assertRaises(ValueError):
            align_draft(target, draft, width=108, previous=100, vocab=101)
        align_draft(target, draft, width=108, previous=100, vocab=89)
        self.assertTrue(torch.equal(original, target.get_input_embeddings().weight))
        self.assertEqual(
            float(draft.get_input_embeddings().weight[100:].detach().abs().sum()), 0
        )
        configure(target, draft, pad=2)
        prefix = torch.tensor([[8, 11, 5, 2, 3]])
        vanilla, _ = generate_one(target, None, prefix, gpu=False, vocab=89)
        assisted, metrics = generate_one(target, draft, prefix, gpu=False, vocab=89)
        self.assertEqual(len(vanilla), 64)
        self.assertEqual(vanilla, assisted)
        self.assertTrue(all(x < 89 for x in assisted))
        self.assertGreater(metrics["proposed"], 0)
        self.assertEqual(metrics["verification_rounds"] + metrics["accepted"], 64)


if __name__ == "__main__":
    unittest.main()
