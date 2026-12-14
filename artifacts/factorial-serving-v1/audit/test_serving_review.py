"""Offline public checks. With SERVING_PRIVATE, also validate both pinned archives."""

import copy
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_serving as public
import verify_archives as archives


ROOT = Path(os.environ.get("SERVING_REPO", public.DEFAULT_REPO))
ARTIFACT = ROOT / "artifacts/factorial-serving-v1"


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stages = public.read_csv(ARTIFACT / "cells.csv")
        cls.aggregates = public.read_csv(ARTIFACT / "aggregates.csv")

    def test_frozen_design_and_public_data(self):
        report, ratios = public.review(ROOT)
        self.assertEqual(
            (report["stages"], report["aggregates"], report["successes"]), (256, 64, 16384)
        )
        self.assertEqual(report["matched_cache_hashes_as_reported"], 5378)
        self.assertEqual(
            report["header_lengths_in_characters"], {"unique": [87], "shared": [27, 28, 29]}
        )
        self.assertEqual(len(ratios), 32)
        c32 = [r for r in ratios if r["concurrency"] == 32]
        self.assertEqual(
            [round(r["throughput_mean"], 3) for r in c32],
            [1.285, 1.002, 1.470, 1.010, 1.227, 1.003, 1.459, 1.004],
        )
        self.assertEqual(
            [round(r["first_text_p95_mean"], 3) for r in c32],
            [0.252, 1.053, 0.191, 0.958, 0.276, 1.003, 0.225, 0.962],
        )

    def test_duplicate_missing_inconsistent_and_nonfinite_stages_rejected(self):
        for rows in [self.stages[:-1], self.stages + [self.stages[0]]]:
            with self.assertRaises(ValueError):
                public.reconstruct(rows, self.aggregates)
        for field, value in [
            ("completion_tokens_per_s", "nan"),
            ("failed", "1"),
            ("ttft_p95_s", "inf"),
        ]:
            rows = copy.deepcopy(self.stages)
            rows[0][field] = value
            with self.assertRaises(ValueError):
                public.reconstruct(rows, self.aggregates)
        changed = copy.deepcopy(self.aggregates)
        changed[0]["mean_latency_p95_s"] = "1000"
        with self.assertRaises(ValueError):
            public.reconstruct(self.stages, changed)

    def test_linear_quantiles(self):
        self.assertAlmostEqual(archives.percentile(range(64), 95), 59.85)
        self.assertAlmostEqual(archives.percentile([22, 8, 9, 4], 50), 8.5)

    def test_metric_schema_requires_cache_state(self):
        example = ['vllm:cache_config_info{enable_prefix_caching="True"} 1.0']
        for key in archives.METRIC_NAMES:
            example.append("vllm:" + key + '{model_name="X",finished_reason="length"} 128.0')
        data = "\n".join(example).encode()
        self.assertEqual(archives.metrics(data, "X", True)["generation_tokens_total"], 128)
        for model, cache in [("X", False), ("Y", True)]:
            with self.assertRaises(ValueError):
                archives.metrics(data, model, cache)

    def test_malformed_rows(self):
        row = dict(
            ok=True,
            error=None,
            http_status=200,
            stream_done=True,
            non_text_output_seen=False,
            actual_model="example",
            prompt_tokens=10,
            completion_tokens=128,
            finish_reason="length",
            content_sha256="a" * 64,
            events=[dict(elapsed_s=x, utf8_bytes=1) for x in (1, 2)],
            ttft_s=1,
            latency_s=3,
            itl_stream_s=[1],
            tpot_s=1 / 127,
            started_at="2026-01-01T00:00:00+00:00",
            finished_at="2026-01-01T00:00:03+00:00",
        )
        self.assertEqual(archives.validate_row(row, "example"), 0)
        for key, val in [
            ("finish_reason", "stop"),
            ("completion_tokens", 127),
            ("ttft_s", 2),
            ("actual_model", "other"),
            ("http_status", 429),
            ("content_sha256", "invalid"),
            ("itl_stream_s", [3]),
        ]:
            with self.assertRaises(ValueError):
                archives.validate_row({**row, key: val}, "example")

    def test_unexpected_digest_paths_and_links_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.tar.gz"
            for name, kind in [
                ("../escape", tarfile.REGTYPE),
                ("/outside", tarfile.REGTYPE),
                ("output/manifest.json", tarfile.SYMTYPE),
                ("output/manifest.json", tarfile.LNKTYPE),
            ]:
                with tarfile.open(path, "w:gz") as tf:
                    item = tarfile.TarInfo(name)
                    item.type = kind
                    tf.addfile(item, io.BytesIO(b""))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    archives.verified_files(path, "rtx4090", {})
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with patch.dict(archives.PINS, rtx4090=digest):
                    with self.assertRaisesRegex(ValueError, "Unexpected"):
                        archives.verified_files(
                            path, "rtx4090", {"configuration": {"cells_per_hardware": []}}
                        )

    @unittest.skipUnless(os.getenv("SERVING_PRIVATE"), "private evidence not supplied")
    def test_pinned_archive_recomputation(self):
        result, rows, parity, ratios = archives.audit(ROOT, Path(os.environ["SERVING_PRIVATE"]))
        self.assertEqual((len(rows), len(parity), len(ratios)), (256, 16, 32))
        self.assertEqual(result["completion_tokens"], 2097152)
        self.assertEqual(result["measured_prompt_tokens"], 8615976)
        self.assertEqual(sum(x["active_samples"] for x in result["hardware"].values()), 14047)
        self.assertEqual(sum(r["hash_equal"] for r in parity), 5378)
        self.assertEqual(sum(r["hash_equal"] for r in parity if r["concurrency"] == 32), 1294)
        self.assertEqual(result["preemptions"], 0)
        for kind, hits, queries in [("shared", 454912, 513920), ("unique", 16384, 563612)]:
            r = result["prefix_conditions"][kind]["by_concurrency"]["32"]
            self.assertEqual((r["hit_tokens"], r["query_tokens"]), (hits, queries))
        for field in (
            "workload_id",
            "gpu_identity_measured",
            "content_sha256",
            "uuid",
            "started_at",
            "finished_at",
        ):
            self.assertNotIn(field, json.dumps([result, rows, parity, ratios]))


if __name__ == "__main__":
    unittest.main()
