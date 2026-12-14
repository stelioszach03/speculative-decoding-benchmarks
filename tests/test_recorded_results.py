"""Unit and corruption tests for the offline Colab artifact audit."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "colab-archive" / "source"
from scripts import check_recorded_results as audit


class TestCalculations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.logs = audit.audit(ROOT)

    def test_latency_and_token_totals(self):
        rows = self.report["timings"]
        direct = [t for t in rows if t["total_time_s"] is not None]
        self.assertEqual(len(direct), 14)
        for t in direct:
            self.assertEqual(t["n"], 24)
            self.assertEqual(t["total_tokens"], 3072)
            self.assertAlmostEqual(t["global_tps"], 128 / t["mean_latency_s"], places=10)
            self.assertAlmostEqual(t["ratio_from_means"], t["printed_ratio"], delta=0.000001)
        qa = next(t for t in rows if t["suite"] == "qa" and t["model"] == "mismatch_b16")
        self.assertAlmostEqual(qa["ratio_from_means"], 0.3545496092714)
        self.assertAlmostEqual(qa["latency_change_pct"], 182.0479769, places=5)

    def test_no_invented_study2_baseline(self):
        rows = [t for t in self.report["timings"] if t["study"] == 2]
        baseline, three, five, math, summary = rows
        self.assertEqual(baseline["n"], math["n"] + summary["n"])
        for field in ("total_tokens", "total_time_s", "median_latency_s", "mean_request_tps", "global_tps"):
            self.assertIsNone(baseline[field])
        self.assertAlmostEqual(baseline["mean_latency_s"], 1.6009605)
        self.assertAlmostEqual(three["latency_change_pct"], -27.9230939, places=5)
        self.assertAlmostEqual(five["latency_change_pct"], -24.5043427, places=5)
        self.assertNotAlmostEqual((math["printed_ratio"] + summary["printed_ratio"]) / 2,
                                  three["ratio_from_means"], places=3)
        low, high = self.report["reconstruction"]["baseline_mean_feasible_interval_s"]
        self.assertGreater(low, 1.60096)
        self.assertLess(high, 1.600961)
        self.assertLess(low, high)
        for row in (three, five):
            for b in (low, high):
                self.assertAlmostEqual(row["printed_ratio"], b / row["mean_latency_s"], delta=.000000500001)

    def test_qa_and_output_agreement(self):
        q = self.report["quality"]
        self.assertEqual([x["baseline_normalized_matches"] for x in q], [None, 6, 6, 4, None, 0, 0])
        self.assertEqual([x["reference_em"] for x in q], [0, 0, 0, 0, None, None, None])
        self.assertIsNone(q[4]["reference_f1"])
        for x in q[1:4]:
            self.assertEqual(x["agreement_n"], 12)
            self.assertLess(x["f1_delta_rounding_high"], 0)
        for x in q[5:]:
            self.assertEqual(x["agreement_definition"], "position_match")
            self.assertEqual(x["agreement_n"], 24)
            self.assertIsNone(x["f1_delta_from_printed_baseline"])

    def test_partial_progress_and_plots(self):
        self.assertEqual(len(self.logs), 12 * 6 + 2 * 7)
        self.assertEqual(len(self.report["saved_plot_hashes"]), 4)
        points = self.report["plot_points"]
        self.assertEqual(len(points), 11)
        self.assertEqual([(p["x"], p["y"]) for p in points if p["plot"] == "study2_budget"],
                         [(3, 1.387407), (5, 1.324579)])

    def test_impossible_rates_and_counts(self):
        for x in ("nan", "inf", -1, 1.1, 0.123, True):
            with self.assertRaises(ValueError):
                audit.successes(x, 24)
        self.assertEqual(audit.successes(0.166667, 24), 4)

    def test_joint_rounding(self):
        rows = {k: {"baseline_latency_s": 1.4, "best_spec_latency_s": 1, "speedup": 1.4} for k in audit.CATS}
        low, high = audit.category_bounds(rows, 1)
        self.assertLessEqual(low, 1.4)
        self.assertGreaterEqual(high, 1.4)
        # Both displayed category ratios are individually consistent, but
        # the two speculative means cannot aggregate to the supplied mean.
        with self.assertRaises(ValueError):
            audit.category_bounds(rows, 1.000002)

    def test_idempotent_cli_and_corrupt_output(self):
        script = Path(audit.__file__)
        with tempfile.TemporaryDirectory() as temp:
            command = [sys.executable, "-B", str(script), "--root", str(ROOT)]
            subprocess.run([*command, "--write", temp], check=True, capture_output=True)
            verify = [*command, "--verify", temp]
            subprocess.run(verify, check=True, capture_output=True)
            exported = Path(temp) / "colab_timings.csv"
            exported.write_text("wrong\n")
            self.assertNotEqual(subprocess.run(verify, capture_output=True).returncode, 0)


class TestSourceDrift(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        (self.path / "data").mkdir(parents=True)
        for name in [audit.NOTEBOOK, "extracted_metrics.json", *("data/" + x for x in audit.CSVS)]:
            shutil.copyfile(ROOT / name, self.path / name)

    def corrupt(self, name, before, after):
        path = self.path / name
        original = path.read_text(encoding="utf-8")
        self.assertIn(before, original)
        path.write_text(original.replace(before, after, 1), encoding="utf-8")
        with self.assertRaises(ValueError):
            audit.audit(self.path)

    def test_tamper_with_proxy(self):
        self.corrupt("data/phase2_results.csv", "0.059029", "0.000000")

    def test_duplicate_configuration(self):
        self.corrupt("data/phase3_results.csv", "eagle3_n5", "eagle3_n3")

    def test_changed_aggregate_summary(self):
        self.corrupt("extracted_metrics.json", "31.588911112371072", "35.0")

    def test_changed_progress_print(self):
        self.corrupt(audit.NOTEBOOK, "latency=4.024s", "latency=9.024s")

    def test_changed_interpretation(self):
        self.corrupt(audit.NOTEBOOK, "SEED = 42", "SEED = 0")

    def test_changed_category_weight(self):
        self.corrupt(audit.NOTEBOOK, "math_reasoning    12", "math_reasoning    11")

    def test_missing_dataframe_rows(self):
        path = self.path / audit.NOTEBOOK
        nb = json.loads(path.read_text(encoding="utf-8"))
        saved = nb["cells"][9]["outputs"][1]["data"]["text/plain"]
        nb["cells"][9]["outputs"][1]["data"]["text/plain"] = saved[:-1]
        path.write_text(json.dumps(nb), encoding="utf-8")
        with self.assertRaises(ValueError):
            audit.audit(self.path)


if __name__ == "__main__":
    unittest.main()
