"""Independent public checks for Study 2. No original continuations required."""
import csv
import copy
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
STAGED = (HERE / "check_drive.py").is_file()
sys.path.insert(0, str(HERE if STAGED else HERE.parent / "scripts"))
try:
    import check_drive as audit
finally:
    sys.path.pop(0)
ARCHIVE = (HERE.parent / "repo" if STAGED else HERE.parent) / "artifacts" / "colab-archive"
RELEASE = HERE / "recovered" if STAGED else ARCHIVE / "recovered"


class TestMethods(unittest.TestCase):
    def test_keep_english_articles_and_repeated_terms(self):
        self.assertEqual(audit.words("The CAT, an A-1 cat!"), ["the","cat","an","a","1","cat"])
        self.assertEqual(audit.f1(0,0,0),1)
        self.assertEqual(audit.f1(0,0,5),0)
        self.assertAlmostEqual(audit.f1(2,4,3),4/7)
        with self.assertRaises(ValueError):
            audit.f1(3,2,5)

    def test_prefix_stops_on_the_first_mismatch(self):
        self.assertEqual(audit.agreement([1,2,3],[1,9,3]),(2,1))
        self.assertEqual(audit.agreement([1],[1,9]),(1,1))
        self.assertEqual(audit.agreement([1,2],[3,2]),(1,0))
        self.assertEqual(audit.agreement([],[]),(0,0))

    def test_allowlist_does_not_export_private_material(self):
        src = dict(prompt="private",reference="A cat cat",category="summarization")
        arms = {name: dict(**src,idx=0,token_ids=[1]*128,text="The cat cat cat",new_tokens=128,
                           tps=64.,latency_s=2.,sensitive_metadata="forbidden") for name in audit.ARMS}
        arms["n3"]["text"] = "the CAT CAT CAT!"
        arms["n3"]["token_ids"][5] = 2
        row = audit.fields(0,src,arms)
        self.assertTrue(all(isinstance(v,(int,float)) for k,v in row.items() if k != "category"))
        self.assertEqual(row["n3_overlap"],2)
        self.assertEqual(row["n3_normalized_equal"],1)
        self.assertEqual(row["n3_text_equal"],0)
        self.assertEqual(row["n3_matching_positions"],127)
        self.assertEqual(row["n3_prefix_tokens"],5)
        self.assertNotIn("private", str(row))
        self.assertNotIn("forbidden", str(row))
        arms["n3"]["prompt"] = "changed"
        with self.assertRaises(ValueError):
            audit.fields(0,src,arms)


class TestPublicReconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = audit.parse_pairs(RELEASE / "study2_pairs.csv")
        cls.result = audit.summarize(cls.rows)

    def test_exact_agreement_with_release(self):
        self.assertEqual(self.result,json.loads((RELEASE/"study2_summary.json").read_bytes()))
        self.assertEqual(audit.stable_csv(self.rows),(RELEASE/"study2_pairs.csv").read_bytes())
        audit.crosscheck(self.result, ARCHIVE/"source")
        self.assertEqual(self.result["seed"],42)
        with (RELEASE/"study2_pairs.csv").open() as f:
            for row in csv.DictReader(f):
                self.assertIn(row.pop("category"),audit.TASKS)
                self.assertTrue(all(v.replace(".","",1).isdigit() for v in row.values()))

    def test_all_ratios(self):
        r = self.result["results"]
        self.assertAlmostEqual(r["all"]["baseline"]["global_tps"],79.952011568)
        self.assertAlmostEqual(r["all"]["baseline"]["reference_f1"],.2827436045)
        expected = {"all": (1.3874068091,1.3245793711), "math_reasoning":(1.4603990042,1.3747410809),
                    "summarization":(1.3233636153,1.2793792479)}
        for group, ratios in expected.items():
            for arm, value in zip(("n3","n5"),ratios):
                row=r[group][arm]
                self.assertAlmostEqual(row["latency_ratio"],value)
                self.assertEqual(row["faster_pairs"],row["n"])
                self.assertEqual(row["normalized_match_count"],0)
                self.assertEqual(row["raw_text_match_count"],0)
                self.assertEqual(row["token_match_count"],0)
                self.assertAlmostEqual(row["latency_reduction_pct"],100*(1-1/value))

    def test_positional_agreement_is_not_prefix_agreement(self):
        for k, position, prefix in (("n3",262,154),("n5",279,135)):
            r=self.result["results"]["all"][k]
            self.assertAlmostEqual(r["position_rate"],position/3072)
            self.assertAlmostEqual(r["common_prefix_rate"],prefix/3072)
            self.assertAlmostEqual(r["mean_common_prefix_tokens"],prefix/24)

    def test_corrupt_grid_rejected(self):
        with self.assertRaises(ValueError):
            audit.summarize(self.rows[:-1])
        for k,v in [("prompt_id",3),("category","payload"),("n5_output_tokens",7),("n5_text_equal",1),
                    ("n3_prefix_tokens",128),("baseline_f1",.5),("n5_f1",float("nan")),
                    ("n3_latency_s",0),("baseline_latency_s",float("inf")),("raw_prompt","private")]:
            broken = copy.deepcopy(self.rows)
            broken[0][k] = v
            with self.assertRaises(ValueError,msg=k):
                audit.summarize(broken)

    def test_notebook_drift_rejected(self):
        broken = copy.deepcopy(self.rows)
        broken[0]["n5_latency_s"] += 0.001
        with self.assertRaises(ValueError):
            audit.crosscheck(audit.summarize(broken),ARCHIVE/"source")


if __name__ == "__main__":
    unittest.main()
