import unittest, numpy as np
import os
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import config_e as ce
from poc.test_cases import build_test_case_results

POS = ["win a free prize now click link", "claim your reward today send account number", "urgent you have won cash prize call now",
       "free entry weekly draw text win now", "your bonus is waiting claim prize link"] * 12
NEG = ["see you at lunch tomorrow", "your appointment is confirmed for monday", "thanks for the update talk later",
       "package delivered please check the door", "meeting moved to friday afternoon"] * 12

def build():
    X = POS + NEG; y = np.r_[np.ones(len(POS)), np.zeros(len(NEG))].astype(int)
    A = make_pipeline(TfidfVectorizer(analyzer="word", min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced", random_state=42)).fit(X, y)
    C = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True), LinearSVC(class_weight="balanced", random_state=42)).fit(X, y)
    return A, C, X, y

class T(unittest.TestCase):
    def setUp(self):
        self.A, self.C, self.X, self.y = build()
        rng = np.random.default_rng(0)
        self.obf = [t.replace("prize", "pr1ze").replace("claim", "cl4im").replace("free", "fr33") for t in POS[:30]]
        self.e = ce.ConfigE(self.A, self.C).fit(self.X, self.y, np.arange(len(self.X)), self.obf, np.arange(len(self.obf)))

    def test_reduces_to_d(self): self.assertLess(self.e.reduces_to_d(self.X + self.obf), 1e-9)
    def test_weights_in_unit_interval(self):
        r = self.e.score(self.X); self.assertTrue(((r["weight_A"] >= 0) & (r["weight_A"] <= 1)).all())
    def test_s_e_is_convex_mix(self):
        r = self.e.score(self.X); lo = np.minimum(r["z_A"], r["z_C"]); hi = np.maximum(r["z_A"], r["z_C"])
        self.assertTrue(((r["s_E"] >= lo - 1e-9) & (r["s_E"] <= hi + 1e-9)).all())
    def test_fpr_target_on_validation(self):
        s = self.e.score(self.X)["s_E"]; fpr = float((s[self.y == 0] > self.e.tau).mean()); self.assertLessEqual(fpr, self.e.fpr_star + 1e-12)
    def test_accepts_minus_one_plus_one_labels(self):
        y = np.where(self.y == 1, 1, -1)
        fitted = ce.ConfigE(self.A, self.C).fit(
            self.X, y, np.arange(len(self.X)), self.obf, np.arange(len(self.obf)))
        self.assertAlmostEqual(fitted.fpr_star, self.e.fpr_star)
        self.assertAlmostEqual(fitted.tau, self.e.tau)
        np.testing.assert_allclose(fitted.score(self.X)["s_E"], self.e.score(self.X)["s_E"])
    def test_fpr_threshold_rejects_empty_legitimate_scores(self):
        with self.assertRaisesRegex(ValueError, "without legitimate validation scores"):
            ce.tau_for_fpr([], 0.05)
    def test_deterministic_repeat(self):
        a = self.e.check_one("Claim your free prize now"); b = self.e.check_one("Claim your free prize now"); self.assertEqual(a, b)
    def test_empty_input_rejected(self):
        for bad in ("", "   ", None):
            r = self.e.check_one(bad); self.assertFalse(r["ok"]); self.assertIn("enter", r["message"].lower())
    def test_check_one_fields(self):
        r = self.e.check_one("see you at lunch tomorrow"); self.assertTrue(r["ok"])
        for k in ("label", "s_E", "z_A", "z_C", "weight_A", "weight_C", "threshold", "obfuscation_flags"): self.assertIn(k, r)
        self.assertAlmostEqual(r["weight_A"] + r["weight_C"], 1.0)
    def test_save_load_roundtrip(self):
        import tempfile, os
        p = os.path.join(tempfile.mkdtemp(), "e.pkl"); self.e.save(p); e2 = ce.ConfigE.load(p)
        np.testing.assert_allclose(self.e.score(self.X)["s_E"], e2.score(self.X)["s_E"])
    def test_uses_no_labels_at_inference(self):
        r1 = self.e.score(["abc def ghi"]); r2 = self.e.score(["abc def ghi"]); np.testing.assert_array_equal(r1["s_E"], r2["s_E"])
    def test_prototype_case_log_has_all_twelve_cases(self):
        path = os.path.join(os.path.dirname(__file__), "results", "prototype_test_cases.csv")
        self.assertTrue(os.path.exists(path))
        rows = pd.read_csv(path)
        self.assertEqual(len(rows), 12)
        self.assertEqual(set(rows["no"]), set(range(1, 13)))

    def test_live_prototype_case_table_includes_scores_and_validation_case(self):
        path = os.path.join(os.path.dirname(__file__), "results", "prototype_test_cases.csv")
        cases = pd.read_csv(path)
        class FixedD:
            tau = 0.1

            def decision_function(self, texts):
                return np.array([0.2 if text else 0.0 for text in texts])

        results = build_test_case_results(self.e, cases, FixedD())
        self.assertEqual(len(results), 15)
        self.assertEqual(
            list(results.columns),
            ["Case", "Test case", "Input", "Expected result", "z_A", "z_C",
             "g(x)", "s_E", "tau_E", "s_D", "tau_D", "Actual D result",
             "Actual result", "Interpretation"],
        )
        self.assertEqual(
            set(results["Case"]),
            {str(i) for i in range(2, 12)} | {"1a", "1b", "1c", "12a", "12b"},
        )
        language_cases = results[results["Case"].isin(["1a", "1b", "1c"])]
        self.assertTrue(language_cases["Test case"].str.contains("Filipino|English|Taglish").all())
        self.assertEqual(language_cases["Input"].nunique(), 3)
        self.assertTrue(language_cases["Expected result"].str.contains("Legitimate").all())

        invalid = results.loc[results["Case"] == "10"].iloc[0]
        self.assertIn("Rejected:", invalid["Actual result"])
        self.assertTrue(pd.isna(invalid["s_E"]))
        self.assertEqual(invalid["Actual D result"], "Not scored")

        conflict = results.loc[results["Case"] == "8"].iloc[0]
        expected_label = "Scam" if conflict["s_E"] > conflict["tau_E"] else "Legitimate"
        self.assertEqual(conflict["Actual result"], expected_label)
        self.assertEqual(conflict["Actual D result"], "Scam")

        repeated = results.loc[results["Case"] == "11"].iloc[0]
        self.assertIn("identical", repeated["Interpretation"])

if __name__ == "__main__": unittest.main()
