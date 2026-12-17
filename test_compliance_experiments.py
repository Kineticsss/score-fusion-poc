import unittest

import numpy as np
import pandas as pd

import run_compliance_experiments as exp
from poc import obfuscate as ob


class ComplianceExperimentTests(unittest.TestCase):
    def make_pool(self):
        rows = []
        for group in range(70):
            label = 1 if group % 2 else -1
            for copy in range(2):
                rows.append({
                    "text": f"message {group} copy {copy}",
                    "y": label,
                    "source": "UCI" if label < 0 else "Kaggle-PH",
                    "group_id": f"G{group}",
                })
        return pd.DataFrame(rows)

    def test_grouped_split_is_repeatable_and_leakage_free(self):
        pool = self.make_pool()
        first = exp.make_grouped_split(pool, 42)
        again = exp.make_grouped_split(pool, 42)
        for part, repeated in zip(first, again):
            self.assertEqual(part.index.tolist(), repeated.index.tolist())
        groups = [set(part.group_id) for part in first]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])
        self.assertEqual(sum(len(part) for part in first), len(pool))

    def test_size_control_has_exact_requested_size(self):
        control = exp.size_matched_control_texts(["alpha scam", "beta scam"], 101, 9)
        self.assertEqual(len(control), 101)
        self.assertTrue(set(control) <= {"alpha scam", "beta scam"})
        with self.assertRaisesRegex(ValueError, "without training scam texts"):
            exp.size_matched_control_texts([], 1, 9)

    def test_loo_variant_generation_excludes_held_out_technique_and_keeps_pairs(self):
        frame = pd.DataFrame([
            {"text": "Claim your prize at https://claim.example.com", "group_id": "G1"},
            {"text": "Win a bonus at www.example.org", "group_id": "G2"},
        ])
        included = [tech for tech in ob.TECHNIQUES if tech != "url"]
        variants = exp.generate_variants(frame, included, 44, reset_each_technique=True)
        self.assertTrue(variants)
        self.assertTrue(all(row[2] != "url" for row in variants))
        self.assertTrue(all(row[0] != row[1] for row in variants))
        self.assertTrue(all(row[3] in {"G1", "G2"} for row in variants))

    def test_auc_uses_continuous_decision_scores(self):
        y = np.array([-1, -1, 1, 1])
        prediction = np.array([0, 0, 1, 1])
        scores = np.array([-0.8, -0.1, 0.1, 0.8])
        result = exp.classification_metrics(y, prediction, scores)
        self.assertEqual(result["AUC"], 1.0)
        self.assertEqual(result["n_scam"], 2)
        self.assertEqual(result["n_legit"], 2)
        self.assertLess(result["DR_ci_low"], result["DR"])
        self.assertLessEqual(result["DR"], result["DR_ci_high"])

    def test_promotion_false_positives_are_reported_separately(self):
        y = np.array([1, -1, -1, -1])
        prediction = np.array([1, 1, 1, 0])
        scores = np.array([0.8, 0.3, 0.2, -0.2])
        promotion = np.array([False, False, True, True])

        result = exp.classification_metrics(y, prediction, scores, promotion)

        self.assertEqual(result["n_non_scam"], 3)
        self.assertEqual(result["n_legit"], 1)
        self.assertEqual(result["n_promotion"], 2)
        self.assertAlmostEqual(result["FPR"], 2 / 3)
        self.assertEqual(result["FPR_legitimate"], 1.0)
        self.assertEqual(result["FPR_promotion"], 0.5)

    def test_grouped_split_keeps_promotion_class_disjoint_and_stratified(self):
        rows = []
        for class_name, label, count in (
            ("scam_candidate", 1, 21),
            ("legit_candidate", -1, 28),
            ("promotion_candidate", -1, 21),
        ):
            for group in range(count):
                rows.append({
                    "text": f"{class_name} {group}",
                    "y": label,
                    "source": "SMS",
                    "group_id": f"{class_name}-{group}",
                    "provisional_class": class_name,
                })
        train, validation, test = exp.make_grouped_split(pd.DataFrame(rows), 42)

        for part in (train, validation, test):
            self.assertGreater(part.provisional_class.eq("promotion_candidate").sum(), 0)
            self.assertTrue((part.loc[part.provisional_class.eq("promotion_candidate"), "y"] == -1).all())
        groups = [set(part.group_id) for part in (train, validation, test)]
        self.assertFalse(groups[0] & groups[1])
        self.assertFalse(groups[0] & groups[2])
        self.assertFalse(groups[1] & groups[2])

    def test_wilson_interval_handles_empty_groups(self):
        self.assertTrue(all(np.isnan(value) for value in exp.wilson_interval(0, 0)))
        low, high = exp.wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, low)

    def test_saved_metric_intervals_keep_empty_subgroups_as_nan(self):
        frame = pd.DataFrame([{
            "DR": 0.5, "n_scam": 2,
            "FPR": 0.25, "n_non_scam": 4,
            "FPR_legitimate": 0.25, "n_legit": 4,
            "FPR_promotion": np.nan, "n_promotion": 0,
        }])

        result = exp.add_saved_metric_intervals(frame)

        self.assertTrue(np.isnan(result.loc[0, "FPR_promotion_ci_low"]))
        self.assertTrue(np.isnan(result.loc[0, "FPR_promotion_ci_high"]))


if __name__ == "__main__":
    unittest.main()
