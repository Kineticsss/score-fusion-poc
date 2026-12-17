import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from argparse import Namespace

import pandas as pd

import split_review_set as s


class SplitReviewSetTests(unittest.TestCase):
    def test_export_annotation_final_format(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "annotation_final.csv"
            pd.DataFrame([
                {"uid": "X-00001", "final_label": "Filipino", "basis": "agreement", "task": "language", "field": "language"}
            ]).to_csv(fp, index=False)
            fin = pd.DataFrame([
                {"uid": "X-00001", "final_class": "scam", "basis": "agreement", "part": "R1_Filipino_p1"},
                {"uid": "X-00002", "final_class": "legitimate", "basis": "adjudicated", "part": "R1_Filipino_p1"},
            ])

            count = s.export_annotation_final(fp, fin)
            out = pd.read_csv(fp, keep_default_na=False)

            self.assertEqual(count, 3)
            self.assertEqual(set(out.columns), {"uid", "final_label", "basis", "task", "field"})
            self.assertEqual(len(out[(out.field == "class") & out.uid.isin(["X-00001", "X-00002"])]), 2)
            self.assertEqual(len(out[out.field == "language"]), 1)

    def test_export_removes_pending_class_label(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "annotation_final.csv"
            pd.DataFrame([
                {"uid": "X-00001", "final_label": "scam", "basis": "agreement", "task": "old", "field": "class"}
            ]).to_csv(fp, index=False)
            fin = pd.DataFrame([
                {"uid": "X-00001", "final_class": "", "basis": "pending adjudication", "part": "R1_Filipino_p1"}
            ])

            s.export_annotation_final(fp, fin)
            out = pd.read_csv(fp, keep_default_na=False)
            self.assertFalse(((out.field == "class") & (out.uid == "X-00001")).any())

    def test_read_submission_rejects_invalid_labels(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "returned.csv"
            pd.DataFrame([
                {"ann_id": "R1-1001", "class_label": "scam"},
                {"ann_id": "R1-1002", "class_label": "not_a_label"},
            ]).to_csv(fp, index=False)
            d = s.read_submission(fp.with_suffix(""), "annotator1", "R1_Filipino_p1")
            self.assertEqual(d.loc[0, "label"], "scam")
            self.assertEqual(d.loc[1, "label"], "")

    def test_read_any_prefers_most_recent_file(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "returned"
            csv = base.with_suffix(".csv")
            xlsx = base.with_suffix(".xlsx")
            pd.DataFrame([{"class_label": "csv"}]).to_csv(csv, index=False)
            pd.DataFrame([{"class_label": "xlsx"}]).to_excel(xlsx, index=False)
            old = time.time() - 60
            os.utime(csv, (old, old))
            self.assertEqual(s.read_any(base).loc[0, "class_label"], "xlsx")

    def _write_merge_case(self, root, key_rows, labels1, labels2, todo_rows=None):
        root = Path(root)
        out = root / "annotation_split"
        data = root / "data"
        part = "R1_Filipino_p1"
        (out / "_private").mkdir(parents=True)
        (out / "returned" / "annotator1").mkdir(parents=True)
        (out / "returned" / "annotator2").mkdir(parents=True)
        (out / "adjudicator").mkdir(parents=True)
        data.mkdir()
        (out / "manifest.json").write_text(json.dumps({
            "annotators": ["annotator1", "annotator2"],
            "parts": [{"part": part}],
        }), encoding="utf-8")
        pd.DataFrame(key_rows).to_csv(out / "_private" / f"key_{part}.csv", index=False)
        for name, labels in [("annotator1", labels1), ("annotator2", labels2)]:
            if labels is not None:
                pd.DataFrame(labels).to_csv(out / "returned" / name / f"{part}.csv", index=False)
        all_uids = [uid for row in key_rows for uid in row["applies_to_uids"].split(";")]
        pd.DataFrame({"uid": all_uids}).to_csv(data / "master_dataset.csv", index=False)
        if todo_rows is not None:
            pd.DataFrame(todo_rows).to_csv(
                out / "adjudicator" / f"{part}_adjudicator_todo.csv", index=False)
        return Namespace(out=str(out), part=part, no_xlsx=True,
                         master=str(data / "master_dataset.csv")), out

    def test_double_assigned_single_label_remains_pending(self):
        with tempfile.TemporaryDirectory() as td:
            args, out = self._write_merge_case(
                td,
                [{"ann_id": "A1", "assigned_to": "both", "applies_to_uids": "X-00001"}],
                [{"ann_id": "A1", "class_label": "scam"}],
                None,
            )
            s.cmd_merge(args)
            final = pd.read_csv(out / "final" / "labels_by_uid.csv", keep_default_na=False)
            self.assertEqual(final.loc[0, "final_class"], "")
            self.assertEqual(final.loc[0, "basis"], "awaiting second annotator")

    def test_merge_appends_new_disagreements_without_overwriting_adjudication(self):
        with tempfile.TemporaryDirectory() as td:
            args, out = self._write_merge_case(
                td,
                [
                    {"ann_id": "A1", "assigned_to": "both", "applies_to_uids": "X-00001"},
                    {"ann_id": "A2", "assigned_to": "both", "applies_to_uids": "X-00002"},
                ],
                [{"ann_id": "A1", "class_label": "scam"},
                 {"ann_id": "A2", "class_label": "scam"}],
                [{"ann_id": "A1", "class_label": "legitimate"},
                 {"ann_id": "A2", "class_label": "legitimate"}],
                [{"ann_id": "A1", "text": "old text", "a1_label": "scam",
                  "a2_label": "legitimate", "a1_borderline": "", "a2_borderline": "",
                  "final_label": "legitimate", "final_note": "keep this decision"}],
            )
            s.cmd_merge(args)
            s.cmd_merge(args)
            todo = pd.read_csv(out / "adjudicator" / f"{args.part}_adjudicator_todo.csv",
                               keep_default_na=False)
            self.assertEqual(todo["ann_id"].tolist(), ["A1", "A2"])
            self.assertEqual(todo.loc[0, "final_note"], "keep this decision")
            self.assertEqual(todo.loc[1, "final_label"], "")

    def test_build_units_collapses_identical_templates(self):
        rev = pd.DataFrame([
            {"batch": "R1_Filipino", "group_id": "G1", "uid": "X-00001", "text_shareable": "same",
             "source": "UCI", "review_reason": "", "group_class_conflict": False,
             "group_basis": "identical template copy"},
            {"batch": "R1_Filipino", "group_id": "G1", "uid": "X-00002", "text_shareable": "same",
             "source": "UCI", "review_reason": "", "group_class_conflict": False,
             "group_basis": "identical template copy"},
        ])
        units = s.build_units(rev)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["applies_to"], 2)
        self.assertEqual(units[0]["applies_to_uids"], "X-00001;X-00002")


if __name__ == "__main__":
    unittest.main()
