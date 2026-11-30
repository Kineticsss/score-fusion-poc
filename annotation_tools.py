"""Annotation utilities for manuscript 3.5.2-3.5.3.
  python annotation_tools.py queue                  build the prioritised work queue
  python annotation_tools.py kappa --task pilot     agreement between annotator1 and annotator2 + disagreement list
  python annotation_tools.py apply --task pilot     merge agreed + adjudicated labels into data/annotation_final.csv
Tasks: pilot, language, B2..B6. Annotators work independently; only the adjudicator sees both labels."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["scam", "legitimate", "nondeceptive_promotion", "insufficient_evidence"]
LANGS = ["Filipino", "English", "Taglish", "Unclear"]
TASKS = ["pilot", "language", "B2", "B3", "B4", "B5", "B6"]
SEED = 42


def task_sheet(task, res="results"):
    if task == "pilot":
        return pd.read_csv(f"{res}/annotation_pilot_sheet.csv", keep_default_na=False)[["uid", "text_shareable"]]
    if task == "language":
        return pd.read_csv(f"{res}/annotation_language_sheet.csv", keep_default_na=False)[["uid", "text_shareable"]]
    q = pd.read_csv(f"{res}/annotation_queue.csv", keep_default_na=False)
    return q[q.batch == task][["uid", "text_shareable"]]


def task_key(task, res="results"):
    f = {"pilot": "annotation_pilot_key.csv", "language": "annotation_language_key.csv"}.get(task, "annotation_queue_key.csv")
    k = pd.read_csv(f"{res}/{f}", keep_default_na=False)
    return k[k.batch == task] if "batch" in k else k


def ann_path(adir, task, who): return f"{adir}/{task}__{who}.csv"


def read_ann(adir, task, who):
    p = ann_path(adir, task, who)
    return pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else pd.DataFrame(columns=["uid", "label", "borderline", "note", "timestamp"])


def build_queue(data, res):
    df = pd.read_csv(f"{data}/master_dataset.csv", keep_default_na=False)
    R = df[df.status == "retained"].copy()
    R["pilot"] = R.in_pilot_sheet.astype(str).eq("True")
    fl = R.language_lexicon.isin(["Filipino", "Taglish", "Unknown"])
    cand = R.provisional_class.isin(["scam_candidate", "legit_candidate"])
    R["batch"] = ""
    def tag(mask, name):
        R.loc[mask & (R.batch == "") & ~R.pilot, "batch"] = name
    tag((R.provisional_class == "review") & fl, "B2")            # unscreened Filipino/Taglish/unknown
    tag(cand & fl, "B3")                                           # Filipino/Taglish candidates
    tag(R.provisional_class == "review", "B4")                     # remaining review pool (English)
    tag(R.provisional_class == "scam_candidate", "B5")             # English scam candidates (spam != scam)
    rest = R[(R.batch == "") & ~R.pilot & (R.provisional_class == "legit_candidate")]
    R.loc[rest.sample(min(200, len(rest)), random_state=SEED).index, "batch"] = "B6"   # sample check of English legitimate candidates
    Q = R[R.batch != ""].sample(frac=1, random_state=SEED).sort_values("batch", kind="stable")
    Q[["uid", "batch", "text_shareable"]].to_csv(f"{res}/annotation_queue.csv", index=False)
    Q[["uid", "batch", "source", "original_category", "provisional_class", "language_lexicon"]].to_csv(f"{res}/annotation_queue_key.csv", index=False)
    n = Q.groupby("batch").size()
    print(n.to_string()); tot = int(n.sum()) + 300
    print(f"Queue total (with 300 pilot): {tot}. At ~12 s/message, double annotation = about {tot*12/3600:.1f} h per annotator.")
    return n


def kappa(task, adir, res):
    a1, a2 = read_ann(adir, task, "annotator1"), read_ann(adir, task, "annotator2")
    m = a1.merge(a2, on="uid", suffixes=("_1", "_2"))
    total = len(task_sheet(task, res))
    print(f"Task {task}: annotator1 {len(a1)}, annotator2 {len(a2)}, both {len(m)} of {total}")
    if len(m) < 2: return
    k = cohen_kappa_score(m.label_1, m.label_2)
    print(f"Cohen's kappa = {k:.3f}  | raw agreement = {(m.label_1 == m.label_2).mean():.3f}  (threshold 0.70)")
    labs = sorted(set(m.label_1) | set(m.label_2))
    print(pd.DataFrame(confusion_matrix(m.label_1, m.label_2, labels=labs), index=[f"A1 {l}" for l in labs], columns=[f"A2 {l}" for l in labs]).to_string())
    key = task_key(task, res)
    if "source" in key:
        mm = m.merge(key[["uid", "source"]], on="uid")
        for s, g in mm.groupby("source"):
            if len(g) >= 10 and g.label_1.nunique() + g.label_2.nunique() > 2:
                print(f"  kappa within {s}: {cohen_kappa_score(g.label_1, g.label_2):.3f} (n={len(g)})")
    d = m[m.label_1 != m.label_2].merge(task_sheet(task, res), on="uid")
    d = d.rename(columns={"label_1": "label_annotator1", "label_2": "label_annotator2"})
    d.to_csv(f"{res}/annotation_{task}_disagreements.csv", index=False)
    print(f"{len(d)} disagreements -> results/annotation_{task}_disagreements.csv (for the adjudicator)")
    if task == "pilot" and k < 0.70:
        print("kappa < 0.70: revise the guide, discuss disagreements, then annotate the NEW pilot sample (results/annotation_pilot_resample.csv).")
        old = pd.read_csv(f"{res}/annotation_pilot_sheet.csv", keep_default_na=False).uid
        print("Resample: run build_master.py with a different pilot seed (documented) so the sheet excludes", len(old), "used ids.")


def apply(task, adir, res, data):
    a1, a2, aj = (read_ann(adir, task, w) for w in ["annotator1", "annotator2", "adjudicator"])
    m = a1.merge(a2, on="uid", suffixes=("_1", "_2"))
    ajm = dict(zip(aj.uid, aj.label))
    rows, pending = [], 0
    for _, r in m.iterrows():
        if r.label_1 == r.label_2: rows.append((r.uid, r.label_1, "agreement"))
        elif r.uid in ajm: rows.append((r.uid, ajm[r.uid], "adjudicated"))
        else: pending += 1
    fin = pd.DataFrame(rows, columns=["uid", "final_label", "basis"]); fin["task"] = task
    fin["field"] = "language" if task == "language" else "class"
    p = f"{data}/annotation_final.csv"
    old = pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else pd.DataFrame(columns=fin.columns)
    out = pd.concat([old, fin]).drop_duplicates(["uid", "field"], keep="last"); out.to_csv(p, index=False)
    print(f"{task}: {len(fin)} final labels ({int((fin.basis == 'agreement').sum())} agreed, {int((fin.basis == 'adjudicated').sum())} adjudicated); "
          f"{pending} disagreements still waiting for the adjudicator. Saved to {p}")
    if task == "language" and len(fin):
        key = task_key(task, res).merge(fin, on="uid")
        labs = ["English", "Filipino", "Taglish"]; kk = key[key.final_label.isin(labs) & key.language_lexicon.isin(labs)]
        if len(kk):
            print(f"Lexicon accuracy vs human labels: {(kk.language_lexicon == kk.final_label).mean():.3f} (n={len(kk)})")
            pr, rc, f1, _ = precision_recall_fscore_support(kk.final_label, kk.language_lexicon, labels=labs, zero_division=0)
            print(pd.DataFrame({"precision": pr, "recall": rc, "f1": f1}, index=labs).round(3).to_string())
            print(pd.DataFrame(confusion_matrix(kk.final_label, kk.language_lexicon, labels=labs), index=[f"human {l}" for l in labs], columns=[f"lexicon {l}" for l in labs]).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["queue", "kappa", "apply"]); ap.add_argument("--task", choices=TASKS, default="pilot")
    ap.add_argument("--dir", default="annotations"); ap.add_argument("--results", default="results"); ap.add_argument("--data", default="data")
    a = ap.parse_args()
    if a.cmd == "queue": build_queue(a.data, a.results)
    elif a.cmd == "kappa": kappa(a.task, a.dir, a.results)
    else: apply(a.task, a.dir, a.results, a.data)
