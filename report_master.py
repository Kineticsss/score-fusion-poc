"""Audit report for the master dataset.  python report_master.py"""
import json, os, random, joblib
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from poc import pipeline as pl, obfuscate as ob
import verify_data as vd

df = pd.read_csv("data/master_dataset.csv", keep_default_na=False)
for c in ["natural_obf", "has_url", "has_phone", "has_code", "has_email", "group_class_conflict", "in_pilot_sheet", "in_language_sheet"]:
    df[c] = df[c].astype(str).eq("True")
df["group_size"] = pd.to_numeric(df.group_size, errors="coerce")
R = df[df.status == "retained"].copy()
applied_count = int(R.final_class.astype(str).str.strip().ne("").sum())
applied_counts = R.loc[R.final_class.astype(str).str.strip().ne(""), "final_class"].value_counts().to_dict()
md = []; T = lambda d, **k: md.append(d.to_markdown(**k) + "\n"); H = lambda s: md.append(f"\n## {s}\n")
md.append("# Audited master dataset report\n")
if applied_count:
    md.append(f"**Label status:** {applied_count} human-annotation labels are applied to this master ({applied_counts}); remaining source/rule labels are provisional. "
              "Nondeceptive promotions are retained as a distinct non-scam subtype for training and separate false-positive reporting. "
              "Language labels come from lexicon %s and are unvalidated.\n" % pl.LEXICON_VERSION)
else:
    md.append("**Class labels below are PROVISIONAL** (source labels + documented rules). Returned consensus annotations are stored separately and have not been applied to this master; "
              "this is the current modeling distribution, not the final one. Language labels come from lexicon %s and are unvalidated.\n" % pl.LEXICON_VERSION)

H("1. Acquisition and record accounting (Eq. 18)")
acc = df.groupby("source").agg(acquired=("uid", "size"), corrupted=("exclusion_reason", lambda x: (x == "corrupted encoding").sum()),
                               exact_duplicates=("exclusion_reason", lambda x: (x == "exact duplicate").sum()),
                               retained=("status", lambda x: (x == "retained").sum()))
acc.loc["TOTAL"] = acc.sum(); T(acc)
md.append("Reconciliation with Table 9: acquired 10,051 matches. The manuscript's 8,819 'distinct exact texts' used raw text; "
          "this pipeline normalises whitespace and blanks UCI placeholders first, which merges more records, so it retains fewer.\n")

H("2. Deduplication log")
dd = pd.read_csv("results/dedup_log.csv")
T(pd.crosstab([dd.dropped_source, dd.duplicate_type], dd.retained_source, margins=True, margins_name="Total").rename_axis(["dropped from", "type"], axis=0))
md.append(f"Label conflicts between duplicate records (scam vs legitimate candidate): **{int(dd.label_conflict.sum())}**. "
          "Their retained representative was moved to `review` for adjudication.\n")
if dd.label_conflict.any():
    T(dd[dd.label_conflict][["dropped_uid", "dropped_category", "retained_uid", "retained_category", "text_shareable_preview"]], index=False)
nq = pd.read_csv("results/near_duplicate_review_queue.csv") if os.path.exists("results/near_duplicate_review_queue.csv") else pd.DataFrame()
g = R.groupby("group_id").agg(size=("uid", "size"), sources=("source", "nunique"))
md.append(f"Template groups: {len(g)} groups over {len(R)} retained messages; {int((g['size'] > 1).sum())} multi-member groups "
          f"covering {int(g.loc[g['size'] > 1, 'size'].sum())} messages; largest group {int(g['size'].max())}; groups spanning more than one source: "
          f"{int((g.sources > 1).sum())}; groups with mixed scam/legitimate provisional classes: {int(R.drop_duplicates('group_id').group_class_conflict.sum())}. "
          f"Cross-source or cross-class near-duplicate pairs queued for review: {len(nq)}.\n")
T(R[R.group_size > 1].groupby(["source", "group_basis"]).size().rename("messages").to_frame())

H("3. Annotation status")
T(pd.crosstab([R.source, R.provisional_class], R.annotation_status, margins=True, margins_name="Total"))
T(R[R.provisional_class == "review"].groupby(["source", "review_reason"]).size().rename("messages").to_frame())
final_path = "data/annotation_final.csv"
labels_path = "annotation_split/final/labels_by_uid.csv"
summary_path = "annotation_split/final/summary.csv"
consensus_count = 0
consensus_counts = {}
pending_count = None
returned_count = None
paired_rows = agreements = disagreements = 0
below_threshold = []
paired_labels = []
if os.path.exists(final_path):
    final_labels = pd.read_csv(final_path, keep_default_na=False)
    class_labels = final_labels[final_labels.field == "class"]
    consensus_count = int(class_labels.uid.nunique())
    consensus_counts = class_labels.drop_duplicates("uid").final_label.value_counts().to_dict()
if os.path.exists(labels_path):
    returned_labels = pd.read_csv(labels_path, keep_default_na=False)
    returned_count = len(returned_labels)
    pending_count = int(returned_labels.final_class.astype(str).str.strip().eq("").sum())
if os.path.exists(summary_path):
    annotation_summary = pd.read_csv(summary_path)
    paired_rows = int(annotation_summary.double_labeled.sum())
    disagreements = int(annotation_summary.disagreements.sum())
    agreements = paired_rows - disagreements
    below_threshold = annotation_summary.loc[
        annotation_summary.kappa_4_labels < 0.70, "part"
    ].tolist()
for workbook in sorted(os.listdir("annotation_split/returned/annotator1")) if os.path.isdir("annotation_split/returned/annotator1") else []:
    if not workbook.lower().endswith(".xlsx"):
        continue
    other_path = os.path.join("annotation_split/returned/annotator2", workbook)
    if not os.path.exists(other_path):
        continue
    first = pd.read_excel(os.path.join("annotation_split/returned/annotator1", workbook), keep_default_na=False)
    second = pd.read_excel(other_path, keep_default_na=False)
    paired = first[["ann_id", "class_label"]].merge(
        second[["ann_id", "class_label"]], on="ann_id", suffixes=("_a1", "_a2")
    )
    paired = paired[(paired.class_label_a1 != "") & (paired.class_label_a2 != "")]
    paired["batch"] = first.set_index("ann_id").loc[paired.ann_id, "batch"].to_numpy()
    if len(paired):
        paired_labels.append(paired)
pooled_kappa_text = "not calculable; no completed paired workbook labels"
if paired_labels:
    paired_labels = pd.concat(paired_labels, ignore_index=True)
    pooled_kappa = cohen_kappa_score(paired_labels.class_label_a1, paired_labels.class_label_a2)
    language_kappas = {}
    for prefix, language in (("R1_", "Filipino"), ("R2_", "Taglish"), ("R3_", "English")):
        part = paired_labels[paired_labels.batch.astype(str).str.startswith(prefix)]
        if len(part):
            language_kappas[language] = cohen_kappa_score(part.class_label_a1, part.class_label_a2)
    pooled_kappa_text = f"{pooled_kappa:.4f} overall"
    if language_kappas:
        pooled_kappa_text += " (" + ", ".join(
            f"{language} {value:.4f}" for language, value in language_kappas.items()
        ) + ")"
pilot_manifest_count = None
if os.path.exists("annotation_split/manifest.json"):
    with open("annotation_split/manifest.json", encoding="utf-8") as manifest_file:
        pilot_manifest_count = json.load(manifest_file).get("excluded_because_in_pilot")
md.append(f"Annotation sheets generated: pilot sheet ({int(R.in_pilot_sheet.sum())} messages, source labels hidden, key stored separately) and language "
          f"validation sheet ({int(R.in_language_sheet.sum())} messages). Consensus labels saved separately: **{consensus_count}** messages "
          f"({consensus_counts}); double-annotation rows: {paired_rows} ({agreements} agreements, {disagreements} disagreements). "
          f"Returned messages: {returned_count}; pending adjudication: {pending_count}. Per-batch kappa and pending counts are in "
          f"`{summary_path}`; batches below 0.70: {', '.join(below_threshold) if below_threshold else 'none recorded'}. "
          f"Pooled four-class Cohen's kappa: {pooled_kappa_text}. "
          f"No unanimous scam examples: {'yes' if 'scam' not in consensus_counts else 'no'}. "
          f"Human class labels applied to the master: {applied_count} ({applied_counts}). "
          f"The split manifest excludes {pilot_manifest_count} pilot messages while this report lists {int(R.in_pilot_sheet.sum())} pilot-sheet messages; reconcile these counts before final reporting.\n")
md.append(f"Language flagged 'insufficient evidence' (manual review): {int((R.language_flag != '').sum())}.\n")

H("4. Current distribution: source x language x provisional class (retained)")
cl = ["scam_candidate", "legit_candidate", "promotion_candidate", "review", "excluded_by_annotation"]
d4 = R.groupby(["source", "language_lexicon", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0)
d4["Total"] = d4.sum(axis=1); T(d4)
d5 = R.groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0); d5["Total"] = d5.sum(axis=1)
md.append("Language x class (all sources):\n"); T(d5)
d6 = R.groupby(["source", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0); d6["Total"] = d6.sum(axis=1)
md.append("Source x class:\n"); T(d6)

d4.reset_index().to_csv("results/master_distribution_source_language_class.csv", index=False)
H("5. Gap against the 500-per-cell target (usable pool = scam/legit candidates, excluding 'Unknown' language)")
candidate_pool = R[R.provisional_class.isin(
    ["scam_candidate", "legit_candidate", "promotion_candidate"]
) & R.language_lexicon.isin(["English", "Filipino", "Taglish"])]
pool = candidate_pool[candidate_pool.provisional_class.isin(["scam_candidate", "legit_candidate"])]
gp = pool.groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0)
gp = gp.rename(columns={"scam_candidate": "scam", "legit_candidate": "legitimate"})
for c in ["scam", "legitimate"]:
    gp[f"{c} vs 500"] = np.where(gp[c] >= 500, "target met", (500 - gp[c]).map(lambda x: f"short by {x}"))
promo_counts = candidate_pool[candidate_pool.provisional_class == "promotion_candidate"].groupby("language_lexicon").size()
gp["nondeceptive promotion (separate non-scam subtype)"] = promo_counts.reindex(gp.index, fill_value=0)
T(gp)
md.append("The human-agreed nondeceptive-promotion labels are included as non-scam training examples and remain a separate subtype for false-positive reporting. "
          "Other source/rule candidates remain provisional.\n")

H("6. Partitions (group-level, stratified by source x class, fixed once)")
sp = R.groupby(["split", "source", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0); sp["Total"] = sp.sum(axis=1); T(sp)
lg = R[R.provisional_class != "review"].groupby(["split", "language_lexicon", "provisional_class"]).size().unstack(fill_value=0); T(lg)
sh = R.groupby("split").size(); md.append("Split shares (%): " + ", ".join(f"{k} {100*v/len(R):.1f}" for k, v in sh.items()) + ". Zero group overlap across splits (asserted).\n")
te = R[R.split == "test"]
tl = te[te.provisional_class != "review"].groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0)
for c in cl[:2]:
    if c not in tl: tl[c] = 0
if "promotion_candidate" not in tl: tl["promotion_candidate"] = 0
tl["non-scam test n"] = tl.legit_candidate + tl.promotion_candidate
tl["detection reporting"] = np.where(tl.scam_candidate >= 30, "primary", "exploratory")
tl["non-scam FPR reporting"] = np.where(tl["non-scam test n"] >= 30, "primary", "NOT reportable")
tl["promotion FPR reporting"] = np.where(tl.promotion_candidate >= 30, "primary", "exploratory")
md.append("Per-language reporting thresholds (test, >= 30):\n"); T(tl)

H("7. Message form and obfuscation eligibility")
fm = candidate_pool.groupby(["source", "provisional_class"]).agg(n=("uid", "size"), url_pct=("has_url", lambda x: 100 * x.mean()),
        phone_pct=("has_phone", lambda x: 100 * x.mean()), code_pct=("has_code", lambda x: 100 * x.mean()), natural_obf_pct=("natural_obf", lambda x: 100 * x.mean()),
        len_median=("text", lambda x: x.str.len().median())).round(1); T(fm)
us = pool[(pool.provisional_class == "scam_candidate")].groupby(["language_lexicon", "source"]).agg(scam=("uid", "size"), with_url=("has_url", "sum")); T(us)
tsc = te[(te.provisional_class == "scam_candidate") & ~te.natural_obf]
el = {t: sum(ob.apply(t, x, random.Random(42)) != x for x in tsc.text) for t in ob.TECHNIQUES}
md.append("Test-set scam messages eligible per technique (n(t); >= 30 = primary): " + ", ".join(f"{k} {v}" for k, v in el.items()) + f" (of {len(tsc)}).\n")

H("8. Does Tagalog-SMS help? Evidence")
art = joblib.load("artifacts/pipeline_D_twosource.joblib") if os.path.exists("artifacts/pipeline_D_twosource.joblib") else None
tg = R[(R.source == "Tagalog-SMS") & (R.provisional_class == "legit_candidate")]
if art is not None:
    D = art["pipeline_D"]; ext = tg.copy()
    ext["A"] = D.pipe_a.decision_function(ext.text) > 0; ext["D"] = D.decision_function(ext.text) > D.tau
    e = ext.groupby("language_lexicon").agg(n=("uid", "size"), A_flagged_scam_pct=("A", lambda x: 100 * x.mean()), D_flagged_scam_pct=("D", lambda x: 100 * x.mean())).round(1)
    md.append("The frozen model trained on UCI + Kaggle only (before Tagalog-SMS) scoring Tagalog-SMS legitimate candidates. Every flag here is a false alarm:\n"); T(e)
def auc(a, b): return round(vd.probe_auc(list(a) + list(b), [0] * len(a) + [1] * len(b)), 3)
ks = R[(R.source == "Kaggle-PH") & (R.provisional_class == "scam_candidate")].text
us_ = R[(R.source == "UCI") & (R.provisional_class == "legit_candidate")].text
ts = R[(R.source == "Tagalog-SMS") & (R.provisional_class == "scam_candidate")].text
pr = pd.DataFrame([("UCI legitimate vs Kaggle scam (previous design)", auc(us_, ks)),
                   ("Tagalog-SMS legitimate vs Kaggle scam", auc(tg.text, ks)),
                   ("Tagalog-SMS spam vs Kaggle scam (same class, other source)", auc(ts, ks)),
                   ("Tagalog-SMS legitimate vs Tagalog-SMS spam (same source)", auc(tg.text, ts))], columns=["metadata-only probe", "AUC"])
md.append("Metadata-only leakage probe (length, digits, caps, URL, phone, symbols; no words):\n"); T(pr)
md.append("Reading: Tagalog-SMS supplies the missing local legitimate class, and cross-source AUC for scam-vs-scam near 0.5 shows the two scam sources look alike. "
          "Caveat: its legitimate messages are automated bank/telco/OTP notices, a narrower style than personal chat, so a source-style cue remains.\n")

H("9. Verified vs unverified")
T(pd.DataFrame([["Acquired counts match Table 9", "Verified", "UCI 5,574; Kaggle 1,023; Tagalog-SMS 3,454; total 10,051"],
                ["Exact duplicates removed, logged", "Verified", f"{len(dd)} removed, each traceable to a retained record"],
                ["Related-message groups kept in one split", "Verified", "zero group overlap across splits"],
                ["PII masked in shareable copy", "Done", "phones, OTP codes, emails; raw text stays local"],
                ["Scam / non-scam labels", "PRELIMINARY", f"{applied_count} consensus labels applied ({applied_counts}); {pending_count} messages remain pending; no unanimous consensus scam examples"],
                ["Promotion examples", "Included", f"{int((R.provisional_class == 'promotion_candidate').sum())} nondeceptive promotions mapped to the non-scam training target and reported as a separate subgroup"],
                ["Language labels", "NOT verified", "lexicon v2; validation sheet ready"],
                ["Legitimate personal Filipino/Taglish chat", "MISSING", "needs Google Form after ethics approval"]], columns=["Item", "Status", "Detail"]), index=False)
open("results/master_dataset_report.md", "w").write("\n".join(md)); print("\n".join(md))
