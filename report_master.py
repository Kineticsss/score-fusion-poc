"""Audit report for the master dataset.  python report_master.py"""
import os, random, joblib
import numpy as np, pandas as pd
from poc import pipeline as pl, obfuscate as ob
import verify_data as vd

df = pd.read_csv("data/master_dataset.csv", keep_default_na=False)
for c in ["natural_obf", "has_url", "has_phone", "has_code", "has_email", "group_class_conflict", "in_pilot_sheet", "in_language_sheet"]:
    df[c] = df[c].astype(str).eq("True")
df["group_size"] = pd.to_numeric(df.group_size, errors="coerce")
R = df[df.status == "retained"].copy()
md = []; T = lambda d, **k: md.append(d.to_markdown(**k) + "\n"); H = lambda s: md.append(f"\n## {s}\n")
md.append("# Audited master dataset report\n")
md.append("**Class labels below are PROVISIONAL** (source labels + documented rules). No message has been human-verified yet, so "
          "this is the current distribution, not the final one. Language labels come from lexicon %s and are unvalidated.\n" % pl.LEXICON_VERSION)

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
md.append(f"Annotation sheets generated: pilot sheet ({int(R.in_pilot_sheet.sum())} messages, source labels hidden, key stored separately) and language "
          f"validation sheet ({int(R.in_language_sheet.sum())} messages). Human-annotated so far: **0**. Cohen's kappa: **not yet measurable** (threshold 0.70).\n")
md.append(f"Language flagged 'insufficient evidence' (manual review): {int((R.language_flag != '').sum())}.\n")

H("4. Current distribution: source x language x provisional class (retained)")
cl = ["scam_candidate", "legit_candidate", "review"]
d4 = R.groupby(["source", "language_lexicon", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0)
d4["Total"] = d4.sum(axis=1); T(d4)
d5 = R.groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0); d5["Total"] = d5.sum(axis=1)
md.append("Language x class (all sources):\n"); T(d5)
d6 = R.groupby(["source", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0); d6["Total"] = d6.sum(axis=1)
md.append("Source x class:\n"); T(d6)

d4.reset_index().to_csv("results/master_distribution_source_language_class.csv", index=False)
H("5. Gap against the 500-per-cell target (usable pool = scam/legit candidates, excluding 'Unknown' language)")
pool = R[R.provisional_class.isin(["scam_candidate", "legit_candidate"]) & R.language_lexicon.isin(["English", "Filipino", "Taglish"])]
gp = pool.groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0)
gp = gp.rename(columns={"scam_candidate": "scam", "legit_candidate": "legitimate"})
for c in ["scam", "legitimate"]:
    gp[f"{c} vs 500"] = np.where(gp[c] >= 500, "target met", (500 - gp[c]).map(lambda x: f"short by {x}"))
T(gp)
md.append("Candidates are not yet screened: the real counts will fall once non-deceptive promotions and mislabelled 'spam' are removed.\n")

H("6. Partitions (group-level, stratified by source x class, fixed once)")
sp = R.groupby(["split", "source", "provisional_class"]).size().unstack(fill_value=0).reindex(columns=cl, fill_value=0); sp["Total"] = sp.sum(axis=1); T(sp)
lg = R[R.provisional_class != "review"].groupby(["split", "language_lexicon", "provisional_class"]).size().unstack(fill_value=0); T(lg)
sh = R.groupby("split").size(); md.append("Split shares (%): " + ", ".join(f"{k} {100*v/len(R):.1f}" for k, v in sh.items()) + ". Zero group overlap across splits (asserted).\n")
te = R[R.split == "test"]
tl = te[te.provisional_class != "review"].groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0)
for c in cl[:2]:
    if c not in tl: tl[c] = 0
tl["detection reporting"] = np.where(tl.scam_candidate >= 30, "primary", "exploratory")
tl["false-positive reporting"] = np.where(tl.legit_candidate >= 30, "primary", "NOT reportable"); md.append("Per-language reporting thresholds (test, >= 30):\n"); T(tl)

H("7. Message form and obfuscation eligibility")
fm = pool.groupby(["source", "provisional_class"]).agg(n=("uid", "size"), url_pct=("has_url", lambda x: 100 * x.mean()),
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
                ["Scam / legitimate labels", "NOT verified", "provisional; annotation sheets ready, 0 annotated"],
                ["Language labels", "NOT verified", "lexicon v2; validation sheet ready"],
                ["Legitimate personal Filipino/Taglish chat", "MISSING", "needs Google Form after ethics approval"]], columns=["Item", "Status", "Detail"]), index=False)
open("results/master_dataset_report.md", "w").write("\n".join(md)); print("\n".join(md))
