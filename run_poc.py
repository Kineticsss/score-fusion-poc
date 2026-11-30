"""Run the POC end to end: python run_poc.py [--data data]  ->  results/*.csv, artifacts/pipeline_D.joblib"""
import argparse
import os
import random
import sys
import time

import joblib
import numpy as np
import pandas as pd

from poc import obfuscate as ob
from poc import pipeline as pl

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
args = ap.parse_args()
os.makedirs("results", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)
t0 = time.time()

# ------------------------------------------------------------ verification gate (runs BEFORE any training)
import verify_data
fails = verify_data.run(args.data, quiet=True)
if fails:
    sys.exit("DATA VERIFICATION FAILED, not training: " + "; ".join(fails))
print("Data verification passed (see results/data_verification_report.md)")

# ------------------------------------------------------------ data + split
df, has_kaggle, n_dups = pl.load_data(args.data)
df = pl.grouped_split(df)
print("=" * 70)
if not has_kaggle:
    print("WARNING: SPAM_SMS.csv (Kaggle Philippine SMS) NOT FOUND in", args.data)
    print("         UCI-only run: scam class is English UCI spam only. Pipeline test, NOT study evidence.")
print(f"Messages after exact-duplicate removal: {len(df)} ({n_dups} duplicates removed)")
counts = df.groupby(["split", "source", "y"]).size().unstack(fill_value=0)
counts.to_csv("results/table_counts_by_split_source_class.csv")
print(counts)
lang = df.groupby(["language", "y"]).size().unstack(fill_value=0)
lang.to_csv("results/table_counts_by_language_class.csv")
print(lang)
tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])

# natural obfuscation flags (excluded from E(t))
df["natural_obf"] = df["text"].map(ob.is_natural_obfuscation)
te = df[df.split == "test"]

# ------------------------------------------------------------ augmentation set for C (seed != test seed)
AUG_SEED = 43
rng_aug = random.Random(AUG_SEED)
aug_rows = []
for _, r in df[(df.split == "train") & (df.y == 1)].iterrows():
    for t in ob.TECHNIQUES:
        v = ob.apply(t, r.text, rng_aug)
        if v != r.text:
            aug_rows.append((v, 1, t))
aug = pd.DataFrame(aug_rows, columns=["text", "y", "tech"])
print("Augmentation variants per technique:", aug.tech.value_counts().to_dict())
trC_text = list(tr.text) + list(aug.text)
trC_y = np.concatenate([tr.y.values, aug.y.values])

# ------------------------------------------------------------ train A, B, C
print("Tuning A, B, C on clean validation set (F1 scam)...")
pipeA, cfgA, f1A = pl.tune_and_fit("A", tr.text, tr.y.values, va.text, va.y.values)
pipeB, cfgB, f1B = pl.tune_and_fit("B", tr.text, tr.y.values, va.text, va.y.values)
pipeC, cfgC, f1C = pl.tune_and_fit("C", trC_text, trC_y, va.text, va.y.values)
print("A:", cfgA, round(f1A, 4), "| B:", cfgB, round(f1B, 4), "| C:", cfgC, round(f1C, 4))

# operating points
sA = pipeA.decision_function(va.text)
neg = va.y.values == -1
fpr_star = float((sA[neg] > 0).mean())
tau = {"A": 0.0}
for k, p in [("B", pipeB), ("C", pipeC)]:
    tau[k] = pl.calibrate_threshold(p.decision_function(va.text)[neg], fpr_star)
pipeD, (drD, alphaD, tauD) = pl.fit_fusion(pipeA, pipeC, va.text, va.y.values, fpr_star)
tau["D"] = tauD
print(f"FPR* (A at tau=0, validation) = {fpr_star:.4f}; alpha* = {alphaD}; tau = {tau}")

models = {"A": pipeA, "B": pipeB, "C": pipeC, "D": pipeD}
def score(k, texts):
    return models[k].decision_function(list(texts))
def pred(k, texts):
    return (score(k, texts) > tau[k]).astype(int)

hp = pd.DataFrame([
    dict(config="A", analyzer=cfgA[0], C=cfgA[1], ngram=cfgA[2], val_f1=f1A, tau=0.0),
    dict(config="B", analyzer=cfgB[0], C=cfgB[1], ngram=cfgB[2], val_f1=f1B, tau=tau["B"]),
    dict(config="C", analyzer=cfgC[0], C=cfgC[1], ngram=cfgC[2], val_f1=f1C, tau=tau["C"]),
    dict(config="D", analyzer="fusion(A,C)", C=np.nan, ngram=None, val_f1=np.nan, tau=tauD),
])
hp["alpha"] = [np.nan, np.nan, np.nan, alphaD]
hp["fpr_star_val"] = fpr_star
hp.to_csv("results/table_selected_hyperparameters.csv", index=False)

# ------------------------------------------------------------ matched evaluation
test_scam = te[(te.y == 1)]
test_leg = te[te.y == -1]
rows, disc = [], []
TEST_SEED = 42
for t in ob.TECHNIQUES:
    rng = random.Random(TEST_SEED)
    E_orig, E_obf = [], []
    for _, r in test_scam.iterrows():
        if r.natural_obf:
            continue
        v = ob.apply(t, r.text, rng)
        if v != r.text:
            E_orig.append(r.text); E_obf.append(v)
    n_t = len(E_orig)
    status = "primary" if n_t >= 30 else "exploratory (n<30)"
    if n_t == 0:
        rows.append(dict(technique=t, n_t=0, note="no eligible messages")); continue
    for k in "ABCD":
        dr_c = pred(k, E_orig).mean(); dr_o = pred(k, E_obf).mean()
        det_c = pred(k, E_orig) == 1
        esr = ((det_c) & (pred(k, E_obf) == 0)).sum() / max(det_c.sum(), 1)
        lo, hi = pl.wilson(int(pred(k, E_obf).sum()), n_t)
        rows.append(dict(technique=t, status=status, n_t=n_t, config=k,
                         DR_clean=dr_c, DR_obf=dr_o, RD=dr_c - dr_o, ESR=esr,
                         DR_obf_lo=lo, DR_obf_hi=hi))
    P = {k: pred(k, E_obf) for k in "ABCD"}
    for a, b in [("D", "C"), ("D", "A"), ("D", "B"), ("B", "A"), ("C", "A"), ("C", "B")]:
        bb = int(((P[a] == 1) & (P[b] == 0)).sum()); cc = int(((P[a] == 0) & (P[b] == 1)).sum())
        disc.append(dict(technique=t, n_t=n_t, cmp=f"{a} vs {b}", primary=(a, b) == ("D", "C"),
                         b_only_first=bb, c_only_second=cc, RR=(bb - cc) / n_t, p=pl.mcnemar(bb, cc)))
res = pd.DataFrame(rows)
disc = pd.DataFrame(disc)
for fam, mask in [("primary", disc.primary), ("secondary", ~disc.primary)]:
    disc.loc[mask, "p_holm"] = pl.holm(disc.loc[mask, "p"].values)
res.to_csv("results/table_matched_evaluation.csv", index=False)
disc.to_csv("results/table_mcnemar_holm.csv", index=False)

# clean-test overall + FPR
over = []
for k in "ABCD":
    p = pred(k, te.text); y = te.y.values
    tp = ((p == 1) & (y == 1)).sum(); fn = ((p == 0) & (y == 1)).sum()
    fp = ((p == 1) & (y == -1)).sum(); tn = ((p == 0) & (y == -1)).sum()
    prec = tp / max(tp + fp, 1); dr = tp / max(tp + fn, 1)
    lo, hi = pl.wilson(int(fp), int(fp + tn))
    over.append(dict(config=k, DR=dr, FPR=fp / (fp + tn), FPR_lo=lo, FPR_hi=hi, precision=prec,
                     F1=2 * prec * dr / max(prec + dr, 1e-9), n_scam=int(tp + fn), n_legit=int(fp + tn)))
pd.DataFrame(over).to_csv("results/table_clean_test_overall.csv", index=False)
print("\nClean test set:\n", pd.DataFrame(over).round(4).to_string(index=False))
print("\nMatched evaluation (DR clean -> obfuscated):")
if "config" in res:
    piv = res.pivot_table(index=["technique", "n_t"], columns="config", values="RD")
    print(piv.round(3))
print("\nMcNemar primary (D vs C):\n", disc[disc.primary].round(4).to_string(index=False))

# ------------------------------------------------------------ real-message scoring table (Comment #9)
# Real held-out TEST messages only (never used for training or tuning), seed 42.
rs = np.random.RandomState(42)
cand = te[~te.natural_obf]
picked = []
for (lg, y), g in cand.groupby(["language", "y"]):
    picked += list(g.sample(min(2, len(g)), random_state=42).index)
url_scams = cand[(cand.y == 1) & cand.text.map(lambda x: bool(ob.URL_RE.search(x)))]
if len(url_scams):
    picked.append(url_scams.sample(1, random_state=42).index[0])
picked = list(dict.fromkeys(picked))
srows = []
for ix in picked:
    r = df.loc[ix]
    for cond in ["clean"] + ob.TECHNIQUES:
        m = r.text if cond == "clean" else ob.apply(cond, r.text, random.Random(42))
        row = dict(msg_id=int(r.msg_id), source=r.source, language=r.language,
                   true_label="Scam" if r.y == 1 else "Legit", condition=cond,
                   changed=(m != r.text) or cond == "clean", text=m)
        for k in "ABCD":
            s = float(score(k, [m])[0])
            row[f"score_{k}"] = round(s, 3)
            row[f"pred_{k}"] = "Scam" if s > tau[k] else "Legit"
        srows.append(row)
pd.DataFrame(srows).to_csv("results/table_real_message_scoring.csv", index=False)
if os.path.exists("results/table_synthetic_scoring.csv"):
    os.remove("results/table_synthetic_scoring.csv")

# real test messages for the prototype's picker
samp = pd.concat([cand[cand.y == 1].sample(min(40, (cand.y == 1).sum()), random_state=42),
                  cand[cand.y == -1].sample(min(40, (cand.y == -1).sum()), random_state=42)])
samp[["msg_id", "source", "language", "y", "text"]].to_csv("results/real_test_samples.csv", index=False)

# ------------------------------------------------------------ save frozen artifact for the prototype
vocab = set(pipeA.named_steps["tfidf"].vocabulary_.keys())
mv = np.abs(pipeD.decision_function(va.text) - tauD)
bands = {"q33": float(np.quantile(mv, 0.33)), "q75": float(np.quantile(mv, 0.75))}   # signal-strength bands (validation |margin|)
meta = dict(sources=sorted(df.source.unique().tolist()), n_train=int(len(tr)), n_train_C=int(len(trC_text)), n_val=int(len(va)),
            n_test=int(len(te)), lexicon=pl.LEXICON_VERSION, seed=42, aug_seed=43, built=time.strftime("%Y-%m-%d"),
            label_status="provisional (source labels, not human-verified)")
joblib.dump(dict(pipeline_D=pipeD, vocab=vocab, tau=tau, alpha=alphaD, fpr_star=fpr_star,
                 has_kaggle=has_kaggle, bands=bands, meta=meta), "artifacts/pipeline_D.joblib")
print(f"\nDone in {time.time() - t0:.1f}s. Tables in results/, artifact in artifacts/pipeline_D.joblib")
