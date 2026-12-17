"""Train and evaluate on the three-source MASTER dataset (fixed partition).  python run_master.py
Human-annotated labels are used when applied by build_master.py; remaining source/rule labels are provisional."""
import argparse, os, random, sys, time
import joblib, numpy as np, pandas as pd
from poc import obfuscate as ob, pipeline as pl, indicators as ind
from config_e import ConfigE, RELIABILITY_FEATURES

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
os.makedirs("results", exist_ok=True); os.makedirs("artifacts", exist_ok=True); t0 = time.time()

import verify_data
fails = verify_data.run(a.data, quiet=True)
if fails: sys.exit("DATA VERIFICATION FAILED: " + "; ".join(fails))

M = pd.read_csv(f"{a.data}/master_dataset.csv", keep_default_na=False)
for c in ["natural_obf", "has_phone", "has_code", "has_email"]: M[c] = M[c].astype(str).eq("True")
MODEL_CLASSES = ["scam_candidate", "legit_candidate", "promotion_candidate"]
POOL = M[(M.status == "retained") & M.provisional_class.isin(MODEL_CLASSES)].copy()
POOL["y"] = np.where(POOL.provisional_class == "scam_candidate", 1, -1)
tr, va, te = (POOL[POOL.split == s] for s in ["train", "validation", "test"])
cnt = POOL.groupby(["split", "source", "provisional_class"]).size().unstack(fill_value=0); cnt["Total"] = cnt.sum(axis=1)
cnt.to_csv("results/table_counts_by_split_source_class.csv"); print(cnt)
POOL.groupby(["language_lexicon", "provisional_class"]).size().unstack(fill_value=0).to_csv("results/table_counts_by_language_class.csv")

# ---- augmentation set for C (seed 43)
rng = random.Random(43); aug = []
for _, r in tr[tr.y == 1].iterrows():
    for t in ob.TECHNIQUES:
        v = ob.apply(t, r.text, rng)
        if v != r.text: aug.append((v, t))
aug = pd.DataFrame(aug, columns=["text", "tech"]); print("augmentation variants:", aug.tech.value_counts().to_dict())
trC_text = list(tr.text) + list(aug.text); trC_y = np.concatenate([tr.y.values, np.ones(len(aug), dtype=int)])

# ---- tune + fit
pipeA, cfgA, f1A = pl.tune_and_fit("A", tr.text, tr.y.values, va.text, va.y.values)
pipeB, cfgB, f1B = pl.tune_and_fit("B", tr.text, tr.y.values, va.text, va.y.values)
pipeC, cfgC, f1C = pl.tune_and_fit("C", trC_text, trC_y, va.text, va.y.values)
print("A", cfgA, round(f1A, 4), "| B", cfgB, round(f1B, 4), "| C", cfgC, round(f1C, 4))
neg = va.y.values == -1
fpr_star = float((pipeA.decision_function(va.text)[neg] > 0).mean())
tau = {"A": 0.0}
for k, p in [("B", pipeB), ("C", pipeC)]: tau[k] = pl.calibrate_threshold(p.decision_function(va.text)[neg], fpr_star)
pipeD, (drD, alphaD, tauD) = pl.fit_fusion(pipeA, pipeC, va.text, va.y.values, fpr_star); tau["D"] = tauD
print(f"FPR*={fpr_star:.4f} alpha*={alphaD} tau={ {k: round(v, 3) for k, v in tau.items()} }")

# ---- adaptive Configuration E; validation variants never enter model training
val_scam = va[(va.y == 1) & (~va.natural_obf)]
obf_texts, obf_groups = [], []
for technique in ob.TECHNIQUES:
    rng_val = random.Random(44)
    for row in val_scam.itertuples():
        variant = ob.apply(technique, row.text, rng_val)
        if variant != row.text:
            obf_texts.append(variant)
            obf_groups.append(row.group_id)
val_y = (va.y.values == 1).astype(int)
E = ConfigE(pipeA, pipeC, use=RELIABILITY_FEATURES).fit(
    va.text, val_y, va.group_id, obf_texts, obf_groups, fpr_star=fpr_star)
E_4f = ConfigE(pipeA, pipeC, use=(0, 1, 2, 3)).fit(
    va.text, val_y, va.group_id, obf_texts, obf_groups, fpr_star=fpr_star)
E_sc = ConfigE(pipeA, pipeC, use=(2, 3)).fit(
    va.text, val_y, va.group_id, obf_texts, obf_groups, fpr_star=fpr_star)
print(f"E alpha_D'={E.alpha_dprime} lambda={E.lam} tau={E.tau:.3f}; "
      f"validation scam variants={len(obf_texts)}")

models = {"A": pipeA, "B": pipeB, "C": pipeC, "D": pipeD}
E_models = {"E": E, "E_4f": E_4f, "E_sc": E_sc}
CONFIGS = ["A", "B", "C", "D", "Dprime", "E", "E_4f", "E_sc"]
thresholds = {**tau, "Dprime": E.tau_dprime, "E": E.tau, "E_4f": E_4f.tau, "E_sc": E_sc.tau}

def score(k, texts):
    texts = list(texts)
    if k in models:
        return models[k].decision_function(texts)
    if k == "Dprime":
        z_a, z_c = E.z(texts)
        return E.alpha_dprime * z_a + (1 - E.alpha_dprime) * z_c
    return E_models[k].score(texts)["s_E"]

def pred(k, texts):
    return (score(k, texts) > thresholds[k]).astype(int)

pd.DataFrame([dict(config="A", analyzer=cfgA[0], C=cfgA[1], ngram=cfgA[2], val_f1=f1A, tau=0.0, alpha=np.nan, fpr_star_val=fpr_star),
              dict(config="B", analyzer=cfgB[0], C=cfgB[1], ngram=cfgB[2], val_f1=f1B, tau=tau["B"], alpha=np.nan, fpr_star_val=fpr_star),
              dict(config="C", analyzer=cfgC[0], C=cfgC[1], ngram=cfgC[2], val_f1=f1C, tau=tau["C"], alpha=np.nan, fpr_star_val=fpr_star),
              dict(config="D", analyzer="fusion(A,C)", C=np.nan, ngram=None, val_f1=np.nan, tau=tauD, alpha=alphaD, fpr_star_val=fpr_star),
              dict(config="Dprime", analyzer="fixed-weight fusion(A,C)", C=np.nan, ngram=None, val_f1=np.nan,
                   tau=E.tau_dprime, alpha=E.alpha_dprime, fpr_star_val=fpr_star),
              dict(config="E", analyzer="adaptive fusion(A,C)", C=np.nan, ngram=None, val_f1=np.nan,
                   tau=E.tau, alpha=np.nan, gate_features="unseen-word share + obfuscation indicator", lambda_=E.lam,
                   fpr_star_val=fpr_star),
              dict(config="E_4f", analyzer="adaptive fusion ablation", C=np.nan, ngram=None, val_f1=np.nan,
                   tau=E_4f.tau, alpha=np.nan, gate_features="all four features", lambda_=E_4f.lam,
                   fpr_star_val=fpr_star),
              dict(config="E_sc", analyzer="adaptive shortcut control", C=np.nan, ngram=None, val_f1=np.nan,
                   tau=E_sc.tau, alpha=np.nan, gate_features="length + symbol share", lambda_=E_sc.lam,
                   fpr_star_val=fpr_star)]
             ).to_csv("results/table_selected_hyperparameters.csv", index=False)

# ---- clean test: overall, by source, by language
def rates(df, k):
    p = pred(k, df.text); y = df.y.values
    scam, non_scam = y == 1, y == -1
    promotion = df.provisional_class.eq("promotion_candidate").to_numpy()
    legitimate = non_scam & ~promotion
    tp, fn = ((p == 1) & scam).sum(), ((p == 0) & scam).sum()
    fp, tn = ((p == 1) & non_scam).sum(), ((p == 0) & non_scam).sum()
    fp_legit, tn_legit = ((p == 1) & legitimate).sum(), ((p == 0) & legitimate).sum()
    fp_promo, tn_promo = ((p == 1) & promotion).sum(), ((p == 0) & promotion).sum()
    prec = tp / max(tp + fp, 1); dr = tp / max(tp + fn, 1)
    return dict(n_scam=int(tp + fn), n_non_scam=int(fp + tn), n_legit=int(legitimate.sum()),
                n_promotion=int(promotion.sum()), DR=dr if tp + fn else np.nan,
                FPR=fp / (fp + tn) if fp + tn else np.nan,
                FPR_legitimate=fp_legit / (fp_legit + tn_legit) if fp_legit + tn_legit else np.nan,
                FPR_promotion=fp_promo / (fp_promo + tn_promo) if fp_promo + tn_promo else np.nan,
                precision=prec, F1=2 * prec * dr / max(prec + dr, 1e-9),
                FPR_lo=pl.wilson(int(fp), int(fp + tn))[0], FPR_hi=pl.wilson(int(fp), int(fp + tn))[1],
                FPR_legitimate_lo=pl.wilson(int(fp_legit), int(fp_legit + tn_legit))[0],
                FPR_legitimate_hi=pl.wilson(int(fp_legit), int(fp_legit + tn_legit))[1],
                FPR_promotion_lo=pl.wilson(int(fp_promo), int(fp_promo + tn_promo))[0],
                FPR_promotion_hi=pl.wilson(int(fp_promo), int(fp_promo + tn_promo))[1])
pd.DataFrame([dict(config=k, **rates(te, k)) for k in CONFIGS]).to_csv("results/table_clean_test_overall.csv", index=False)
rows = []
for dim in ["source", "language_lexicon"]:
    for g, d in te.groupby(dim):
        for k in CONFIGS:
            r = rates(d, k); r["status_DR"] = "primary" if r["n_scam"] >= 30 else "exploratory"
            r["status_FPR"] = "primary" if r["n_non_scam"] >= 30 else "not reportable"
            r["status_FPR_promotion"] = "primary" if r["n_promotion"] >= 30 else "exploratory"
            rows.append(dict(by=dim, group=g, config=k, **r))
pd.DataFrame(rows).to_csv("results/table_clean_test_by_group.csv", index=False)
print("\nClean test overall:\n", pd.read_csv("results/table_clean_test_overall.csv").round(3).to_string(index=False))

# ---- matched evaluation (five techniques), overall and by source
tsc = te[(te.y == 1) & ~te.natural_obf]; rows, srows, disc = [], [], []
for t in ob.TECHNIQUES:
    r_ = random.Random(42); O, V, S = [], [], []
    for _, r in tsc.iterrows():
        v = ob.apply(t, r.text, r_)
        if v != r.text: O.append(r.text); V.append(v); S.append(r.source)
    n = len(O)
    if n == 0: continue
    S = np.array(S); P = {}
    for k in CONFIGS:
        po, pv = pred(k, O), pred(k, V); P[k] = pv; det = po == 1
        rows.append(dict(technique=t, status="primary" if n >= 30 else "exploratory (n<30)", n_t=n, config=k, DR_clean=po.mean(), DR_obf=pv.mean(),
                         RD=po.mean() - pv.mean(), ESR=(det & (pv == 0)).sum() / max(det.sum(), 1), DR_obf_lo=pl.wilson(int(pv.sum()), n)[0], DR_obf_hi=pl.wilson(int(pv.sum()), n)[1]))
        for s in np.unique(S):
            m = S == s; srows.append(dict(technique=t, source=s, n_t=int(m.sum()), config=k, DR_clean=po[m].mean(), DR_obf=pv[m].mean(), RD=po[m].mean() - pv[m].mean()))
    comparisons = [("E", "Dprime", True)] + [( "E", k, False) for k in ("A", "B", "C", "D", "E_4f", "E_sc")]
    comparisons += [(x, y_, False) for x, y_ in
                    [("D", "C"), ("D", "A"), ("D", "B"), ("B", "A"), ("C", "A"), ("C", "B")]]
    for x, y_, primary in comparisons:
        b = int(((P[x] == 1) & (P[y_] == 0)).sum()); c = int(((P[x] == 0) & (P[y_] == 1)).sum())
        disc.append(dict(technique=t, n_t=n, cmp=f"{x} vs {y_}", primary=primary,
                         b_only_first=b, c_only_second=c, RR=(b - c) / n, p=pl.mcnemar(b, c)))
pd.DataFrame(rows).to_csv("results/table_matched_evaluation.csv", index=False); pd.DataFrame(srows).to_csv("results/table_matched_by_source.csv", index=False)
disc = pd.DataFrame(disc)
clean_pred = {k: pred(k, te.text) for k in CONFIGS}
for x, y_ in [("E", k) for k in ("Dprime", "A", "B", "C", "D", "E_4f", "E_sc")]:
    b = int(((clean_pred[x] == 1) & (clean_pred[y_] == 0)).sum())
    c = int(((clean_pred[x] == 0) & (clean_pred[y_] == 1)).sum())
    disc.loc[len(disc)] = dict(technique="clean", n_t=len(te), cmp=f"{x} vs {y_}", primary=False,
                               b_only_first=b, c_only_second=c, RR=(b - c) / max(len(te), 1),
                               p=pl.mcnemar(b, c))
for mask in [disc.primary, ~disc.primary]: disc.loc[mask, "p_holm"] = pl.holm(disc.loc[mask, "p"].values)
disc.to_csv("results/table_mcnemar_holm.csv", index=False)
ev = pd.DataFrame(rows); print("\nRobustness drop:\n", ev.pivot_table(index=["technique", "n_t"], columns="config", values="RD").round(3))
print("\nMcNemar primary:\n", disc[disc.primary].round(4).to_string(index=False))

# ---- before/after: old two-source model vs new on the SAME test messages
lp = "artifacts/pipeline_D_twosource.joblib"
if os.path.exists(lp):
    L = joblib.load(lp)["pipeline_D"]; rows = []
    for dim in ["source", "language_lexicon"]:
        for g, d in te.groupby(dim):
            for nm, sc, th in [("old A (UCI+Kaggle)", L.pipe_a.decision_function(d.text), 0.0), ("old D", L.decision_function(d.text), L.tau),
                               ("new A", pipeA.decision_function(d.text), 0.0), ("new D", pipeD.decision_function(d.text), tauD)]:
                fl = sc > th; sc_m, ns_m = d.y.values == 1, d.y.values == -1
                pr_m = d.provisional_class.eq("promotion_candidate").to_numpy()
                lg_m = ns_m & ~pr_m
                rows.append(dict(by=dim, group=g, model=nm, n_scam=int(sc_m.sum()),
                                 DR=fl[sc_m].mean() if sc_m.any() else np.nan,
                                 n_non_scam=int(ns_m.sum()), FPR=fl[ns_m].mean() if ns_m.any() else np.nan,
                                 n_legit=int(lg_m.sum()), FPR_legitimate=fl[lg_m].mean() if lg_m.any() else np.nan,
                                 n_promotion=int(pr_m.sum()), FPR_promotion=fl[pr_m].mean() if pr_m.any() else np.nan))
    pd.DataFrame(rows).to_csv("results/table_old_vs_new_model.csv", index=False)
    print("\nOld vs new on the same test messages (legit false-positive rate):\n",
          pd.DataFrame(rows).query("by=='source' and n_legit>0").pivot_table(index="group", columns="model", values="FPR").round(3))

# ---- informational: flag rate on the REVIEW pool (unlabelled promos/notices), not accuracy
rv = M[(M.status == "retained") & (M.provisional_class == "review")]
rows = [dict(source=s, language=l, n=len(d), flagged_A_pct=100 * (pred("A", d.text)).mean(),
             flagged_D_pct=100 * (pred("D", d.text)).mean(), flagged_E_pct=100 * (pred("E", d.text)).mean())
        for (s, l), d in rv.groupby(["source", "language_lexicon"])]
pd.DataFrame(rows).round(1).to_csv("results/table_review_pool_flag_rate.csv", index=False)

# ---- real test messages without personal data (for the picker and the scoring table)
safe = te[~te.has_phone & ~te.has_code & ~te.has_email & ~te.natural_obf]
pk = []
for (lg, y), g in safe.groupby(["language_lexicon", "y"]):
    pk += list(g.sample(min(2, len(g)), random_state=42).index)
for _, g in safe[safe.provisional_class == "promotion_candidate"].groupby("language_lexicon"):
    pk += list(g.sample(min(2, len(g)), random_state=42).index)
us = safe[(safe.y == 1) & safe.text.map(lambda x: bool(ob.URL_RE.search(x)))]
if len(us): pk.append(us.sample(1, random_state=42).index[0])
srows = []
for ix in dict.fromkeys(pk):
    r = safe.loc[ix]
    for cond in ["clean"] + ob.TECHNIQUES:
        if r.provisional_class == "promotion_candidate" and cond != "clean":
            continue
        m = r.text if cond == "clean" else ob.apply(cond, r.text, random.Random(42)); row = dict(uid=r.uid, source=r.source, language=r.language_lexicon,
              true_label=("Scam" if r.y == 1 else
                          "Nondeceptive promotion" if r.provisional_class == "promotion_candidate" else "Legitimate"),
              true_binary_label="Scam" if r.y == 1 else "Non-scam",
              condition=cond, changed=(m != r.text) or cond == "clean", text=m)
        for k in CONFIGS:
            s = float(score(k, [m])[0]); row[f"score_{k}"] = round(s, 3)
            row[f"pred_{k}"] = "Scam" if s > thresholds[k] else "Legit"
        srows.append(row)
pd.DataFrame(srows).to_csv("results/table_real_message_scoring.csv", index=False)
negative_samples = safe[safe.y == -1]
promo_samples = safe[safe.provisional_class == "promotion_candidate"]
smp = pd.concat([
    safe[safe.y == 1].sample(min(40, int((safe.y == 1).sum())), random_state=42),
    negative_samples.sample(min(40, len(negative_samples)), random_state=42),
    promo_samples.sample(min(20, len(promo_samples)), random_state=43),
]).drop_duplicates("uid")
smp[["uid", "source", "language_lexicon", "y", "provisional_class", "text"]].rename(
    columns={"uid": "msg_id", "language_lexicon": "language", "provisional_class": "true_subtype"}
).to_csv("results/real_test_samples.csv", index=False)

# ---- save artifact
lex = ind.Lexicon.from_pipeline(pipeA)
mv = np.abs(pipeD.decision_function(va.text) - tauD); bands = {"q33": float(np.quantile(mv, .33)), "q75": float(np.quantile(mv, .75))}
meta = dict(sources=sorted(POOL.source.unique().tolist()), n_train=int(len(tr)), n_train_C=int(len(trC_text)), n_val=int(len(va)), n_test=int(len(te)),
            n_train_promotion=int(tr.provisional_class.eq("promotion_candidate").sum()),
            n_validation_promotion=int(va.provisional_class.eq("promotion_candidate").sum()),
            n_test_promotion=int(te.provisional_class.eq("promotion_candidate").sum()),
            lexicon=pl.LEXICON_VERSION, seed=42, aug_seed=43, built=time.strftime("%Y-%m-%d"),
            label_status="partly human-verified; remaining source/rule labels provisional",
            training_data="three-source master")
joblib.dump(dict(pipeline_D=pipeD, vocab=set(lex.words), lex=lex, tau=tau, alpha=alphaD, fpr_star=fpr_star, has_kaggle=True, bands=bands, meta=meta), "artifacts/pipeline_D.joblib")
E.save("artifacts/config_E.pkl")
E_4f.save("artifacts/config_E_4f.pkl")
E_sc.save("artifacts/config_E_shortcut.pkl")
print(f"\nDone in {time.time() - t0:.0f}s")
