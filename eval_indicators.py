"""Benchmark the obfuscation-indicator detector: old rules vs improved detector.  python eval_indicators.py
Tuned on the validation split, reported on the test split. Variants are the five simulated techniques (same generator as training/evaluation),
so recall is an upper bound for unseen real-world tricks; false-alarm rates on clean real messages are the honest part."""
import random
import joblib, numpy as np, pandas as pd
from poc import indicators as ind, obfuscate as ob, pipeline as pl

art = joblib.load("artifacts/pipeline_D.joblib"); lex = ind.Lexicon.from_pipeline(art["pipeline_D"].pipe_a); vocab = art["vocab"]
M = pd.read_csv("data/master_dataset.csv", keep_default_na=False)
M["natural_obf"] = M.natural_obf.astype(str).eq("True")
P = M[(M.status == "retained") & M.provisional_class.isin(["scam_candidate", "legit_candidate"])]
val, test = P[P.split == "validation"], P[P.split == "test"]

old = lambda t: bool(pl.indicators(t, vocab))
new = lambda t, k, ml, us=True: ind.is_obfuscated(ind.detect(t, lex, ml, us), k)

def variants(df, seed=42):
    out = {}
    for t in ob.TECHNIQUES:
        r_, V = random.Random(seed), []
        for _, r in df[(df.y == 1) & ~df.natural_obf].iterrows():
            v = ob.apply(t, r.text, r_)
            if v != r.text: V.append(v)
        out[t] = V
    return out

for d in (val, test): d["y"] = np.where(d.provisional_class == "scam_candidate", 1, -1)
# ---- tune (min_len, k_weak) on validation: max mean recall s.t. clean false-alarm <= 5%
vv = variants(val); clean_v = list(val[(val.y == -1)].text) + list(val[(val.y == 1) & ~val.natural_obf].text)
rows = []
for us in (False, True):
  for ml in (3, 4):
    for k in (1, 2, 3):
        fa = np.mean([new(t, k, ml, us) for t in clean_v]); rec = np.mean([np.mean([new(v, k, ml, us) for v in V]) for V in vv.values() if V])
        rows.append(dict(scam_keyword_rule=us, min_len=ml, k_weak=k, val_false_alarm=fa, val_mean_recall=rec))
grid = pd.DataFrame(rows); grid.to_csv("results/table_indicator_params.csv", index=False); print(grid.round(3))
ok = grid[grid.val_false_alarm <= 0.05]; best = (ok if len(ok) else grid).sort_values(["val_mean_recall", "val_false_alarm"], ascending=[False, True]).iloc[0]
ML, K, US = int(best.min_len), int(best.k_weak), bool(best.scam_keyword_rule); print(f"chosen on validation: scam_keyword_rule={US}, min_len={ML}, k_weak={K}")

# ---- test: recall per technique, false alarm per population
tv = variants(test); rows = []
for t, V in tv.items():
    rows.append(dict(technique=t, n=len(V), old_recall=np.mean([old(v) for v in V]), new_recall=np.mean([new(v, K, ML, US) for v in V]),
                     new_strong_only=np.mean([any(f["strength"] == "strong" for f in ind.detect(v, lex, ML, US)) for v in V])))
R = pd.DataFrame(rows); R.to_csv("results/table_indicator_eval.csv", index=False); print("\nRecall on test variants:\n", R.round(3).to_string(index=False))
pops = {"clean legitimate (all)": test[test.y == -1], "clean scam": test[(test.y == 1) & ~test.natural_obf]}
for lg in ["English", "Filipino", "Taglish"]:
    pops[f"clean legitimate, {lg}"] = test[(test.y == -1) & (test.language_lexicon == lg)]
for s in ["UCI", "Tagalog-SMS"]:
    pops[f"clean legitimate, {s}"] = test[(test.y == -1) & (test.source == s)]
FA = pd.DataFrame([dict(population=n, n=len(d), old_flag_rate=d.text.map(old).mean() if len(d) else np.nan,
                        new_flag_rate=d.text.map(lambda t: new(t, K, ML, US)).mean() if len(d) else np.nan) for n, d in pops.items()])
FA.to_csv("results/table_indicator_false_alarm.csv", index=False); print("\nFalse alarms (flag rate on CLEAN messages):\n", FA.round(3).to_string(index=False))

# ---- token-level recovery: does the finding read back to the original word?
rng = random.Random(7); fns = {"sub": ob._sub, "homo": ob._homo, "spell": ob._spell, "space": ob._space}; mins = {"sub": 4, "homo": 4, "spell": 4, "space": 5}; rows = []
pool = test[(test.y == 1) & ~test.natural_obf].text.tolist()
for t, fn in fns.items():
    tried = hit = flagged = 0
    for msg in rng.sample(pool, min(len(pool), 500)):
        cand = [(s, e) for s, e in ob._eligible_spans(msg, mins[t]) if msg[s:e].lower() in lex.words]
        if not cand: continue
        s, e = rng.choice(cand); w = msg[s:e]; ew = fn(w, rng)
        if ew == w: continue
        m2 = msg[:s] + ew + msg[e:]; fs = ind.detect(m2, lex, ML, US); tried += 1; flagged += ind.is_obfuscated(fs, K)
        hit += any(f["reads_as"].lower().replace(" ", "") == w.lower() and (f["token"].replace(" ", "").lower() == ew.replace(" ", "").lower()) for f in fs)
    rows.append(dict(technique=t, words_tested=tried, flagged_pct=100 * flagged / max(tried, 1), recovered_original_pct=100 * hit / max(tried, 1)))
RC = pd.DataFrame(rows); RC.to_csv("results/table_indicator_recovery.csv", index=False); print("\nToken-level recovery (finding reads back to the original word):\n", RC.round(1).to_string(index=False))
nat = P.groupby(["source", "provisional_class"]).natural_obf.agg(["sum", "size"]); nat["pct"] = 100 * nat["sum"] / nat["size"]
nat.round(2).to_csv("results/table_natural_obfuscation_prevalence.csv"); print("\nNaturally obfuscated messages in the pool:\n", nat.round(2))

art["lex"] = lex; art["indicator_params"] = dict(min_len=ML, k_weak=K, scam_keyword_rule=US); joblib.dump(art, "artifacts/pipeline_D.joblib")
print("artifact updated with the tuned indicator settings")
