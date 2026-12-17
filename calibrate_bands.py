"""Empirical check of the user-facing verdict levels on held-out data.  python calibrate_bands.py"""
import joblib, numpy as np, pandas as pd
from poc import explain as ex
art = joblib.load("artifacts/pipeline_D.joblib"); D, b = art["pipeline_D"], art["bands"]
M = pd.read_csv("data/master_dataset.csv", keep_default_na=False)
P = M[(M.status == "retained") & M.provisional_class.isin(
    ["scam_candidate", "legit_candidate", "promotion_candidate"]
)].copy()
P["scam"] = (P.provisional_class == "scam_candidate").astype(int); rows = []
P["promotion"] = P.provisional_class.eq("promotion_candidate")
for split in ["validation", "test"]:
    d = P[P.split == split].copy(); d["margin"] = D.decision_function(d.text) - D.tau
    d["level"] = d.margin.map(lambda m: ex.verdict(m, b)["title"])
    g = d.groupby("level").agg(
        n=("scam", "size"),
        pct_scam_label=("scam", lambda x: 100 * x.mean()),
        n_promotion=("promotion", "sum"),
    )
    g["promotion_share_of_split_%"] = 100 * g.n_promotion / max(int(d.promotion.sum()), 1)
    g["share_of_messages_%"] = 100 * g.n / len(d); g.insert(0, "split", split); rows.append(g.reset_index())
out = pd.concat(rows); out.to_csv("results/table_verdict_band_calibration.csv", index=False); print(out.round(1).to_string(index=False))
