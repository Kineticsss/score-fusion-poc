"""Pre-training data verification (manuscript 3.5.1-3.5.4). Run BEFORE training:  python verify_data.py [--data data]
Checks each source for integrity, duplicates, labels, encoding, PII, fragments, anonymisation artefacts and
metadata cues that could leak the class (source confound). Writes results/data_verification_*.csv|md."""
import argparse, html, os, re, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from poc.pipeline import template_key
from poc.obfuscate import URL_RE, is_natural_obfuscation

EXPECTED = {"UCI": 5574, "Kaggle": 1023}   # Table 9 (Annex A says 1,021 for Kaggle: confirm the file version)
PHONE = re.compile(r"(?<!\d)(\+?\d[\d\s-]{8,}\d)(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PLACEHOLDER = re.compile(r"&lt;#&gt;|&lt;(?:DECIMAL|TIME|URL|EMAIL)&gt;|<#>|<(?:DECIMAL|TIME|URL|EMAIL)>")
MOJIBAKE = re.compile(r"\ufffd|Ã.|â€|鈥")


def load_raw(data_dir):
    out, notes = {}, []
    p = os.path.join(data_dir, "SMSSpamCollection")
    if os.path.exists(p):
        raw_lines = sum(1 for _ in open(p, encoding="utf-8", errors="replace"))
        d = pd.read_csv(p, sep="\t", header=None, names=["lab", "text"], quoting=3,
                        encoding="utf-8", encoding_errors="replace")
        d["y"] = np.where(d.lab == "spam", 1, -1); d["source"] = "UCI"
        out["UCI"] = d; notes.append(("UCI", f"file lines={raw_lines}, parsed rows={len(d)}"))
    p = os.path.join(data_dir, "SPAM_SMS.csv")
    if os.path.exists(p):
        d = pd.read_csv(p, encoding="utf-8", encoding_errors="replace")
        d["y"] = np.nan; d["lab"] = "unlabelled"; d["source"] = "Kaggle"   # no class column: all are scam CANDIDATES
        out["Kaggle"] = d; notes.append(("Kaggle", f"columns={list(d.columns)}"))
    return out, notes


def meta_features(t):
    n = max(len(t), 1)
    return [len(t), len(t.split()), sum(c.isdigit() for c in t) / n, sum(c.isupper() for c in t) / n,
            int(bool(URL_RE.search(t))), int(bool(PHONE.search(t))), sum(ord(c) > 127 for c in t) / n,
            sum(c in "!?£$" for c in t) / n]


def probe_auc(texts, y):
    X = np.array([meta_features(t) for t in texts]); y = np.asarray(y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def verify_source(name, d, other_texts):
    r = []   # (check, value, status, note)
    add = lambda c, v, s, n="": r.append((c, v, s, n))
    exp = EXPECTED[name]
    add("Row count vs Table 9", f"{len(d)} / {exp}", "PASS" if len(d) == exp else "WARN",
        "" if len(d) == exp else "Confirm file version; Annex A lists 1,021 for Kaggle" if name == "Kaggle" else "Parsing/quoting issue?")
    t = d["text"].astype("string")
    miss = int(t.isna().sum() + (t.str.strip().str.len() == 0).sum())
    add("Missing/empty text", miss, "PASS" if miss == 0 else "FAIL")
    t = d["text"].fillna("").astype(str).map(html.unescape).str.strip()
    moj = int(t.map(lambda x: bool(MOJIBAKE.search(x))).sum())
    add("Encoding artefacts (mojibake)", moj, "PASS" if moj == 0 else "WARN", "inspect/remove these rows")
    ex = int(t.duplicated().sum())
    add("Exact duplicates (within source)", f"{ex} ({100*ex/len(d):.1f}%)", "PASS" if ex / len(d) < .01 else "WARN",
        "removed before splitting (keep lowest id)")
    key = t.map(template_key)
    near = int(key.duplicated().sum()) - ex
    add("Near-duplicates beyond exact (template key)", near, "PASS" if near / len(d) < .02 else "WARN",
        "must stay in one partition (grouped split)")
    if other_texts is not None:
        cross = len(set(t) & set(other_texts))
        add("Exact duplicates across sources", cross, "PASS" if cross == 0 else "WARN")
    frag = int((t.str.len() < 20).sum() + ((t.str.len() >= 20) & (t.str.split().str.len() < 3)).sum())
    add("Fragments (<20 chars or <3 words)", frag, "PASS" if frag / len(d) < .01 else "WARN", "review/exclude")
    ph = int(t.map(lambda x: bool(PHONE.search(x))).sum()); em = int(t.map(lambda x: bool(EMAIL.search(x))).sum())
    if name == "UCI":
        phl = int(t[d.y == -1].map(lambda x: bool(PHONE.search(x) or EMAIL.search(x))).sum())
        add("Phone numbers / emails in LEGITIMATE (ham) text", phl, "WARN" if phl else "PASS",
            "possible personal data; mask in any shared table")
    else:
        add("Phone numbers / emails in text", f"{ph} / {em}", "WARN" if ph or em else "PASS", "mask in any shared table")
    pc = PLACEHOLDER.search
    if name == "UCI":
        hasph = t.map(lambda x: bool(pc(x))); n_ph = int(hasph.sum()); ham_share = (d.y[hasph] == -1).mean() if n_ph else 0
        add("Anonymisation placeholders (<#>, <DECIMAL>, <TIME>...)", f"{n_ph} msgs, {100*ham_share:.0f}% ham",
            "WARN" if n_ph and ham_share > .9 else "PASS", "near-exclusive to ham: a class cue; replace with neutral token")
    nl = int(d["text"].astype(str).str.contains("\n").sum())
    add("Messages with line breaks", f"{nl} ({100*nl/len(d):.1f}%)", "WARN" if nl else "PASS",
        "whitespace is normalised in load_data; present in one source only would be a cue" if nl else "")
    nat = int(t.map(is_natural_obfuscation).sum())
    add("Naturally obfuscated messages (flag, keep)", nat, "PASS", "excluded from E(t), reported separately")
    ln = t.str.len().describe()
    add("Length chars (median / max)", f"{ln['50%']:.0f} / {ln['max']:.0f}", "PASS")
    if name == "UCI":
        c = d.y.value_counts()
        add("Class counts (scam / legit)", f"{c.get(1,0)} / {c.get(-1,0)}", "PASS",
            "source label is 'spam', NOT verified 'scam' (3.5.2 screening required)")
    else:
        add("Class labels", "none (all unscreened candidates)", "WARN", "no legitimate class; scam label needs 2-annotator screening")
        if "date" in d.columns:
            dt = pd.to_datetime(d["date"], errors="coerce")
            add("Date coverage", f"{dt.min().date()} to {dt.max().date()}" if dt.notna().any() else "unparseable", "PASS")
    return pd.DataFrame(r, columns=["check", "value", "status", "note"])


def run(data_dir="data", out="results", quiet=False):
    os.makedirs(out, exist_ok=True)
    srcs, notes = load_raw(data_dir)
    fails, md = [], ["# Data verification report (before training)\n"]
    if "UCI" not in srcs:
        fails.append("UCI file missing")
    for nm, msg in notes:
        md.append(f"- {nm}: {msg}")
    allrows = {}
    for nm in ["UCI", "Kaggle"]:
        if nm not in srcs:
            md.append(f"\n## {nm}: NOT FOUND, NOT VERIFIED\nPlace the file in `{data_dir}/` and re-run."); continue
        other = None
        if nm == "Kaggle" and "UCI" in srcs: other = set(srcs["UCI"].text.map(html.unescape).str.strip())
        v = verify_source(nm, srcs[nm], other); v.insert(0, "source", nm); allrows[nm] = v
        md.append(f"\n## {nm}\n\n" + v.drop(columns="source").to_markdown(index=False))
        fails += [f"{nm}: {c}" for c, s in zip(v.check, v.status) if s == "FAIL"]
    # leakage probes
    probe = []
    if "UCI" in srcs:
        u = srcs["UCI"]; probe.append(("UCI spam vs ham, metadata only", probe_auc(u.text.map(html.unescape), u.y)))
    if "Kaggle" in srcs and "UCI" in srcs:
        u = srcs["UCI"]; k = srcs["Kaggle"]
        both = pd.concat([u[u.y == 1][["text"]].assign(s=0), k[["text"]].assign(s=1)])
        probe.append(("UCI-spam vs Kaggle-scam (source), metadata only", probe_auc(both.text.map(html.unescape), both.s)))
        cmb = pd.concat([u[u.y == -1][["text"]].assign(s=0), k[["text"]].assign(s=1)])
        probe.append(("UCI-ham (legit) vs Kaggle-scam, metadata only (SOURCE CONFOUND)", probe_auc(cmb.text.map(html.unescape), cmb.s)))
    pdf = pd.DataFrame(probe, columns=["probe", "AUC"]); pdf["reading"] = np.where(pdf.AUC > .9, "strong cue", np.where(pdf.AUC > .75, "moderate cue", "weak"))
    md.append("\n## Metadata leakage probes (length, digits, caps, URL, phone, symbols; no words)\n\n" + pdf.round(3).to_markdown(index=False))
    md.append("\nAUC near 0.5 = metadata cannot tell the groups apart; near 1.0 = a model can separate them without reading content.")
    # screening sheet
    if "UCI" in srcs:
        u = srcs["UCI"]; s = u[u.y == 1].sample(min(100, (u.y == 1).sum()), random_state=42)[["text"]].copy()
        s.insert(0, "id", s.index); s["annotator1"] = ""; s["annotator2"] = ""; s["final"] = ""
        s.to_csv(f"{out}/screening_sheet_UCI_spam.csv", index=False)
    if "Kaggle" in srcs:
        k = srcs["Kaggle"].sample(min(100, len(srcs["Kaggle"])), random_state=42)[["text"]].copy()
        k.insert(0, "id", k.index); k["annotator1"] = ""; k["annotator2"] = ""; k["final"] = ""
        k.to_csv(f"{out}/screening_sheet_Kaggle.csv", index=False)
    if allrows:
        pd.concat(allrows.values()).to_csv(f"{out}/data_verification_checks.csv", index=False)
    pdf.to_csv(f"{out}/data_verification_probes.csv", index=False)
    md.append("\n## Verdict\n" + ("**FAIL**: " + "; ".join(fails) if fails else "No blocking failures. WARN items need action before the final split."))
    open(f"{out}/data_verification_report.md", "w").write("\n".join(md))
    if not quiet:
        print("\n".join(md))
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
    sys.exit(1 if run(a.data) else 0)
