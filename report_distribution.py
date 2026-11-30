"""Dataset distribution report for the current verified dataset.  python report_distribution.py [--data data]"""
import argparse, html, random, re
import numpy as np, pandas as pd
from poc import pipeline as pl, obfuscate as ob

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
md = []
H = lambda t: md.append(f"\n## {t}\n")
T = lambda d, **k: md.append(d.to_markdown(**k) + "\n")

# ---------- raw acquisition + accounting (replicates load_data steps per source)
uci = pd.read_csv(f"{a.data}/SMSSpamCollection", sep="\t", header=None, names=["lab", "text"], quoting=3,
                  encoding="utf-8", encoding_errors="replace")
kag = pd.read_csv(f"{a.data}/SPAM_SMS.csv", encoding="utf-8", encoding_errors="replace")
acq = {"UCI": len(uci), "Kaggle": len(kag)}
def clean(s):
    s = s.astype(str).map(html.unescape).str.replace(r"<(?:#|DECIMAL|TIME|URL|EMAIL)>", " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()
acc = []
for nm, d in [("UCI", uci), ("Kaggle", kag)]:
    t = clean(d["text"]); moj = t.str.contains("\ufffd|Ã.|â€|鈥", regex=True); emp = t.str.len() == 0
    t2 = t[~moj & ~emp]; dup = int(t2.duplicated().sum())
    acc.append(dict(source=nm, acquired=len(d), corrupted_encoding=int(moj.sum()), empty=int(emp.sum()),
                    exact_duplicates=dup, retained=len(t2) - dup))
acc = pd.DataFrame(acc); acc.loc[len(acc)] = ["TOTAL"] + acc.iloc[:, 1:].sum().tolist()

df, has_k, _ = pl.load_data(a.data)
df = pl.grouped_split(df)
df["natural_obf"] = df.text.map(ob.is_natural_obfuscation)
df["cls"] = df.y.map({1: "Scam (candidate)", -1: "Legitimate"})
df["has_url"] = df.text.map(lambda x: bool(ob.URL_RE.search(x)))
df["has_phone"] = df.text.str.contains(r"(?<!\d)\+?\d[\d\s-]{8,}\d(?!\d)")
df["len"] = df.text.str.len()
df["digit_ratio"] = df.text.map(lambda x: sum(c.isdigit() for c in x) / max(len(x), 1))
assert len(df) == acc.retained.iloc[-1]

md.append("# Dataset distribution report (current verified dataset)\n")
md.append("Verification status: automated integrity, duplicate, leakage and artefact checks PASSED (verify_data.py). "
          "Scam labels, language labels and the legitimate Filipino/Taglish class are NOT yet verified.\n")

H("1. Record accounting (Eq. 18: retained = acquired - excluded)")
T(acc, index=False)

H("2. Class x source")
T(pd.crosstab(df.source, df.cls, margins=True, margins_name="Total"))
H("3. Class x language (rough lexicon labels, unvalidated)")
T(pd.crosstab(df.language, df.cls, margins=True, margins_name="Total"))
H("4. Source x language x class")
T(df.groupby(["source", "language", "cls"]).size().unstack(fill_value=0).assign(Total=lambda x: x.sum(axis=1)))

H("5. Partitions (target 70/15/15, related-message groups kept together)")
sp = pd.crosstab([df.split, df.source], df.cls, margins=True, margins_name="Total")
T(sp)
r = df.groupby(["split", "cls"]).size().unstack(); r = (r / r.sum() * 100).round(1)
md.append("Share of each class falling in each split (%):\n"); T(r)
lg = df.groupby(["split", "language", "cls"]).size().unstack(fill_value=0)
md.append("Per-split language x class counts:\n"); T(lg)

H("6. Natural obfuscation flags (kept, excluded from obfuscation test sets)")
nat = df.groupby(["source", "cls"]).natural_obf.agg(["sum", "count"]); nat["share_%"] = (100 * nat["sum"] / nat["count"]).round(1)
T(nat.rename(columns={"sum": "flagged", "count": "n"}))

H("7. Message form (length, URL, phone-like numbers, digit share)")
form = df.groupby(["source", "cls"]).agg(n=("len", "size"), len_median=("len", "median"), len_p90=("len", lambda x: x.quantile(.9)),
                                         url_pct=("has_url", lambda x: 100 * x.mean()), phone_pct=("has_phone", lambda x: 100 * x.mean()),
                                         digit_ratio_mean=("digit_ratio", "mean")).round(2)
T(form)

H("8. Related-message (template) groups")
g = df.groupby("group").agg(size=("msg_id", "size"), srcs=("source", "nunique"))
gs = df.groupby(["source", "group"]).size().groupby("source").agg(groups="size", multi_member_groups=lambda x: int((x > 1).sum()),
                                                                 largest_group="max", messages_in_multi=lambda x: int(x[x > 1].sum()))
T(gs)
md.append(f"Groups spanning more than one source: {int((g.srcs > 1).sum())}.\n")

H("9. Kaggle composition (keyword estimate for sizing the screening, NOT labels)")
kd = df[df.source == "Kaggle"].copy()
rules = [("Online casino / betting", r"casino|\bbet\b|betting|slots?\b|jackpot|bingo|spin|rebate|deposit|bonus|sabong|lucky wheel|welcome bonus|tongits|baccarat|epic ?win"),
         ("Wallet / bank / gov impersonation", r"gcash|maya|bank|account|verify|otp|dswd|ayuda|sss|pag-?ibig|confirm|suspend|forfeit"),
         ("Recharge-to-claim / cash prize", r"recharge|mag-?recharge|claim|prize|cash|natanggap|won\b|nanalo|reward|k cash|\bP\d"),
         ("Loan / job offers", r"loan|utang|hiring|trabaho|\bjob\b|earn|kumita|work from home|part-?time"),
         ("Event / property promotion (likely non-deceptive)", r"sky bar|lounge|condo|studio units|invite|join us|opt out|presentation|live dj|rock band")]
tags = []
for _, row in kd.iterrows():
    hit = next((n for n, p in rules if re.search(p, row.text, re.I)), "Other / unclear")
    tags.append(hit)
kd["type"] = tags
tc = kd.type.value_counts().rename("messages").to_frame(); tc["share_%"] = (100 * tc.messages / len(kd)).round(1)
T(tc)
md.append("Years (message date):\n"); k_raw = kag.copy(); k_raw["year"] = pd.to_datetime(k_raw.date, errors="coerce").dt.year
T(k_raw.year.value_counts().sort_index().rename("messages").to_frame().T)
md.append("Carrier:\n"); T(k_raw.carrier.value_counts().rename("messages").to_frame().T)

H("10. Obfuscation eligibility: scam messages that change under each technique (not naturally obfuscated)")
el = {}
for sname in ["train", "val", "test"]:
    sc = df[(df.split == sname) & (df.y == 1) & ~df.natural_obf]
    el[sname] = {t: sum(ob.apply(t, x, random.Random(42)) != x for x in sc.text) for t in ob.TECHNIQUES}
    el[sname]["scam messages"] = len(sc)
E = pd.DataFrame(el).T[["scam messages"] + ob.TECHNIQUES]; T(E)
md.append("Test-set technique n(t) >= 30 is needed for a PRIMARY result:\n")
T(pd.DataFrame({"n(t) test": E.loc["test", ob.TECHNIQUES], "status": ["primary" if v >= 30 else "exploratory" for v in E.loc["test", ob.TECHNIQUES]]}).T)

H("11. Per-language reporting thresholds (>= 30 scam and >= 30 legitimate in TEST)")
tl = df[df.split == "test"].groupby(["language", "cls"]).size().unstack(fill_value=0)
for c in ["Scam (candidate)", "Legitimate"]:
    if c not in tl: tl[c] = 0
tl["detection result"] = np.where(tl["Scam (candidate)"] >= 30, "primary", "exploratory")
tl["false-positive result"] = np.where(tl["Legitimate"] >= 30, "primary", "NOT reportable")
T(tl)

H("12. Gap against the Google Form target (Table 9: 600 legitimate, ~300 Filipino + ~300 Taglish)")
cur = df[df.y == -1].groupby("language").size()
gap = pd.DataFrame({"current legitimate (lexicon label)": [cur.get("Filipino", 0), cur.get("Taglish", 0), cur.get("English", 0)],
                    "target": [300, 300, "n/a"]}, index=["Filipino", "Taglish", "English"])
T(gap)
md.append("Current legitimate messages are 100% UCI (English-origin). The 'Taglish' legitimate count is lexicon noise "
          "(e.g. 'na', 'oh', 'po' inside English text), not verified Taglish.\n")

H("13. What is verified and what is not")
status = pd.DataFrame([
    ["Row counts match Table 9", "Verified", "UCI 5,574; Kaggle 1,023"],
    ["Duplicates removed / related groups kept together", "Verified", "490 removed; zero template-group leakage across splits"],
    ["Encoding, placeholder and whitespace artefacts", "Handled", "UCI placeholders blanked; 1 corrupted row dropped"],
    ["Scam labels (UCI 'spam', Kaggle all)", "NOT verified", "needs 2-annotator screening; promos must be excluded"],
    ["Legitimate class for Filipino/Taglish", "MISSING", "depends on Google Form + ethics approval"],
    ["Language labels", "NOT verified", "lexicon unvalidated; 100 per category to annotate"],
    ["Source/class confound", "CONFIRMED present", "metadata-only AUC 0.984 (UCI ham vs Kaggle scam)"]],
    columns=["Item", "Status", "Detail"])
T(status, index=False)

open("results/dataset_distribution_report.md", "w").write("\n".join(md))
df.groupby(["split", "source", "language", "cls"]).size().rename("n").reset_index().to_csv("results/dataset_distribution_full.csv", index=False)
print("\n".join(md))
