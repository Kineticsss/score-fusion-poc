"""Build the audited master dataset (manuscript 3.5.1-3.5.4).  python build_master.py [--data data]
Outputs: data/master_dataset.csv (raw text, local only), data/master_dataset_shareable.csv (masked), results/dedup_log.csv,
results/annotation_*.csv, results/near_duplicate_review_queue.csv, results/master_dataset_report.md
Source/rule labels remain provisional; completed human annotations in data/annotation_final.csv are applied when present."""
import argparse, html, os, re, random
import joblib, numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from poc import pipeline as pl, obfuscate as ob

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
os.makedirs("results", exist_ok=True)
SEED = 42

# ------------------------------------------------------------------ 1. acquire in the fixed import order
def acquire():
    parts = []
    u = pd.read_csv(f"{a.data}/SMSSpamCollection", sep="\t", header=None, names=["cat", "text"], quoting=3,
                    encoding="utf-8", encoding_errors="replace")
    parts.append(pd.DataFrame(dict(source="UCI", original_category=u.cat, sender_or_carrier="", date="", text_raw=u.text)))
    k = pd.read_csv(f"{a.data}/SPAM_SMS.csv", encoding="utf-8", encoding_errors="replace")
    parts.append(pd.DataFrame(dict(source="Kaggle-PH", original_category="(unlabelled)", sender_or_carrier=k.get("carrier", ""),
                                   date=k.get("date", ""), text_raw=k.text)))
    t = pd.read_excel(f"{a.data}/tagalog-sms.xlsx")
    parts.append(pd.DataFrame(dict(source="Tagalog-SMS", original_category=t.category, sender_or_carrier=t.sender.astype(str),
                                   date=t.Date.astype(str), text_raw=t.text)))
    df = pd.concat(parts, ignore_index=True)
    df["source_row"] = df.groupby("source").cumcount() + 1
    df["msg_id"] = np.arange(1, len(df) + 1)
    df["uid"] = df.source.str.split("-").str[0] + "-" + df.source_row.astype(str).str.zfill(5)
    return df

df = acquire()
df["text_raw"] = df.text_raw.astype(str)
df["text"] = (df.text_raw.map(html.unescape)
              .str.replace(r"<(?:#|DECIMAL|TIME|URL|EMAIL)>", " ", regex=True)   # UCI anonymisation tokens (class cue)
              .str.replace(r"\s+", " ", regex=True).str.strip())
N_ACQ = len(df)

# ------------------------------------------------------------------ 2. provisional class (source label / rules; NOT human-verified)
TRANS = re.compile(r"(?i)\b(balance|ref(?:erence)?\.?\s*(?:no|number)?|loaded|received|sent|paid|payment|transaction|successfully|"
                   r"charged|debited|credited|statement|bill|expires|expiry|registered to|has been|was|your (?:one|otp|passcode)|"
                   r"verification|do not share|never share)\b")
PROMO = re.compile(r"(?i)\b(promo|enjoy|avail|free|bonus|discount|reward|win|chance|buy|download|visit|register now|exclusive|offer|"
                   r"save|grab|limited|deal|sale|subscribe|giga|sulit|unli|power|celebrate|get up to|treat)\b")
EVENT = re.compile(r"(?i)sky bar|lounge|condo|studio units|live dj|rock band|join us|you are invited|presentation")

def provisional(r):
    s, c, t = r.source, r.original_category, r.text
    if s == "UCI":
        return ("scam_candidate", "UCI label 'spam' (spam != scam: needs screening)", "") if c == "spam" else ("legit_candidate", "UCI label 'ham'", "")
    if s == "Kaggle-PH":
        if EVENT.search(t):
            return ("review", "Kaggle: unlabelled; event/property promotion cues", "likely non-deceptive promotion")
        return ("scam_candidate", "Kaggle: all messages are spam/scam candidates", "")
    if c == "spam":
        return ("scam_candidate", "Tagalog-SMS category 'spam'", "")
    if c in ("otp", "gov"):
        return ("legit_candidate", f"Tagalog-SMS category '{c}' (candidate legitimate)", "")
    if c == "ads":
        return ("review", "Tagalog-SMS category 'ads'", "promotion vs fraud must be judged")
    tr, pr = bool(TRANS.search(t)), bool(PROMO.search(t))   # notifs
    if tr and not pr:
        return ("legit_candidate", "Tagalog-SMS 'notifs' with transactional cues, no promo cues", "")
    return ("review", "Tagalog-SMS category 'notifs'",
            "mixed transactional+promo cues" if tr and pr else "promo-like" if pr else "unclassified notification")

pv = df.apply(provisional, axis=1, result_type="expand"); pv.columns = ["provisional_class", "class_basis", "review_reason"]
df = pd.concat([df, pv], axis=1)

# ------------------------------------------------------------------ 3. exclusions + deduplication (lowest id retained)
df["status"], df["exclusion_reason"], df["duplicate_of"] = "retained", "", ""
bad = df.text.str.contains("\ufffd|Ã.|â€|鈥", regex=True)
df.loc[bad, ["status", "exclusion_reason"]] = ["excluded", "corrupted encoding"]
df.loc[df.text.str.len() == 0, ["status", "exclusion_reason"]] = ["excluded", "empty text"]
live = df[df.status == "retained"]
rep = live.groupby("text").msg_id.transform("min")
dupmask = live.msg_id != rep
src_of = df.set_index("msg_id").source
cls_of = df.set_index("msg_id").provisional_class
dl = []
for ix, r in live[dupmask].iterrows():
    rid = int(rep.loc[ix])
    kind = "cross-source" if src_of[rid] != r.source else "within-source"
    dl.append(dict(dropped_uid=r.uid, dropped_source=r.source, dropped_category=r.original_category, retained_uid=df.loc[df.msg_id == rid, "uid"].iloc[0],
                   retained_source=src_of[rid], retained_category=df.loc[df.msg_id == rid, "original_category"].iloc[0],
                   duplicate_type=kind, dropped_class=r.provisional_class, retained_class=cls_of[rid],
                   label_conflict=bool({r.provisional_class, cls_of[rid]} == {"scam_candidate", "legit_candidate"}), text_shareable_preview=r.text[:60]))
    df.loc[ix, ["status", "exclusion_reason", "duplicate_of"]] = ["excluded", "exact duplicate", df.loc[df.msg_id == rid, "uid"].iloc[0]]
dedup = pd.DataFrame(dl)
# label conflicts -> representative goes to review (adjudication before selection, 3.5.2)
if len(dedup):
    conf_reps = set(dedup[dedup.label_conflict].retained_uid)
    m = df.uid.isin(conf_reps)
    df.loc[m, "review_reason"] = "label conflict across duplicate records"
    df.loc[m, "provisional_class"] = "review"
assert (df.status == "retained").sum() == N_ACQ - (df.status == "excluded").sum()  # Eq. 18

R = df.status == "retained"
df.loc[R, "language_lexicon"] = df.loc[R, "text"].map(pl.label_language)
df["language_lexicon"] = df.language_lexicon.fillna("")
df["language_flag"] = np.where(df.language_lexicon == "Unknown", "insufficient evidence: manual review", "")

# ------------------------------------------------------------------ 4. flags + masking
PH = re.compile(r"(?<!\d)(?:\+?63|0)9\d{9}(?!\d)"); GEN = re.compile(r"(?<!\d)\+?\d[\d\s-]{8,}\d(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
CODE = re.compile(r"(?i)((?:otp|code|pin|passcode|password|verification)[^.\d]{0,40})(\d{4,8})")
CODE2 = re.compile(r"(?i)\b(\d{4,8})\b(?=[^.]{0,25}(?:is your|otp|code|pin|passcode))")
def mask(t):
    t = EMAIL.sub("[EMAIL]", t); t = PH.sub("[PHONE]", t); t = GEN.sub("[PHONE]", t)
    t = CODE.sub(r"\1[CODE]", t); return CODE2.sub("[CODE]", t)
df["text_shareable"] = df.text.map(mask)
df["has_phone"] = df.text.map(lambda x: bool(PH.search(x) or GEN.search(x)))
df["has_code"] = df.text.map(lambda x: bool(CODE.search(x) or CODE2.search(x)))
df["has_email"] = df.text.map(lambda x: bool(EMAIL.search(x)))
df["has_url"] = df.text.map(lambda x: bool(ob.URL_RE.search(x)))
df["natural_obf"] = df.text.map(ob.is_natural_obfuscation)

# ------------------------------------------------------------------ 5. template groups (identical comparison copy, token Jaccard >= 0.85)
def comp(t):
    t = t.lower(); t = ob.URL_RE.sub(" xurl ", t); t = PH.sub(" xnum ", t); t = GEN.sub(" xnum ", t)
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:[.,]\d+)*", " xnum ", t)).strip()
L = df[R].copy(); L["copy"] = L.text.map(comp); idx = L.index.values
parent = {i: i for i in idx}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(x, y):
    rx, ry = find(x), find(y)
    if rx != ry: parent[ry] = rx
for _, g in L.groupby("copy"):
    ids = g.index.tolist()
    for j in ids[1:]: union(ids[0], j)
X = CountVectorizer(binary=True, token_pattern=r"[a-z]+", lowercase=False, dtype=np.float32).fit_transform(L["copy"])
sz = np.asarray(X.sum(axis=1)).ravel(); pairs = []
for i in range(0, X.shape[0], 400):
    inter = (X[i:i + 400] @ X.T).toarray(); un = sz[i:i + 400, None] + sz[None, :] - inter
    J = np.divide(inter, un, out=np.zeros_like(inter), where=un > 0)
    for ri, ci in zip(*np.where(J >= 0.85)):
        gi = i + ri
        if ci > gi and sz[gi] >= 5 and sz[ci] >= 5 and L["copy"].iloc[gi] != L["copy"].iloc[ci]:
            pairs.append((idx[gi], idx[ci], float(J[ri, ci]))); union(idx[gi], idx[ci])
df.loc[R, "group_id"] = ["G%05d" % (find(i) + 1) for i in idx]
gsz = df[R].groupby("group_id").size(); df.loc[R, "group_size"] = df.loc[R, "group_id"].map(gsz)
gbasis = L.groupby("copy").size()
df.loc[R, "group_basis"] = np.where(df.loc[R, "group_size"] == 1, "singleton",
                                    np.where(L["copy"].map(gbasis).values > 1, "identical template copy", "similarity >= 0.85 (provisional)"))
gcls = df[R & df.provisional_class.isin(["scam_candidate", "legit_candidate"])].groupby("group_id").provisional_class.nunique()
df["group_class_conflict"] = df.group_id.map(gcls).fillna(0).gt(1)
pq = pd.DataFrame(pairs, columns=["i", "j", "jaccard"])
if len(pq):
    pq["uid_a"], pq["uid_b"] = df.loc[pq.i, "uid"].values, df.loc[pq.j, "uid"].values
    pq["src_a"], pq["src_b"] = df.loc[pq.i, "source"].values, df.loc[pq.j, "source"].values
    pq["class_a"], pq["class_b"] = df.loc[pq.i, "provisional_class"].values, df.loc[pq.j, "provisional_class"].values
    pq["cross_source"] = pq.src_a != pq.src_b; pq["cross_class"] = pq.class_a != pq.class_b
    pq[pq.cross_source | pq.cross_class].sort_values("jaccard", ascending=False).head(1000).drop(columns=["i", "j"]).to_csv("results/near_duplicate_review_queue.csv", index=False)

# ------------------------------------------------------------------ 6. partition manifest (fixed once, at group level, stratified by source x class)
S = df[R].copy(); strat = (S.source + "|" + S.provisional_class).values
fold = np.zeros(len(S), dtype=int)
for f, (_, te) in enumerate(StratifiedGroupKFold(7, shuffle=True, random_state=SEED).split(S, strat, S.group_id)):
    fold[te] = f
df.loc[R, "split"] = np.where(fold == 0, "test", np.where(fold == 1, "validation", "train"))
for x, y in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    assert not (set(df.loc[df.split == x, "group_id"]) & set(df.loc[df.split == y, "group_id"])), "group leakage"

# ------------------------------------------------------------------ 7. annotation status + sheets
df["annotation_status"] = np.where(~R, "n/a (excluded)", np.where(df.provisional_class == "review", "flagged: needs annotation",
                                    "provisional (source label/rule), not human-verified"))
rs = np.random.RandomState(SEED); pilot = []
Rr = df[R]
pilot += list(Rr[(Rr.source == "UCI") & (Rr.original_category == "spam")].sample(50, random_state=SEED).index)
pilot += list(Rr[(Rr.source == "UCI") & (Rr.original_category == "ham")].sample(50, random_state=SEED).index)
pilot += list(Rr[Rr.source == "Kaggle-PH"].sample(100, random_state=SEED).index)
for c, n in {"spam": 30, "notifs": 30, "otp": 10, "ads": 20, "gov": 10}.items():
    g = Rr[(Rr.source == "Tagalog-SMS") & (Rr.original_category == c)]; pilot += list(g.sample(min(n, len(g)), random_state=SEED).index)
P = df.loc[pilot]
P[["uid", "text_shareable"]].assign(annotator1="", annotator2="", final="").sample(frac=1, random_state=SEED).to_csv("results/annotation_pilot_sheet.csv", index=False)
P[["uid", "source", "original_category", "provisional_class"]].to_csv("results/annotation_pilot_key.csv", index=False)
lv = pd.concat([Rr[Rr.language_lexicon == c].sample(min(100, (Rr.language_lexicon == c).sum()), random_state=SEED) for c in ["English", "Filipino", "Taglish"]]
               + [Rr[Rr.language_lexicon == "Unknown"].head(100)])
lv[["uid", "text_shareable"]].assign(annotator1_language="", annotator2_language="", final_language="").sample(frac=1, random_state=SEED) \
    .to_csv("results/annotation_language_sheet.csv", index=False)
lv[["uid", "source", "language_lexicon"]].to_csv("results/annotation_language_key.csv", index=False)
df["in_pilot_sheet"] = df.index.isin(pilot); df["in_language_sheet"] = df.index.isin(lv.index)

# ------------------------------------------------------------------ 7b. merge human annotation results (if any)
df["final_class"], df["final_language"] = "", ""
fp = f"{a.data}/annotation_final.csv"
if os.path.exists(fp):
    fin = pd.read_csv(fp, keep_default_na=False)
    for fld, col in [("class", "final_class"), ("language", "final_language")]:
        mp = dict(zip(fin[fin.field == fld].uid, fin[fin.field == fld].final_label))
        df[col] = df.uid.map(mp).astype("string").fillna("")
    hv = df.final_class != ""
    df.loc[hv, "annotation_status"] = "human-verified (A1/A2 agreement)"
    class_map = {
        "scam": "scam_candidate",
        "legitimate": "legit_candidate",
        "nondeceptive_promotion": "promotion_candidate",
    }
    mapped_class = df.final_class.map(class_map)
    df.loc[hv & mapped_class.notna(), "provisional_class"] = mapped_class[hv & mapped_class.notna()]
    df.loc[hv & mapped_class.isna(), "provisional_class"] = "excluded_by_annotation"

# ------------------------------------------------------------------ 8. write master + log
cols = ["uid", "msg_id", "source", "source_row", "original_category", "sender_or_carrier", "date", "text", "text_shareable",
        "status", "exclusion_reason", "duplicate_of", "provisional_class", "class_basis", "review_reason", "annotation_status",
        "in_pilot_sheet", "in_language_sheet", "language_lexicon", "language_flag", "natural_obf", "has_url", "has_phone", "has_code",
        "has_email", "final_class", "final_language", "group_id", "group_size", "group_basis", "group_class_conflict", "split"]
df[cols].to_csv(f"{a.data}/master_dataset.csv", index=False)
df[[c for c in cols if c != "text"]].to_csv(f"{a.data}/master_dataset_shareable.csv", index=False)
dedup.to_csv("results/dedup_log.csv", index=False)
print("acquired", N_ACQ, "retained", int(R.sum()), "excluded", int((~R).sum()), "| dedup log rows", len(dedup), "| pairs>=0.85", len(pq))
