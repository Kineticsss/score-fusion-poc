"""Core POC pipeline: data loading, grouped split, models A/B/C, score fusion D."""
import html
import itertools
import math
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
LEXICON_VERSION = "v2-2026-11-28"
# STRONG: unambiguous Filipino function/content words. AMBIG: also common in English/Nigerian/Indian English or pidgin
# (e.g. "may", "na", "pa", "para", "oh na"); they count only as supporting evidence.
FIL_STRONG = set("""ang ng mga ako ikaw ka mo ko kayo kami tayo sila siya niya nila namin natin nito ito iyan iyon hindi wala
ba lang naman kung niyo nyo po opo ngayon bukas salamat paki pakitingnan mag nag pag gusto kailangan upang dahil kasi yung
yong sa sumali maghintay huwag ipadala makakuha magrehistro doblehin deposito libre natanggap panalo pera mayroon dito
doon ngayong niyang namang pwede puwede talaga sobra lahat kaya ikaw iyong inyong aming amin atin""".split())
FIL_AMBIG = set("na pa may para din rin ay si kay ni".split())


# ---------------------------------------------------------------- data
def load_data(data_dir):
    """UCI (spam/ham) + optional Kaggle Philippine SMS (all treated as scam candidates)."""
    parts = []
    uci_path = os.path.join(data_dir, "SMSSpamCollection")
    uci = pd.read_csv(uci_path, sep="\t", header=None, names=["lab", "text"],
                      quoting=3, encoding="utf-8", encoding_errors="replace")
    uci["y"] = np.where(uci["lab"] == "spam", 1, -1)
    uci["source"] = "UCI"
    parts.append(uci[["text", "y", "source"]])
    kag_path = os.path.join(data_dir, "SPAM_SMS.csv")
    has_kaggle = os.path.exists(kag_path)
    if has_kaggle:
        k = pd.read_csv(kag_path, encoding="utf-8", encoding_errors="replace")
        k = k.rename(columns={c: c.strip() for c in k.columns})
        k = k[["text"]].copy()
        k["y"] = 1  # provisional: source labels are candidates until screened (manuscript 3.5.2)
        k["source"] = "Kaggle"
        parts.append(k)
    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).map(html.unescape)
    # Dataset-construction artefacts (verify_data.py): UCI's <#>/<DECIMAL>/<TIME>/<URL>/<EMAIL> placeholders occur
    # only in ham, so they would leak the class. They are not message content, so they are blanked.
    df["text"] = df["text"].str.replace(r"<(?:#|DECIMAL|TIME|URL|EMAIL)>", " ", regex=True)
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[~df["text"].str.contains("\ufffd|Ã.|â€|鈥", regex=True)]  # encoding-corrupted rows
    df = df[df["text"].str.len() > 0]
    n0 = len(df)
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)  # lowest id retained
    df["msg_id"] = np.arange(len(df))
    return df, has_kaggle, n0 - len(df)


def template_key(t):
    t = re.sub(r"(https?://\S+|www\.\S+)", " ", t.lower())
    return re.sub(r"[^a-z]+", "", t)


def label_language(t):
    """Rule-based language label (lexicon v2). Returns Filipino / Taglish / English / Unknown (insufficient evidence)."""
    toks = re.findall(r"[a-z]+", t.lower())
    if len(toks) < 3:
        return "Unknown"
    strong = sum(w in FIL_STRONG for w in toks)
    amb = sum(w in FIL_AMBIG for w in toks)
    en = sum(w in ENGLISH_STOP_WORDS and w not in FIL_STRONG and w not in FIL_AMBIG for w in toks)
    evidence = strong >= 2 or (strong >= 1 and amb >= 2) or (strong + amb >= 4 and strong >= 1)
    if not evidence:
        return "English"
    return "Filipino" if en <= 1 else "Taglish"


def grouped_split(df):
    """70/15/15-ish split stratified by class, related (template) messages kept together."""
    df = df.copy()
    df["group"] = df["text"].map(template_key)
    df["language"] = df["text"].map(label_language)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fold = np.zeros(len(df), dtype=int)
    for i, (_, te) in enumerate(sgkf.split(df, df["y"], df["group"])):
        fold[te] = i
    df["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    # leakage audit
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        ga, gb = set(df.loc[df.split == a, "group"]), set(df.loc[df.split == b, "group"])
        assert not (ga & gb), f"template-group leakage between {a} and {b}"
    return df


# ---------------------------------------------------------------- models
def make_pipe(kind, C, ngram, analyzer):
    vec = TfidfVectorizer(analyzer=analyzer, lowercase=True, ngram_range=ngram,
                          min_df=2, sublinear_tf=True)
    clf = LinearSVC(C=C, class_weight="balanced", random_state=SEED, max_iter=10000)
    return Pipeline([("tfidf", vec), ("svm", clf)])


def candidate_grid(kind):
    Cs = [0.01, 0.1, 1, 10, 100]
    if kind == "A":
        return [("word", C, ng) for ng in [(1, 1), (1, 2)] for C in Cs]
    return [(an, C, ng) for an in ["char", "char_wb"] for ng in [(2, 4), (2, 5), (3, 5)] for C in Cs]


def tune_and_fit(kind, tr_text, tr_y, val_text, val_y):
    """Same search as before (recorded order, validation scam-F1, ties to the earlier candidate), but each vectorizer is fitted
    once per (analyzer, n-gram) and reused across the C values, which gives identical models much faster."""
    best, best_f1, best_cfg, key, cache = None, -1, None, None, None
    for an, C, ng in candidate_grid(kind):
        if (an, ng) != key:
            vec = TfidfVectorizer(analyzer=an, lowercase=True, ngram_range=ng, min_df=2, sublinear_tf=True)
            cache = (vec, vec.fit_transform(tr_text), None); cache = (vec, cache[1], vec.transform(val_text)); key = (an, ng)
        vec, Xtr, Xva = cache
        clf = LinearSVC(C=C, class_weight="balanced", random_state=SEED, max_iter=10000).fit(Xtr, tr_y)
        f1 = f1_score(val_y, clf.predict(Xva), pos_label=1)
        if f1 > best_f1:
            best, best_f1, best_cfg = Pipeline([("tfidf", vec), ("svm", clf)]), f1, (an, C, ng)
    return best, best_cfg, best_f1


def calibrate_threshold(scores_neg, fpr_target):
    """Smallest tau with FPR_val <= target (Eq. 16). Label scam when s > tau."""
    cands = np.unique(np.concatenate([[scores_neg.min() - 1e-6], scores_neg]))
    for tau in cands:
        if (scores_neg > tau).mean() <= fpr_target + 1e-12:
            return float(tau)
    return float(scores_neg.max())


class FusionD:
    """Configuration D: weighted sum of z-normalised decision scores of frozen A and C (Eq. 14-15)."""

    def __init__(self, pipe_a, pipe_c, mu, sigma, alpha, tau):
        self.pipe_a, self.pipe_c = pipe_a, pipe_c
        self.mu, self.sigma, self.alpha, self.tau = mu, sigma, alpha, tau

    def components(self, texts):
        sa = (self.pipe_a.decision_function(texts) - self.mu["A"]) / self.sigma["A"]
        sc = (self.pipe_c.decision_function(texts) - self.mu["C"]) / self.sigma["C"]
        return sa, sc

    def decision_function(self, texts):
        sa, sc = self.components(texts)
        return self.alpha * sa + (1 - self.alpha) * sc

    def predict(self, texts):
        return np.where(self.decision_function(texts) > self.tau, 1, -1)


def fit_fusion(pipe_a, pipe_c, val_text, val_y, fpr_target):
    sa, sc = pipe_a.decision_function(val_text), pipe_c.decision_function(val_text)
    mu = {"A": sa.mean(), "C": sc.mean()}
    sigma = {"A": sa.std(), "C": sc.std()}
    za, zc = (sa - mu["A"]) / sigma["A"], (sc - mu["C"]) / sigma["C"]
    best = None
    for alpha in np.round(np.arange(0, 1.0001, 0.1), 1):  # grid G in recorded order
        s = alpha * za + (1 - alpha) * zc
        tau = calibrate_threshold(s[val_y == -1], fpr_target)
        dr = (s[val_y == 1] > tau).mean()
        if best is None or dr > best[0]:
            best = (dr, float(alpha), tau)
    _, alpha, tau = best
    return FusionD(pipe_a, pipe_c, mu, sigma, alpha, tau), best


# ---------------------------------------------------------------- stats
def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(b, c):
    """Exact two-sided binomial McNemar if b+c < 25, else continuity-corrected chi-square."""
    n = b + c
    if n == 0:
        return 1.0
    if n < 25:
        return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))
    chi2 = (abs(b - c) - 1) ** 2 / n
    return float(stats.chi2.sf(chi2, 1))


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- indicators (prototype)
def indicators(text, vocab=None):
    """Lightweight rule checks. Possible signs of obfuscation, not evidence of a scam."""
    out = []
    bad = [ch for ch in text if ch.isalpha() and ord(ch) > 127
           and unicodedata.name(ch, "").startswith(("CYRILLIC", "GREEK"))]
    if bad:
        out.append(f"Lookalike non-Latin characters ({len(bad)}): {''.join(sorted(set(bad)))}")
    if re.search(r"\[\.\]|hxxp|\bdot\b", text, re.I):
        out.append("Altered URL pattern ([.], hxxp or 'dot')")
    if re.search(r"\b(?:[A-Za-z] ){4,}[A-Za-z]\b", text):
        out.append("Spaced-out letters")
    if vocab:
        toks = re.findall(r"[A-Za-z]+", text.lower())
        for a, b in zip(toks, toks[1:]):
            if len(a) >= 2 and len(b) >= 2 and a + b in vocab and (a not in vocab or b not in vocab):
                out.append(f"Possible intra-word spacing: '{a} {b}'")
                break
    return out


# ---------------------------------------------------------------- explanation (prototype, Section 3.7.6)
def feature_contributions(D, text, which):
    """Exact linear contributions of each active feature to the fused score s_D (Section 3.2.7).

    s_D = (alpha/sigma_A) w_A.phi_A + ((1-alpha)/sigma_C) w_C.phi_C + b_D, so each feature's share
    is its weight x TF-IDF value x the component's scale. The bias term b_D is not a feature.
    """
    pipe = D.pipe_a if which == "A" else D.pipe_c
    scale = D.alpha / D.sigma["A"] if which == "A" else (1 - D.alpha) / D.sigma["C"]
    vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["svm"]
    X = vec.transform([text])
    names = vec.get_feature_names_out()
    contrib = svm.coef_[0][X.indices] * X.data * scale
    out = pd.DataFrame({"feature": names[X.indices], "contribution": contrib})
    return out.sort_values("contribution", ascending=False).reset_index(drop=True)


def coverage(D, text):
    """Share of the message's units that the model has seen in training (vocabulary coverage)."""
    res = {}
    for which, pipe in [("A", D.pipe_a), ("C", D.pipe_c)]:
        vec = pipe.named_steps["tfidf"]
        units = vec.build_analyzer()(text)
        known = sum(u in vec.vocabulary_ for u in units)
        res[which] = (known, len(units))
    return res


def word_occlusion(D, text, max_tokens=80):
    """Score change when each whitespace token is removed: positive = pushes toward Scam."""
    toks = text.split()[:max_tokens]
    full = float(D.decision_function([text])[0])
    variants = [" ".join(toks[:i] + toks[i + 1:]) for i in range(len(toks))]
    if not variants:
        return []
    sc = D.decision_function(variants)
    return [(t, full - float(s)) for t, s in zip(toks, sc)]


def highlight_html(pairs):
    """Red = pushes toward Scam, green = toward Legitimate; opacity scales with the score change."""
    if not pairs:
        return ""
    m = max(abs(d) for _, d in pairs) or 1.0
    spans = []
    for t, d in pairs:
        a = min(abs(d) / m, 1.0) * 0.75
        if abs(d) < 0.02 * m:
            spans.append(html.escape(t))
        else:
            col = "255,75,75" if d > 0 else "40,180,99"
            spans.append(f'<span title="score change {d:+.3f}" style="background:rgba({col},{a:.2f});'
                         f'padding:1px 3px;border-radius:3px">{html.escape(t)}</span>')
    return " ".join(spans)
