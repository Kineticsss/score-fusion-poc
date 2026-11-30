"""Obfuscation indicator detection (rule-based, independent of the classifier).
Strong findings are definite tricks (look-alike scripts, invisible characters, altered links, spaced-out letters, split words,
digit/symbol swaps that read as a known word). Weak findings are likely altered spellings (a near-miss of a known word).
A message is flagged when it has >= 1 strong finding or >= k_weak distinct weak findings."""
import re
import string
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from poc.obfuscate import HOMOGLYPH
from poc.pipeline import FIL_AMBIG, FIL_STRONG

REV_HOMO = {v: k for k, v in HOMOGLYPH.items()}
REV_HOMO.update({"\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
                 "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H", "\u0399": "I",
                 "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
                 "\u03bf": "o", "\u03b1": "a", "\u03b5": "e"})
INVISIBLE = "\u200b\u200c\u200d\u2060"   # zero-width characters (soft hyphen / BOM are common formatting artefacts, ignored)
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "€": "e"}
TLD = r"(?:com|net|org|ph|tv|xyz|co|me|club|vip|top|cc|io|ly|bet|info)"
URL_TRICKS = [
    (re.compile(r"(?i)\bhxxps?\b"), "The link starts with “hxxp” instead of “http” so filters do not recognise it."),
    (re.compile(r"(?<=\w)(?:\[\.\]|\(\.\)|\{\.\}|(?i:\[dot\]|\(dot\)))(?=\w)"), "The link uses [.] or (.) in place of a dot so filters do not recognise it."),
    (re.compile(r"(?i)\b[\w-]+ dot " + TLD + r"\b"), "The link spells out “dot” instead of using a dot."),
    (re.compile(r"(?i)(?:https?://|www\.)[\w.-]*\w [\w.-]+\." + TLD + r"\b"), "The link has a space inside it, which hides it from filters."),
    (re.compile(r"(?i)\bwww(?: \. ?|\. )[\w-]+ ?\. ?" + TLD + r"\b"), "The link is written with extra spaces around the dots."),
]
SPREAD = re.compile(r"(?<![A-Za-z])[A-Za-z]([ .\-_*•])(?:[A-Za-z]\1){3,}[A-Za-z](?![A-Za-z])")


def _spread(text):
    """Spread-out letters such as 'p r i z e' or 'p.r.i.z.e'. Ignores kisses ('x x x x') and dotted capital acronyms (T.G.I.F)."""
    for m in SPREAD.finditer(text):
        letters = re.sub(r"[^A-Za-z]", "", m.group(0))
        if len(set(letters.lower())) < 3 or (m.group(1) == "." and letters.isupper()):
            continue
        return m
    return None


class Lexicon:
    """Known words (from the word-level model's training vocabulary) with idf for ranking suggestions."""
    def __init__(self, idf, scam=None):
        self.idf = idf
        self.scam = set(scam or [])   # words the word-level model weights most toward 'scam'
        self.words = set(idf)
        self.known = self.words | set(ENGLISH_STOP_WORDS) | FIL_STRONG | FIL_AMBIG

    @classmethod
    def from_pipeline(cls, pipe, top_scam=400):
        vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["svm"]
        idf = {t: float(vec.idf_[i]) for t, i in vec.vocabulary_.items() if " " not in t and t.isalpha() and t.isascii() and len(t) >= 3}
        w = {t: float(svm.coef_[0][i]) for t, i in vec.vocabulary_.items() if t in idf and len(t) >= 4}
        scam = sorted([t for t in w if w[t] > 0], key=lambda t: -w[t])[:top_scam]
        return cls(idf, scam)

    def edits1(self, w):
        sp = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        out = {a + b[1:] for a, b in sp if b} | {a + b[1] + b[0] + b[2:] for a, b in sp if len(b) > 1}
        out |= {a + c + b[1:] for a, b in sp if b for c in string.ascii_lowercase} | {a + c + b for a, b in sp for c in string.ascii_lowercase}
        out.discard(w)
        return out

    def nearest(self, w):
        c = [x for x in self.edits1(w) if x in self.words]
        s = [x for x in c if x in self.scam]
        return (min(s, key=lambda x: self.idf[x]), True) if s else ((min(c, key=lambda x: self.idf[x]), False) if c else (None, False))


def _f(kind, strength, token, reads_as, why):
    return dict(kind=kind, strength=strength, token=token, reads_as=reads_as, why=why)


def _core(w):
    return re.sub(r"^[^\w@$€]+|[^\w@$€]+$", "", w)


def _script_findings(text):
    out = []
    if any(c in text for c in INVISIBLE):
        out.append(_f("invisible_chars", "strong", "", "", "Invisible characters are hidden in the text. They can split words apart for filters."))
    for m in re.finditer(r"\S+", text):
        core = _core(m.group(0))
        if not core:
            continue
        bad = [c for c in core if c.isalpha() and not c.isascii() and unicodedata.name(c, "").startswith(("CYRILLIC", "GREEK"))]
        has_lat = any(c.isascii() and c.isalpha() for c in core)
        if bad and (has_lat or all(c in REV_HOMO for c in bad)):
            out.append(_f("lookalike_letters", "strong", core, "".join(REV_HOMO.get(c, c) for c in core),
                          "Some letters are look-alike symbols from another alphabet. The word looks normal to you but not to a filter."))
        elif any(unicodedata.name(c, "").startswith(("FULLWIDTH LATIN", "MATHEMATICAL", "CIRCLED LATIN", "SQUARED LATIN")) for c in core):
            out.append(_f("styled_letters", "strong", core, unicodedata.normalize("NFKC", core),
                          "Fancy-styled letters are used so the word looks normal to you but not to a filter."))
    return out


def _url_findings(text):
    out = []
    for rx, why in URL_TRICKS:
        m = rx.search(text)
        if m:
            out.append(_f("altered_link", "strong", m.group(0).strip(), "", why))
    return out


def _leet_inside(core):
    return [i for i, c in enumerate(core) if c in LEET and 0 < i < len(core) - 1 and core[i - 1].isalpha() and core[i + 1].isalpha()]


def natural_obfuscation(text):
    """Lexicon-free check used by the data pipeline to flag messages that are ALREADY disguised (kept, not perturbed)."""
    if any(f["strength"] == "strong" for f in _script_findings(text) + _url_findings(text)):
        return True
    if _spread(text):
        return True
    return sum(len(_leet_inside(_core(w))) > 0 for w in text.split()) >= 2


def detect(text, lex=None, min_len=4, use_scam=True):
    out = _script_findings(text) + _url_findings(text)
    sm = _spread(text)
    if sm:
        m = sm.group(0)
        out.append(_f("spread_letters", "strong", m, re.sub(r"[^A-Za-z]", "", m), "Letters are spread apart so the word is hidden from filters."))
    words_seen, toks = set(), re.findall(r"[A-Za-z0-9@$€]+", text)
    for w in text.split():
        core = _core(w)
        if len(core) < min_len or not any(c.isalpha() for c in core):
            continue
        ins = _leet_inside(core)
        lead = (core[0] in LEET and not core[0].isalpha()) or (core[-1] in LEET and not core[-1].isalpha())
        if ins or (lead and sum(c.isalpha() for c in core) >= 3):
            norm = "".join(LEET.get(c, c) if not c.isalpha() else c for c in core)
            if norm.isalpha():
                known = lex is not None and norm.lower() in lex.words
                if known:
                    out.append(_f("digit_symbol_swap", "strong", core, norm.lower(), "Digits or symbols replace letters so the word looks different to a filter."))
                elif ins and lex is not None:
                    out.append(_f("digit_symbol_swap", "weak", core, norm.lower(), "Digits or symbols seem to replace letters inside this word."))
                continue
        if lex is not None and core.isalpha() and core.isascii():
            low = core.lower()
            if low in lex.known or low in words_seen:
                continue
            if core[0].isupper() and core[1:].islower() and not text.strip().startswith(core):
                continue  # likely a name
            near, is_scam = lex.nearest(low)
            if near:
                words_seen.add(low)
                out.append(_f("altered_spelling", "strong" if (use_scam and is_scam) else "weak", core, near, "This word looks like a slightly altered spelling, which scammers use to dodge filters."))
    if lex is not None:   # split words: fragments that join into a known word
        al = [_core(w).lower() for w in text.split() if _core(w).isalpha()]
        for i in range(len(al) - 1):
            for n in (2, 3):
                parts = al[i:i + n]
                if len(parts) == n:
                    cat = "".join(parts)
                    if len(cat) >= 5 and cat in lex.words and any(p not in lex.known for p in parts):
                        out.append(_f("split_word", "strong", " ".join(parts), cat, "A word is split with spaces so a filter does not recognise it."))
                        break
    return out


def is_obfuscated(findings, k_weak=2):
    strong = sum(f["strength"] == "strong" for f in findings)
    weak = len({f["token"].lower() for f in findings if f["strength"] == "weak"})
    return strong >= 1 or weak >= k_weak
