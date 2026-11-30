"""Five simulated obfuscation techniques (Table 7 of the manuscript).

Custom implementations are used so the POC runs without TextAttack. The final
study plans TextAttack for substitution / homoglyph / spelling; these functions
follow the same perturbation limits (<=20% of eligible words, 1 edit per word,
words >= 4 characters, >= 5 for spacing, exactly 1 pattern per URL).
"""
import math
import random
import re
import string

URL_RE = re.compile(r"(https?://[^\s]+|www\.[^\s]+)", re.I)

# Latin -> visually similar Cyrillic (different Unicode code points)
HOMOGLYPH = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440",
             "c": "\u0441", "x": "\u0445", "y": "\u0443", "i": "\u0456"}

TECHNIQUES = ["sub", "homo", "spell", "space", "url"]
TECH_NAMES = {"sub": "Character substitution", "homo": "Homoglyph replacement",
              "spell": "Spelling alteration", "space": "Spacing manipulation",
              "url": "URL obfuscation"}


def _eligible_spans(text, min_len):
    """Alphabetic words of >= min_len chars that are not part of a URL."""
    url_spans = [m.span() for m in URL_RE.finditer(text)]
    out = []
    for m in re.finditer(r"(?<![A-Za-z0-9])[A-Za-z]{%d,}(?![A-Za-z0-9])" % min_len, text):
        s, e = m.span()
        if not any(us <= s < ue for us, ue in url_spans):
            out.append((s, e))
    return out


def _word_edit(text, min_len, edit_fn, rng, frac=0.20):
    spans = _eligible_spans(text, min_len)
    if not spans:
        return text
    k = max(1, math.ceil(frac * len(spans)))
    chosen = sorted(rng.sample(spans, k), reverse=True)
    for s, e in chosen:
        text = text[:s] + edit_fn(text[s:e], rng) + text[e:]
    return text


def _sub(w, rng):
    i = rng.randrange(len(w))
    choices = [c for c in string.ascii_lowercase if c != w[i].lower()]
    return w[:i] + rng.choice(choices) + w[i + 1:]


def _homo(w, rng):
    pos = [i for i, c in enumerate(w) if c.lower() in HOMOGLYPH]
    if not pos:
        return w
    i = rng.choice(pos)
    return w[:i] + HOMOGLYPH[w[i].lower()] + w[i + 1:]


def _spell(w, rng):
    if rng.random() < 0.5:  # neighbouring swap
        pos = [i for i in range(len(w) - 1) if w[i] != w[i + 1]]
        if pos:
            i = rng.choice(pos)
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    i = rng.randrange(len(w))  # deletion
    return w[:i] + w[i + 1:]


def _space(w, rng):
    i = rng.randrange(1, len(w))
    return w[:i] + " " + w[i:]


def _url(text, rng):
    def repl(m):
        u = m.group(0)
        patterns = ["dot", "space"] + (["hxxp"] if u.lower().startswith("http") else [])
        p = rng.choice(patterns)
        body_start = u.find("//") + 2 if "//" in u else 0
        dom_end = len(u)
        for ch in "/?#":
            j = u.find(ch, body_start)
            if j != -1:
                dom_end = min(dom_end, j)
        if p == "hxxp":
            return "hxxp" + u[4:]
        dom = u[body_start:dom_end]
        if p == "dot" and "." in dom:
            j = dom.index(".")
            rep = rng.choice(["[.]", "dot"])
            dom = dom[:j] + rep + dom[j + 1:]
        elif p == "space" and len(dom) > 2:
            j = rng.randrange(1, len(dom))
            dom = dom[:j] + " " + dom[j:]
        return u[:body_start] + dom + u[dom_end:]
    return URL_RE.sub(repl, text)


def apply(technique, text, seed_or_rng):
    rng = seed_or_rng if isinstance(seed_or_rng, random.Random) else random.Random(seed_or_rng)
    if technique == "sub":
        return _word_edit(text, 4, _sub, rng)
    if technique == "homo":
        return _word_edit(text, 4, _homo, rng)
    if technique == "spell":
        return _word_edit(text, 4, _spell, rng)
    if technique == "space":
        return _word_edit(text, 5, _space, rng)
    if technique == "url":
        return _url(text, rng)
    raise ValueError(technique)


def is_natural_obfuscation(text):
    """Flag messages that are ALREADY disguised (kept, not perturbed). Delegates to poc.indicators (lexicon-free rules)."""
    from poc import indicators
    return indicators.natural_obfuscation(text)
