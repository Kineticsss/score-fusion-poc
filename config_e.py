"""config_e.py - Configuration E: adaptive dual-granularity score fusion (drop-in module for poc/).

Inputs you already have:
  * pipe_a : fitted scikit-learn Pipeline (word TF-IDF + LinearSVC)  -> decision_function(list_of_str)
  * pipe_c : fitted scikit-learn Pipeline (char TF-IDF + LinearSVC, trained with augmentation)
  * clean validation messages (+labels, group ids) and obfuscated validation SCAM variants (seed 44)
E is a convex mix of the z-normalised scores:  s_E = g(x) z_A + (1 - g(x)) z_C,
  g(x) = sigmoid(theta0 + theta . standardise(f(x))),  f = [unseen-word share, obfuscation indicators, log length, symbol share]
It reduces to Configuration D (fixed alpha) when theta_1.. = 0 (g = sigmoid(theta0) = alpha).
Scores are NOT probabilities of fraud.  No test data is used anywhere in fit().
"""
import re
import pickle
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

ALPHAS = [round(0.1 * i, 1) for i in range(11)]
FEATURE_NAMES = ["unseen_word_share", "obfuscation_indicator", "log_length", "symbol_share"]
RELIABILITY_FEATURES = (0, 1)          # E_uo: the recommended gate (no length/symbol shortcuts)
_WORD = re.compile(r"[^\W\d_]+")


# ------------------------------------------------------------------ helpers
def tau_for_fpr(scores_legit, fpr_target):
    """Eq. 16: smallest threshold whose FPR on validation legitimate messages is <= target (rule: score > tau)."""
    s = np.sort(np.asarray(scores_legit)); n = len(s)
    if n == 0:
        raise ValueError("cannot calibrate an FPR threshold without legitimate validation scores")
    if not np.isfinite(fpr_target) or not 0 <= fpr_target <= 1:
        raise ValueError("fpr_target must be between 0 and 1")
    allowed = int(np.floor(fpr_target * n + 1e-12))
    return s[0] - 1e-9 if allowed >= n else float(s[n - allowed - 1])


def find_vocab(pipe):
    """Word vocabulary of configuration A (from its TfidfVectorizer step)."""
    steps = getattr(pipe, "steps", None)
    for _, st in (steps or [("v", pipe)]):
        if hasattr(st, "vocabulary_"):
            return set(st.vocabulary_)
    raise ValueError("no fitted vectorizer with vocabulary_ found in pipe_a; pass vocab= explicitly")


def gate_features(texts, vocab):
    """Label-free input characteristics: [unseen-word share, log(1+obfuscation flags), log(1+length), symbol share]."""
    out = []
    for t in texts:
        low = t.lower(); toks = _WORD.findall(low)
        long_toks = [w for w in toks if len(w) >= 3]
        u = sum(w not in vocab for w in long_toks) / len(long_toks) if long_toks else 0.0
        flags = sum(1 for w in toks if any(ord(c) > 0x24F and c.isalpha() for c in w))          # lookalike (non-Latin) letters
        flags += len(re.findall(r"\[\.\]|hxxp|[a-z0-9]\s?dot\s?(?:com|net|org)", low))          # altered URL patterns
        for a, b in zip(toks, toks[1:]):                                                         # split words ("pri ze")
            if len(a) >= 2 and len(b) >= 2 and len(a + b) >= 5 and (a not in vocab or b not in vocab) and (a + b) in vocab:
                flags += 1
        sym = sum(1 for c in t if not c.isalnum() and not c.isspace()) / max(len(t), 1)
        out.append([u, np.log1p(flags), np.log1p(len(t)), sym])
    return np.array(out, dtype=float)


def validate_input(text):
    """Prototype input check (dean's test case 10)."""
    if text is None or not str(text).strip():
        return False, "Please enter a message to check."
    if len(str(text)) > 2000:
        return False, "Message is too long (limit 2,000 characters)."
    return True, ""


class _Gate:
    def __init__(self, lam, use):
        self.lam, self.use = lam, list(use)

    def _s(self, p, Fs, zA, zC):
        k = Fs.shape[1]; g = expit(p[0] + Fs @ p[1:1 + k])
        return np.exp(p[1 + k]) * (g * zA + (1 - g) * zC) + p[2 + k], g

    def fit(self, F, zA, zC, y, alpha_starts):
        F = F[:, self.use]; k = F.shape[1]
        self.m, self.sd = F.mean(0), F.std(0) + 1e-9; Fs = (F - self.m) / self.sd
        w = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1)); w = w / w.sum(); yy = 2 * y - 1

        def loss(p):
            s, _ = self._s(p, Fs, zA, zC)
            return float(np.sum(w * np.logaddexp(0, -yy * s)) + self.lam * np.sum(p[1:1 + k] ** 2) / max(len(y), 1) * 100)
        best = None
        for a0 in alpha_starts:                                    # multi-start: a saturated start can stall L-BFGS
            a0 = float(np.clip(a0, 1e-3, 1 - 1e-3))
            r = minimize(loss, np.r_[np.log(a0 / (1 - a0)), np.zeros(k), 0.0, 0.0], method="L-BFGS-B", options=dict(maxiter=500))
            if best is None or r.fun < best.fun:
                best = r
        self.p = best.x
        return self

    def nll(self, F, zA, zC, y):
        Fs = (F[:, self.use] - self.m) / self.sd; s, _ = self._s(self.p, Fs, zA, zC)
        w = np.where(y == 1, 0.5 / max((y == 1).sum(), 1), 0.5 / max((y == 0).sum(), 1))
        return float(np.sum(w / w.sum() * np.logaddexp(0, -(2 * y - 1) * s)))

    def mix(self, F, zA, zC):
        Fs = (F[:, self.use] - self.m) / self.sd; g = expit(self.p[0] + Fs @ self.p[1:1 + Fs.shape[1]])
        return g * zA + (1 - g) * zC, g


class ConfigE:
    """Adaptive score fusion. fit() uses validation data only; score()/predict() are deterministic."""

    def __init__(self, pipe_a, pipe_c, use=RELIABILITY_FEATURES, lam_grid=(0.01, 0.1, 1, 10), vocab=None, tau_a=0.0):
        self.A, self.C, self.use, self.lam_grid, self.tau_a = pipe_a, pipe_c, tuple(use), tuple(lam_grid), tau_a
        self.vocab = vocab if vocab is not None else find_vocab(pipe_a)

    # ---- normalised component scores (Eq. 14); mu/sigma fixed at fit time from clean validation only
    def z(self, texts):
        texts = list(texts)
        return (self.A.decision_function(texts) - self.mu[0]) / self.sd[0], (self.C.decision_function(texts) - self.mu[1]) / self.sd[1]

    def fit(self, clean_texts, clean_y, clean_groups, obf_texts, obf_groups, fpr_star=None):
        """clean_*: all clean validation messages. obf_*: obfuscated validation SCAM variants (seed 44; all five techniques)."""
        clean_texts = list(clean_texts); raw_y = np.asarray(clean_y); obf_texts = list(obf_texts)
        clean_groups = np.asarray(clean_groups); obf_groups = np.asarray(obf_groups)
        if raw_y.ndim != 1 or len(clean_texts) != len(raw_y) or len(clean_groups) != len(raw_y):
            raise ValueError("clean_texts, clean_y, and clean_groups must have the same one-dimensional length")
        if len(obf_texts) != len(obf_groups):
            raise ValueError("obf_texts and obf_groups must have the same length")
        label_values = set(np.unique(raw_y).tolist())
        if label_values == {0, 1}:
            clean_y = raw_y.astype(int)
        elif label_values == {-1, 1}:
            clean_y = (raw_y == 1).astype(int)
        else:
            raise ValueError("clean_y must contain both classes encoded as 0/1 or -1/1")
        sa, sc = self.A.decision_function(clean_texts), self.C.decision_function(clean_texts)
        self.mu, self.sd = (sa.mean(), sc.mean()), (sa.std(), sc.std())
        legit_c = clean_y == 0
        self.fpr_star = float((sa[legit_c] > self.tau_a).mean()) if fpr_star is None else fpr_star
        if not np.isfinite(self.fpr_star) or not 0 <= self.fpr_star <= 1:
            raise ValueError("fpr_star must be between 0 and 1")
        texts = np.array(clean_texts + obf_texts, dtype=object)
        y = np.r_[clean_y, np.ones(len(obf_texts), int)]; grp = np.r_[clean_groups, obf_groups]
        if np.unique(grp).size < 5:
            raise ValueError("at least five distinct groups are required for grouped 5-fold validation")
        zA, zC = self.z(texts); F = gate_features(texts, self.vocab); legit = y == 0
        # D' baseline (fair fixed-weight fusion: alpha chosen on the SAME clean+obfuscated validation data, Eq. 17)
        best = (-1, None, None)
        for a in ALPHAS:
            s = a * zA + (1 - a) * zC; tau = tau_for_fpr(s[legit], self.fpr_star); dr = (s[y == 1] > tau).mean()
            if dr > best[0] + 1e-12:
                best = (dr, a, tau)
        _, self.alpha_dprime, self.tau_dprime = best
        starts = (0.5, self.alpha_dprime, 0.9)
        # regularisation strength by grouped 5-fold CV (held-out weighted log-loss)
        scores = {}
        for lam in self.lam_grid:
            errs = []
            for tr, te in GroupKFold(5).split(F, y, grp):
                g = _Gate(lam, self.use).fit(F[tr], zA[tr], zC[tr], y[tr], starts); errs.append(g.nll(F[te], zA[te], zC[te], y[te]))
            scores[lam] = float(np.mean(errs))
        self.lam = min(scores, key=scores.get)
        self.gate = _Gate(self.lam, self.use).fit(F, zA, zC, y, starts)
        s, _ = self.gate.mix(F, zA, zC); self.tau = tau_for_fpr(s[legit], self.fpr_star)
        self.cv_nll = scores
        return self

    # ---- scoring
    def score(self, texts):
        texts = list(texts); zA, zC = self.z(texts); F = gate_features(texts, self.vocab); sE, g = self.gate.mix(F, zA, zC)
        return dict(z_A=zA, z_C=zC, weight_A=g, s_E=sE, features=F)

    def predict(self, texts):
        r = self.score(texts); return r["s_E"] > self.tau

    def check_one(self, text):
        """Prototype entry point: validation + all values the UI must show (not a probability of fraud)."""
        ok, msg = validate_input(text)
        if not ok:
            return dict(ok=False, message=msg)
        r = self.score([text]); f = r["features"][0]; sE = float(r["s_E"][0])
        return dict(ok=True, label="scam" if sE > self.tau else "legitimate", s_E=sE, threshold=float(self.tau), margin=sE - float(self.tau),
                    z_A=float(r["z_A"][0]), z_C=float(r["z_C"][0]), weight_A=float(r["weight_A"][0]), weight_C=float(1 - r["weight_A"][0]),
                    gate_features=dict(zip(FEATURE_NAMES, map(float, f))), obfuscation_flags=int(round(np.expm1(f[1]))))

    def reduces_to_d(self, texts):
        """Item 16: with theta_1.. = 0, E must equal fixed-weight fusion D. Returns max abs deviation."""
        zA, zC = self.z(texts); F = gate_features(list(texts), self.vocab)
        g0 = _Gate(1.0, self.use); g0.m, g0.sd = self.gate.m, self.gate.sd
        a = self.alpha_dprime if 0 < self.alpha_dprime < 1 else 0.5
        g0.p = np.r_[np.log(a / (1 - a)), np.zeros(len(self.use)), 0.0, 0.0]
        s, _ = g0.mix(F, zA, zC)
        return float(np.abs(s - (a * zA + (1 - a) * zC)).max())

    # ---- persistence (pickle pipelines with the sklearn version recorded in your requirements file)
    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
