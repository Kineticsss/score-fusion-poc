"""Plain-language explanation helpers for the user-facing page.
Two kinds of evidence are kept apart on purpose:
  (1) what the MODEL noticed (word highlighting from the fused score), and
  (2) common warning signs checked by simple RULES that do not change the score."""
import html
import re
import unicodedata

from poc.obfuscate import HOMOGLYPH, URL_RE

REV_HOMO = {v: k for k, v in HOMOGLYPH.items()}
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}

# (key, icon, title, plain explanation, regex)
RULES = [
    ("urgency", "⏰", "Pressure to act quickly",
     "Scammers rush you so you do not stop to think or check.",
     r"\b(urgent|immediately|asap|last chance|final (?:notice|attempt)|act now|limited time|don'?t miss|expires?(?: today| soon)?|within \d+ ?(?:hours?|hrs?|minutes?|mins?)|agad|ngayon na|huwag palampasin)\b"),
    ("prize", "🎁", "Prize, reward or 'free money' bait",
     "Real prizes do not ask you to click, register or pay first.",
     r"\b(won|win|winner|prize|reward|claim|congratulations|nanalo|panalo|premyo|libre|jackpot|bonus|free (?:gift|cash|load))\b"),
    ("credentials", "🔑", "Asks for codes, passwords or account details",
     "Banks and e-wallets never ask you to share your OTP, PIN or password by text.",
     r"\b(otp|mpin|pin|password|passcode|cvv|card number|account number|(?:verify|confirm|update) (?:your|ur) (?:account|details|info)|i-?verify|i-?confirm)\b"),
    ("money", "💸", "Talks about money, loans or deposits",
     "Offers that involve cash, loans or deposits from unknown senders are a common trap.",
     r"(₱|\bphp\b|\bP\s?\d[\d,]*|\bpesos?\b|\bloans?\b|\butang\b|\bpautang\b|\bcash\b|\bdeposit|\binvest)"),
    ("gambling", "🎰", "Online gambling promotion",
     "Casino and betting texts often promise bonuses to get you to deposit.",
     r"\b(casino|slots?|betting|sabong|tongits|bingo|spin|jackpot)\b"),
]
BRANDS = r"\b(gcash|maya|paymaya|bdo|bpi|metrobank|unionbank|landbank|dswd|sss|philhealth|pag-?ibig|bir|globe|smart|tnt|dito|lazada|shopee)\b"
BARE_DOMAIN = re.compile(r"\b[\w-]+\.(?:com|ph|net|org|tv|xyz|club|top|cc|bet|vip|co|me|ly|io)\b", re.I)


def has_link(t):
    return bool(URL_RE.search(t) or BARE_DOMAIN.search(t))


def warning_signs(text):
    """Rule-based warning signs. They are shown separately and do NOT change the model's score."""
    out = []
    low = text.lower()
    for key, icon, title, why, rx in RULES:
        m = re.search(rx, low if key != "money" else text, re.I)
        if m:
            out.append(dict(key=key, icon=icon, title=title, why=why, seen=m.group(0).strip()))
    link = has_link(text)
    if link:
        out.append(dict(key="link", icon="🔗", title="Contains a link",
                        why="Do not open links in unexpected texts. Type the official website yourself instead.",
                        seen=(URL_RE.search(text) or BARE_DOMAIN.search(text)).group(0)))
    brand = re.search(BRANDS, low)
    cred = any(o["key"] == "credentials" for o in out)
    if brand and (link or cred):
        out.append(dict(key="impersonation", icon="🏦", title="Names a well-known company or agency",
                        why="Scammers pretend to be banks, e-wallets or government offices. Contact them only through their official app or hotline.",
                        seen=brand.group(0)))
    return out


def disguised_words(text, vocab, limit=6):
    """Words that look disguised (look-alike letters, digits or symbols inside words) and what they likely read as."""
    out = []
    for w in re.findall(r"[^\s]+", text):
        core = re.sub(r"^[^\w@$]+|[^\w@$]+$", "", w)
        if len(core) < 4:
            continue
        fixed = "".join(REV_HOMO.get(c, c) for c in core)
        fixed = "".join(LEET.get(c, c) if (0 < i < len(fixed) or c in "@$") else c for i, c in enumerate(fixed))
        if fixed.lower() != core.lower() and fixed.isalpha() and (fixed.lower() in vocab):
            out.append((core, fixed.lower()))
    seen, uniq = set(), []
    for a, b in out:
        if a not in seen:
            seen.add(a); uniq.append((a, b))
    return uniq[:limit]


def verdict(margin, bands):
    """Five levels. The middle two show which way the model leans, so the label never contradicts its decision."""
    t1, t2 = bands.get("q33", 0.2), bands.get("q75", 0.8)
    if margin >= t2:
        return dict(level="high", icon="⚠️", title="Very likely a scam", tone="error")
    if margin >= t1:
        return dict(level="medium", icon="⚠️", title="Likely a scam", tone="error")
    if margin > 0:
        return dict(level="unsure_scam", icon="❓", title="Possibly a scam: be careful", tone="warning")
    if margin > -t1:
        return dict(level="unsure_normal", icon="❓", title="Probably fine, but be careful", tone="warning")
    return dict(level="low", icon="✅", title="Looks like a normal message", tone="success")


def meter_value(margin, bands):
    """0 = looks normal, 1 = strongly resembles scams. A display scale, not a probability."""
    span = 2 * bands.get("q75", 0.8)
    return float(min(max(0.5 + 0.5 * margin / span, 0.0), 1.0))


def advice(level):
    base = ["Do not click links or call numbers in the message.",
            "Never share an OTP, PIN or password with anyone, even if they say they are from your bank.",
            "Check using the official app or website you already trust, not the details in the text."]
    if level in ("high", "medium"):
        return ["Do not reply, click, or send money or codes."] + base[1:] + \
               ["Report it to your mobile provider and to the company it pretends to be, then delete it."]
    if level.startswith("unsure"):
        return ["Treat it as suspicious until you confirm it through an official channel."] + base
    return ["No filter is perfect. If the message asks for money, codes or a click you did not expect, verify it first."]


def reasons_from_occlusion(pairs, k=4):
    """Top words that pushed the model toward 'scam' (plain list)."""
    up = sorted([(t, d) for t, d in pairs if d > 0], key=lambda x: -x[1])[:k]
    return [re.sub(r"^\W+|\W+$", "", t) for t, _ in up if re.sub(r"^\W+|\W+$", "", t)]


def highlight_plain(pairs):
    """Red = raised suspicion; green = looked more normal. Colour strength shows how much."""
    if not pairs:
        return ""
    m = max(abs(d) for _, d in pairs) or 1.0
    out = []
    for t, d in pairs:
        if abs(d) < 0.08 * m:
            out.append(html.escape(t))
            continue
        a = 0.15 + 0.6 * min(abs(d) / m, 1.0)
        col = "255,75,75" if d > 0 else "40,180,99"
        out.append(f'<span style="background:rgba({col},{a:.2f});padding:2px 4px;border-radius:4px">{html.escape(t)}</span>')
    return " ".join(out)
