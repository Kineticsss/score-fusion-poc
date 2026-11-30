"""User-facing page: plain-language result and explanation. No benchmark or model internals here."""
import os
import re

import joblib
import pandas as pd
import streamlit as st

from poc import explain as ex
from poc import indicators as indm
from poc import pipeline as pl


@st.cache_resource
def load():
    return joblib.load("artifacts/pipeline_D.joblib")


art = load()
D, vocab, bands, meta = art["pipeline_D"], art["vocab"], art.get("bands", {}), art.get("meta", {})
PHONE = re.compile(r"(?<!\d)\+?\d[\d\s-]{8,}\d(?!\d)|[\w.+-]+@[\w-]+\.[\w.]+")
PARAMS = art.get("indicator_params", {"min_len": 4, "k_weak": 2, "scam_keyword_rule": False})

_, mid, _ = st.columns([1, 3, 1])
with mid:
    st.title("🔍 Is this message a scam?")
    st.write("Paste a text message you received. The checker gives a second opinion and **explains why**.")
    st.info("**Research prototype.** It learned from a limited set of example messages and can be wrong, especially with "
            "genuine Filipino or Taglish messages. Use it as a second opinion, never the only one. Do not paste passwords, "
            "OTPs or private information.")

    samples = None
    if os.path.exists("results/real_test_samples.csv"):
        s = pd.read_csv("results/real_test_samples.csv")
        samples = s[~s.text.map(lambda t: bool(PHONE.search(t)))].sample(min(10, len(s)), random_state=7).text.tolist()
    if samples:
        with st.expander("Try an example message"):
            pick = st.selectbox("Example", [""] + samples, format_func=lambda x: (x[:90] + "…") if len(x) > 90 else (x or "Choose one"))
            if st.button("Use this example") and pick:
                st.session_state["msg"] = pick

    msg = st.text_area("Message", height=130, key="msg", placeholder="Paste the message here")
    go = st.button("Check message", type="primary")

    if go and msg.strip():
        s_d = float(D.decision_function([msg])[0]); margin = s_d - D.tau
        v = ex.verdict(margin, bands)
        pairs = pl.word_occlusion(D, msg)
        reasons = ex.reasons_from_occlusion(pairs)
        signs = ex.warning_signs(msg)
        findings = indm.detect(msg, art["lex"], PARAMS["min_len"], PARAMS["scam_keyword_rule"])
        disguised = indm.is_obfuscated(findings, PARAMS["k_weak"])

        st.divider()
        box = {"error": st.error, "warning": st.warning, "success": st.success}[v["tone"]]
        box(f"## {v['icon']} {v['title']}")
        if v["level"] in ("high", "medium"):
            summary = "This message looks a lot like the scam messages the checker learned from."
            if reasons:
                summary += " Main clues: **" + "**, **".join(reasons[:4]) + "**."
        elif v["level"] == "unsure_scam":
            summary = "The clues are mixed, but they lean toward a scam. Treat it as suspicious until you confirm it."
        elif v["level"] == "unsure_normal":
            summary = "The clues are mixed, but they lean toward a normal message. Still confirm anything that asks for money, codes or a click."
        else:
            summary = "The checker did not find strong scam clues in this message."
        st.write(summary)
        st.progress(ex.meter_value(margin, bands))
        st.caption("Left: looks normal. Right: strongly resembles scams. This is a guide, not a percentage chance of fraud.")
        if v["level"] in ("low", "unsure_normal") and len([x for x in signs if x["key"] != "link"]) >= 3:
            st.warning("The checker was not alarmed, but we found several warning signs below. Please verify before acting.")

        st.subheader("Why did it say this?")
        st.markdown("**1. What the checker noticed in the text**")
        st.markdown(ex.highlight_plain(pairs), unsafe_allow_html=True)
        st.caption("🟥 Red words made the message look more like a scam. 🟩 Green words made it look more normal. "
                   "Darker colour = bigger effect.")
        if reasons and v["level"] != "low":
            st.write("These words and patterns showed up often in scam messages it learned from: " + ", ".join(f"“{r}”" for r in reasons) + ".")

        st.markdown("**2. Common warning signs we checked**")
        st.caption("These simple checks are separate from the score above. They are things scam texts often do.")
        if signs:
            for x in signs:
                st.markdown(f"{x['icon']} **{x['title']}**  \n{x['why']}  \n*Found:* `{x['seen']}`")
        else:
            st.write("✔️ None of the common warning signs were found.")

        if disguised:
            st.markdown("**3. Disguised text**")
            shown = set()
            for f in findings:
                key = (f["kind"], f["token"].lower())
                if key in shown or len(shown) >= 6:
                    continue
                shown.add(key)
                if f["token"] and f["reads_as"] and f["token"].lower() != f["reads_as"].lower():
                    st.write(f"• “{f['token']}” likely means “{f['reads_as']}”. {f['why']}")
                else:
                    st.write(f"• {f['why']}")
            st.caption("Scammers disguise words to slip past filters. This checker also reads small letter pieces, "
                       "so disguised words can still be partly recognised. These hints can be wrong.")

        st.subheader("What should I do?")
        for a in ex.advice(v["level"]):
            st.write("• " + a)

    elif go:
        st.warning("Please paste a message first.")

    with st.expander("How does this checker work?"):
        st.markdown(
            "- It compares your message with thousands of example messages that were already sorted into scam and normal.\n"
            "- It looks at whole words **and** small pieces of letters, so a disguised word like “pr1ze” can still be recognised.\n"
            "- The colours show which words pushed the result. The warning signs are a separate, simple checklist.\n"
            "- It cannot check who really sent the message, and it can be wrong. Always confirm through an official app or hotline.")
    st.caption("Researcher? Benchmark results and technical details are on the **Researcher view** page.")
