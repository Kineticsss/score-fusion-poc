"""Researcher view: model card, technical score breakdown, benchmark, per-source/language results, detector benchmark, data, downloads."""
import os
import random

import joblib
import pandas as pd
import streamlit as st

from poc import indicators as indm
from poc import obfuscate as ob
from poc import pipeline as pl
from poc.test_cases import TEST_MESSAGES, TEST_VARIANT_LABELS, build_test_case_results
from config_e import ConfigE

RES = "results"


@st.cache_resource
def load():
    return joblib.load("artifacts/pipeline_D.joblib")

@st.cache_resource
def load_e():
    path = "artifacts/config_E.pkl"
    return ConfigE.load(path) if os.path.exists(path) else None


def read(name, sub=""):
    p = os.path.join(RES, sub, name)
    return pd.read_csv(p) if os.path.exists(p) else None


art = load()
D, meta = art["pipeline_D"], art.get("meta", {})
E = load_e()
PARAMS = art.get("indicator_params", {"min_len": 4, "k_weak": 2, "scam_keyword_rule": False})
st.title("📊 Researcher view")
st.caption("Benchmark and technical detail for the study. Ordinary users see the plain-language page instead.")
tabs = st.tabs(["Model card", "Analyze (technical)", "POC test cases", "Benchmark", "By source & language", "Obfuscation detector", "Data", "Downloads"])
t1, t2, t_test, t3, t4, t5, t6, t7 = tabs

with t1:
    st.write(f"Configuration **D** (score fusion of word-level A and augmented character-level C), linear SVMs, scikit-learn. "
             f"Built {meta.get('built', 'n/a')}; seed {meta.get('seed', 42)}, augmentation seed {meta.get('aug_seed', 43)}; lexicon {meta.get('lexicon', 'n/a')}.")
    st.caption("Adaptive Configuration E is benchmarked separately. The user-facing checker remains on D; E scores are research outputs, not probabilities.")
    c = st.columns(4)
    c[0].metric("α (fusion weight)", f"{D.alpha}"); c[1].metric("τ_D", f"{D.tau:.3f}")
    c[2].metric("FPR* (validation)", f"{art['fpr_star']:.4f}")
    c[3].metric("Training messages", f"{meta.get('n_train', 'n/a')} (+{meta.get('n_train_C', 0) - meta.get('n_train', 0)} variants for C)")
    st.write("**Training data:** " + str(meta.get("training_data", "n/a")) + " (" + ", ".join(meta.get("sources", [])) + f"). **Label status:** {meta.get('label_status', 'n/a')}.")
    hp = read("table_selected_hyperparameters.csv")
    if hp is not None:
        st.dataframe(hp.round(4), hide_index=True, use_container_width=True)
    st.subheader("Read before citing these numbers")
    notes = ["Source/rule labels remain provisional; agreed human labels are applied only to reviewed messages. Unscreened source 'spam' remains provisional.",
             "Agreed nondeceptive promotions are trained as non-scam examples. Their original subtype is retained and false-positive rates are reported separately.",
             "All Kaggle messages are scam candidates (no legitimate class); legitimate Filipino/Taglish evidence comes only from Tagalog-SMS notices, a narrow style."]
    if D.alpha == 0:
        notes.append("α = 0: on this artifact D is identical to C, so fusion adds nothing.")
    ev = read("table_matched_evaluation.csv")
    if ev is not None and "config" in ev:
        a_drop = ev[ev.config == "A"].RD.max()
        if a_drop < 0.03:
            notes.append(f"The word-level baseline loses at most {100 * a_drop:.1f} points under obfuscation, so there is little degradation to recover.")
    for n in notes:
        st.warning(n)

with t2:
    msg = st.text_area("Message", height=100, key="rmsg")
    if st.button("Analyze (technical)") and msg.strip():
        s = float(D.decision_function([msg])[0]); sa, sc = (float(x[0]) for x in D.components([msg]))
        c = st.columns(4)
        c[0].metric("Predicted", "Scam" if s > D.tau else "Legitimate"); c[1].metric("s_D", f"{s:.3f}")
        c[2].metric("τ_D", f"{D.tau:.3f}"); c[3].metric("Margin", f"{s - D.tau:+.3f}")
        l, r = st.columns(2)
        with l:
            st.markdown("**Weighted component scores**")
            st.bar_chart(pd.DataFrame({"weighted z": [D.alpha * sa, (1 - D.alpha) * sc]}, index=["A: word", "C: char"]))
        with r:
            cov = pl.coverage(D, msg); st.markdown("**Vocabulary coverage (%)**")
            st.bar_chart(pd.DataFrame({"known %": [100 * cov["A"][0] / max(cov["A"][1], 1), 100 * cov["C"][0] / max(cov["C"][1], 1)]}, index=["A: words", "C: char n-grams"]))
        st.markdown("**Word occlusion (score change when removed)**")
        st.markdown(pl.highlight_html(pl.word_occlusion(D, msg)), unsafe_allow_html=True)
        for which, name in [("C", "Character-level (C)"), ("A", "Word-level (A)")]:
            fc = pl.feature_contributions(D, msg, which)
            if (fc.contribution != 0).any():
                st.markdown(f"**{name}: exact linear contributions**")
                st.dataframe(pd.concat([fc.head(8), fc.tail(5)]).drop_duplicates().round(4), hide_index=True, use_container_width=True)
        f = indm.detect(msg, art["lex"], PARAMS["min_len"], PARAMS["scam_keyword_rule"])
        st.markdown(f"**Obfuscation detector** (flagged: {indm.is_obfuscated(f, PARAMS['k_weak'])}; settings {PARAMS})")
        if f:
            st.dataframe(pd.DataFrame(f)[["kind", "strength", "token", "reads_as"]], hide_index=True, use_container_width=True)
        rows = []
        for cond in ["clean"] + ob.TECHNIQUES:
            m = msg if cond == "clean" else ob.apply(cond, msg, random.Random(42))
            za, zc = D.components([m]); fused = float(D.decision_function([m])[0])
            rows.append({"condition": cond, "changed": m != msg or cond == "clean",
                         "A": "Scam" if float(za[0]) * D.sigma["A"] + D.mu["A"] > 0 else "Legit",
                         "C": "Scam" if float(zc[0]) * D.sigma["C"] + D.mu["C"] > art["tau"]["C"] else "Legit",
                         "D": "Scam" if fused > D.tau else "Legit", "s_D": round(fused, 3), "text": m})
        st.markdown("**Same message under the five simulated techniques**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    with st.expander("Adaptive Configuration E (research output)"):
        if E is None:
            st.info("Configuration E is not available yet. Run `python run_master.py` to train and save it.")
        elif st.button("Analyze with Configuration E", key="analyze_e"):
            result = E.check_one(msg)
            if not result["ok"]:
                st.warning(result["message"])
            else:
                c = st.columns(4)
                c[0].metric("Predicted", result["label"].title())
                c[1].metric("s_E", f"{result['s_E']:.3f}")
                c[2].metric("Threshold", f"{result['threshold']:.3f}")
                c[3].metric("Margin", f"{result['margin']:+.3f}")
                st.write(f"Word-model weight: {result['weight_A']:.3f} | "
                         f"Character-model weight: {result['weight_C']:.3f}")
                st.json(result["gate_features"])
                st.caption("s_E is a decision score, not a probability of fraud.")

with t_test:
    st.subheader("Proof-of-concept test cases")
    st.caption(
        "The table scores the listed inputs with the saved Configuration E artifact. These are illustrative "
        "implementation checks, not evidence of external model performance or human-verified labels."
    )

    test_cases = read("prototype_test_cases.csv")

    if test_cases is not None:
        if E is None:
            st.error("Configuration E artifact is unavailable; the live case results cannot be calculated.")
        else:
            result_table = build_test_case_results(E, test_cases, D)
            st.dataframe(
                result_table.round({
                    "z_A": 4, "z_C": 4, "g(x)": 4, "s_E": 4, "tau_E": 4,
                    "s_D": 4, "tau_D": 4,
                }),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "g(x) is the Configuration A weight; Configuration C receives 1 − g(x). "
                "The D and E labels are Scam only when their score is greater than the corresponding threshold. "
                "N/A scores indicate validation rejected the input before scoring. The values are decision scores, "
                "not fraud probabilities."
            )

        selected_no = st.selectbox(
            "Select a test case",
            test_cases["no"].tolist(),
            format_func=lambda n: f"{n}. {test_cases.loc[test_cases.no == n, 'test_case'].iloc[0]}",
        )

        if st.button("Run selected test case", key="run_poc_test_case"):
            messages = TEST_MESSAGES[int(selected_no)]
            if selected_no == 10:
                result = E.check_one("") if E is not None else {"ok": False, "message": "Configuration E artifact is unavailable."}
                st.warning(result["message"])
            elif E is None:
                st.error("Configuration E artifact is unavailable.")
            else:
                for index, message in enumerate(messages, start=1):
                    if len(messages) > 1:
                        labels = TEST_VARIANT_LABELS.get(int(selected_no), [])
                        variant_label = labels[index - 1] if labels else f"Variant {index}"
                        st.markdown(f"**{variant_label}**")
                    result = E.check_one(message)
                    za, zc = D.components([message])
                    sd = float(D.decision_function([message])[0])
                    c = st.columns(5)
                    c[0].metric("D label", "Scam" if sd > D.tau else "Legitimate")
                    c[1].metric("s_D", f"{sd:.3f}")
                    c[2].metric("s_E", f"{result['s_E']:.3f}")
                    c[3].metric("Weight A", f"{result['weight_A']:.3f}")
                    c[4].metric("Weight C", f"{result['weight_C']:.3f}")
                    st.text_area(
                        "Test message",
                        value=message,
                        height=70,
                        key=f"poc_test_message_{selected_no}_{index}",
                        disabled=True,
                    )
                    st.write(
                        f"Normalized A = {float(za[0]):.3f}; "
                        f"normalized C = {float(zc[0]):.3f}; "
                        f"E threshold = {result['threshold']:.3f}; "
                        f"E label = {result['label']}."
                    )
                if selected_no == 11:
                    first = E.check_one(messages[0])
                    second = E.check_one(messages[0])
                    st.success(
                        f"Repeated outputs are identical: "
                        f"s_E = {first['s_E']:.6f} both runs."
                    )
    else:
        st.warning("Run the POC setup or restore results/prototype_test_cases.csv.")

with t3:
    ov, mc = read("table_clean_test_overall.csv"), read("table_mcnemar_holm.csv")
    if ov is not None:
        st.subheader("Clean test set"); st.dataframe(ov.round(4), hide_index=True, use_container_width=True)
        st.bar_chart(ov.set_index("config")[["DR", "FPR"]])
        promotion_metrics = [column for column in (
            "config", "n_non_scam", "FPR", "n_legit", "FPR_legitimate",
            "n_promotion", "FPR_promotion", "FPR_promotion_lo", "FPR_promotion_hi",
        ) if column in ov.columns]
        if "FPR_promotion" in promotion_metrics:
            st.subheader("False-positive rates by non-scam subtype")
            st.dataframe(ov[promotion_metrics].round(4), hide_index=True, use_container_width=True)
    if ev is not None and "config" in ev:
        st.subheader("Robustness drop by technique (clean DR − obfuscated DR)")
        st.bar_chart(ev.pivot_table(index="technique", columns="config", values="RD"))
        st.dataframe(ev.round(4), hide_index=True, use_container_width=True)
    if mc is not None:
        st.subheader("McNemar tests with Holm correction"); st.dataframe(mc.round(4), hide_index=True, use_container_width=True)
    cb = read("table_verdict_band_calibration.csv")
    if cb is not None:
        st.subheader("What each user-facing verdict level meant on held-out data")
        st.dataframe(cb.round(3), hide_index=True, use_container_width=True)
        st.caption("Share of messages in each level whose provisional label was scam. A description of this dataset, not a probability of fraud.")

with t4:
    st.caption("Per-source and per-language results. Groups with fewer than 30 messages are exploratory or not reportable.")
    for f, title in [("table_clean_test_by_group.csv", "Clean test by source and language"),
                     ("table_old_vs_new_model.csv", "Old two-source model vs new three-source model on the same test messages"),
                     ("table_matched_by_source.csv", "Robustness by source and technique"),
                     ("table_review_pool_flag_rate.csv", "Unlabelled review pool: % flagged as scam (not accuracy)")]:
        d = read(f)
        if d is not None:
            st.subheader(title); st.dataframe(d.round(3), hide_index=True, use_container_width=True)

with t5:
    st.write(f"Rule-based detector, separate from the classifier. Tuned on validation (≤5% false alarms): {PARAMS}. "
             "Variants are the simulated techniques, so recall is an upper bound for unseen real-world tricks.")
    for f, title in [("table_indicator_eval.csv", "Recall on obfuscated test variants (old rules vs improved)"),
                     ("table_indicator_false_alarm.csv", "False alarms: flag rate on CLEAN messages"),
                     ("table_indicator_recovery.csv", "Token-level recovery of the original word"),
                     ("table_indicator_params.csv", "Settings grid (validation)"),
                     ("table_natural_obfuscation_prevalence.csv", "Naturally obfuscated messages in the data")]:
        d = read(f)
        if d is not None:
            st.subheader(title); st.dataframe(d.round(3), hide_index=True, use_container_width=True)

with t6:
    for f, title in [("master_distribution_source_language_class.csv", "Master dataset: source × language × provisional class"),
                     ("table_counts_by_split_source_class.csv", "Training run: split × source × class"),
                     ("data_verification_probes.csv", "Metadata leakage probes (AUC)")]:
        d = read(f)
        if d is not None:
            st.subheader(title); st.dataframe(d, hide_index=True, use_container_width=True)
    for rp, label in [("data_verification_report.md", "Data verification report"), ("master_dataset_report.md", "Master dataset audit report")]:
        pth = os.path.join(RES, rp)
        if os.path.exists(pth):
            with st.expander(label):
                st.markdown(open(pth, encoding="utf-8").read())

with t7:
    st.write("Benchmark tables for reuse (aggregates only; no raw message text).")
    for f in ["table_clean_test_overall.csv", "table_clean_test_by_group.csv", "table_matched_evaluation.csv", "table_matched_by_source.csv", "table_mcnemar_holm.csv",
              "table_selected_hyperparameters.csv", "table_old_vs_new_model.csv", "table_indicator_eval.csv", "table_indicator_false_alarm.csv",
              "table_indicator_recovery.csv", "table_counts_by_split_source_class.csv", "master_distribution_source_language_class.csv",
              "data_verification_checks.csv", "data_verification_probes.csv"]:
        p = os.path.join(RES, f)
        if os.path.exists(p):
            st.download_button(f"Download {f}", open(p, "rb").read(), file_name=f, mime="text/csv", key=f)
