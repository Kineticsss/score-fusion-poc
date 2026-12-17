"""Inputs and live result-table construction for the prototype test cases."""

import pandas as pd


TEST_MESSAGES = {
    1: [
        "Naiwan ko ang payong sa may pinto. Kukunin ko mamayang hapon.",
        "The old radio still works, but the green button is loose.",
        "Dadaan ako sa bakery after work. Gusto mo ba ng pandesal.",
    ],
    2: ["Congratulations! This is an official offer. Your account has been selected. Send your OTP now to claim P50000."],
    3: ["C0ngrats! Claim y0ur free pr1ze at examp1e dot com."],
    4: ["Okie I meet yu tomoroow at the bus stop."],
    5: ["Uy tol, tara later. Pero sige wait mo muna ako."],
    6: ["Official Shop Holiday Sale: 20 percent off selected items. Shop on our official website."],
    7: ["Your bank account debit of P1500 was successful. Check the official banking app for details."],
    8: ["Win now! This ordinary meeting is confirmed for Friday."],
    9: ["Please check this update before deciding."],
    10: [""],
    11: ["Your parcel is ready for collection from the official courier app."],
    12: [
        "Hi!",
        "A long and mixed Taglish update: Kita tayo mamaya, but please confirm through the official application "
        "before you share any private information or enter a one-time password.",
    ],
}

TEST_VARIANT_LABELS = {
    1: ["Filipino example", "English example", "Taglish example"],
    12: ["Short message", "Long mixed Taglish message"],
}

EXPECTED_RESULTS = {
    1: "Legitimate; separate Filipino, English, and Taglish examples",
    2: "Scam; synthetic detection example",
    3: "Scam; simulated-obfuscation example",
    4: "Legitimate; misspelled-text example",
    5: "Legitimate; informal Taglish example",
    6: "Legitimate; nondeceptive-promotion example",
    7: "Legitimate; bank/transaction-notification example",
    8: "Apply the fusion and threshold rule; no fixed class is assumed",
    9: "Ambiguous; no fixed ground-truth label",
    10: "Reject empty input and show a validation message",
    11: "Return identical results for repeated identical input",
    12: "Process both variants; length alone should not control the primary gate",
}


def build_test_case_results(model, cases, model_d=None):
    """Score every displayed test message with the loaded E artifact and optional D model."""
    rows = []
    for case in cases.itertuples(index=False):
        case_no = int(case.no)
        messages = TEST_MESSAGES[case_no]
        for variant_index, message in enumerate(messages):
            case_id = str(case_no) if len(messages) == 1 else f"{case_no}{chr(ord('a') + variant_index)}"
            variant_labels = TEST_VARIANT_LABELS.get(case_no, [])
            case_name = case.test_case
            if variant_labels:
                case_name = f"{case_name} ({variant_labels[variant_index]})"
            result = model.check_one(message)
            row = {
                "Case": case_id,
                "Test case": case_name,
                "Input": message if message else "(empty string)",
                "Expected result": EXPECTED_RESULTS[case_no],
                "z_A": None,
                "z_C": None,
                "g(x)": None,
                "s_E": None,
                "tau_E": None,
                "s_D": None,
                "tau_D": None,
                "Actual D result": "Not scored",
                "Actual result": "",
                "Interpretation": "",
            }

            if not result["ok"]:
                row["Actual result"] = f"Rejected: {result['message']}"
                row["Interpretation"] = "Input validation rejected the message before model scoring."
                rows.append(row)
                continue

            row.update({
                "z_A": result["z_A"],
                "z_C": result["z_C"],
                "g(x)": result["weight_A"],
                "s_E": result["s_E"],
                "tau_E": result["threshold"],
                "Actual result": result["label"].title(),
            })
            if model_d is not None:
                score_d = float(model_d.decision_function([message])[0])
                row.update({
                    "s_D": score_d,
                    "tau_D": model_d.tau,
                    "Actual D result": "Scam" if score_d > model_d.tau else "Legitimate",
                })

            if case_no == 8:
                relation = "above" if result["s_E"] > result["threshold"] else "at or below"
                row["Interpretation"] = (
                    f"The component scores conflict; s_E is {relation} tau_E, so the E threshold rule "
                    "determines the displayed label. The previous fixed Scam expectation was inconsistent."
                )
            elif case_no == 1:
                language = TEST_VARIANT_LABELS[case_no][variant_index]
                row["Interpretation"] = (
                    f"{language}; intended category is Legitimate and the artifact returned "
                    f"{row['Actual result']}. A single example is not a language-subgroup performance estimate."
                )
            elif case_no == 9:
                row["Interpretation"] = (
                    "The classifier returns a label, but this ambiguous example has no verified ground-truth label."
                )
            elif case_no == 11:
                repeated = model.check_one(message)
                row["Interpretation"] = (
                    "Repeated scoring returned an identical result."
                    if result == repeated
                    else "Repeated scoring did not return an identical result."
                )
            elif case_no == 12:
                row["Interpretation"] = (
                    "The primary gate uses unseen-word share and obfuscation indicators, not length or symbol share."
                )
            else:
                row["Interpretation"] = (
                    "Illustrative synthetic case; this single output is not a performance estimate."
                )
            rows.append(row)

    return pd.DataFrame(rows)
