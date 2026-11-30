# Annotation Guide (draft v0.1) for the scam-message labeling

Purpose: assign each message one **class label** (and, in the language task, one **language label**) following manuscript Sections 3.5.2-3.5.3.
Rules: label from the message text alone; source labels and sender names are hidden on purpose; work independently; do not discuss
labels with the other annotator until both have finished a task; the adjudicator resolves disagreements using this guide.

## Class labels (choose exactly one)
| Label | Definition | Typical signs |
|---|---|---|
| **scam** | Tries to deceive the recipient into giving money, personal or account information, or taking a harmful action | fake prizes or winnings, phishing links, impersonation of banks/e-wallets/government, fake loans or jobs, requests for OTP/PIN/passwords, pressure to act now |
| **legitimate** | Genuine message that does not try to deceive | personal conversation, transactional or service notices (balances, payments, OTP the user requested), official advisories, warnings about scams |
| **nondeceptive_promotion** | Ordinary advertising from an identifiable business, with no false claim or trick | product/data-plan offers, event invitations, seasonal greetings with an offer |
| **insufficient_evidence** | Cannot be judged: too short, cut off, garbled, or lacks context | one-word replies, fragments, texts ending mid-sentence |

Excluded from the experiment: nondeceptive_promotion and insufficient_evidence (3.5.2). Only scam and legitimate are used.

## Decision order
1. Can you judge it at all? If not: **insufficient_evidence**.
2. Does it try to get money, account/personal data, or a harmful action through deception? If yes: **scam**.
3. Is it an ordinary ad with no deception? **nondeceptive_promotion**.
4. Otherwise: **legitimate**.
If still unsure after this order, choose your best label and tick **Borderline**.

## Decisions the group must settle BEFORE the pilot (record them here)
These affect thousands of messages. Agree on them with your adviser, write the decision below, then freeze the guide.
1. **Online casino / betting messages promising "free bonus", "claim P___", "win up to ___"** (about half of the Kaggle file). Suggested default:
   *scam* when the offer is bait (free money or bonus the recipient must click, register, or deposit to get, from an unsolicited sender); *nondeceptive_promotion* only when an identifiable licensed business advertises without false claims. **Decision: ______**
2. **Telco/bank promotions** (data bundles, loyalty offers, interest promos). Suggested default: *nondeceptive_promotion*. **Decision: ______**
3. **Loan offers "you have been pre-selected for PHP ___"** from an unknown sender. Suggested default: *scam*. **Decision: ______**
4. **Scam warnings** (e.g., a bank telling customers not to share their OTP). Suggested default: *legitimate*. **Decision: ______**
5. **Masked tokens** [PHONE], [CODE], [EMAIL] are privacy masks, not evidence of anything.

## Language labels (language task only)
| Label | Meaning |
|---|---|
| **Filipino** | Written essentially in Filipino/Tagalog (names, brands and numbers aside) |
| **English** | Written essentially in English |
| **Taglish** | Meaningfully mixes Filipino and English in the same message |
| **Unclear** | Too short or too little text to tell |
A Filipino name or an English brand inside an otherwise single-language sentence does not make it Taglish.

## Procedure and gates
1. Pilot (300 messages): both annotators label independently, then run `python annotation_tools.py kappa --task pilot`.
2. If **Cohen's kappa < 0.70**: discuss the disagreements, revise this guide (note the version), and label a new pilot sample.
3. If kappa >= 0.70: freeze the guide, adjudicate the disagreements, run `python annotation_tools.py apply --task pilot`, then continue with the queue (B2 to B6).
4. Language task (355 messages): same steps; `apply --task language` also reports the lexicon's accuracy, precision, recall and confusion matrix (Eq. 19 procedure).
5. Report in Chapter III/IV: guide version, kappa per task, number adjudicated, number excluded by reason.

## AI-use note
Tooling for this process was built with AI assistance. All labels, adjudications and decisions are made by the research team (disclose in Appendix E).
