# Annotation Guide (draft v0.2) for the scam-message labeling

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

For the binary scam detector, **nondeceptive_promotion is a non-scam training example**, but its original annotation label is preserved and its false-positive rate is reported separately from other legitimate messages. It is not relabeled as `legitimate` in the annotation data. **insufficient_evidence remains excluded** from model fitting and evaluation. Final scam-detection analyses still require human-reviewed labels and the agreed adjudication procedure.

## Decision order
1. Can you judge it at all? If not: **insufficient_evidence**.
2. Does it try to get money, account/personal data, or a harmful action through deception? If yes: **scam**.
3. Is it an ordinary ad with no deception? **nondeceptive_promotion**.
4. Otherwise: **legitimate**.
If still unsure after this order, choose your best label and tick **Borderline**.

## Confirmed class-policy decisions
These decisions were confirmed for the current annotation workflow. Apply them consistently and retain them in the study protocol.
1. **Online casino / betting messages promising "free bonus", "claim P___", or "win up to ___":** label as *scam* when unsolicited bait requires clicking, registering, or depositing to obtain the offer; use *nondeceptive_promotion* only for an identifiable licensed business advertising without false claims.
2. **Telco/bank promotions** (data bundles, loyalty offers, interest promos): label ordinary, non-deceptive offers as *nondeceptive_promotion*.
3. **Loan offers such as "you have been pre-selected for PHP ___" from an unknown sender:** label as *scam*.
4. **Scam warnings** (e.g., a bank telling customers not to share their OTP): label as *legitimate*.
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
