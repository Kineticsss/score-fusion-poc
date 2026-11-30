# Dataset distribution report (current verified dataset)

Verification status: automated integrity, duplicate, leakage and artefact checks PASSED (verify_data.py). Scam labels, language labels and the legitimate Filipino/Taglish class are NOT yet verified.


## 1. Record accounting (Eq. 18: retained = acquired - excluded)

| source   |   acquired |   corrupted_encoding |   empty |   exact_duplicates |   retained |
|:---------|-----------:|---------------------:|--------:|-------------------:|-----------:|
| UCI      |       5574 |                    1 |       0 |                414 |       5159 |
| Kaggle   |       1023 |                    0 |       0 |                 76 |        947 |
| TOTAL    |       6597 |                    1 |       0 |                490 |       6106 |


## 2. Class x source

| source   |   Legitimate |   Scam (candidate) |   Total |
|:---------|-------------:|-------------------:|--------:|
| Kaggle   |            0 |                947 |     947 |
| UCI      |         4517 |                642 |    5159 |
| Total    |         4517 |               1589 |    6106 |


## 3. Class x language (rough lexicon labels, unvalidated)

| language   |   Legitimate |   Scam (candidate) |   Total |
|:-----------|-------------:|-------------------:|--------:|
| English    |         4416 |               1175 |    5591 |
| Filipino   |            1 |                236 |     237 |
| Taglish    |          100 |                178 |     278 |
| Total      |         4517 |               1589 |    6106 |


## 4. Source x language x class

|                        |   Legitimate |   Scam (candidate) |   Total |
|:-----------------------|-------------:|-------------------:|--------:|
| ('Kaggle', 'English')  |            0 |                568 |     568 |
| ('Kaggle', 'Filipino') |            0 |                236 |     236 |
| ('Kaggle', 'Taglish')  |            0 |                143 |     143 |
| ('UCI', 'English')     |         4416 |                607 |    5023 |
| ('UCI', 'Filipino')    |            1 |                  0 |       1 |
| ('UCI', 'Taglish')     |          100 |                 35 |     135 |


## 5. Partitions (target 70/15/15, related-message groups kept together)

|                     |   Legitimate |   Scam (candidate) |   Total |
|:--------------------|-------------:|-------------------:|--------:|
| ('test', 'Kaggle')  |            0 |                150 |     150 |
| ('test', 'UCI')     |          646 |                 77 |     723 |
| ('train', 'Kaggle') |            0 |                676 |     676 |
| ('train', 'UCI')    |         3225 |                459 |    3684 |
| ('val', 'Kaggle')   |            0 |                121 |     121 |
| ('val', 'UCI')      |          646 |                106 |     752 |
| ('Total', '')       |         4517 |               1589 |    6106 |

Share of each class falling in each split (%):

| split   |   Legitimate |   Scam (candidate) |
|:--------|-------------:|-------------------:|
| test    |         14.3 |               14.3 |
| train   |         71.4 |               71.4 |
| val     |         14.3 |               14.3 |

Per-split language x class counts:

|                       |   Legitimate |   Scam (candidate) |
|:----------------------|-------------:|-------------------:|
| ('test', 'English')   |          627 |                169 |
| ('test', 'Filipino')  |            0 |                 26 |
| ('test', 'Taglish')   |           19 |                 32 |
| ('train', 'English')  |         3153 |                839 |
| ('train', 'Filipino') |            1 |                168 |
| ('train', 'Taglish')  |           71 |                128 |
| ('val', 'English')    |          636 |                167 |
| ('val', 'Filipino')   |            0 |                 42 |
| ('val', 'Taglish')    |           10 |                 18 |


## 6. Natural obfuscation flags (kept, excluded from obfuscation test sets)

|                                |   flagged |    n |   share_% |
|:-------------------------------|----------:|-----:|----------:|
| ('Kaggle', 'Scam (candidate)') |        47 |  947 |       5   |
| ('UCI', 'Legitimate')          |         2 | 4517 |       0   |
| ('UCI', 'Scam (candidate)')    |         6 |  642 |       0.9 |


## 7. Message form (length, URL, phone-like numbers, digit share)

|                                |    n |   len_median |   len_p90 |   url_pct |   phone_pct |   digit_ratio_mean |
|:-------------------------------|-----:|-------------:|----------:|----------:|------------:|-------------------:|
| ('Kaggle', 'Scam (candidate)') |  947 |          126 |     189.4 |     11.4  |        1.8  |               0.06 |
| ('UCI', 'Legitimate')          | 4517 |           52 |     142   |      0.02 |        0.04 |               0    |
| ('UCI', 'Scam (candidate)')    |  642 |          148 |     160   |     13.71 |       57.63 |               0.12 |


## 8. Related-message (template) groups

| source   |   groups |   multi_member_groups |   largest_group |   messages_in_multi |
|:---------|---------:|----------------------:|----------------:|--------------------:|
| Kaggle   |      915 |                    17 |              11 |                  49 |
| UCI      |     5081 |                    58 |               9 |                 136 |

Groups spanning more than one source: 0.


## 9. Kaggle composition (keyword estimate for sizing the screening, NOT labels)

| type                                              |   messages |   share_% |
|:--------------------------------------------------|-----------:|----------:|
| Online casino / betting                           |        475 |      50.2 |
| Wallet / bank / gov impersonation                 |        162 |      17.1 |
| Other / unclear                                   |        133 |      14   |
| Recharge-to-claim / cash prize                    |        133 |      14   |
| Loan / job offers                                 |         26 |       2.7 |
| Event / property promotion (likely non-deceptive) |         18 |       1.9 |

Years (message date):

|          |   2018 |   2019 |   2020 |   2022 |   2023 |   2024 |   2025 |   2026 |
|:---------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|
| messages |     24 |     17 |      3 |     70 |    289 |    569 |     44 |      7 |

Carrier:

|          |   TNT |   Smart |   Smart/TNT |   <unknown> |   Smart/Sun |   Globe |   Globe/TM |   Sun |   Globe PostPaid |   DITO |
|:---------|------:|--------:|------------:|------------:|------------:|--------:|-----------:|------:|-----------------:|-------:|
| messages |   349 |     298 |         219 |          55 |          41 |      37 |         16 |     4 |                3 |      1 |


## 10. Obfuscation eligibility: scam messages that change under each technique (not naturally obfuscated)

|       |   scam messages |   sub |   homo |   spell |   space |   url |
|:------|----------------:|------:|-------:|--------:|--------:|------:|
| train |            1096 |  1095 |   1093 |    1095 |    1092 |   142 |
| val   |             220 |   220 |    220 |     220 |     220 |    16 |
| test  |             220 |   220 |    220 |     220 |     220 |    31 |

Test-set technique n(t) >= 30 is needed for a PRIMARY result:

|           | sub     | homo    | spell   | space   | url     |
|:----------|:--------|:--------|:--------|:--------|:--------|
| n(t) test | 220     | 220     | 220     | 220     | 31      |
| status    | primary | primary | primary | primary | primary |


## 11. Per-language reporting thresholds (>= 30 scam and >= 30 legitimate in TEST)

| language   |   Legitimate |   Scam (candidate) | detection result   | false-positive result   |
|:-----------|-------------:|-------------------:|:-------------------|:------------------------|
| English    |          627 |                169 | primary            | primary                 |
| Filipino   |            0 |                 26 | exploratory        | NOT reportable          |
| Taglish    |           19 |                 32 | primary            | NOT reportable          |


## 12. Gap against the Google Form target (Table 9: 600 legitimate, ~300 Filipino + ~300 Taglish)

|          |   current legitimate (lexicon label) | target   |
|:---------|-------------------------------------:|:---------|
| Filipino |                                    1 | 300      |
| Taglish  |                                  100 | 300      |
| English  |                                 4416 | n/a      |

Current legitimate messages are 100% UCI (English-origin). The 'Taglish' legitimate count is lexicon noise (e.g. 'na', 'oh', 'po' inside English text), not verified Taglish.


## 13. What is verified and what is not

| Item                                              | Status            | Detail                                                 |
|:--------------------------------------------------|:------------------|:-------------------------------------------------------|
| Row counts match Table 9                          | Verified          | UCI 5,574; Kaggle 1,023                                |
| Duplicates removed / related groups kept together | Verified          | 490 removed; zero template-group leakage across splits |
| Encoding, placeholder and whitespace artefacts    | Handled           | UCI placeholders blanked; 1 corrupted row dropped      |
| Scam labels (UCI 'spam', Kaggle all)              | NOT verified      | needs 2-annotator screening; promos must be excluded   |
| Legitimate class for Filipino/Taglish             | MISSING           | depends on Google Form + ethics approval               |
| Language labels                                   | NOT verified      | lexicon unvalidated; 100 per category to annotate      |
| Source/class confound                             | CONFIRMED present | metadata-only AUC 0.984 (UCI ham vs Kaggle scam)       |
