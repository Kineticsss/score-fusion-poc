# Audited master dataset report

**Label status:** 1004 human-annotation labels are applied to this master ({'nondeceptive_promotion': 564, 'legitimate': 440}); remaining source/rule labels are provisional. Nondeceptive promotions are retained as a distinct non-scam subtype for training and separate false-positive reporting. Language labels come from lexicon v2-2026-11-28 and are unvalidated.


## 1. Acquisition and record accounting (Eq. 18)

| source      |   acquired |   corrupted |   exact_duplicates |   retained |
|:------------|-----------:|------------:|-------------------:|-----------:|
| Kaggle-PH   |       1023 |           0 |                 76 |        947 |
| Tagalog-SMS |       3454 |           0 |                796 |       2658 |
| UCI         |       5574 |           1 |                414 |       5159 |
| TOTAL       |      10051 |           1 |               1286 |       8764 |

Reconciliation with Table 9: acquired 10,051 matches. The manuscript's 8,819 'distinct exact texts' used raw text; this pipeline normalises whitespace and blanks UCI placeholders first, which merges more records, so it retains fewer.


## 2. Deduplication log

|                                  |   Kaggle-PH |   Tagalog-SMS |   UCI |   Total |
|:---------------------------------|------------:|--------------:|------:|--------:|
| ('Kaggle-PH', 'within-source')   |          76 |             0 |     0 |      76 |
| ('Tagalog-SMS', 'cross-source')  |         107 |             0 |     1 |     108 |
| ('Tagalog-SMS', 'within-source') |           0 |           688 |     0 |     688 |
| ('UCI', 'within-source')         |           0 |             0 |   414 |     414 |
| ('Total', '')                    |         183 |           688 |   415 |    1286 |

Label conflicts between duplicate records (scam vs legitimate candidate): **11**. Their retained representative was moved to `review` for adjudication.

| dropped_uid   | dropped_category   | retained_uid   | retained_category   | text_shareable_preview                                       |
|:--------------|:-------------------|:---------------|:--------------------|:-------------------------------------------------------------|
| Tagalog-01049 | spam               | UCI-01926      | ham                 | Ok                                                           |
| Tagalog-01320 | otp                | Kaggle-00345   | (unlabelled)        | Payday Blast is here! Claim your 6888p Bonus & Chance to win |
| Tagalog-01326 | otp                | Kaggle-00353   | (unlabelled)        | Celebrate TGIF at GJP! Join the Holy Week tournament and win |
| Tagalog-01342 | otp                | Kaggle-00375   | (unlabelled)        | Claim worth 49k Ipad Air on GoJackpot by Joining our Slot to |
| Tagalog-01346 | otp                | Kaggle-00386   | (unlabelled)        | Don't miss the GoJackpot Payday Blast promo event! Claim up  |
| Tagalog-01531 | otp                | Kaggle-00554   | (unlabelled)        | #BDOStopScam: Here's to a New Year of staying safe and vigil |
| Tagalog-01744 | otp                | Kaggle-00683   | (unlabelled)        | #BDOStopScam: IGNORE emails/SMS with links to "update" your  |
| Tagalog-01777 | otp                | Kaggle-00688   | (unlabelled)        | #BDOStopScam: Ang pagbigay ng OTP ay maaaring mauwi sa pagka |
| Tagalog-01853 | otp                | Kaggle-00722   | (unlabelled)        | #BDOStopScam: Mag-ingat sa scam texts at emails na may link. |
| Tagalog-03062 | otp                | Kaggle-00979   | (unlabelled)        | Huwag mag-pascam sa mga fake GCash text messages! Huwag i-cl |
| Tagalog-03066 | otp                | Kaggle-00979   | (unlabelled)        | Huwag mag-pascam sa mga fake GCash text messages! Huwag i-cl |

Template groups: 7355 groups over 8764 retained messages; 408 multi-member groups covering 1817 messages; largest group 82; groups spanning more than one source: 66; groups with mixed scam/legitimate provisional classes: 8. Cross-source or cross-class near-duplicate pairs queued for review: 296.

|                                                     |   messages |
|:----------------------------------------------------|-----------:|
| ('Kaggle-PH', 'identical template copy')            |         67 |
| ('Kaggle-PH', 'similarity >= 0.85 (provisional)')   |        174 |
| ('Tagalog-SMS', 'identical template copy')          |        983 |
| ('Tagalog-SMS', 'similarity >= 0.85 (provisional)') |        328 |
| ('UCI', 'identical template copy')                  |         46 |
| ('UCI', 'similarity >= 0.85 (provisional)')         |        219 |


## 3. Annotation status

|                                        |   flagged: needs annotation |   human-verified (A1/A2 agreement) |   provisional (source label/rule), not human-verified |   Total |
|:---------------------------------------|----------------------------:|-----------------------------------:|------------------------------------------------------:|--------:|
| ('Kaggle-PH', 'legit_candidate')       |                           0 |                                  5 |                                                     0 |       5 |
| ('Kaggle-PH', 'promotion_candidate')   |                           0 |                                 18 |                                                     0 |      18 |
| ('Kaggle-PH', 'review')                |                          16 |                                  0 |                                                     0 |      16 |
| ('Kaggle-PH', 'scam_candidate')        |                           0 |                                  0 |                                                   908 |     908 |
| ('Tagalog-SMS', 'legit_candidate')     |                           0 |                                435 |                                                  1069 |    1504 |
| ('Tagalog-SMS', 'promotion_candidate') |                           0 |                                546 |                                                     0 |     546 |
| ('Tagalog-SMS', 'review')              |                          97 |                                  0 |                                                     0 |      97 |
| ('Tagalog-SMS', 'scam_candidate')      |                           0 |                                  0 |                                                   511 |     511 |
| ('UCI', 'legit_candidate')             |                           0 |                                  0 |                                                  4516 |    4516 |
| ('UCI', 'review')                      |                           1 |                                  0 |                                                     0 |       1 |
| ('UCI', 'scam_candidate')              |                           0 |                                  0 |                                                   642 |     642 |
| ('Total', '')                          |                         114 |                               1004 |                                                  7646 |    8764 |

|                                                          |   messages |
|:---------------------------------------------------------|-----------:|
| ('Kaggle-PH', 'label conflict across duplicate records') |          3 |
| ('Kaggle-PH', 'likely non-deceptive promotion')          |         13 |
| ('Tagalog-SMS', 'mixed transactional+promo cues')        |         18 |
| ('Tagalog-SMS', 'promo-like')                            |         26 |
| ('Tagalog-SMS', 'promotion vs fraud must be judged')     |         31 |
| ('Tagalog-SMS', 'unclassified notification')             |         22 |
| ('UCI', 'label conflict across duplicate records')       |          1 |

Annotation sheets generated: pilot sheet (300 messages, source labels hidden, key stored separately) and language validation sheet (355 messages). Consensus labels saved separately: **1004** messages ({'nondeceptive_promotion': 564, 'legitimate': 440}); double-annotation rows: 1018 (947 agreements, 71 disagreements). Returned messages: 1077; pending adjudication: 73. Per-batch kappa and pending counts are in `annotation_split/final/summary.csv`; batches below 0.70: R2_Taglish_p2, R2_Taglish_p3, R3_English_p1, R3_English_p7. Pooled four-class Cohen's kappa: 0.8570 overall (Filipino 0.8026, Taglish 0.7549, English 0.8354). No unanimous scam examples: yes. Human class labels applied to the master: 1004 ({'nondeceptive_promotion': 564, 'legitimate': 440}). The split manifest excludes 41 pilot messages while this report lists 300 pilot-sheet messages; reconcile these counts before final reporting.

Language flagged 'insufficient evidence' (manual review): 55.


## 4. Current distribution: source x language x provisional class (retained)

|                             |   scam_candidate |   legit_candidate |   promotion_candidate |   review |   excluded_by_annotation |   Total |
|:----------------------------|-----------------:|------------------:|----------------------:|---------:|-------------------------:|--------:|
| ('Kaggle-PH', 'English')    |              573 |                 3 |                    18 |       15 |                        0 |     609 |
| ('Kaggle-PH', 'Filipino')   |              213 |                 1 |                     0 |        0 |                        0 |     214 |
| ('Kaggle-PH', 'Taglish')    |              120 |                 1 |                     0 |        1 |                        0 |     122 |
| ('Kaggle-PH', 'Unknown')    |                2 |                 0 |                     0 |        0 |                        0 |       2 |
| ('Tagalog-SMS', 'English')  |              307 |              1350 |                   270 |       71 |                        0 |    1998 |
| ('Tagalog-SMS', 'Filipino') |              120 |                59 |                    13 |        4 |                        0 |     196 |
| ('Tagalog-SMS', 'Taglish')  |               80 |                95 |                   263 |       22 |                        0 |     460 |
| ('Tagalog-SMS', 'Unknown')  |                4 |                 0 |                     0 |        0 |                        0 |       4 |
| ('UCI', 'English')          |              640 |              4470 |                     0 |        0 |                        0 |    5110 |
| ('UCI', 'Unknown')          |                2 |                46 |                     0 |        1 |                        0 |      49 |

Language x class (all sources):

| language_lexicon   |   scam_candidate |   legit_candidate |   promotion_candidate |   review |   excluded_by_annotation |   Total |
|:-------------------|-----------------:|------------------:|----------------------:|---------:|-------------------------:|--------:|
| English            |             1520 |              5823 |                   288 |       86 |                        0 |    7717 |
| Filipino           |              333 |                60 |                    13 |        4 |                        0 |     410 |
| Taglish            |              200 |                96 |                   263 |       23 |                        0 |     582 |
| Unknown            |                8 |                46 |                     0 |        1 |                        0 |      55 |

Source x class:

| source      |   scam_candidate |   legit_candidate |   promotion_candidate |   review |   excluded_by_annotation |   Total |
|:------------|-----------------:|------------------:|----------------------:|---------:|-------------------------:|--------:|
| Kaggle-PH   |              908 |                 5 |                    18 |       16 |                        0 |     947 |
| Tagalog-SMS |              511 |              1504 |                   546 |       97 |                        0 |    2658 |
| UCI         |              642 |              4516 |                     0 |        1 |                        0 |    5159 |


## 5. Gap against the 500-per-cell target (usable pool = scam/legit candidates, excluding 'Unknown' language)

| language_lexicon   |   legitimate |   scam | scam vs 500   | legitimate vs 500   |   nondeceptive promotion (separate non-scam subtype) |
|:-------------------|-------------:|-------:|:--------------|:--------------------|-----------------------------------------------------:|
| English            |         5823 |   1520 | target met    | target met          |                                                  288 |
| Filipino           |           60 |    333 | short by 167  | short by 440        |                                                   13 |
| Taglish            |           96 |    200 | short by 300  | short by 404        |                                                  263 |

The human-agreed nondeceptive-promotion labels are included as non-scam training examples and remain a separate subtype for false-positive reporting. Other source/rule candidates remain provisional.


## 6. Partitions (group-level, stratified by source x class, fixed once)

|                               |   scam_candidate |   legit_candidate |   promotion_candidate |   review |   excluded_by_annotation |   Total |
|:------------------------------|-----------------:|------------------:|----------------------:|---------:|-------------------------:|--------:|
| ('test', 'Kaggle-PH')         |              129 |                 2 |                     3 |        1 |                        0 |     135 |
| ('test', 'Tagalog-SMS')       |               73 |               205 |                    86 |       16 |                        0 |     380 |
| ('test', 'UCI')               |               92 |               645 |                     0 |        0 |                        0 |     737 |
| ('train', 'Kaggle-PH')        |              649 |                 3 |                    11 |       13 |                        0 |     676 |
| ('train', 'Tagalog-SMS')      |              365 |              1100 |                   367 |       67 |                        0 |    1899 |
| ('train', 'UCI')              |              458 |              3226 |                     0 |        1 |                        0 |    3685 |
| ('validation', 'Kaggle-PH')   |              130 |                 0 |                     4 |        2 |                        0 |     136 |
| ('validation', 'Tagalog-SMS') |               73 |               199 |                    93 |       14 |                        0 |     379 |
| ('validation', 'UCI')         |               92 |               645 |                     0 |        0 |                        0 |     737 |

|                            |   legit_candidate |   promotion_candidate |   scam_candidate |
|:---------------------------|------------------:|----------------------:|-----------------:|
| ('test', 'English')        |               823 |                    41 |              229 |
| ('test', 'Filipino')       |                11 |                     3 |               41 |
| ('test', 'Taglish')        |                12 |                    45 |               24 |
| ('test', 'Unknown')        |                 6 |                     0 |                0 |
| ('train', 'English')       |              4185 |                   202 |             1072 |
| ('train', 'Filipino')      |                40 |                     8 |              242 |
| ('train', 'Taglish')       |                70 |                   168 |              150 |
| ('train', 'Unknown')       |                34 |                     0 |                8 |
| ('validation', 'English')  |               815 |                    45 |              219 |
| ('validation', 'Filipino') |                 9 |                     2 |               50 |
| ('validation', 'Taglish')  |                14 |                    50 |               26 |
| ('validation', 'Unknown')  |                 6 |                     0 |                0 |

Split shares (%): test 14.3, train 71.4, validation 14.3. Zero group overlap across splits (asserted).

Per-language reporting thresholds (test, >= 30):

| language_lexicon   |   legit_candidate |   promotion_candidate |   scam_candidate |   non-scam test n | detection reporting   | non-scam FPR reporting   | promotion FPR reporting   |
|:-------------------|------------------:|----------------------:|-----------------:|------------------:|:----------------------|:-------------------------|:--------------------------|
| English            |               823 |                    41 |              229 |               864 | primary               | primary                  | primary                   |
| Filipino           |                11 |                     3 |               41 |                14 | primary               | NOT reportable           | exploratory               |
| Taglish            |                12 |                    45 |               24 |                57 | exploratory           | primary                  | primary                   |
| Unknown            |                 6 |                     0 |                0 |                 6 | exploratory           | NOT reportable           | exploratory               |


## 7. Message form and obfuscation eligibility

|                                        |    n |   url_pct |   phone_pct |   code_pct |   natural_obf_pct |   len_median |
|:---------------------------------------|-----:|----------:|------------:|-----------:|------------------:|-------------:|
| ('Kaggle-PH', 'legit_candidate')       |    5 |       0   |         0   |        0   |               0   |        157   |
| ('Kaggle-PH', 'promotion_candidate')   |   18 |      27.8 |         0   |        0   |               0   |        187   |
| ('Kaggle-PH', 'scam_candidate')        |  906 |      11.4 |         1.7 |        0.8 |               1.7 |        124   |
| ('Tagalog-SMS', 'legit_candidate')     | 1504 |       3.3 |        37.2 |       34.6 |               0.1 |        143   |
| ('Tagalog-SMS', 'promotion_candidate') |  546 |      25.6 |         1.5 |        0.4 |               0.5 |        172.5 |
| ('Tagalog-SMS', 'scam_candidate')      |  507 |      13.4 |         1   |        1.4 |               2.2 |        118   |
| ('UCI', 'legit_candidate')             | 4470 |       0   |         0   |        0   |               0   |         53   |
| ('UCI', 'scam_candidate')              |  640 |      13.8 |        57.8 |        4.2 |               0.2 |        148   |

|                             |   scam |   with_url |
|:----------------------------|-------:|-----------:|
| ('English', 'Kaggle-PH')    |    573 |         82 |
| ('English', 'Tagalog-SMS')  |    307 |         51 |
| ('English', 'UCI')          |    640 |         88 |
| ('Filipino', 'Kaggle-PH')   |    213 |         14 |
| ('Filipino', 'Tagalog-SMS') |    120 |         10 |
| ('Taglish', 'Kaggle-PH')    |    120 |          7 |
| ('Taglish', 'Tagalog-SMS')  |     80 |          7 |

Test-set scam messages eligible per technique (n(t); >= 30 = primary): sub 289, homo 288, spell 289, space 289, url 55 (of 289).


## 8. Does Tagalog-SMS help? Evidence

The frozen model trained on UCI + Kaggle only (before Tagalog-SMS) scoring Tagalog-SMS legitimate candidates. Every flag here is a false alarm:

| language_lexicon   |    n |   A_flagged_scam_pct |   D_flagged_scam_pct |
|:-------------------|-----:|---------------------:|---------------------:|
| English            | 1350 |                 78.4 |                 96.4 |
| Filipino           |   59 |                 96.6 |                100   |
| Taglish            |   95 |                100   |                100   |

Metadata-only leakage probe (length, digits, caps, URL, phone, symbols; no words):

|    | metadata-only probe                                        |   AUC |
|---:|:-----------------------------------------------------------|------:|
|  0 | UCI legitimate vs Kaggle scam (previous design)            | 0.985 |
|  1 | Tagalog-SMS legitimate vs Kaggle scam                      | 0.863 |
|  2 | Tagalog-SMS spam vs Kaggle scam (same class, other source) | 0.567 |
|  3 | Tagalog-SMS legitimate vs Tagalog-SMS spam (same source)   | 0.902 |

Reading: Tagalog-SMS supplies the missing local legitimate class, and cross-source AUC for scam-vs-scam near 0.5 shows the two scam sources look alike. Caveat: its legitimate messages are automated bank/telco/OTP notices, a narrower style than personal chat, so a source-style cue remains.


## 9. Verified vs unverified

| Item                                      | Status       | Detail                                                                                                                                               |
|:------------------------------------------|:-------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------|
| Acquired counts match Table 9             | Verified     | UCI 5,574; Kaggle 1,023; Tagalog-SMS 3,454; total 10,051                                                                                             |
| Exact duplicates removed, logged          | Verified     | 1286 removed, each traceable to a retained record                                                                                                    |
| Related-message groups kept in one split  | Verified     | zero group overlap across splits                                                                                                                     |
| PII masked in shareable copy              | Done         | phones, OTP codes, emails; raw text stays local                                                                                                      |
| Scam / non-scam labels                    | PRELIMINARY  | 1004 consensus labels applied ({'nondeceptive_promotion': 564, 'legitimate': 440}); 73 messages remain pending; no unanimous consensus scam examples |
| Promotion examples                        | Included     | 564 nondeceptive promotions mapped to the non-scam training target and reported as a separate subgroup                                               |
| Language labels                           | NOT verified | lexicon v2; validation sheet ready                                                                                                                   |
| Legitimate personal Filipino/Taglish chat | MISSING      | needs Google Form after ethics approval                                                                                                              |
