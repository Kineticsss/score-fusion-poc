# Preliminary Results

**Status:** Updated after applying the agreed human labels and rerunning the promotion-inclusive experiments. These remain preliminary: most scam and legitimate labels are still source/rule-derived, and there are no unanimous human-labeled scam examples.

## Dataset and annotation status

The rebuilt master contains 8,764 retained records from 10,051 acquired records. The current binary modeling pool has 8,650 messages: 2,061 scam candidates, 6,025 legitimate candidates (including 440 A1/A2-agreed legitimate labels), and 564 agreed nondeceptive promotions. Promotions retain their annotation subtype and are mapped to the non-scam target only for binary model fitting and evaluation. The 114 remaining review records comprise 73 returned messages pending human adjudication and 41 pilot exclusions; AI recommendations for disputed labels remain separate and were not applied.

The 22 returned annotation workbooks cover 1,077 messages. Of 1,018 double-annotated messages, the annotators agreed on 947 and disagreed on 71. The 1,004 canonical consensus class labels comprise 564 nondeceptive promotions and 440 legitimate messages; there are no unanimous scam examples. Pooled four-class Cohen's kappa is 0.8570 overall; by language it is 0.8354 for English, 0.7549 for Taglish, and 0.8026 for Filipino. Four batches are below 0.70: R2 Taglish p2, R2 Taglish p3, R3 English p1, and R3 English p7.

The split manifest excludes 41 pilot messages, while the separate pilot sheet contains 300 messages; their counts and overlap remain to be reconciled. The 355-message language-validation sheet remains unvalidated. Source/rule labels are therefore still provisional, and low-agreement batches and unresolved labels remain limitations.

## Experimental design

The fixed-split prototype was retrained from the rebuilt master, including configurations A, B, C, D, D-prime, and E. The repeated experiment uses five group-disjoint train/validation/test splits (seeds 42-46) and five seed-42 leave-one-technique-out (LOO) experiments. The test data are not used to fit or calibrate models. Configuration C-size adds the same number of repeated original training scam texts as Configuration C adds synthetic variants and reuses C's selected hyperparameters.

Promotions are treated as non-scam only for the binary target; their subtype is retained for separate false-positive rates. Insufficient-evidence and unresolved messages are not used as labeled examples. Some source-by-class strata have fewer than seven groups, so stratification is approximate; the group-disjointness checks passed, but sparse subgroup estimates are exploratory. The five repeated seeds are internal resamples of the same curated source pool, not independent external validations.

## Clean-test results across five full splits

Values are mean (standard deviation) across seeds 42-46. Overall FPR includes legitimate and promotion examples; the two subgroup rates are reported separately.

| Configuration | Detection rate | Overall FPR | Legitimate-only FPR | Promotion FPR | F1 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.9341 (0.0170) | 0.0142 (0.0045) | 0.0107 (0.0036) | 0.0521 (0.0252) | 0.9437 (0.0058) | 0.9919 (0.0005) |
| B | 0.9524 (0.0099) | 0.0249 (0.0218) | 0.0209 (0.0226) | 0.0671 (0.0256) | 0.9383 (0.0324) | 0.9917 (0.0016) |
| C | 0.9429 (0.0097) | 0.0259 (0.0145) | 0.0223 (0.0178) | 0.0645 (0.0293) | 0.9313 (0.0230) | 0.9899 (0.0040) |
| C-size | 0.9389 (0.0178) | 0.0253 (0.0165) | 0.0214 (0.0193) | 0.0670 (0.0320) | 0.9301 (0.0293) | 0.9897 (0.0038) |
| D | 0.9477 (0.0130) | 0.0170 (0.0055) | 0.0121 (0.0057) | 0.0695 (0.0332) | 0.9468 (0.0093) | 0.9914 (0.0035) |
| D-prime | 0.9463 (0.0148) | 0.0183 (0.0066) | 0.0139 (0.0065) | 0.0645 (0.0293) | 0.9442 (0.0120) | 0.9906 (0.0043) |
| E | 0.9491 (0.0148) | 0.0170 (0.0082) | 0.0132 (0.0086) | 0.0571 (0.0239) | 0.9475 (0.0114) | 0.9922 (0.0027) |

Across the five test splits, each configuration evaluated an average of 80.4 promotions. The mean promotion FPR ranged from 0.0521 for A to 0.0695 for D; E's mean was 0.0571. These subgroup rates are descriptive, not a basis for a final promotion-safety claim.

## Paired comparisons and robustness

For E versus D-prime, all 25 Holm-adjusted full-split p-values and all five seed-42 LOO p-values were 1.0. Across the repeated splits, mean clean detection was 0.9491 for E and 0.9463 for D-prime; mean overall FPR was 0.0170 and 0.0183. This does not support an E advantage and does not establish equivalence.

For C versus C-size, one of the 25 full-split comparisons reached adjusted significance: seed 46, homoglyph variants, n=287, risk difference +0.0348 for C over C-size, Holm-adjusted p=0.0293 within that seed's secondary comparison family. The other comparisons did not reach that threshold. Treat this isolated result cautiously; it does not establish a general augmentation advantage.

| Seed-42 LOO technique | Test messages | D-prime clean DR | D-prime obfuscated DR | E clean DR | E obfuscated DR |
|---|---:|---:|---:|---:|---:|
| Substitution | 292 | 0.9486 | 0.9349 | 0.9521 | 0.9418 |
| Homoglyph | 292 | 0.9521 | 0.9486 | 0.9521 | 0.9452 |
| Spelling | 292 | 0.9418 | 0.9486 | 0.9418 | 0.9349 |
| Spacing | 292 | 0.9349 | 0.9349 | 0.9418 | 0.9452 |
| URL | 38 | 0.9474 | 0.9737 | 1.0000 | 0.9737 |

Each LOO case uses only seed 42. URL results are exploratory because the eligible subset is small. The full grouped-split and LOO reports, paired tests, and resource tables are saved under `results/compliance_experiments/`.

## Fixed-split prototype results

The saved prototype artifacts use the fixed split from `build_master.py`, which differs from the seven-fold repeated-split test sets. Its clean test set contains 294 scam candidates, 852 legitimate candidates, and 89 nondeceptive promotions. Selected results:

| Configuration | Detection rate | Overall FPR | Legitimate-only FPR | Promotion FPR |
|---|---:|---:|---:|---:|
| A | 0.9286 | 0.0128 | 0.0094 | 0.0449 |
| B | 0.9388 | 0.0170 | 0.0141 | 0.0449 |
| C | 0.9320 | 0.0106 | 0.0082 | 0.0337 |
| D | 0.9422 | 0.0106 | 0.0070 | 0.0449 |
| D-prime | 0.9422 | 0.0106 | 0.0070 | 0.0449 |
| E | 0.9422 | 0.0096 | 0.0070 | 0.0337 |

For E, the fixed-split promotion FPR is 3/89 (95% Wilson interval: 0.0115-0.0945). This is a small, descriptive subgroup result.

## Runtime and memory

Runtime is wall-clock time; peak RSS increase is sampled every 20 ms and is approximate and phase-local. Means and maxima below aggregate the five full-split and five LOO runs.

| Fit phase | Mean time (s) | Mean peak RSS increase (MB) | Maximum peak RSS increase (MB) |
|---|---:|---:|---:|
| A | 2.762 | 9.723 | 21.863 |
| B | 47.748 | 91.474 | 106.387 |
| C | 87.622 | 166.016 | 192.707 |
| C-size | 6.788 | 93.019 | 143.633 |
| D | 0.361 | 3.591 | 7.340 |
| E | 2.242 | 9.209 | 14.816 |

Mean clean-test batch-scoring time for approximately 1,235 messages was 0.038 s for A, 0.247 s for B, 0.240 s for C, 0.229 s for C-size, 0.267 s for D and D-prime, and 0.328 s for E. Median single-message latency and serialized model size were not measured.

## Interpretation and outstanding work

These are preliminary results on a curated, mixed-label pool and simulated transformations. They do not establish final scam recall, real-world robustness, or production performance. Promotions are now included as non-scam examples and measured as a distinct subgroup, but human-confirmed scam examples are still absent.

Before final claims, adjudicate the 73 pending messages, address the four low-kappa batches, reconcile the pilot counts, complete language validation, and obtain human-confirmed scam examples. The AI recommendation file remains a draft and was not merged. Then rerun the analysis after any approved annotation changes. Paired bootstrap intervals for between-model effects and F1, serialized model size, median single-message latency, final prototype usability testing, and persistent prototype test-case score logging remain outstanding.
