# Repeated-split and robustness experiments

These are preliminary estimates. Source/rule-derived labels remain provisional. Agreed nondeceptive-promotion labels are included as non-scam examples, while their subtype and false-positive rates are reported separately.
Mean promotion examples in full-split training sets: 402.8.

- Full-experiment split seeds: 42, 43, 44, 45, 46
- Leave-one-technique-out experiments: sub, homo, spell, space, url
- Grouped 7-fold assignment creates train/validation/test partitions at approximately 5/1/1 folds and audits that group IDs do not cross partitions.
- Some source-by-class strata contain fewer than seven groups, so stratification is approximate; group-disjointness is preserved, and sparse subgroup estimates remain exploratory.
- The size-matched control adds exactly as many sampled duplicate training scam texts as Configuration C adds synthetic variants.
- The control uses Configuration C's selected vectorizer and SVM hyperparameters so the training-data content/augmentation is the paired difference.
- McNemar comparisons use paired predictions on the same obfuscated test messages; the exact binomial p-value is used below 25 discordances and the continuity-corrected chi-square approximation otherwise. Holm correction is applied within each pre-specified family.
- Runtime is wall-clock seconds. Peak RSS is sampled every 20 ms with psutil; RSS deltas are phase-local and approximate.
- Linear SVM training scales approximately with sparse feature nonzeros and optimization iterations; prediction scales with nonzeros in each example. Configuration E adds feature extraction and a constant-width logistic gate.

## Clean-test Wilson intervals (split seed 42)

| config   |   n_scam |     DR |   DR_ci_low |   DR_ci_high |   n_non_scam |    FPR |   FPR_ci_low |   FPR_ci_high |   n_promotion |   FPR_promotion |   FPR_promotion_ci_low |   FPR_promotion_ci_high |
|:---------|---------:|-------:|------------:|-------------:|-------------:|-------:|-------------:|--------------:|--------------:|----------------:|-----------------------:|------------------------:|
| A        |      295 | 0.9254 |      0.8897 |       0.9502 |          941 | 0.0085 |       0.0043 |        0.0167 |            80 |          0.025  |                 0.0069 |                  0.0866 |
| B        |      295 | 0.939  |      0.9056 |       0.9611 |          941 | 0.0053 |       0.0023 |        0.0124 |            80 |          0.025  |                 0.0069 |                  0.0866 |
| C        |      295 | 0.9322 |      0.8976 |       0.9557 |          941 | 0.0191 |       0.0121 |        0.03   |            80 |          0.0625 |                 0.027  |                  0.1381 |
| C_size   |      295 | 0.9288 |      0.8936 |       0.953  |          941 | 0.0117 |       0.0065 |        0.0208 |            80 |          0.0625 |                 0.027  |                  0.1381 |
| D        |      295 | 0.939  |      0.9056 |       0.9611 |          941 | 0.0149 |       0.0089 |        0.0248 |            80 |          0.075  |                 0.0348 |                  0.1541 |
| Dprime   |      295 | 0.9322 |      0.8976 |       0.9557 |          941 | 0.0191 |       0.0121 |        0.03   |            80 |          0.0625 |                 0.027  |                  0.1381 |
| E        |      295 | 0.939  |      0.9056 |       0.9611 |          941 | 0.0096 |       0.005  |        0.0181 |            80 |          0.05   |                 0.0196 |                  0.1216 |

## Per-language false-positive rates (split seed 42)

| language   | config   |   n_non_scam |    FPR |   FPR_ci_low |   FPR_ci_high |
|:-----------|:---------|-------------:|-------:|-------------:|--------------:|
| English    | A        |          893 | 0.0056 |       0.0024 |        0.013  |
| Taglish    | A        |           35 | 0.0857 |       0.0296 |        0.2238 |
| English    | B        |          893 | 0.0022 |       0.0006 |        0.0081 |
| Taglish    | B        |           35 | 0.0857 |       0.0296 |        0.2238 |
| English    | C        |          893 | 0.0157 |       0.0094 |        0.0261 |
| Taglish    | C        |           35 | 0.0857 |       0.0296 |        0.2238 |
| English    | C_size   |          893 | 0.009  |       0.0045 |        0.0176 |
| Taglish    | C_size   |           35 | 0.0857 |       0.0296 |        0.2238 |
| English    | D        |          893 | 0.0112 |       0.0061 |        0.0205 |
| Taglish    | D        |           35 | 0.1143 |       0.0454 |        0.2595 |
| English    | Dprime   |          893 | 0.0157 |       0.0094 |        0.0261 |
| Taglish    | Dprime   |           35 | 0.0857 |       0.0296 |        0.2238 |
| English    | E        |          893 | 0.0056 |       0.0024 |        0.013  |
| Taglish    | E        |           35 | 0.1143 |       0.0454 |        0.2595 |

Language-specific FPR cells with fewer than 30 non-scam test messages are exploratory and are not listed above.

## Promotion-specific false-positive rates across full splits

| config   |   n_promotion |   FPR_promotion_mean |   FPR_promotion_std |
|:---------|--------------:|---------------------:|--------------------:|
| A        |          80.4 |                0.052 |               0.025 |
| B        |          80.4 |                0.067 |               0.026 |
| C        |          80.4 |                0.065 |               0.029 |
| C_size   |          80.4 |                0.067 |               0.032 |
| D        |          80.4 |                0.07  |               0.033 |
| Dprime   |          80.4 |                0.065 |               0.029 |
| E        |          80.4 |                0.057 |               0.024 |

Promotion subgroup rates are descriptive. Cells with fewer than 30 promotional test messages should be treated as exploratory.

## Language-level promotion false-positive rates (split seed 42)

| language   | config   |   n_promotion |   FPR_promotion |   FPR_promotion_ci_low |   FPR_promotion_ci_high |
|:-----------|:---------|--------------:|----------------:|-----------------------:|------------------------:|
| English    | A        |            55 |          0.0182 |                 0.0032 |                  0.0961 |
| Filipino   | A        |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | A        |            23 |          0.0435 |                 0.0077 |                  0.2099 |
| English    | B        |            55 |          0.0182 |                 0.0032 |                  0.0961 |
| Filipino   | B        |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | B        |            23 |          0.0435 |                 0.0077 |                  0.2099 |
| English    | C        |            55 |          0.0727 |                 0.0286 |                  0.1726 |
| Filipino   | C        |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | C        |            23 |          0.0435 |                 0.0077 |                  0.2099 |
| English    | C_size   |            55 |          0.0727 |                 0.0286 |                  0.1726 |
| Filipino   | C_size   |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | C_size   |            23 |          0.0435 |                 0.0077 |                  0.2099 |
| English    | D        |            55 |          0.0727 |                 0.0286 |                  0.1726 |
| Filipino   | D        |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | D        |            23 |          0.087  |                 0.0242 |                  0.268  |
| English    | Dprime   |            55 |          0.0727 |                 0.0286 |                  0.1726 |
| Filipino   | Dprime   |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | Dprime   |            23 |          0.0435 |                 0.0077 |                  0.2099 |
| English    | E        |            55 |          0.0364 |                 0.01   |                  0.1232 |
| Filipino   | E        |             2 |          0      |                 0      |                  0.6576 |
| Taglish    | E        |            23 |          0.087  |                 0.0242 |                  0.268  |

## Clean test metrics across full splits

| config   |   ('DR', 'mean') |   ('DR', 'std') |   ('FPR', 'mean') |   ('FPR', 'std') |   ('FPR_legitimate', 'mean') |   ('FPR_legitimate', 'std') |   ('FPR_promotion', 'mean') |   ('FPR_promotion', 'std') |   ('F1', 'mean') |   ('F1', 'std') |   ('AUC', 'mean') |   ('AUC', 'std') |
|:---------|-----------------:|----------------:|------------------:|-----------------:|-----------------------------:|----------------------------:|----------------------------:|---------------------------:|-----------------:|----------------:|------------------:|-----------------:|
| A        |           0.9341 |          0.017  |            0.0142 |           0.0045 |                       0.0107 |                      0.0036 |                      0.0521 |                     0.0252 |           0.9437 |          0.0058 |            0.9919 |           0.0005 |
| B        |           0.9524 |          0.0099 |            0.0249 |           0.0218 |                       0.0209 |                      0.0226 |                      0.0671 |                     0.0256 |           0.9383 |          0.0324 |            0.9917 |           0.0016 |
| C        |           0.9429 |          0.0097 |            0.0259 |           0.0145 |                       0.0223 |                      0.0178 |                      0.0645 |                     0.0293 |           0.9313 |          0.023  |            0.9899 |           0.004  |
| C_size   |           0.9389 |          0.0178 |            0.0253 |           0.0165 |                       0.0214 |                      0.0193 |                      0.067  |                     0.032  |           0.9301 |          0.0293 |            0.9897 |           0.0038 |
| D        |           0.9477 |          0.013  |            0.017  |           0.0055 |                       0.0121 |                      0.0057 |                      0.0695 |                     0.0332 |           0.9468 |          0.0093 |            0.9914 |           0.0035 |
| Dprime   |           0.9463 |          0.0148 |            0.0183 |           0.0066 |                       0.0139 |                      0.0065 |                      0.0645 |                     0.0293 |           0.9442 |          0.012  |            0.9906 |           0.0043 |
| E        |           0.9491 |          0.0148 |            0.017  |           0.0082 |                       0.0132 |                      0.0086 |                      0.0571 |                     0.0239 |           0.9475 |          0.0114 |            0.9922 |           0.0027 |

## Resource measurements

| phase              |   ('seconds', 'mean') |   ('seconds', 'max') |   ('peak_rss_delta_mb', 'mean') |   ('peak_rss_delta_mb', 'max') |
|:-------------------|----------------------:|---------------------:|--------------------------------:|-------------------------------:|
| fit_A              |                 2.762 |                3.063 |                           9.723 |                         21.863 |
| fit_B              |                47.748 |               52.261 |                          91.474 |                        106.387 |
| fit_C              |                87.622 |               98.565 |                         166.016 |                        192.707 |
| fit_C_size         |                 6.788 |               21.264 |                          93.019 |                        143.633 |
| fit_D              |                 0.361 |                0.502 |                           3.591 |                          7.34  |
| fit_E              |                 2.242 |                2.729 |                           9.209 |                         14.816 |
| score_clean_A      |                 0.038 |                0.044 |                           0.035 |                          0.152 |
| score_clean_B      |                 0.247 |                0.28  |                           3.95  |                          4.93  |
| score_clean_C      |                 0.24  |                0.325 |                           3.43  |                          6.418 |
| score_clean_C_size |                 0.229 |                0.363 |                           3.423 |                          6.375 |
| score_clean_D      |                 0.267 |                0.364 |                           3.842 |                          6.672 |
| score_clean_Dprime |                 0.267 |                0.41  |                           3.3   |                          7.828 |
| score_clean_E      |                 0.328 |                0.461 |                           3.64  |                          7.824 |

## Primary E vs D' McNemar tests

|   seed | mode      | technique   | family       | comparison   |   n |   b_only_first |   c_only_second |   risk_difference |        p |   p_holm |
|-------:|:----------|:------------|:-------------|:-------------|----:|---------------:|----------------:|------------------:|---------:|---------:|
|     42 | full      | sub         | primary_full | E vs Dprime  | 292 |              2 |               6 |       -0.0136986  | 0.289062 |        1 |
|     42 | full      | homo        | primary_full | E vs Dprime  | 292 |              2 |               2 |        0          | 1        |        1 |
|     42 | full      | spell       | primary_full | E vs Dprime  | 292 |              1 |               4 |       -0.010274   | 0.375    |        1 |
|     42 | full      | space       | primary_full | E vs Dprime  | 292 |              3 |               3 |        0          | 1        |        1 |
|     42 | full      | url         | primary_full | E vs Dprime  |  38 |              0 |               0 |        0          | 1        |        1 |
|     43 | full      | sub         | primary_full | E vs Dprime  | 290 |              1 |               0 |        0.00344828 | 1        |        1 |
|     43 | full      | homo        | primary_full | E vs Dprime  | 290 |              0 |               0 |        0          | 1        |        1 |
|     43 | full      | spell       | primary_full | E vs Dprime  | 290 |              2 |               0 |        0.00689655 | 0.5      |        1 |
|     43 | full      | space       | primary_full | E vs Dprime  | 289 |              1 |               0 |        0.00346021 | 1        |        1 |
|     43 | full      | url         | primary_full | E vs Dprime  |  33 |              0 |               0 |        0          | 1        |        1 |
|     44 | full      | sub         | primary_full | E vs Dprime  | 290 |              1 |               0 |        0.00344828 | 1        |        1 |
|     44 | full      | homo        | primary_full | E vs Dprime  | 288 |              0 |               0 |        0          | 1        |        1 |
|     44 | full      | spell       | primary_full | E vs Dprime  | 290 |              1 |               0 |        0.00344828 | 1        |        1 |
|     44 | full      | space       | primary_full | E vs Dprime  | 290 |              3 |               0 |        0.0103448  | 0.25     |        1 |
|     44 | full      | url         | primary_full | E vs Dprime  |  35 |              0 |               0 |        0          | 1        |        1 |
|     45 | full      | sub         | primary_full | E vs Dprime  | 287 |              2 |               0 |        0.00696864 | 0.5      |        1 |
|     45 | full      | homo        | primary_full | E vs Dprime  | 285 |              0 |               0 |        0          | 1        |        1 |
|     45 | full      | spell       | primary_full | E vs Dprime  | 287 |              0 |               0 |        0          | 1        |        1 |
|     45 | full      | space       | primary_full | E vs Dprime  | 286 |              1 |               1 |        0          | 1        |        1 |
|     45 | full      | url         | primary_full | E vs Dprime  |  30 |              1 |               0 |        0.0333333  | 1        |        1 |
|     46 | full      | sub         | primary_full | E vs Dprime  | 287 |              1 |               0 |        0.00348432 | 1        |        1 |
|     46 | full      | homo        | primary_full | E vs Dprime  | 287 |              0 |               2 |       -0.00696864 | 0.5      |        1 |
|     46 | full      | spell       | primary_full | E vs Dprime  | 287 |              0 |               2 |       -0.00696864 | 0.5      |        1 |
|     46 | full      | space       | primary_full | E vs Dprime  | 287 |              0 |               1 |       -0.00348432 | 1        |        1 |
|     46 | full      | url         | primary_full | E vs Dprime  |  25 |              0 |               0 |        0          | 1        |        1 |
|     42 | loo-sub   | sub         | primary_loo  | E vs Dprime  | 292 |              4 |               2 |        0.00684932 | 0.6875   |        1 |
|     42 | loo-homo  | homo        | primary_loo  | E vs Dprime  | 292 |              1 |               2 |       -0.00342466 | 1        |        1 |
|     42 | loo-spell | spell       | primary_loo  | E vs Dprime  | 292 |              1 |               5 |       -0.0136986  | 0.21875  |        1 |
|     42 | loo-space | space       | primary_loo  | E vs Dprime  | 292 |              4 |               1 |        0.010274   | 0.375    |        1 |
|     42 | loo-url   | url         | primary_loo  | E vs Dprime  |  38 |              0 |               0 |        0          | 1        |        1 |

## Leave-one-technique-out summary

|   seed | mode      | technique   |   n | config   |   DR_clean |   DR_obf |   robustness_drop |   DR_clean_ci_low |   DR_clean_ci_high |   DR_obf_ci_low |   DR_obf_ci_high |
|-------:|:----------|:------------|----:|:---------|-----------:|---------:|------------------:|------------------:|-------------------:|----------------:|-----------------:|
|     42 | loo-sub   | sub         | 292 | A        |   0.928082 | 0.907534 |        0.0205479  |          0.892564 |           0.952483 |        0.868811 |         0.935674 |
|     42 | loo-sub   | sub         | 292 | B        |   0.941781 | 0.917808 |        0.0239726  |          0.908752 |           0.963337 |        0.880619 |         0.944147 |
|     42 | loo-sub   | sub         | 292 | C        |   0.94863  | 0.934932 |        0.0136986  |          0.916984 |           0.968625 |        0.900617 |         0.957951 |
|     42 | loo-sub   | sub         | 292 | C_size   |   0.952055 | 0.931507 |        0.0205479  |          0.921142 |           0.971228 |        0.896581 |         0.955227 |
|     42 | loo-sub   | sub         | 292 | D        |   0.94863  | 0.938356 |        0.010274   |          0.916984 |           0.968625 |        0.904673 |         0.960655 |
|     42 | loo-sub   | sub         | 292 | Dprime   |   0.94863  | 0.934932 |        0.0136986  |          0.916984 |           0.968625 |        0.900617 |         0.957951 |
|     42 | loo-sub   | sub         | 292 | E        |   0.952055 | 0.941781 |        0.010274   |          0.921142 |           0.971228 |        0.908752 |         0.963337 |
|     42 | loo-homo  | homo        | 292 | A        |   0.928082 | 0.924658 |        0.00342466 |          0.892564 |           0.952483 |        0.888566 |         0.949721 |
|     42 | loo-homo  | homo        | 292 | B        |   0.941781 | 0.934932 |        0.00684932 |          0.908752 |           0.963337 |        0.900617 |         0.957951 |
|     42 | loo-homo  | homo        | 292 | C        |   0.945205 | 0.941781 |        0.00342466 |          0.912855 |           0.965994 |        0.908752 |         0.963337 |
|     42 | loo-homo  | homo        | 292 | C_size   |   0.931507 | 0.928082 |        0.00342466 |          0.896581 |           0.955227 |        0.892564 |         0.952483 |
|     42 | loo-homo  | homo        | 292 | D        |   0.955479 | 0.94863  |        0.00684932 |          0.92533  |           0.9738   |        0.916984 |         0.968625 |
|     42 | loo-homo  | homo        | 292 | Dprime   |   0.952055 | 0.94863  |        0.00342466 |          0.921142 |           0.971228 |        0.916984 |         0.968625 |
|     42 | loo-homo  | homo        | 292 | E        |   0.952055 | 0.945205 |        0.00684932 |          0.921142 |           0.971228 |        0.912855 |         0.965994 |
|     42 | loo-spell | spell       | 292 | A        |   0.928082 | 0.900685 |        0.0273973  |          0.892564 |           0.952483 |        0.861006 |         0.929958 |
|     42 | loo-spell | spell       | 292 | B        |   0.941781 | 0.938356 |        0.00342466 |          0.908752 |           0.963337 |        0.904673 |         0.960655 |
|     42 | loo-spell | spell       | 292 | C        |   0.934932 | 0.945205 |       -0.010274   |          0.900617 |           0.957951 |        0.912855 |         0.965994 |
|     42 | loo-spell | spell       | 292 | C_size   |   0.931507 | 0.934932 |       -0.00342466 |          0.896581 |           0.955227 |        0.900617 |         0.957951 |
|     42 | loo-spell | spell       | 292 | D        |   0.94863  | 0.938356 |        0.010274   |          0.916984 |           0.968625 |        0.904673 |         0.960655 |
|     42 | loo-spell | spell       | 292 | Dprime   |   0.941781 | 0.94863  |       -0.00684932 |          0.908752 |           0.963337 |        0.916984 |         0.968625 |
|     42 | loo-spell | spell       | 292 | E        |   0.941781 | 0.934932 |        0.00684932 |          0.908752 |           0.963337 |        0.900617 |         0.957951 |
|     42 | loo-space | space       | 292 | A        |   0.928082 | 0.924658 |        0.00342466 |          0.892564 |           0.952483 |        0.888566 |         0.949721 |
|     42 | loo-space | space       | 292 | B        |   0.941781 | 0.945205 |       -0.00342466 |          0.908752 |           0.963337 |        0.912855 |         0.965994 |
|     42 | loo-space | space       | 292 | C        |   0.934932 | 0.934932 |        0          |          0.900617 |           0.957951 |        0.900617 |         0.957951 |
|     42 | loo-space | space       | 292 | C_size   |   0.934932 | 0.928082 |        0.00684932 |          0.900617 |           0.957951 |        0.892564 |         0.952483 |
|     42 | loo-space | space       | 292 | D        |   0.934932 | 0.934932 |        0          |          0.900617 |           0.957951 |        0.900617 |         0.957951 |
|     42 | loo-space | space       | 292 | Dprime   |   0.934932 | 0.934932 |        0          |          0.900617 |           0.957951 |        0.900617 |         0.957951 |
|     42 | loo-space | space       | 292 | E        |   0.941781 | 0.945205 |       -0.00342466 |          0.908752 |           0.963337 |        0.912855 |         0.965994 |
|     42 | loo-url   | url         |  38 | A        |   0.973684 | 0.947368 |        0.0263158  |          0.865051 |           0.995339 |        0.827145 |         0.985446 |
|     42 | loo-url   | url         |  38 | B        |   0.973684 | 0.947368 |        0.0263158  |          0.865051 |           0.995339 |        0.827145 |         0.985446 |
|     42 | loo-url   | url         |  38 | C        |   0.947368 | 0.973684 |       -0.0263158  |          0.827145 |           0.985446 |        0.865051 |         0.995339 |
|     42 | loo-url   | url         |  38 | C_size   |   0.947368 | 0.973684 |       -0.0263158  |          0.827145 |           0.985446 |        0.865051 |         0.995339 |
|     42 | loo-url   | url         |  38 | D        |   0.973684 | 0.973684 |        0          |          0.865051 |           0.995339 |        0.865051 |         0.995339 |
|     42 | loo-url   | url         |  38 | Dprime   |   0.947368 | 0.973684 |       -0.0263158  |          0.827145 |           0.985446 |        0.865051 |         0.995339 |
|     42 | loo-url   | url         |  38 | E        |   1        | 0.973684 |        0.0263158  |          0.90819  |           1        |        0.865051 |         0.995339 |

Interpret differences cautiously: this master still contains provisional labels, and repeated splits of the same source pool are not independent external validations.
