# Results: end-to-end M1, frozen M2 and the TF-IDF follow-up

Status on 13 December 2026, evening. DEC, test quarters 2021Q1 to 2023Q4, 1,080 test calls.
MSE is computed per quarter and then averaged, as everywhere else in this repo.
Every number below comes from a script in this repo. Predictions stay under
`results/`, which is not in git.

Column names follow `evaluate.py`. `ticker_share` is the share of prediction
variance explained by the ticker, the quantity `scripts/analysis/r2.py` reports.

## 1. End-to-end M1 (residual target), 3 seeds

`uv run python scripts/run_e2e.py --corpus dec --target residual --seed <k>` on the L4.

| model | seeds | mse | mse3 | mse7 | mse15 | mse30 | r2_oos | rho_resid | rho_within | ticker_share |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| stpev | 1 | 0.2524 | 0.5393 | 0.2232 | 0.1425 | 0.1045 | 0 | | -0.2461 | 0.967 |
| e2e, raw target | 3 | 0.2786 | 0.5539 | 0.2530 | 0.1720 | 0.1356 | -0.1040 | 0.1397 | 0.0041 | 0.5335 |
| e2e M1, seed 2021 | 1 | 0.2551 | 0.5436 | 0.2263 | 0.1473 | 0.1032 | -0.0107 | 0.0699 | -0.0890 | 0.9245 |
| e2e M1, seed 2022 | 1 | 0.2578 | 0.5346 | 0.2341 | 0.1540 | 0.1084 | -0.0214 | 0.0163 | -0.1204 | 0.9172 |
| e2e M1, seed 2023 | 1 | 0.2531 | 0.5365 | 0.2290 | 0.1439 | 0.1029 | -0.0027 | 0.0350 | -0.1425 | 0.9396 |
| e2e M1, mean of 3 | 3 | 0.2553 | 0.5382 | 0.2298 | 0.1484 | 0.1048 | -0.0116 | 0.0404 | -0.1173 | 0.9271 |

The raw-target row is copied from `report/numbers/dec_2021_2023.csv` on the
`final-report` branch.

- M1 is 0.023 below the raw-target model and 0.003 above STPEV. The sample standard
  deviation of the M1 MSE over the three seeds is 0.0024.
- No seed beats STPEV and every rho_within is negative.
- Early stopping kept epoch 0, the model before any fine-tuning step, in 4 of 12
  quarters for seed 2021, in 1 of 12 for seed 2022 and in 1 of 12 for seed 2023.
- One seed takes about 15.8 hours on the L4.

## 2. Frozen M2 and its control, 3 seeds

`uv run python scripts/run_m2.py`. The hierarchical model on frozen DeBERTa chunk
vectors, residual target, seeds 2021 to 2023. The three variants differ only in
what the linear head reads. Calls with no previous call are dropped from train
and val for all three, so they see the same rows.

| model | head input | seeds | mse | mse_std | mse3 | mse7 | mse15 | mse30 | r2_oos | rho_resid | rho_within | ticker_share |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| stpev | | 1 | 0.2524 | 0 | 0.5393 | 0.2232 | 0.1425 | 0.1045 | 0 | | -0.2461 | 0.9670 |
| single | z_t | 3 | 0.2536 | 0.0023 | 0.5400 | 0.2250 | 0.1453 | 0.1039 | -0.0047 | 0.0891 | -0.0974 | 0.9453 |
| diff (M2) | z_t - z_{t-1} | 3 | 0.2602 | 0.0022 | 0.5510 | 0.2290 | 0.1472 | 0.1136 | -0.0311 | 0.0071 | -0.1235 | 0.9133 |
| concat (M2c) | [z_t ; z_{t-1}] | 3 | 0.2544 | 0.0046 | 0.5420 | 0.2265 | 0.1417 | 0.1076 | -0.0082 | 0.0720 | -0.0753 | 0.9275 |

`mse_std` is the sample standard deviation over seeds.

- H3 asked for diff to beat concat on residual MSE and on rho_within. It loses on both.
- Concat is no better than the single call, so the previous call adds nothing here.
- No variant beats STPEV and every rho_within is negative.
- The frozen single-call model at 0.2536 is not worse than end-to-end M1 at 0.2553.
- The whole grid runs in about four minutes on an M4 Max.

End-to-end M2 and its control are running on four test quarters and will be reported separately.

## 3. TF-IDF follow-up

`uv run python scripts/analysis/tfidf_followup.py`. Ridge on TF-IDF, with the raw
target or the residual target, and with the vocabulary restricted to terms that
occur in calls of at least k of the 90 tickers among the fitting rows.

| target | k | features | mse | r2_oos | rho_resid | rho_within | ticker_share |
|:--|--:|--:|--:|--:|--:|--:|--:|
| raw | 1 | 50,000 | 0.2429 | 0.0374 | 0.1934 | 0.0219 | 0.7828 |
| raw | 10 | 50,000 | 0.2437 | 0.0344 | 0.2109 | 0.0550 | 0.7481 |
| raw | 30 | 26,515 | 0.2457 | 0.0266 | 0.2005 | 0.0400 | 0.7304 |
| raw | 60 | 9,824 | 0.2485 | 0.0152 | 0.2015 | 0.0599 | 0.6865 |
| raw | 80 | 4,562 | 0.2555 | -0.0123 | 0.1819 | 0.0472 | 0.6530 |
| resid | 1 | 50,000 | 0.2522 | 0.0007 | 0.0719 | -0.2381 | 0.9663 |
| resid | 10 | 50,000 | 0.2493 | 0.0121 | 0.0974 | -0.1306 | 0.9517 |
| resid | 30 | 26,515 | 0.2490 | 0.0134 | 0.1103 | -0.0982 | 0.9364 |
| resid | 60 | 9,824 | 0.2497 | 0.0106 | 0.1204 | -0.0776 | 0.9362 |
| resid | 80 | 4,562 | 0.2501 | 0.0092 | 0.1152 | -0.0752 | 0.9364 |

The raw row with k = 1 reproduces the `tfidf_ridge` baseline.

- On the residual target with the full vocabulary, ridge picks the largest alpha
  in all 12 quarters and lands on STPEV. TF-IDF adds nothing once the company mean
  is removed.
- The ticker explains 78% of the variance of the raw TF-IDF predictions. The same
  share is 53% for the end-to-end model and 36% for the true labels.
- Removing company-specific terms raises the raw-target MSE step by step.
- With shared vocabulary the residual model reaches 0.249, which is 1.3% below STPEV.

### Shrunk STPEV, a control without text

`uv run python scripts/analysis/stpev_shrink.py`. pred = PEV + w (STPEV - PEV).

| w | mse | r2_oos | rho_within |
|--:|--:|--:|--:|
| 1.0 | 0.2524 | 0 | -0.2461 |
| 0.9 | 0.2497 | 0.0105 | -0.2448 |
| 0.8 | 0.2489 | 0.0136 | -0.2498 |
| 0.7 | 0.2500 | 0.0093 | -0.2508 |
| 0.6 | 0.2530 | -0.0025 | -0.2478 |
| 0.5 | 0.2578 | -0.0217 | -0.2423 |
| 0.0 | 0.3102 | -0.2293 | -0.1092 |

- Shrinking STPEV toward PEV with w = 0.8 gives 0.2489 with no text at all. That
  matches the best TF-IDF residual model at 0.2490.
- The grid is scored on the test quarters. The best w is a diagnostic, not a
  tuned model. Choose w on validation before this number goes into the report.
- Raw TF-IDF at 0.2429 is still 0.006 below the shrunk STPEV. That gap is not
  explained yet.
