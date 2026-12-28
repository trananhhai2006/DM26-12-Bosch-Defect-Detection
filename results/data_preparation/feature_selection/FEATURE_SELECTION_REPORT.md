# Feature Selection — Bosch V3
**Status:** DONE

- 1,800 source-level candidates; 1,756 structurally eligible on complete Fit. All-missing or fully observed constant rejected; constant observed with varying missingness preserved. No physical source deletion.
- All 5,091 Fit defects and 40,000 randomly sampled Fit negatives used in diagnostic fitting and feature ranking. Inverse sampling weights restore Fit prevalence; positive training multiplier 5. Not calibrated probabilities.
- Weighted discretized MI (sampled Fit quantile bins, missing bucket), purged early-Fit fixed bin-risk direction checked in later Fit windows, and tree importance rank combined (35/25/40%). Temporal checks descriptive within Fit, not out-of-sample final score.
- Pearson correlation only on Fit sample with identical sampled observation masks; same-family pruning is one candidate trial, not irreversible deletion. Nominal IDs excluded from Pearson.
- 9 diagnostic trials on natural complete Validation (234,178 rows, 712 defects). Backend lightgbm; fallback ExtraTrees uses fixed missing sentinel and arbitrary numeric ordinal IDs, unlike native LightGBM nominal handling.
- Winner: top_400_ordinal, 400 source candidates, 400 model columns, Validation AP 0.07658006, ROC-AUC 0.590494.
- Budget sweep: 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 2.0, 3.0, 5.0, 10.0% of Validation. Winner's provisional max-MCC budget 0.2%, precision 26.652%, recall 17.556%. Score ties use fixed seeded label-independent permutation.
- Selection uses Validation repeatedly, therefore selected Validation estimate is optimistic. No Holdout/Test feature shards loaded and their labels are not used for selection. The raw Train Id/Response scan includes all rows, but inactive rows are discarded; fallback raw Date scan retains only Fit bounds. Earlier EDA already explored full labeled Train; Holdout is internal, not pristine external evidence.
- No final model persisted; 07_selected_configuration.json and 06_selected_features.csv drive Model-ready Dataset. Final model/threshold tuning still required. Retrospective feature availability NOT verified.
