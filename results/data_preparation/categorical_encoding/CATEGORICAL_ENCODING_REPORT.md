# Categorical Encoding — Bosch V3

**Status:** DONE

- Fit-only: 690,157 products; 54 nominal source features.
- 135 categorical missing representatives retained.
- Reserved code 0 = missing; 1 = unseen; observed literal codes >=2. No conflation with strings such as NA.
- Frequency uses count in Fit / all Fit rows, including missing; unseen frequency = 0.
- One-hot has 468 conceptual columns. Ordinal + frozen offsets encode it losslessly. Do not concatenate the alternatives automatically.
- Encoded active rows: 2,344,717. Purged/undated rows audited, not exported as model input.
- Target Encoding: NOT_RUN_DEFAULT_DISABLED. Optional retrospective experiment; Fit rows use earlier completed Fit cohorts only, with missing warm-up output where no valid historical fit exists. Label availability NOT verified. External cohorts use full Fit vocabulary/risk, not as-of Test history.
- All missing masks verified against previous stage by Id.
- No model trained, no AP comparison claimed. Compare predictive utility on Validation after building models. Holdout/Test diagnostic drift is not a selection rule.
- Outputs are separate categorical feature blocks; join by Id, never by row position. Numeric/Date blocks will be produced separately.
- Prediction-time feature availability and semantic leakage remain unresolved. Source columns preserved; no automatic selection using Validation/Holdout/Test.
