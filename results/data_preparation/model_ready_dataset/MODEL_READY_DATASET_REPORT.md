# Model-ready Dataset — Bosch V3
**Status:** DONE (retrospective research, not deployment approval)

- Frozen Feature Selection winner: top_400_ordinal, 400 source features, 400 model columns, ordinal encoding.
- Complete natural partitions, not the diagnostic sampled Fit. No resampling, scaling, imputation, supervised encoding, feature selection, fitting, or model evaluation here.
- Frozen Id alignment, source shard SHA-256 checks, exact selected feature order and typed Parquet row-group read-back verified. Id sorted within each partition, not chronological by Id.
- Train partitions: Fit 690,157, Validation 234,178, internal Holdout 236,634; official Test 1,183,748 unlabeled.
- Defects: Fit 5,091, Validation 712, Holdout 964. Labels kept at natural prevalence.
- Excluded Train partitions: {"purged_fit": 19728, "purged_validation": 2468, "undated_train": 582}; no reassignment.
- Id and Response are not predictors. Read 06_model_schema.json and select its model_columns in exact order. Ordinal codes are nominal categorical variables; retain 0=missing, 1=unseen. Frequency/one-hot (if selected) use the same frozen Fit vocabulary.
- Numeric NaN represented as Parquet null; no global fill. Native tree handling recommended. Explicit missing masks stored uint8.
- Feature quality and unseen-category statistics are descriptive only. No selection based on Holdout or Test.
- Holdout labels are now exported but not evaluated. Internal Holdout is not pristine external evidence because earlier EDA explored full Train. Tune using Validation only; lock settings before final Holdout evaluation.
- Prediction horizon, semantic leakage and production availability remain NOT verified. This is an end-of-record research artifact; no deployed predictive claim.
- Technical checks: 29/29 PASS.
