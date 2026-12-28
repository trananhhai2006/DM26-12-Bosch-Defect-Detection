# Feature Engineering — Bosch V3
**Status:** DONE

- 566 engineered candidate columns across 52 stations and 4 lines; 1156 original Date source columns preserved.
- 109,764 distinct Fit timestamp-route patterns. Route uses station first recorded timestamps, with explicit ties; not proven physical sequence. Route frequency learned on Fit only.
- Numeric statistics use Fit-only mean/std and clipped z scores; different anonymous sensors aggregate only after within-feature standardization. Raw Numeric block exported: True.
- Date spans, distinct observed timestamps, relative starts/ends and max consecutive observed timestamp gaps calculated per product. Gaps measure recorded timestamps, not proven physical idle time; inter-group interval/overlap proxies use adjacent distinct recorded start groups.
- Coverage uses Fit-supported original Numeric/Categorical columns, full Date sources, not assumed physical station visit.
- S32 category-conditioned values use preserved Fit category IDs and source features; prior EDA inspected full Train; do not claim independent validation.
- No Response read; no label-based feature selection, no raw Date or Id predictor. No resampling/model training. No accuracy/AP improvement claimed.
- All candidate blocks are retrospective, not confirmed available at prediction time. Test chronology overlaps Train; learned Fit route/scales not an as-of deployment policy.
- Engineered Fit empty: 0; constant observed: 151; variable: 415. No automatic deletion before Feature Selection.
- Join blocks from 07_block_manifest.csv and previous categorical_encoding by Id, never row order. Purged/undated rows excluded from exported model input.
