
# STATION PRODUCTION FLOW REPORT

## Dataset

- Products: 1,183,747
- Defects: 6,879
- Baseline: 0.5811%
- Stations: 52
- Unique observed routes: 150,468
- Products without timestamps: 582

## Methodology

- Stations ordered by first observed timestamp.
- Simultaneous timestamps retained as unordered groups.
- Station-to-station transition matrices include only
  singleton-to-singleton adjacent timestamp groups.
- Transition probabilities are conditional on those
  unambiguous outgoing transitions.
- Last-to-first gaps use the last timestamp of the
  preceding station and first timestamp of the next.
- Negative gaps indicate overlapping observed spans.
- Timestamp units are preserved from the original data.
- Wilson confidence intervals are descriptive.
- Minimum risk support: 100 products.

## S32

- Products with S32: 24,543

## Limitations

- Observed timestamp order is not an official factory layout.
- Station first/last timestamps cannot establish repeated visits.
- Overlapping spans do not prove rework.
- The gap histogram is a bounded diagnostic sample.
- Route and station defect rates are product-level associations.
- Leakage is not certified by timestamp ordering alone.
- Prediction cutoff: None

## Runtime

- Elapsed seconds: 241.56
- Elapsed minutes: 4.03
