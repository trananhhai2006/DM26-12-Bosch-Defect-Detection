# NUMERIC VALUE DISTRIBUTION ANALYSIS

## Dataset

- Products: 1,183,747
- Numeric features: 968
- Normal: 1,176,868
- Defect: 6,879
- Baseline defect rate: 0.581121%

## Feature quality

- Constant: 0
- All missing: 0
- Missing >=95%: 492
- High skew: 231
- Zero IQR: 142

## Top numeric features

| Feature | Station | Cohen's d | Normal n | Defect n |
|---|---|---:|---:|---:|
| L1_S24_F867 | L1_S24 | -2.962222 | 11,951 | 75 |
| L1_S24_F1723 | L1_S24 | -1.979503 | 65,891 | 609 |
| L1_S24_F839 | L1_S24 | -1.802107 | 11,951 | 75 |
| L1_S24_F1695 | L1_S24 | -1.423343 | 65,891 | 609 |
| L1_S24_F1632 | L1_S24 | -1.351034 | 65,976 | 607 |
| L1_S24_F1604 | L1_S24 | -1.106805 | 65,976 | 607 |
| L1_S24_F902 | L1_S24 | -1.078726 | 11,951 | 75 |
| L1_S24_F1758 | L1_S24 | -0.986326 | 65,891 | 609 |
| L1_S24_F1667 | L1_S24 | -0.883126 | 65,976 | 607 |
| L2_S28_F3259 | L2_S28 | -0.743018 | 9,516 | 67 |

## Methodological limitations

- Mean, variance, min, max and missingness use all rows.
- Quantiles, skewness, kurtosis and IQR outliers are sampled.
- Missing values are not replaced with zero.
- Infinite values are counted and treated as missing.
- IQR outliers are not necessarily defective products.
- Cohen's d measures descriptive class differences.
- Feature ranking is not independent test performance.
- Recompute supervised rankings on training splits only.
- Prediction-time feature availability is not certified.

Runtime: 220.76 seconds.