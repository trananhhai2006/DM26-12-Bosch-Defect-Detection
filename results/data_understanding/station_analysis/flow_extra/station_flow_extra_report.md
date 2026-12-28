# Station Production Flow Extra

- Products: 1,183,747
- Defects: 6,879
- Baseline: 0.5811%

## Station combinations

- 100: n=4,602, defects=837, rate=18.1877%, lift=31.30
- 101: n=1,965, defects=177, rate=9.0076%, lift=15.50
- 111: n=17,960, defects=92, rate=0.5122%, lift=0.88
- 000: n=62,482, defects=319, rate=0.5105%, lift=0.88
- 011: n=1,095,190, defects=5,449, rate=0.4975%, lift=0.86
- 010: n=1,529, defects=5, rate=0.3270%, lift=0.56
- 001: n=3, defects=0, rate=0.0000%, lift=0.00
- 110: n=16, defects=0, rate=0.0000%, lift=0.00

## Exact patterns

- P0432: n=194, defects=85, rate=43.8144%
- P2845: n=231, defects=98, rate=42.4242%

## Statistical tests

- S32 vs no S32: RR=9.049, OR=9.429, Holm p=0
- Within S32: neither S33/S34 vs both: RR=35.51, OR=43.18, Holm p=0
- Within S32: S33 absent vs present: RR=30.17, OR=35.5, Holm p=0
- Within S32: S34 absent vs present: RR=13.43, OR=16.18, Holm p=0
- Within S32: 12 stations vs other counts: RR=5.441, OR=6.344, Holm p=1.049e-142
- Within S32: END vs continuing: RR=2.997, OR=3.28, Holm p=3.009e-27
- P0432 vs other S32 products: RR=10.45, OR=17.82, Holm p=1.039e-61
- P2845 vs other S32 products: RR=10.23, OR=17.04, Holm p=2.548e-69

## Limitations

- Associations do not establish causation.
- Response is a product-level label.
- Equal timestamps do not prove physical concurrency.
- Gap analysis covers unambiguous singleton transitions.
- Timestamp units are not assumed to be seconds.
- Temporal dependence may affect statistical inference.
- Exploratory tests require independent validation.
- Data leakage has not been certified.
- Full-route features may be unavailable at prediction time.