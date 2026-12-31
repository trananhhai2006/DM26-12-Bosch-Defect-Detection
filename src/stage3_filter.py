"""Partial external check of historical filtering, without fitting on Validation."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stage3_source import CACHE, OUT, PREP


def selected(path, ids):
    if path.is_dir():
        path = path/path.name
    wanted = set(ids)
    buf = io.BytesIO()
    with path.open("rb") as f:
        buf.write(next(f))
        for line in f:
            if int(line[:line.index(b",")]) in wanted:
                buf.write(line)
    buf.seek(0)
    return pd.read_csv(buf,low_memory=False).set_index("Id").loc[ids]


def main(raw):
    base = PREP/"v4_history_1_1/competition_fixed"
    q = pd.read_csv(base/"feature_quality_audit.csv").set_index("feature",verify_integrity=True)
    rank = pd.read_csv(base/"competition_ranking.csv").set_index("feature",verify_integrity=True)
    keep = q.index[q.status=="KEEP"]
    assert set(keep)==set(rank.index) and q.duplicate_of.dropna().isin(keep).all()
    np.testing.assert_allclose(q.loc[keep,"fit_coverage"]*10182,rank.loc[keep,"sample_observed"],atol=1e-8,rtol=0)
    ids = pd.read_parquet(CACHE/"membership.parquet").query("split != 'holdout'").Id
    num = selected(raw/"train_numeric.csv",ids).drop(columns="Response")
    cat = selected(raw/"train_categorical.csv",ids)
    data = {}
    for name in q.index:
        if name in num:
            data[name] = num[name].to_numpy(np.float32)
        elif name.startswith("mask__"):
            _,kind,c = name.split("__")
            data[name] = (num if kind=="numeric" else cat)[c].isna().to_numpy(np.float32)
    results = []
    for name,a in data.items():
        r = q.loc[name]
        x = a[:10182]
        finite = np.isfinite(x)
        if r.status=="DUPLICATE" and r.duplicate_of not in data:
            continue
        def meets(v, offset):
            if r.status=="DUPLICATE":
                return np.array_equal(v,data[r.duplicate_of][offset:offset+len(v)],equal_nan=True)
            if r.status=="ALL_NAN":
                return np.isnan(v).all()
            if r.status=="CONSTANT":
                return (v==x[0]).all()
            return np.isfinite(v).any() and not (v==v[0]).all()
        results.append(dict(feature=name,status=r.status,coverage_match=abs(finite.mean()-r.fit_coverage)<1e-12,
                            fit_condition=meets(x,0),also_on_validation=meets(a[10182:],10182)))
    result = pd.DataFrame(results)
    result.to_csv(OUT/"filter_probe.csv",index=False)
    print(len(data),len(result),result.groupby("status")[["coverage_match","fit_condition","also_on_validation"]].agg(["sum","size"]))
    print(result[~result.fit_condition].head())


if __name__=="__main__":
    main(Path(sys.argv[1]))
