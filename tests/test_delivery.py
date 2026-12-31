"""Read-only consistency checks for the extracted submission."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def test_saved_notebook():
    cells = json.loads(Path("notebooks/DM12_V3_FINAL.ipynb").read_text(encoding="utf8"))["cells"]
    code = [c for c in cells if c["cell_type"]=="code"]
    assert len(code)==91
    for c in code:
        assert c["execution_count"] and not any(o["output_type"]=="error" for o in c["outputs"])
        for p in re.findall(r"""["'](results/[^"'\n]+?\.(?:png|csv|json|txt))["']""","".join(c["source"])):
            assert Path(p).is_file(), p


def test_all_saved_decisions():
    base = Path("results")
    a,b = [pd.read_parquet(base/k/"scores.parquet") for k in ["stage4","course"]]
    assert a.index.is_unique and b.index.is_unique and len(a)==len(b)==236634
    pd.testing.assert_series_equal(a.Response.sort_index(),b.Response.sort_index())
    assert a.balanced.sum()==1928 and a.loc[a.balanced,"Response"].sum()==a.Response.sum()==964
    for name,d,n in [("stage4",a,102),("course",b,6)]:
        table = pd.read_csv(base/name/"metrics.csv",float_precision="round_trip")
        assert len(table)==n
        for row in table.itertuples():
            part = d[d.balanced] if getattr(row,"protocol","natural")=="balanced" else d
            pred = part[row.model].to_numpy()>=row.threshold
            counts = np.bincount(2*part.Response.to_numpy().astype(int)+pred,minlength=4)
            assert list(counts)==[row.tn,row.fp,row.fn,row.tp]
        tie = np.random.default_rng(2026).permutation(len(d))
        budget = pd.read_csv(base/name/"budget.csv")
        assert len(budget)==3*table.model.nunique()
        for model,t in budget.groupby("model"):
            order = np.lexsort((tie,-d[model].values))
            hits = d.Response.values[order].cumsum()
            for row in t.itertuples():
                assert row.k==int(len(d)*row.budget) and hits[row.k-1]==row.hits
                np.testing.assert_allclose([row.precision,row.recall],[row.hits/row.k,row.hits/964])

