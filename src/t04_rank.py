"""Run the original ranking function with a reconstructed input adapter, never replace project fixtures."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from t04_history import H,D,OUT,CACHE
import v4_modeling as vm
from feature_selection import rank_competition_fixed

def run():
    x=pd.read_parquet(D/"mixed_retained.parquet")
    m=pd.read_parquet(CACHE/"train.parquet",columns=["Id","start","end","L3_S32_F3850","Response","split"],
                      filters=[("split","==","fit")]).set_index("Id").loc[x.index[:10182]].reset_index()
    m["outside"]=m.L3_S32_F3850.isna()
    for k in ["start","end"]:m[k]=(m[k]*100).round().astype(int)
    assert m.split.eq("fit").all()
    out=D/"rank"/"competition_fixed"
    out.mkdir(parents=True,exist_ok=True)
    x.iloc[:10182].reset_index().to_parquet(out/"clean_candidates.parquet",index=False)
    cat=set(pd.read_parquet(D/"categorical.parquet").columns)
    adapter=SimpleNamespace(folder=out.parent,meta=m,cats=cat,groups={})
    # Only substitute the file loader in this process. The ranking computes its scores from Fit.
    with patch.object(vm,"fixed_inputs",return_value=adapter):
        rank_competition_fixed(D)
    a=pd.read_csv(out/"competition_ranking.csv")
    b=pd.read_csv(H/"competition_fixed/competition_ranking.csv")
    a.to_csv(OUT/"ranking_rebuilt.csv",index=False)
    print("rank aligned",(a.feature==b.feature).sum(),"top30 overlap",len(set(a.feature[:30])&set(b.feature[:30])))
    a,b=[d.set_index("feature").sort_index() for d in (a,b)]
    assert a.index.equals(b.index)
    checks=pd.DataFrame(index=a.index)
    for c in b:
        if c=="group":continue
        checks[c]=np.isclose(a[c].astype(float),b[c].astype(float),rtol=1e-7,atol=1e-10,equal_nan=True)
    checks.to_csv(OUT/"ranking_checks.csv")
    print(checks.sum())
if __name__=="__main__":run()
