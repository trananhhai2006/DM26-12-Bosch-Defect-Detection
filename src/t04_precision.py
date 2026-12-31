"""Retain historical precision of R series. Audit values and selection against Fit records."""
import hashlib
import numpy as np
import pandas as pd
from t04_history import D,H,OUT,sha

def exact_screen(x):
    audit=[]
    seen={}
    for name in x:
        a=x[name].to_numpy(dtype="float64",copy=True)
        a[np.isnan(a)]=np.nan
        a[a==0]=0
        h=hashlib.sha256(a.tobytes()).hexdigest()
        ref=seen.get(h)
        s="ALL_NAN" if np.isnan(a).all() else "CONSTANT" if (a==a[0]).all() else "DUPLICATE" if ref else "KEEP"
        if ref:assert np.array_equal(a,x[ref].to_numpy(),equal_nan=True)
        if s=="KEEP":seen[h]=name
        audit.append(dict(feature=name,decision=s,reference=ref,observed=int(np.isfinite(a).sum()),
                   variance=np.nanvar(a) if np.isfinite(a).any() else np.nan,digest=h))
    return pd.DataFrame(audit).set_index("feature")

def run():
    x=pd.read_parquet(D/"candidates.parquet")
    for p in sorted((D/"competition_fixed").glob("R*.parquet")):
        d=pd.read_parquet(p).set_index("Id")
        assert np.array_equal(x.index,d.index)
        for k in d:
            c=p.stem+"__"+k
            if c in x:x[c]=d[k].to_numpy()
    a=exact_screen(x.iloc[:10182])
    q=pd.read_csv(H/"competition_fixed/feature_quality_audit.csv").set_index("feature")
    rank=pd.read_csv(H/"competition_fixed/competition_ranking.csv").set_index("feature").sort_values("column_index")
    a=a.join(q).join(rank[["column_index","sample_variance","sample_observed"]])
    a["match"]=(a.status==a.decision)&(a.reference.fillna("")==a.duplicate_of.fillna(""))
    a["coverage_ok"]=(a.observed/10182-a.fit_coverage).abs()<1e-10
    a["variance_ok"]=np.isclose(a.variance,a.sample_variance,rtol=1e-7,atol=1e-10,equal_nan=False)
    a.to_csv(OUT/"precision_audit.csv")
    cols=a.query("decision=='KEEP'").index
    print("Counts",a.decision.value_counts().to_dict(),"coverage",a.coverage_ok.sum(),"decisions",a.match.sum())
    print(a.loc[~a.match,["status","decision","reference"]].head())
    print("Ranked variance",a.variance_ok.sum(),"order",cols.equals(rank.index),"set difference",len(cols.symmetric_difference(rank.index)))
    records=[]
    for name,frame in [("mixed_candidates",x),("mixed_retained",x[cols]),("historical_order",x[rank.index])]:
        p=D/(name+".parquet")
        frame.to_parquet(p)
        records.append(dict(file=p.name,rows=len(frame),features=len(frame.columns),sha256=sha(p)))
    pd.DataFrame(records).to_csv(OUT/"precision_matrices.csv",index=False)
    print(a.loc[(~a.variance_ok)&a.column_index.notna(),["sample_variance","variance"]].head(8))

if __name__=="__main__":run()
