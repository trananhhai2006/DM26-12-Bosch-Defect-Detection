"""Paired, post-lock evaluation. Never retune on this sample."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from stage4 import sha,SEEDS,now,monitor,predict,report,ranking,BUDGETS,SPEC
from stage4_evaluate import budget,load
from stage4_ci import replicates
from t04_fit import LOCK,OUT,meta,features,matrix,S32,PROJ

SCORE=OUT/"scores.parquet"

def read():
    assert sha(LOCK)==(OUT/"lock.sha256").read_text()
    lock=json.loads(LOCK.read_text())
    assert all(sha(Path(k))==h for k,h in lock["source"].items())
    assert sha(OUT/"validation.parquet")==lock["validation"] and sha(SPEC)==lock["spec"]
    return lock

def evaluate():
    lock=read()
    assert not (OUT/"test_start.json").exists() and sha(PROJ)==lock["projection"]
    (OUT/"test_start.json").write_text(json.dumps(dict(utc=now(),lock=sha(LOCK))))
    log=[]
    with monitor(log,"holdout_features"):
        m=meta(["holdout"])
        x=features(m)
    s=m[["Response","end"]].copy()
    s["outside"]=m[S32].isna()
    for name,v in lock["models"].items():
        path=OUT/"models"/(name+".txt")
        assert sha(path)==v["sha256"]
        model=lgb.Booster(model_file=str(path))
        assert model.feature_name()==v["columns"]
        iso=None
        if "iso" in v:
            import joblib
            assert sha(path.with_suffix(".joblib"))==v["iso"]
            iso=joblib.load(path.with_suffix(".joblib"))
        with monitor(log,"transform",name,len(x)):
            a=matrix(x,model,iso)
        s[name]=predict(model,a,log,name,"test")
    s.to_parquet(SCORE)
    pd.DataFrame(log).to_csv(OUT/"test_cost.csv",index=False)
    (OUT/"test_end.json").write_text(json.dumps(dict(utc=now(),scores=sha(SCORE))))
    print("Scores",len(s),sha(SCORE),flush=True)

def summarize():
    lock=read()
    assert sha(SCORE)==json.loads((OUT/"test_end.json").read_text())["scores"]
    df=pd.read_parquet(SCORE)
    old,base=load()
    course=Path("results/course")
    assert sha(course/"scores.parquet")==json.loads((course/"completed.json").read_text())["scores"]
    ref=pd.read_parquet(course/"scores.parquet")
    assert df.Response.equals(base.Response) and df.Response.equals(ref.Response)
    cuts={"final":{"fixed":.5}}
    df["final"]=base.final
    for k in SEEDS:
        name="full_"+str(k)
        df[name]=base[name]
        cuts[name]={"fixed":.5,"val_mcc":old["models"][name]["threshold"]}
    for name,v in lock["models"].items():cuts[name]=v["cuts"]
    for name,t in json.loads((course/"lock.json").read_text())["thresholds"].items():
        df[name]=ref[name]
        cuts[name]={"val_mcc":t}
    tie=np.random.default_rng(2026).permutation(len(df))
    block=np.floor((df.end.to_numpy()-df.end.min())/30).astype(int)
    n=block.max()+1
    w=np.vstack([np.ones(n),np.random.default_rng(26012).multinomial(n,[1/n]*n,2000)])
    rows,top,intervals=[],[],[]
    for protocol,mask in [("natural",np.ones(len(df),bool)),("balanced",base.balanced.values)]:
        y=df.Response.values[mask]
        def emit(name,rule,kind,z):
            qs=z.iloc[1:].quantile([.025,.975])
            for c in z:
                intervals.append(dict(protocol=protocol,model=name,rule=rule,contrast=kind,metric=c,
                    estimate=z.iloc[0][c],low=qs.loc[.025,c],high=qs.loc[.975,c],blocks=n,excluded=len(w)-len(z)))
        draws={}
        for name,ts in cuts.items():
            group=name.split("_")[0] if name.startswith(("upgrade_","full_")) else name
            p=df[name].values[mask]
            for r in budget(y,p,tie[mask],BUDGETS):
                top.append(dict(protocol=protocol,model=name,group=group,**r))
            for part,sub in [("all",np.ones(len(y),bool)),("missing",df.outside.values[mask]),("present",~df.outside.values[mask])]:
                yy,pp=y[sub],p[sub]
                ranks=ranking(yy,pp)
                for rule,t in ts.items():
                    rows.append(dict(protocol=protocol,cohort=part,model=name,group=group,rule=rule,threshold=t,
                        **ranks,**report(yy,pp,t)))
            for rule,z in replicates(y,p,tie[mask],block[mask],w,list(ts.items()),BUDGETS):
                emit(name,rule,"absolute",z)
                draws.setdefault((group,rule),[]).append(z)
        means={k:sum(a)/len(a) for k,a in draws.items()}
        for (g,r),z in means.items():
            if g in ("full","upgrade"):
                emit(g+"_mean",r,"absolute",z)
            if g=="upgrade":
                for refname,rr in [("full","fixed" if r=="fixed" else "val_mcc"),("final","fixed"),("GB_100","val_mcc")]:
                    emit(g+"_mean",r,"minus_"+refname+"_"+rr,z-means[refname,rr])
        for label,data,keys,cols in [("metrics",rows,["protocol","cohort","group","rule"],["precision","recall","f1","mcc","auc","ap"]),
                ("budget",top,["protocol","group","budget"],["hits","precision","recall","lift"])]:
            d=pd.DataFrame(data)
            d.to_csv(OUT/(label+".csv"),index=False)
            a=d.groupby(keys)[cols].agg(["mean","std"])
            a.columns=["_".join(c) for c in a.columns]
            a.to_csv(OUT/(label+"_summary.csv"))
        pd.DataFrame(intervals).to_csv(OUT/"intervals.csv",index=False)
        print(protocol,len(rows),len(top),len(intervals),flush=True)

if __name__=="__main__":
    if not SCORE.exists():evaluate()
    summarize()

