"""Version 04. Expanding-window selection; Holdout labels excluded by parquet predicate."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from stage4 import sha,now,monitor,report,ranking,PARAMS,SEEDS,threshold,rates,SPEC,sample_good
from stage3_source import SENSORS,CACHE
from t04_data import PROJ,OUT

LOCK=OUT/"lock.json"
S32="L3_S32_F3850"
# fields, negatives per defect, leaves, trees
GRID={"local":("local",1,31,140),"expanded":("all",1,31,140),
      "weighted":("all",8,31,140),"compact":("top40",8,15,110),
      "regularized":("all",8,15,110),"anomaly":("iso",8,15,110)}
COST=[]

def meta(parts):
    return pd.read_parquet(CACHE/"train.parquet",filters=[("split","in",parts)],
        columns=["Id","split","Response","start","end",*SENSORS,S32]).set_index("Id",verify_integrity=True)

def features(m):
    past=pd.read_parquet(CACHE/"past_natural.parquet").loc[m.index]
    assert list(past)==json.loads(SPEC.read_text())["columns"]
    x=m[[*SENSORS,S32]].copy()
    x["duration"]=m.end-m.start
    x=pd.concat([past,x,x.iloc[:,:9].isna().astype("uint8").add_prefix("miss_"),
                 pd.read_parquet(PROJ).loc[m.index]],axis=1)
    assert x.index.equals(m.index) and x.columns.is_unique
    return x.astype("float32")

def screen(x):
    # One scan in schema order. Exact float32 equality, canonical NaN and signed zero.
    import hashlib
    seen={}
    audit=[]
    for c in x:
        v=x[c].to_numpy(dtype="float32",copy=True)
        nan=np.isnan(v)
        v[nan]=np.nan
        v[v==0]=0
        key=hashlib.sha256(v.tobytes()).hexdigest()
        ref=seen.get(key)
        status="ALL_NAN" if nan.all() else "CONSTANT" if (v==v[0]).all() else "DUPLICATE" if ref else "KEEP"
        if status=="KEEP":seen[key]=c
        if ref:assert np.array_equal(v,x[ref].values,equal_nan=True)
        audit.append(dict(feature=c,status=status,duplicate_of=ref,observed=int((~nan).sum()),sha256=key))
    return pd.DataFrame(audit)

def folds(m):
    f=m[m.split=="fit"]
    for a,b in [(550,770),(770,992)]:
        yield f[f.end<a],f[(f.start>=a)&(f.end<b)]
    yield f,m[m.split=="validation"]

def fair_cut(y,p):
    # Estimate expected precision on a balanced population using all validation negatives.
    i=np.argsort(-p,kind="stable")
    j=np.flatnonzero(np.r_[np.diff(p[i])!=0,True])
    tp=y[i].cumsum()[j]
    r=tp/y.sum()
    f=(j+1-tp)/(len(y)-y.sum())
    s=rates(1-f,f,1-r,r)
    k=np.lexsort((-p[i[j]],-s["mcc"],-s["f1"],-np.minimum(s["precision"],r)))[0]
    return float(p[i[j[k]]])

def fit_model(x,f,keep,name,seed):
    mode,k,leaves,rounds=GRID[name]
    rng=np.random.default_rng(seed)
    y=f.Response.to_numpy()
    pos=np.flatnonzero(y)
    pick=sample_good(y,rng) if k==1 else rng.permutation(np.r_[pos,rng.choice(np.flatnonzero(y==0),k*len(pos),replace=False)])
    a=x.loc[f.index[pick],keep].copy()
    if mode=="local": a=a.iloc[:,:36]
    params=dict(PARAMS,num_leaves=leaves,scale_pos_weight=k)
    iso=None
    if mode=="iso":
        iso=IsolationForest(n_estimators=50,max_samples=256,n_jobs=2,random_state=seed).fit(a[y[pick]==0].fillna(0))
        a["isolation"]=-iso.score_samples(a.fillna(0))
    if mode=="top40":
        pilot=lgb.train(params,lgb.Dataset(a,label=y[pick]),num_boost_round=50)
        a=a.iloc[:,np.argsort(-pilot.feature_importance("gain"),kind="stable")[:40]]
    model=lgb.train(params,lgb.Dataset(a,label=y[pick]),num_boost_round=rounds)
    return model,iso,len(pick)

def matrix(x,model,iso):
    cols=model.feature_name()
    if iso is None:return x[cols]
    a=x[cols[:-1]].copy()
    a["isolation"]=-iso.score_samples(a.fillna(0))
    return a

def train():
    assert not LOCK.exists()
    (OUT/"models").mkdir(exist_ok=True,parents=True)
    for file,h in json.loads(SPEC.read_text())["sha256_lf"].items():
        import hashlib
        assert hashlib.sha256(open(file,encoding="utf-8-sig").read().encode()).hexdigest()==h
    with monitor(COST,"features"):
        m=meta(["fit","validation"])
        x=features(m)
    rec=[]
    for i,(f,v) in enumerate(folds(m),1):
        assert f.end.max()<v.start.min() and set(f.split)=={"fit"}
        q=screen(x.loc[f.index])
        q.to_csv(OUT/f"filter_{i}.csv",index=False)
        keep=q.query("status=='KEEP'").feature.tolist()
        y=v.Response.to_numpy()
        for name in GRID:
            with monitor(COST,"search",name,len(f)):
                model,iso,n=fit_model(x,f,keep,name,42)
                p=model.predict(matrix(x.loc[v.index],model,iso),num_threads=3)
            t=fair_cut(y,p)
            r=report(y,p,t)
            tp,fp=r["recall"],r["fp"]/(len(y)-y.sum())
            rec.append(dict(fold=i,model=name,train=len(f),sample=n,last=f.end.max(),first=v.start.min(),
                columns=model.num_feature(),cut=t,balanced_min=min(tp,tp/(tp+fp)),**ranking(y,p),**r))
            print(i,name,n,round(rec[-1]["auc"],4),round(rec[-1]["balanced_min"],4),flush=True)
            pd.DataFrame(rec).to_csv(OUT/"rolling.csv",index=False)
            pd.DataFrame(COST).to_csv(OUT/"train_cost.csv",index=False)
    # Prefer ranking stability over a single split or threshold.
    rank=pd.DataFrame(rec).groupby("model")[["auc","balanced_min","ap"]].mean()
    rank["objective"]=.5*rank.auc+.4*rank.balanced_min+.1*rank.ap
    rank=rank.sort_values("objective",ascending=False,kind="stable")
    rank.to_csv(OUT/"selection.csv")
    winner=rank.index[0]
    print("Selected",winner,flush=True)
    models={}
    validation=v[["Response"]].copy()
    for seed in SEEDS:
        key=f"upgrade_{seed}"
        with monitor(COST,"fit",key,len(f)):
            model,iso,n=fit_model(x,f,keep,winner,seed)
        COST[-1]["rows"]=n
        path=OUT/"models"/(key+".txt")
        model.save_model(str(path))
        p=model.predict(matrix(x.loc[v.index],model,iso),num_threads=3)
        validation[key]=p
        entry=dict(seed=seed,columns=model.feature_name(),sha256=sha(path),
                   cuts=dict(fixed=.5,val_mcc=threshold(y,p),equal=fair_cut(y,p)))
        if iso is not None:
            import joblib
            ipath=path.with_suffix(".joblib")
            joblib.dump(iso,ipath)
            entry["iso"]=sha(ipath)
        models[key]=entry
    validation.to_parquet(OUT/"validation.parquet")
    pd.DataFrame(COST).to_csv(OUT/"train_cost.csv",index=False)
    lock=dict(utc=now(),grid=GRID,selected=winner,params=PARAMS,models=models,spec=sha(SPEC),
        projection=sha(PROJ),validation=sha(OUT/"validation.parquet"),selection=sha(OUT/"selection.csv"),
        primary="equal on balanced, val_mcc on natural",blocks=30,reps=2000,
        source={str(p):sha(p) for p in [__import__("pathlib").Path("src/t04_fit.py"),__import__("pathlib").Path("src/t04_data.py")]})
    LOCK.write_text(json.dumps(lock,indent=2))
    (OUT/"lock.sha256").write_text(sha(LOCK))
    print("LOCK",sha(LOCK),now())

if __name__=="__main__":
    train()
