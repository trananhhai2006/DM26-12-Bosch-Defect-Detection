"""Independent reconstruction. No completion of absent columns by imputation."""
import shutil,sys
from pathlib import Path
import pandas as pd
import numpy as np
import feature_engineering as fe
import v4_features as v4
from stage3_filter import selected
from t04_fit import screen
from t04_data import STORE,OUT,CACHE,sha

def run(raw):
    h=Path("results/data_preparation/v4_history_1_1")
    q=pd.read_csv(h/"competition_fixed/feature_quality_audit.csv").set_index("feature")
    keep=pd.read_csv(h/"competition_fixed/competition_ranking.csv").feature
    assert len(q)==2875 and len(keep)==2315 and set(keep)==set(q.query("status=='KEEP'").index)
    ids=pd.read_parquet(CACHE/"membership.parquet").query("split!='holdout'").Id
    m=pd.read_parquet(CACHE/"train.parquet").set_index("Id").loc[ids]
    assert (m.split.iloc[:10182]=="fit").all() and (m.split.iloc[10182:]=="validation").all()
    d=STORE/"audit"
    d.mkdir(parents=True,exist_ok=True)
    for kind in ("numeric","categorical","date"):
        path=d/(kind+".parquet")
        if path.exists():continue
        print("Extract",kind,flush=True)
        frame=selected(raw/("train_"+kind+".csv"),ids).drop(columns="Response",errors="ignore").reset_index(drop=True)
        if kind=="categorical":
            frame=frame.apply(lambda s:pd.to_numeric(s.astype("string").str.removeprefix("T"),errors="raise").astype(float))
        frame.to_parquet(path,index=False)
    num,cat,date=[pd.read_parquet(d/(k+".parquet")) for k in ("numeric","categorical","date")]
    sts=sorted({fe.station(c) for c in date},key=fe.st_key)
    info=dict(stations=sts,lines=["L0","L1","L2","L3"],date=list(date),
              date_groups={s:[j for j,c in enumerate(date) if fe.station(c)==s] for s in sts})
    parts=[]
    for i in range(0,len(date),750):
        names,values,*_=fe.date_block(date.iloc[i:i+750].to_numpy(),info)
        parts.append(pd.DataFrame(values,columns=names))
    route=pd.concat(parts,ignore_index=True)
    route.to_parquet(d/"date_route.parquet",index=False)
    active=(m[["start","end"]]*100).round().astype(int).assign(outside=m.L3_S32_F3850.isna())
    active.to_parquet(d/"active.parquet",index=False)
    shutil.copyfile(h/"history.json",d/"history.json")
    v4.fixed_mining(d)
    mining=pd.read_parquet(d/"mining.parquet")
    data={}
    for a in [num,route,mining]:
        data.update({k:a[k].to_numpy() for k in a if k in q.index})
    policy=pd.read_csv("results/data_preparation/missing_value_handling/03_fit_missing_policy.csv").set_index("feature")
    for kind,a in [("numeric",num),("categorical",cat)]:
        valid=[c for c in a if policy.at[c,"fit_observed"]>0]
        count=np.column_stack([a[[c for c in valid if fe.station(c)==s]].count(axis=1) for s in sts])
        pre="fe__coverage__"+kind+"__"
        for j,s in enumerate(sts):data[pre+s+"__observed"]=count[:,j]
        data[pre+"total_observed"]=count.sum(axis=1)
        data[pre+"observed_fraction"]=count.sum(axis=1)/len(valid)
        data[pre+"stations_present"]=(count>0).sum(axis=1)
        for l in info["lines"]:
            z=count[:,[s.startswith(l+"_") for s in sts]]
            data[pre+l+"__observed"]=z.sum(axis=1)
            data[pre+l+"__stations_present"]=(z>0).sum(axis=1)
    for k in q.index:
        if k.startswith("mask__"):
            c=k.split("__")[-1]
            data[k]=(num if c in num else cat)[c].isna().to_numpy()
    for key in ["all",*info["lines"],*fe.FOCUS]:
        cols=[k for k in num if k in q.index and (key=="all" or k.startswith(key+"_"))]
        a=num[cols]
        f=a.iloc[:10182]
        z=((a-f.mean())/f.std().replace(0,np.nan)).clip(-10,10)
        for typ,v in zip(["observed","mean","std","mean_abs","max_abs","share_abs_gt3"],fe.stat_group(z.to_numpy())):
            data["fe__numz__"+key+"__"+typ]=v
    final=pd.read_parquet(CACHE/"final30.parquet").loc[ids]
    for c in final:data.setdefault(c,final[c].to_numpy())
    x=pd.DataFrame({k:data[k] for k in q.index if k in data},index=ids,dtype="float32")
    a=screen(x.iloc[:10182]).set_index("feature")
    a=a.join(q,rsuffix="_historical",how="right")
    a["coverage_match"]=(a.observed/10182-a.fit_coverage).abs()<1e-10
    a["same_decision"]=a.status.eq(a.status_historical)&a.duplicate_of.fillna("").eq(a.duplicate_of_historical.fillna(""))
    a["source"]=np.where(a.status.isna(),"unresolved",np.where(a.index.isin(final.columns),"replay_overlap","reconstructed"))
    a.to_csv(OUT/"audit.csv")
    for name,frame in [("candidate",x),("retained",x.loc[:,a.index[a.status=="KEEP"]])]:
        path=d/(name+".parquet")
        frame.to_parquet(path)
        print(name,frame.shape,sha(path))
    print(a.groupby("source")[["coverage_match","same_decision"]].agg(["size","sum"]))
    print("Mining dictionary identical",__import__("json").loads((h/"mining.json").read_text())==__import__("json").loads((d/"mining.json").read_text()))

if __name__=="__main__":
    run(Path(sys.argv[1]))
