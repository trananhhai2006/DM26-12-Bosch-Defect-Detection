"""Build retrospective candidates and independently filter them on 10,182 Fit rows."""
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import feature_engineering as fe
from t04_history import D,H,CACHE,OUT,sha,screen

def run():
    q=pd.read_csv(H/"competition_fixed/feature_quality_audit.csv").set_index("feature")
    ranks=pd.read_csv(H/"competition_fixed/competition_ranking.csv").set_index("feature")
    ids=pd.read_parquet(CACHE/"membership.parquet").query("split!='holdout'").Id
    num,cat,date=[pd.read_parquet(D/(kind+".parquet")) for kind in ["numeric","categorical","date_route"]]
    data={}
    for frame in (num,date,pd.read_parquet(D/"history_online.parquet"),pd.read_parquet(D/"mining.parquet")):
        data.update({k:frame[k].values for k in frame if k in q.index})
    for k in cat:
        if k in q.index:
            vocab=pd.Index(pd.unique(cat[k].iloc[:10182].dropna()))
            data[k]=np.where(cat[k].isna(),0,vocab.get_indexer(cat[k])+2)
    for k in q.index:
        if k.startswith("mask__"):
            c=k.split("__")[-1]
            data[k]=(num if c in num else cat)[c].isna().values
    stations=sorted({c.split("__")[2] for c in date if c.endswith("__distinct_times")},key=fe.st_key)
    policy=pd.read_csv("results/data_preparation/missing_value_handling/03_fit_missing_policy.csv").set_index("feature")
    scales=pd.read_csv("results/data_preparation/feature_engineering/02_numeric_fit_scales.csv").set_index("feature")
    assert set(scales.index)==set(num).intersection(q.index)
    present={}
    for kind,a in [("numeric",num),("categorical",cat)]:
        valid=[c for c in a if policy.at[c,"fit_observed"]>0]
        count=np.column_stack([a[[c for c in valid if fe.station(c)==s]].count(axis=1) for s in stations])
        present[kind]=count>0
        pre="fe__coverage__"+kind+"__"
        for j,s in enumerate(stations):data[pre+s+"__observed"]=count[:,j]
        data[pre+"total_observed"]=count.sum(axis=1)
        data[pre+"observed_fraction"]=count.sum(axis=1)/len(valid)
        data[pre+"stations_present"]=(count>0).sum(axis=1)
        for l in ["L0","L1","L2","L3"]:
            z=count[:,[s.startswith(l+"_") for s in stations]]
            data[pre+l+"__observed"]=z.sum(axis=1)
            data[pre+l+"__stations_present"]=(z>0).sum(axis=1)
    for key in ["all","L0","L1","L2","L3",*fe.FOCUS]:
        cols=[k for k in scales.index if key=="all" or k.startswith(key+"_")]
        z=((num[cols]-scales.loc[cols,"fit_mean"])/scales.loc[cols,"fit_std"].replace(0,np.nan)).clip(-10,10)
        for typ,v in zip(["observed","mean","std","mean_abs","max_abs","share_abs_gt3"],fe.stat_group(z.to_numpy())):
            data["fe__numz__"+key+"__"+typ]=v
    present["date"]=np.column_stack([date["fe__date__"+s+"__observed_cells"].to_numpy()>0 for s in stations])
    compact={"gap__"+k:date["fe__date__"+k+"__max_event_gap"].to_numpy() for k in fe.FOCUS}
    compact.update(L3_S32_F3850=num.L3_S32_F3850.to_numpy(),L3_S32_D3852=date["fe__date__L3_S32_D3852_since_product_first"].to_numpy())
    codes={}
    for k,tokens in fe.FOCUS_CAT.items():
        compact["cat__"+k]=cat[k].values
        for t in tokens:codes[k,t]=int(t[1:])
    class Capture:
        def add(self,block,names,ids,parts,values):
            for i,k in enumerate(names):data[k]=values[:,i]
    fe.cross_features(dict(indices={"train":(num.index,np.zeros(len(num)))},stations=stations,focus_codes=codes),
        "train",{m:np.packbits(v,axis=1,bitorder="little") for m,v in present.items()},compact,SimpleNamespace(shard_rows=len(num)),Capture())
    # Freeze tied-start paths on all natural Fit rows.
    stream=pd.read_parquet(D/"stream_date.parquet")
    fit=pd.read_parquet(CACHE/"train.parquet",columns=["Id","split"]).query("split=='fit'").Id
    def keys(target):
        blocks=[]
        for i in range(0,len(target),12000):
            a=stream.loc[target.iloc[i:i+12000]].to_numpy()
            idx=np.argsort(a,axis=1,kind="stable")
            t=np.take_along_axis(a,idx,axis=1)
            ties=np.zeros_like(t,bool)
            ties[:,1:]=t[:,1:]==t[:,:-1]
            blocks.append(np.where(np.isfinite(t),idx+1+128*ties,0).astype(np.uint8))
        return np.ascontiguousarray(np.vstack(blocks)).view("V52").ravel()
    u,c=np.unique(keys(fit),return_counts=True)
    vocab={k.tobytes():n for k,n in zip(u,c)}
    counts=np.array([vocab.get(k.tobytes(),0) for k in keys(ids)])
    data["fe__route__fit_frequency"]=counts/len(fit)
    data["fe__route__fit_log_count"]=np.log1p(counts)
    assert (counts[:10182]>0).all()
    for path in sorted((D/"competition_fixed").glob("R*.parquet")):
        frame=pd.read_parquet(path)
        assert np.array_equal(frame.pop("Id"),ids)
        for k in frame:data[path.stem+"__"+k]=frame[k].values
    missing=q.index.difference(data)
    print("Unresolved",len(missing),list(missing[:10]))
    x=pd.DataFrame({k:data[k] for k in q.index if k in data},index=ids,dtype="float32")
    assert len(x)==11606 and not np.isinf(x.to_numpy()).any()
    a=q.join(screen(x.iloc[:10182]).set_index("feature"),rsuffix="_new")
    a["coverage_ok"]=(a.observed/10182-a.fit_coverage).abs()<1e-10
    a["decision_ok"]=a.status.eq(a.status_new)&a.duplicate_of.fillna("").eq(a.duplicate_of_new.fillna(""))
    a.to_csv(OUT/"audit_complete.csv")
    print("Coverage",a.coverage_ok.sum(),"decisions",a.decision_ok.sum(),a.status_new.value_counts().to_dict())
    new=x.loc[:,a.index[a.status_new=="KEEP"]]
    print("Ranking symmetric difference",len(new.columns.symmetric_difference(ranks.index)))
    old=pd.read_parquet(CACHE/"final30.parquet").loc[ids]
    compare=[]
    for k in old:
        if k not in x:continue
        v=x[k].values
        b=old[k].values
        compare.append(dict(feature=k,mismatch=int((~np.isclose(v,b,atol=1e-7,rtol=0,equal_nan=True)).sum())))
    pd.DataFrame(compare).to_csv(OUT/"alignment30.csv",index=False)
    print("Replayed",len(compare),"different",sum(t["mismatch"] for t in compare))
    records=[]
    for key,df in [("candidates",x),("screened",new)]:
        dest=D/(key+".parquet")
        df.to_parquet(dest)
        records.append(dict(file=dest.name,rows=len(df),fields=len(df.columns),sha256=sha(dest)))
    pd.DataFrame(records).to_csv(OUT/"matrices.csv",index=False)
    print(records)

if __name__=="__main__":run()
