"""Reproduce the two V4 histories from raw data without installing reconstructed fixtures."""
from pathlib import Path
import json,sys,re
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
import advanced_feature_engineering as af
from t04_data import CACHE,STORE,OUT,sha
from t04_fit import screen

D=STORE/"audit"
H=Path("results/data_preparation/v4_history_1_1")
spec=json.loads((H/"history.json").read_text())
hashes=json.loads((H/"00_summary.json").read_text())["files"]

def src(raw,k):
    p=raw/("train_"+k+".csv")
    return p/p.name if p.is_dir() else p

def extract(raw):
    pa.set_cpu_count(3)
    for kind,cols in [("numeric",spec["sensors"]),("categorical",spec["categorical"]),("date",None)]:
        path=D/("stream_"+kind+".parquet")
        if path.exists():continue
        print("Read",kind,flush=True)
        file=src(raw,kind)
        keys=cols or list(pd.read_csv(file,nrows=0).drop(columns="Id"))
        types={k:pa.string() if kind=="categorical" else pa.float64() for k in keys}
        frames=[]
        for b in pc.open_csv(str(file),read_options=pc.ReadOptions(block_size=8388608),
                 convert_options=pc.ConvertOptions(include_columns=["Id",*keys],column_types=types,strings_can_be_null=True)):
            x=b.to_pandas().set_index("Id")
            if cols is None:
                cols0=np.array([s.rsplit("_",1)[0] for s in keys])
                z=x.to_numpy()
                a={s:np.fmin.reduce(z[:,cols0==s],axis=1) for s in sorted(set(cols0),key=lambda s:int(s.split("_S")[1]))}
                x=pd.DataFrame(a,index=x.index)
            frames.append(x)
        pd.concat(frames).to_parquet(path)
        print("Saved",path,flush=True)

def run():
    m=pd.read_parquet(CACHE/"train.parquet").set_index("Id")
    m=pd.concat([m[m.split==part] for part in ("fit","validation")])
    ids=pd.read_parquet(CACHE/"membership.parquet").query("split!='holdout'").Id
    ix=m.index.get_indexer(ids)
    assert (ix>=0).all() and (ix[:10182]<690157).all() and (ix[10182:]>=690157).all()
    date=pd.read_parquet(D/"stream_date.parquet").loc[m.index]
    n=len(m)
    start=np.rint(m.start.values*100).astype("int64")
    end=np.rint(m.end.values*100).astype("int64")
    assert np.array_equal(np.rint(date.min(axis=1)*100),start)
    route=np.empty((n,52),np.uint8)
    for i in range(0,n,8000):
        block=np.rint(date.iloc[i:i+8000].to_numpy()*100)
        order=np.argsort(block,axis=1,kind="stable")
        tick=np.take_along_axis(block,order,axis=1)
        tie=np.zeros_like(tick,bool)
        tie[:,1:]=tick[:,1:]==tick[:,:-1]
        route[i:i+8000]=np.where(np.isfinite(tick),order+1+128*tie,0)
    _,codes=np.unique(route.view("V52").ravel(),return_inverse=True)
    inputs=dict(start=start,end=end,route=codes.ravel(),st_start={s:np.rint(date[s].values*100) for s in af.FOCUS},focus=list(af.FOCUS))
    del date,route
    num=pd.read_parquet(D/"stream_numeric.parquet").loc[m.index]
    c=spec["categorical"][0]
    cat=pd.read_parquet(D/"stream_categorical.parquet").loc[m.index,c].str[1:].astype(float)
    levels=pd.Index(np.unique(cat.iloc[:690157].dropna()))
    num[c]=np.where(cat.isna(),np.nan,levels.get_indexer(cat)+2)
    class Projection(af.History):
        def add(self,name,family,a,description):
            super().add(name,family,a[ix],description)
    for mode in ["online","fit-only"]:
        name="history_"+mode+".parquet"
        if (D/name).exists():continue
        w=Projection(D/"buffer.bin",len(ix),10182,318)
        args=SimpleNamespace(history_mode=mode,windows=[10,100,500],sensor_windows=[100,500],min_history=5)
        af.generate_history(w,inputs,spec["sensors"],spec["categorical"],lambda k:num[k].to_numpy(),690157,args)
        names=[]
        for j,k in enumerate(w.names):
            if k.endswith("__gap"):w.data[j]/=100.
            names.append(re.sub(r"_w(10|100|500)$",lambda t:"_w"+af.win_name(int(t[1])/100),k))
        assert len(names)==318
        pd.DataFrame(w.data.T,columns=names).to_parquet(D/name,index=False)
        del w
        print(name,sha(D/name),hashes[name]==sha(D/name))
    x=pd.read_parquet(D/"history_online.parquet")
    pd.testing.assert_frame_equal(x.iloc[:10182],pd.read_parquet(D/"history_fit-only.parquet").iloc[:10182])
    y=pd.read_parquet(D/"candidate.parquet")
    x.index=y.index
    for k in set(x)&set(y):np.testing.assert_allclose(x[k],y[k],equal_nan=True,atol=1e-6)
    q=pd.read_csv(H/"competition_fixed/feature_quality_audit.csv").set_index("feature")
    z=pd.concat([y,x.drop(columns=x.columns.intersection(y.columns))],axis=1)
    z=z.loc[:,q.index.intersection(z.columns,sort=False)]
    a=q.join(screen(z.iloc[:10182]).set_index("feature"),rsuffix="_new")
    a["coverage_ok"]=(a.observed/10182-a.fit_coverage).abs()<1e-10
    a["decision_ok"]=a.status.eq(a.status_new)&a.duplicate_of.fillna("").eq(a.duplicate_of_new.fillna(""))
    a.to_csv(OUT/"audit_extended.csv")
    print("Combined",z.shape,a.coverage_ok.sum(),a.decision_ok.sum())
    for k,frame in [("all",z),("kept",z[a.index[a.status_new=="KEEP"]])]:
        p=D/("extended_"+k+".parquet")
        frame.to_parquet(p)
        print(k,frame.shape,sha(p))
    files=[dict(file=p.name,expected=hashes[p.name],actual=sha(p),match=hashes[p.name]==sha(p)) for p in D.glob("*") if p.name in hashes]
    pd.DataFrame(files).to_csv(OUT/"historical_hashes.csv",index=False)

if __name__=="__main__":
    extract(Path(sys.argv[1]))
    run()
