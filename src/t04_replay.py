"""Recompute historical Validation predictions from frozen model text only."""
from itertools import product
from pathlib import Path
import json
import lightgbm as lgb
import numpy as np
import pandas as pd
from t04_history import D,CACHE,H,OUT,sha
from stage4 import ranking,report

def replay():
    p=Path("results/modeling/competition_fixed")
    x=pd.read_parquet(D/"mixed_retained.parquet")
    m=pd.read_parquet(CACHE/"train.parquet",columns=["Id","start","end","L3_S32_F3850","Response","split"],
                    filters=[("split","in",["fit","validation"])]).set_index("Id").loc[x.index].reset_index()
    m["outside"]=m.L3_S32_F3850.isna()
    m=m[["Id","start","end","outside","Response","split"]]
    for c in ["start","end"]:m[c]=np.rint(m[c]*100)
    target=json.loads((H/"00_summary.json").read_text())["files"]["active.parquet"]
    for idt,t,ytype in product(["int64","int32"],["int32","int64","float64"],["int64","int8","uint8","int32"]):
        a=m.astype({"Id":idt,"start":t,"end":t,"Response":ytype})
        dest=D/"active_full.parquet"
        a.to_parquet(dest,index=False)
        if sha(dest)==target:
            print("active matched",idt,t,ytype)
            break
    print("active",sha(dest),sha(dest)==target)
    cats=set(pd.read_parquet(D/"categorical.parquet").columns)|{"R1stations__StationPath","R1stations__LinePath",
                "R5__start_station","R5__end_station","R5__min_time_station","R5__max_time_station"}
    for k in cats.intersection(x.columns):
        vocab=pd.Index(pd.unique(x[k].iloc[:10182].dropna()))
        x[k]=vocab.get_indexer(x[k])+1
    sets=json.loads((p/"sets.json").read_text())
    ref=pd.read_csv(p/"model_comparison.csv").query("window==0 and cohort=='all'").set_index("model")
    out=m.iloc[10182:][["Id","Response"]].copy()
    y=out.Response.values
    rows=[]
    for k,cols in sets.items():
        text=(p/(k+".txt")).read_text(encoding="ascii")
        model=lgb.Booster(model_str="\r\n".join(text.rsplit("\n",2)))
        assert model.feature_name()==cols
        pred=model.predict(x.iloc[10182:][cols].to_numpy(dtype="float32"),num_threads=3)
        out[k]=pred
        orig=ref.loc[k]
        measures=dict(**report(y,pred,orig.threshold),**ranking(y,pred))
        delta=max(abs(v-orig[col]) for col,v in measures.items() if col in orig.index)
        rows.append(dict(model=k,fields=len(cols),max_diff=delta,match=delta<1e-10,**measures))
        print(k,delta)
    out.to_parquet(OUT/"retrospective_validation.parquet",index=False)
    pd.DataFrame(rows).to_csv(OUT/"replay22.csv",index=False)
if __name__=="__main__":replay()
