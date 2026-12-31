"""Verify isolated copies only; preserve every original byte in V3."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
import acceptance
from t04_history import D,H,OUT,sha,hashes
from t04_fixture import root

def repair():
    f=pd.read_csv(OUT/"fixture_inventory.csv")
    f["method"]=np.where(f.verified,"exact","missing")
    for i,r in f.loc[f.name.str.endswith(".txt")].iterrows():
        d=Path("results")/r.folder
        expected=json.loads((d/"00_summary.json").read_text())["files"][r["name"]]
        raw=(d/r["name"]).read_text("ascii")
        data="\r\n".join(raw.rsplit("\n",2)).encode()
        if hashlib.sha256(data).hexdigest()==expected:
            (root/d/r["name"]).write_bytes(data)
            f.loc[i,["verified","method"]]=[True,"restore final CRLF"]
    state=json.loads(Path("results/acceptance/training.json").read_text())
    cat=pd.read_parquet(D/"categorical.parquet")
    num=pd.read_parquet(D/"numeric.parquet")
    meta=pd.read_parquet(D/"active_full.parquet")
    date=pd.read_parquet(D/"date.parquet")
    src=json.loads((H/"source.json").read_text())
    v={k:pd.Index(vals).get_indexer(cat[k])+2 for k,vals in state["vocab"].items()}
    for k in v:v[k][cat[k].isna()]=0
    prev=acceptance.date_features(date,meta.start.values/100,meta.end.values/100)
    prior=pd.concat([num,prev,pd.DataFrame(v)],axis=1)[src["prior_cols"]].astype("float32")
    def verify(name,df):
        dest=D/("trial_"+name)
        df.to_parquet(dest,index=False)
        if sha(dest)==hashes[name]:
            (root/H/name).write_bytes(dest.read_bytes())
            f.loc[f["name"]==name,["verified","available","method"]]=[True,True,"reconstruction"]
            print("Matched",name)
            return True
        return False
    verify("prior160.parquet",prior)
    cols=json.loads(Path("results/modeling/mv_20261228_01/legacy/Legacy_E00.json").read_text())["configuration"]["columns"]
    old=pd.read_parquet(D/"mixed_candidates.parquet",columns=cols).reset_index(drop=True)
    vocab=pd.read_csv("results/data_preparation/categorical_encoding/02_fit_vocabulary.csv").query("kind=='VALUE'")
    for mode in ["sample","natural"]:
        if mode=="natural":
            for k in src["legacy_cat"]:
                dic={int(t.literal[1:]):t.code for t in vocab[vocab.feature==k].itertuples()}
                old[k]=np.where(cat[k].isna(),0,cat[k].map(dic).fillna(1))
        if verify("top400.parquet",old.astype("float32")):break
    f.to_csv(OUT/"verified_artifacts.csv",index=False)
    print(f.loc[~f.verified,["folder","name"]])

if __name__=="__main__":repair()
