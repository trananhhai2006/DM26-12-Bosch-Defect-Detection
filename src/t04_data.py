"""Label-free, row-local summaries on the full sensor schema, without Fit-wide selection."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from stage4 import monitor,sha
from stage3_source import CACHE

OUT=Path("results/task04")
STORE=Path("data/task04")
PROJ=STORE/"numeric.parquet"

def project(path):
    if path.is_dir(): path=path/path.name
    assert sha(path)==pd.read_csv("results/stage3/sources.csv").set_index("source").loc["train_numeric","sha256"]
    cols=list(pd.read_csv(path,nrows=0).drop(columns=["Id","Response"]))
    assert len(cols)==968
    station=np.array([c.rsplit("_",1)[0] for c in cols])
    groups={s:np.where(station==s)[0] for s in np.unique(station)}
    parts=[]
    for b in pd.read_csv(path,usecols=["Id",*cols],chunksize=8000,dtype=dict.fromkeys(cols,"float32")):
        a=b[cols].to_numpy()
        valid=np.isfinite(a)
        f={s:valid[:,idx].sum(axis=1).astype("int16") for s,idx in groups.items()}
        for line in ("L0","L1","L2","L3"):
            j=np.char.startswith(station,line+"_")
            obs=valid[:,j].sum(axis=1)
            z=np.nan_to_num(a[:,j])
            f[line+"_n"]=obs.astype("int16")
            f[line+"_mean"]=z.sum(axis=1)/np.maximum(obs,1)
            f[line+"_max"]=np.abs(z).max(axis=1)
            f[line+"_rms"]=np.sqrt((z*z).sum(axis=1)/np.maximum(obs,1))
        parts.append(pd.DataFrame(f,index=b.Id))
    df=pd.concat(parts)
    assert df.index.is_unique and len(df)==1183747
    df.to_parquet(PROJ)
    print(df.shape,sha(PROJ))

if __name__=="__main__":
    STORE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    times=[]
    with monitor(times,"project_numeric",rows=1183747):
        project(Path(sys.argv[1]))
    pd.DataFrame(times).to_csv(OUT/"projection_cost.csv",index=False)
