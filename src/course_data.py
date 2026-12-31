"""Independent course benchmark. Read original train_numeric in chunks without labels."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from stage3_source import CACHE,PREP,sha

COURSE = Path("results/course")
DATA = COURSE/"station_features.parquet"


def project(path):
    COURSE.mkdir(exist_ok=True,parents=True)
    policy = pd.read_csv(PREP/"missing_value_handling/03_fit_missing_policy.csv")
    fields = policy.query("modality=='numeric' and fit_missing_pct<=95").set_index("feature")
    cols = list(fields.index)
    source = pd.read_csv("results/stage3/sources.csv").set_index("source")
    if sha(path)!=source.at["train_numeric","sha256"]:
        raise ValueError("Source mismatch")
    parts = []
    meta = pd.read_parquet(CACHE/"train.parquet",columns=["Id","split"]).set_index("Id")
    count = np.zeros(len(cols),int)
    station = np.array([c.rsplit("_",1)[0] for c in cols])
    for b in pd.read_csv(path,usecols=["Id",*cols],chunksize=12000,dtype=dict.fromkeys(cols,"float32")):
        ids = b.pop("Id")
        a = b[cols].to_numpy()
        valid = np.isfinite(a)
        count += valid[meta.loc[ids,"split"].eq("fit").to_numpy()].sum(axis=0)
        features = {s:valid[:,station==s].any(axis=1).astype(np.uint8) for s in np.unique(station)}
        for line in ["L0","L1","L2","L3"]:
            idx = np.char.startswith(station,line+"_")
            num = valid[:,idx].sum(axis=1)
            features[line+"_n"] = num.astype(np.int16)
            features[line+"_mean"] = np.nansum(a[:,idx],axis=1)/np.maximum(1,num)
            features[line+"_absmax"] = np.nan_to_num(np.abs(a[:,idx])).max(axis=1)
        parts.append(pd.DataFrame(features,index=ids))
    df = pd.concat(parts)
    np.testing.assert_array_equal(df.index,meta.index)
    np.testing.assert_array_equal(count,fields.fit_observed)
    fields[["fit_rows","fit_observed","fit_missing_pct"]].to_csv(COURSE/"fields.csv")
    df.loc[meta.split.isin(["fit","validation","holdout"])].to_parquet(DATA)
    print("Projection",len(cols),df.shape,sha(DATA))


if __name__=="__main__":
    project(Path(sys.argv[1]))

