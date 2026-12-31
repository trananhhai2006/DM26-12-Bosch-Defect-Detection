"""Auxiliary operating points on the frozen 17-column models for matched-rule analysis."""
import json
import lightgbm as lgb
import pandas as pd
from stage4 import read_lock,SEEDS,CACHE,sha,now
from t04_fit import fair_cut,OUT,meta

def control():
    path=OUT/"control.json"
    assert not path.exists()
    m=meta(["validation"])
    x=pd.read_parquet(CACHE/"past_natural.parquet").loc[m.index]
    cuts={}
    for seed in SEEDS:
        key=f"full_{seed}"
        p=OUT.parent/"stage4"/"models"/(key+".txt")
        assert sha(p)==read_lock()["models"][key]["sha256"]
        model=lgb.Booster(model_file=str(p))
        assert list(x)==model.feature_name()
        cuts[key]=fair_cut(m.Response.values,model.predict(x.to_numpy(dtype="float32"),num_threads=3))
    path.write_text(json.dumps(dict(utc=now(),cuts=cuts),indent=2))
    print(cuts)
if __name__=="__main__":
    control()
