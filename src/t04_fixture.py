"""Isolated historical fixture checks. Never alter signed V3 directories."""
import hashlib,json,shutil,sys,subprocess
from pathlib import Path
import pandas as pd
import numpy as np
from t04_history import D,CACHE,H,OUT,src,sha
from advanced_feature_engineering import bosch_series
from feature_selection import review_windows
root=D/"isolated"
base=root/"results/modeling/kaggle_reproduction"

def population(raw):
    base.mkdir(parents=True,exist_ok=True)
    m=pd.read_parquet(CACHE/"train.parquet",filters=[("split","==","fit")])
    x=m[["Id","Response"]].copy()
    a=pd.concat([pd.read_parquet(D/(key+"_order.parquet")) for key in ("train","test")],ignore_index=True)
    ids=a.Id.values
    pos=np.searchsorted(ids[:1183747],x.Id)
    assert np.array_equal(ids[pos],x.Id)
    for k in ["start","end"]:x[k]=np.rint(m[k]*100).astype("int32")
    x["part"]=np.int8(0)
    x["outside"]=m.L3_S32_F3850.isna()
    x["fold"]=review_windows(x)
    order=np.argsort(ids)
    loc=np.argsort(order)[pos]
    begin,_,groups=bosch_series(ids[order],a.start.values[order])
    x["series"]=groups[loc]
    x["position"]=loc-begin[groups[loc]]
    x["duplicate"]=pd.factorize(pd.MultiIndex.from_frame(a.iloc[pos][["sig1","sig2"]]))[0].astype("int32")
    sig=[]
    used=np.zeros(1183747,bool)
    used[pos]=True
    with src(raw,"date").open("rb",buffering=4<<20) as f:
        next(f)
        for i,line in enumerate(f):
            if used[i]:
                key,body=line.rstrip(b"\r\n").split(b",",1)
                assert int(key)==ids[i]
                sig.append(hashlib.blake2b(body,digest_size=16).digest())
    x["date_duplicate"]=pd.factorize(np.asarray(sig,dtype="V16"))[0]
    x.to_parquet(base/"population.parquet",index=False)
    print("population",len(x),x.Response.sum(),sha(base/"population.parquet"))

def test():
    (root/"tests").mkdir(exist_ok=True)
    for file in ["test_acceptance.py","test_thresholds.py"]:
        shutil.copyfile("tests/"+file,root/"tests"/file)
    records=[]
    for rel in ["data_preparation/v4_history_1_1","modeling/v4_history_1_1","modeling/v5_history_1_1"]:
        real=Path("results")/rel
        sub=root/real
        sub.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(real/"00_summary.json",sub/"00_summary.json")
        for name,h in json.loads((real/"00_summary.json").read_text())["files"].items():
            files=[real/name]
            if real==H:files.extend([D/("active_full.parquet" if name=="active.parquet" else name),CACHE/name])
            source=next((p for p in files if p.is_file() and sha(p)==h),None)
            if source:shutil.copyfile(source,sub/name)
            records.append(dict(folder=rel,name=name,verified=source is not None,available=any(p.exists() for p in files)))
    pd.DataFrame(records).to_csv(OUT/"fixture_inventory.csv",index=False)
    for name,target in [("isolation","tests/test_thresholds.py::ThresholdTest::test_group_and_temporal_isolation"),
                        ("archive","tests/test_acceptance.py")]:
        if name=="isolation":target=target.replace("ThresholdTest","ReferenceTest")
        cmd=[sys.executable,"-m","pytest",target,"--tb=short","-ra","-p","no:cacheprovider"]
        if name=="archive":cmd+=["-k","fixed_manifest_history or fixed_graph_sequence_used or fixed_completed_only or fixed_history_start_alignment or fixed_folds_and_meta or fixed_replay_every_model or fixed_metrics_all_windows"]
        p=subprocess.run(cmd,cwd=root,capture_output=True,text=True)
        print(name,p.returncode,p.stdout[-150:])
        (OUT/(name+".log")).write_text((p.stdout+p.stderr).replace(str(root.resolve()),"." ).replace(str(Path.cwd()),"." ).replace(str(Path.home()),"<HOME>"),encoding="utf8")
    if (base/"splits.csv").exists():
        actual=pd.read_csv(base/"splits.csv")
        actual.to_csv(OUT/"reference_splits.csv",index=False)
        pd.testing.assert_frame_equal(actual,pd.read_csv("results/modeling/kaggle_reproduction/splits.csv"),check_dtype=False)
        print("Historical splits MATCH")
if __name__=="__main__":
    if not (base/"population.parquet").exists():population(Path(sys.argv[1]))
    test()
