"""Frozen internal comparison. Run fit, then evaluate, then intervals separately."""
import argparse
import hashlib
import json
import platform
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score

from stage3_source import CACHE, sha
from data_splitting import sample_good

OUT = Path("results/stage4")
LOCK = OUT/"lock.json"
SPEC = Path("results/stage3/past_lock.json")
SEEDS = [42,73,101,137,211]
BATCH = 4096
BUDGETS = [.005,.01,.02]
PARAMS = dict(objective="binary",metric="average_precision",verbosity=-1,
              learning_rate=.06,num_leaves=31,max_depth=8,min_data_in_leaf=50,
              lambda_l2=5.,feature_fraction=.85,bagging_fraction=1.,bagging_freq=0,
              max_bin=127,num_threads=3,seed=42,force_col_wise=True,histogram_pool_size=256)


def now():
    return datetime.now(timezone.utc).isoformat()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


@contextmanager
def monitor(log, phase, model="", rows=0):
    proc = psutil.Process()
    done = threading.Event()
    rss = []
    def read():
        rss.append(sum(p.memory_info().rss for p in [proc,*proc.children(recursive=True)] if p.is_running()))
    def poll():
        while not done.wait(.01):
            read()
    read()
    th = threading.Thread(target=poll,daemon=True)
    th.start()
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter()-start
        done.set()
        th.join()
        read()
        log.append(dict(phase=phase,model=model,rows=rows,seconds=elapsed,
                        peak_MiB=max(rss)/2**20,initial_MiB=rss[0]/2**20))


def predict(model,x,log,key,phase):
    require(list(x)==model.feature_name(),"Model column order")
    a = x.to_numpy(dtype=np.float32)
    with monitor(log,phase+"_warmup",key,min(len(a),BATCH)):
        model.predict(a[:BATCH],num_threads=3)
    times,parts = [],[]
    with monitor(log,phase,key,len(a)):
        for i in range(0,len(a),BATCH):
            t = perf_counter()
            parts.append(model.predict(a[i:i+BATCH],num_threads=3))
            if len(parts[-1])==BATCH:
                times.append((perf_counter()-t)*1000)
    log[-1].update(median_ms=np.median(times),p95_ms=np.percentile(times,95),batch=BATCH)
    return np.concatenate(parts)


def ratio(a,b):
    return np.divide(a,b,out=np.zeros(np.shape(a),float),where=b!=0)


def rates(tn,fp,fn,tp):
    tn,fp,fn,tp = [np.asarray(v,dtype=float) for v in (tn,fp,fn,tp)]
    rec = ratio(tp,tp+fn)
    return dict(precision=ratio(tp,tp+fp),recall=rec,f1=ratio(2*tp,2*tp+fp+fn),
                accuracy=ratio(tp+tn,tp+tn+fn+fp),balanced_accuracy=(rec+ratio(tn,tn+fp))/2,
                mcc=ratio(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))


def threshold(y,p):
    require(len(y)==len(p) and np.isfinite(p).all() and set(np.unique(y))=={0,1},"Validation input")
    order = np.argsort(-p,kind="stable")
    q = p[order]
    idx = np.flatnonzero(np.r_[q[:-1]!=q[1:], True])
    tp = y[order].cumsum()[idx]
    fp = idx+1-tp
    m = rates(len(y)-y.sum()-fp,fp,y.sum()-tp,tp)
    j = np.lexsort((-q[idx],-m["recall"],-m["mcc"]))[0]
    return float(q[idx[j]])


def report(y,p,t):
    hit = p>=t
    tp = int(y[hit].sum())
    fp = int(hit.sum()-tp)
    fn = int(y.sum()-tp)
    tn = len(y)-fp-tp-fn
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,
                **{k:float(v) for k,v in rates(tn,fp,fn,tp).items()})


def ranking(y,p):
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p))


def variants(cols):
    return dict(full=cols,no_inter=[c for c in cols if not c.startswith("past__")],
                no_history=[c for c in cols if not c.startswith("hist__")],
                no_route=[c for c in cols if not c.startswith("fe__")],
                inter_only=[c for c in cols if c.startswith("past__")])


def block_design(fit):
    # Error-rate dependence in equally spaced Date units, estimated only from Fit.
    rate = fit.groupby(np.floor(fit.end).astype(int)).Response.mean()
    rate = rate.reindex(range(rate.index.min(),rate.index.max()+1))
    ac = {k:float(rate.autocorr(k)) for k in range(1,31)}
    lag = next((k for k in range(1,29) if max(abs(ac[j]) for j in range(k,k+3))<.1),30)
    return max(5,lag),ac


def fit():
    require(not LOCK.exists(),"Existing lock. Use a clean copy to start a new experiment.")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"models").mkdir(exist_ok=True)
    spec = json.loads(SPEC.read_text())
    for name,h in spec["sha256_lf"].items():
        require(hashlib.sha256(Path(name).read_text(encoding="utf-8-sig").encode()).hexdigest()==h,name)
    log,records,models = [],[],{}
    with monitor(log,"load_fit_validation"):
        r = pd.read_parquet(CACHE/"train.parquet",columns=["Id","split","Response","end","start"],
                            filters=[("split","in",["fit","validation"])]).set_index("Id",verify_integrity=True)
        f,v = (r[r.split==part] for part in ["fit","validation"])
        require((len(f),len(v))==(690157,234178) and f.end.max()<v.start.min(),"Invalid split")
        x = pd.read_parquet(CACHE/"past_natural.parquet").loc[r.index]
        require(list(x)==spec["columns"] and len(x.columns)==17,"Feature lock")
        y = v.Response.to_numpy()
        length,acf = block_design(f)
    for seed in SEEDS:
        chosen = f.iloc[sample_good(f.Response.to_numpy(),np.random.default_rng(seed))]
        if seed==42:
            membership = pd.read_parquet(CACHE/"membership.parquet",filters=[("split","==","fit")])
            np.testing.assert_array_equal(chosen.index,membership.Id)
        for group,cols in variants(list(x)).items():
            key = f"{group}_{seed}"
            with monitor(log,"fit",key,len(chosen)):
                ds = lgb.Dataset(x.loc[chosen.index,cols],label=chosen.Response.to_numpy())
                model = lgb.train(PARAMS,ds,num_boost_round=140)
            path = OUT/"models"/(key+".txt")
            model.save_model(str(path))
            p = predict(model,x.loc[v.index,cols],log,key,"validation")
            t = threshold(y,p)
            models[key] = dict(seed=seed,group=group,columns=cols,threshold=t,sha256=sha(path),
                               fit_id_sha256=hashlib.sha256(chosen.index.to_numpy("<i8").tobytes()).hexdigest())
            rank = ranking(y,p)
            for rule,cut in [("fixed",.5),("val_mcc",t)]:
                records.append(dict(model=key,group=group,seed=seed,rule=rule,threshold=cut,
                                    **report(y,p,cut),**rank))
            print(key,"Validation",round(t,7),round(records[-1]["mcc"],6),flush=True)
        pd.DataFrame(records).to_csv(OUT/"validation.csv",index=False)
        pd.DataFrame(log).to_csv(OUT/"fit_cost.csv",index=False)
    save("lock.json",dict(utc=now(),params=PARAMS,rounds=140,models=models,primary="full",
         seeds=SEEDS,rule="natural validation max MCC, recall, threshold",final_threshold=.5,
         block_date=length,fit_acf=acf,replicates=2000,bootstrap_seed=26012,budgets=BUDGETS,tie_seed=2026,
         validation_sha256=sha(OUT/"validation.csv"),spec_sha256=sha(SPEC),
         python=platform.python_version(),lightgbm=lgb.__version__,numpy=np.__version__,
         pandas=pd.__version__,sklearn=sklearn.__version__,psutil=psutil.__version__,batch=BATCH))
    (OUT/"lock.sha256").write_text(sha(LOCK)+"\n")
    print("LOCKED",sha(LOCK),length,now(),flush=True)


def read_lock():
    require(sha(LOCK)==(OUT/"lock.sha256").read_text().strip(),"Lock changed")
    lock = json.loads(LOCK.read_text())
    require(sha(SPEC)==lock["spec_sha256"] and sha(OUT/"validation.csv")==lock["validation_sha256"],"Inputs changed")
    return lock


if __name__=="__main__":
    fit()

