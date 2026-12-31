"""Separate DM26-12 course study. No changes to the two main feature sets."""
import json
import pickle
import platform
from itertools import combinations
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve,auc
from threadpoolctl import threadpool_limits

from course_data import COURSE, DATA
from stage4 import PARAMS,CACHE,threshold,ranking,report,require,now,sha
from stage4_evaluate import budget

LEVELS = [10,25,50,100]


def route_stats(x,y,stations):
    flags = x[stations].to_numpy(np.int64)
    bits = 1 << np.arange(len(stations))
    code = flags@bits
    def label(i):
        return " ".join(s for s,bit in zip(stations,bits) if i&bit) or "none"
    counts = pd.DataFrame(dict(code=code,y=y)).groupby("code").y.agg(["size","sum"])
    counts["rate"] = counts["sum"]/counts["size"]
    counts["lift"] = counts.rate/y.mean()
    popular = counts[counts["size"]>=1000].sort_values("rate",ascending=False).copy()
    popular["stations"] = [label(i) for i in popular.index]
    popular.to_csv(COURSE/"routes.csv")
    # Singleton and two-station antecedents -> defect. Fit-only, descriptive.
    total = flags.T@flags
    bad = flags[y==1].T@flags[y==1]
    rules = []
    for i,j in [*[(j,j) for j in range(len(stations))],*combinations(range(len(stations)),2)]:
        if total[i,j]>=1000:
            c = bad[i,j]/total[i,j]
            rules.append(dict(antecedent=stations[i] if i==j else stations[i]+" + "+stations[j],
                              products=total[i,j],defects=bad[i,j],support=bad[i,j]/len(y),
                              confidence=c,lift=c/y.mean()))
    pd.DataFrame(rules).sort_values("lift",ascending=False).to_csv(COURSE/"rules.csv",index=False)
    return counts,label,bits


def estimate(m,x):
    if isinstance(m,lgb.LGBMClassifier):
        return m.booster_.predict(x,num_threads=3)
    return -m.score_samples(x)


def stats(name,y,p,t):
    pr,rc,_ = precision_recall_curve(y,p)
    return dict(model=name,threshold=t,pr_auc_trapezoid=auc(rc,pr),**ranking(y,p),**report(y,p,t))


def run():
    lockfile = COURSE/"lock.json"
    require(not lockfile.exists(),"Course study already locked")
    data = pd.read_parquet(DATA)
    stations = [c for c in data if "_S" in c]
    meta = pd.read_parquet(CACHE/"train.parquet",columns=["Id","split","Response"],
                           filters=[("split","in",["fit","validation"])]).set_index("Id")
    fit,val = [meta[meta.split==s] for s in ("fit","validation")]
    routes,label,bits = route_stats(data.loc[fit.index],fit.Response.to_numpy(),stations)
    rng = np.random.default_rng(42)
    good = rng.permutation(fit.index[fit.Response==0])[:50000]
    bad = rng.permutation(fit.index[fit.Response==1])
    assert fit.loc[good,"Response"].eq(0).all() and len(bad)==5091
    a = data.loc[good].to_numpy(float)
    scale = StandardScaler().fit(a)
    pca = PCA(n_components=10,svd_solver="full").fit(scale.transform(a))
    def project(ids):
        return pca.transform(scale.transform(data.loc[ids].to_numpy(float)))
    z,defects,v = project(good),project(bad),project(val.index)
    models = {"IF":IsolationForest(n_estimators=100,max_samples=256,n_jobs=3,random_state=42),
              "LOF":LocalOutlierFactor(n_neighbors=20,novelty=True,algorithm="kd_tree",n_jobs=3)}
    sizes = {}
    for level in LEVELS:
        size = round(len(bad)*level/100)
        sizes["GB_"+str(level)] = size
        models["GB_"+str(level)] = lgb.LGBMClassifier(n_estimators=140,class_weight="balanced",**PARAMS)
    cuts,records,weights = {},[],{}
    for name,m in models.items():
        print("Course fit",name,flush=True)
        if name in sizes:
            n = sizes[name]
            m.fit(np.vstack((z,defects[:n])),np.r_[np.zeros(len(z)),np.ones(n)])
        else:
            m.fit(z)
        weights[name] = __import__("hashlib").sha256(pickle.dumps(m,protocol=5)).hexdigest()
        scores = estimate(m,v)
        cuts[name] = threshold(val.Response.to_numpy(),scores)
        records.append(stats(name,val.Response.to_numpy(),scores,cuts[name]))
        pd.DataFrame(records).to_csv(COURSE/"validation.csv",index=False)
    lock = dict(time=now(),python=platform.python_version(),seed=42,healthy=len(good),positive_sizes=sizes,
                pca=10,explained_variance=pca.explained_variance_ratio_.sum(),thresholds=cuts,model_hashes=weights,
                inputs=sha(DATA),columns=list(data),budget=[.005,.01,.02],case_rule="10 highest IF then 10 highest other LOF",
                primary="recall@1%",tie_seed=2026)
    lockfile.write_text(json.dumps(lock,indent=2))
    print("LOCK",sha(lockfile),flush=True)
    test = pd.read_parquet(CACHE/"train.parquet",columns=["Id","split","Response"],
                           filters=[("split","==","holdout")]).set_index("Id")
    h = project(test.index)
    tie = np.random.default_rng(2026).permutation(len(test))
    records,top,selected,examples = [],[],set(),[]
    y = test.Response.to_numpy()
    pred = test[["Response"]].copy()
    for name,m in models.items():
        print("Course score",name,flush=True)
        p = estimate(m,h)
        pred[name] = p
        records.append(stats(name,y,p,cuts[name]))
        for r in budget(y,p,tie,lock["budget"]):
            top.append(dict(model=name,**r))
        if name not in sizes:
            kept = 0
            for rank,i in enumerate(np.lexsort((tie,-p)),1):
                if i in selected:
                    continue
                selected.add(i)
                row = data.loc[test.index[i]]
                code = int(row[stations].to_numpy()@bits)
                n = int(routes.at[code,"size"]) if code in routes.index else 0
                zrow = (row.to_numpy()-scale.mean_)/scale.scale_
                j = np.abs(zrow).argmax()
                examples.append(dict(model=name,rank=rank,Id=test.index[i],Response=y[i],score=p[i],
                                     stations=label(code),fit_support=n,largest_z=data.columns[j],z=zrow[j],
                                     route_group="unseen" if n==0 else ("rare" if n<1000 else "common")))
                kept += 1
                if kept==10:
                    break
        pd.DataFrame(records).to_csv(COURSE/"metrics.csv",index=False)
        pd.DataFrame(top).to_csv(COURSE/"budget.csv",index=False)
    pred.to_parquet(COURSE/"scores.parquet")
    pd.DataFrame(examples).to_csv(COURSE/"cases.csv",index=False)
    (COURSE/"completed.json").write_text(json.dumps(dict(time=now(),lock=sha(lockfile),scores=sha(COURSE/"scores.parquet")),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()

