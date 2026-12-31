"""Rebuild only the 30 locked retrospective inputs. No model fitting."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn import metrics

from advanced_feature_engineering import bosch_series, competition_neighbors, sensor_history
from stage3_source import CACHE, OUT, PREP, SENSORS, sample, sha

FIXED = Path("results/modeling/competition_fixed")
TEST = FIXED.parent/"competition_holdout"
HIST = PREP/"v4_history_1_1"
KEY = "no_membership_top30"


def locked():
    text = (FIXED/(KEY+".txt")).read_text(encoding="ascii")
    original = "\r\n".join(text.rsplit("\n",2))
    expected = json.loads((TEST/"00_summary.json").read_text())["model_sha256"]
    if hashlib.sha256(original.encode()).hexdigest()!=expected:
        raise ValueError("Locked model hash mismatch")
    booster = lgb.Booster(model_str=original)
    assert booster.num_trees()==140 and booster.feature_name()==json.loads((FIXED/"sets.json").read_text())[KEY]
    return booster


def reconstruct(train, target, names):
    # Match competition_fixed_1_1, reference_sort_views and competition_holdout_features.
    cols = ["Id","start","end","first_col","first_time","rep_start",*SENSORS]
    raw = pd.concat([train[cols],pd.read_parquet(CACHE/"test.parquet",columns=cols)],ignore_index=True)
    i = pd.Index(raw.Id).get_indexer(target.Id)
    assert np.all((i>=0)&(i<len(train)))
    ids = raw.Id.to_numpy(np.int32)
    s, e = raw.start.to_numpy(),raw.end.to_numpy()
    d = e-s
    result, availability = {}, {}
    def put(name, value, j):
        result[name] = value
        availability[name] = np.select([~np.isfinite(e[j]),e[j]>e[i],e[j]==e[i]],
                                       ["unknown","later","tie"],default="prior")

    order = np.argsort(ids)
    begin,lengths,groups = bosch_series(ids[order],s[order])
    def positions(idx):
        rank = np.empty(len(idx),np.int32)
        rank[idx] = np.arange(len(idx),dtype=np.int32)
        return rank[i]
    group = groups[positions(order)]
    result["R1__SeriesLen"] = lengths[group]
    last = np.maximum.reduceat(e[order],begin)[group]
    availability["R1__SeriesLen"] = np.where(last>e[i],"later","no_later_in_run")
    del lengths, groups, group, last, begin
    orders = dict(s5=order,s0=np.arange(len(ids)),s1=np.lexsort((ids,s)),s2=np.lexsort((ids,e,s)),
                  station=np.lexsort((ids,raw.first_time.to_numpy(float).round(2),raw.first_col)),
                  end=np.lexsort((ids,e)),total=np.lexsort((ids,d)),rep=np.lexsort((ids,raw.rep_start)))
    for key,idx in orders.items():
        pos = positions(idx)+1
        valid = pos<len(ids)
        j = idx[pos.clip(max=len(ids)-1)]
        for name,kind in [("R2__station_next","station"),("R3__start_next","s1"),
                          ("R3__end_next","end"),("R3__total_next","total"),("R5__min_Id_next","rep")]:
            if key==kind:
                _,v = competition_neighbors(ids,idx,i,boundary=9999999 if name.startswith("R3") else 0)
                put(name,v,j)
        if key=="s5":
            for label,arr in [("start",s),("stop",e)]:
                _,v = competition_neighbors(arr,idx,i,boundary=np.nan,reverse=True)
                put("R4__"+label+"1_next",v,j)
        for name in names:
            if "__"+key+"_next_" not in name:
                continue
            suffix = name.split("_next_")[1]
            if name.startswith("R3sort2"):
                arr = dict(Start=s,End=e,Duration=d,Id=ids)[suffix.removesuffix("Diff")]
                v = np.trunc(arr[i]-arr[j] if suffix.endswith("Diff") else arr[j])
            else:
                arr = raw[suffix.removesuffix("_diff")].to_numpy(np.float32)
                v = arr[i]-arr[j] if suffix.endswith("_diff") else arr[j]
            put(name,np.where(valid,v,np.nan),j)
    del raw, orders
    # Legacy History uses a restricted telemetry population, unlike the new stream.
    old = train.split.isin(["fit","validation"])
    later = train.start>train.end[old].max()
    stream = pd.concat([train[train.split==k] for k in ("fit","validation")]+[train[later]])
    assert old.sum()==924335 and later.sum()==237348 and stream.Id.is_unique
    at = pd.Index(stream.Id).get_indexer(target.Id)
    assert (at>=0).all()
    ticks = np.rint(stream.end.to_numpy()*100)
    for c in SENSORS[:3]:
        v = np.rint(stream[c].to_numpy()*1e6)/1e6
        for w,stats in zip([1,5],sensor_history(ticks,v,np.ones(len(v),bool),[100,500],5)):
            name = f"hist__{c}__mean_w{w}"
            if name in names:
                result[name] = stats[1][at]
    result["fe__date__L3_S33__start_since_product_first"] = train.s33.to_numpy()[i]-s[i]
    assert set(result)==set(names)
    return pd.DataFrame(result,index=target.Id,columns=names,dtype=np.float32),pd.DataFrame(availability,index=target.Id)


def duplicates(x,meta):
    z = x.copy()
    z[z==0] = 0.
    z[z.isna()] = np.float32(np.nan)
    hashes = pd.util.hash_pandas_object(z,index=False)
    pairs = []
    for a,b in combinations(["fit","validation","holdout"],2):
        left,right = [hashes.loc[meta.Id[meta.split==p]] for p in (a,b)]
        common = set(left)&set(right)
        equal = 0
        for h in common:
            for u in left.index[left==h]:
                for v in right.index[right==h]:
                    equal += int(np.array_equal(x.loc[u],x.loc[v],equal_nan=True))
        pairs.append(dict(part1=a,part2=b,shared_hashes=len(common),equal_pairs=equal))
    print(pairs)
    pd.DataFrame(pairs).to_csv(OUT/"duplicates.csv",index=False)


def score(y,p):
    pred = p>=.5
    tn,fp,fn,tp = metrics.confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=metrics.precision_score(y,pred),
                recall=metrics.recall_score(y,pred),f1=metrics.f1_score(y,pred),
                mcc=metrics.matthews_corrcoef(y,pred),accuracy=metrics.accuracy_score(y,pred),
                balanced_accuracy=metrics.balanced_accuracy_score(y,pred),
                auc=metrics.roc_auc_score(y,p),ap=metrics.average_precision_score(y,p))


def main():
    train = pd.read_parquet(CACHE/"train.parquet")
    meta = sample(train)
    member = CACHE/"membership.parquet"
    pd.testing.assert_frame_equal(meta[["Id","split"]],pd.read_parquet(member))
    if sha(member)!=json.loads((HIST/"source.json").read_text())["hashes"]["membership"]:
        raise ValueError("Check membership IDs, schema and writer version before replay")
    print("Membership byte match",True)
    assert meta.Id.is_unique and len(meta)==13534
    model = locked()
    x,availability = reconstruct(train.drop(columns="Response"),meta[["Id"]],model.feature_name())
    duplicates(x,meta)
    rank = pd.read_csv(HIST/"competition_fixed/competition_ranking.csv").set_index("feature").loc[x.columns]
    fit = x.iloc[:10182].astype(float)
    np.testing.assert_array_equal(fit.count(),rank.sample_observed)
    np.testing.assert_allclose(fit.var(ddof=0),rank.sample_variance,rtol=1e-5,atol=1e-12)
    print("Fit coverage and variance matched for all 30 columns")
    x.to_parquet(CACHE/"final30.parquet")
    availability.loc[meta.Id[meta.split!="holdout"]].to_parquet(CACHE/"availability.parquet")
    report = []
    for part in ("validation","holdout"):
        q = meta.loc[meta.split==part].copy()
        p = model.predict(x.loc[q.Id],validate_features=True,num_threads=3)
        m = score(q.Response,p)
        print(part,m)
        if part=="validation":
            saved = pd.read_csv(FIXED/"model_comparison.csv").query("model==@KEY and cohort=='all'").iloc[0]
        else:
            saved = pd.read_csv(TEST/"test_metrics.csv").iloc[0]
        report.append(dict(split=part,n=len(q),threshold=.5,**m))
        for name,val in m.items():
            if name in saved:
                np.testing.assert_allclose(val,saved[name],rtol=0,atol=1e-12,err_msg=name)
        q.assign(probability=p,prediction=(p>=.5).astype(int)).to_parquet(CACHE/(part+"_predictions.parquet"),index=False)
    pd.DataFrame(report).to_csv(OUT/"replay.csv",index=False)


if __name__=="__main__":
    main()
