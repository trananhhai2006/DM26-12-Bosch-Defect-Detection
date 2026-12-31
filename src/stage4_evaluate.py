"""Evaluate locked models on identical rows once. Reuse probabilities for all analyses."""
import numpy as np
import pandas as pd
import lightgbm as lgb

from stage4 import OUT, LOCK, CACHE, monitor, predict, report, ranking, read_lock, save, now, require, sha
from stage3_replay import locked, reconstruct
from data_splitting import sample_good

SCORES = OUT/"scores.parquet"


def budget(y,p,tie,budgets):
    order = np.lexsort((tie,-p))
    for fraction in budgets:
        k = int(np.floor(fraction*len(y)))
        tp = int(y[order[:k]].sum())
        yield dict(budget=fraction,k=k,hits=tp,precision=tp/k,recall=tp/y.sum(),lift=(tp/k)/y.mean())


def evaluate():
    lock = read_lock()
    require(not SCORES.exists(),"Use saved scores for analysis")
    log = []
    save("test_start.json",dict(lock=sha(LOCK),utc=now()))
    with monitor(log,"load_holdout"):
        raw = pd.read_parquet(CACHE/"train.parquet")
        test = raw[raw.split=="holdout"].set_index("Id",verify_integrity=True)
        fixed_ids = pd.read_parquet(CACHE/"membership.parquet").query("split=='holdout'").Id
        require(len(test)==236634 and len(fixed_ids)==1928 and fixed_ids.isin(test.index).all(),"Test IDs")
        past = pd.read_parquet(CACHE/"past_natural.parquet").loc[test.index]
    # Time feature generation independently on the frozen natural stream without writing to it.
    from past_only import transform,INPUT
    with monitor(log,"past_features",rows=len(raw)):
        measured = transform(raw[INPUT]).loc[test.index]
    pd.testing.assert_frame_equal(past,measured,check_exact=True)
    del measured
    baseline = locked()
    with monitor(log,"final_features",rows=len(test)):
        retro,_ = reconstruct(raw.drop(columns="Response"),test.reset_index()[["Id"]],baseline.feature_name())
    require(retro.index.equals(past.index),"Cross-model Id mismatch")
    old = pd.read_parquet(CACHE/"final30.parquet")
    pd.testing.assert_frame_equal(retro.loc[fixed_ids],old.loc[fixed_ids],check_exact=True)
    del raw,old
    scores = {"final":predict(baseline,retro,log,"final","test")}
    for key,m in lock["models"].items():
        path = OUT/"models"/(key+".txt")
        require(sha(path)==m["sha256"],"Model hash mismatch")
        booster = lgb.Booster(model_str=path.read_text(encoding="utf8"))
        scores[key] = predict(booster,past[m["columns"]],log,key,"test")
        print("Scored",key,flush=True)
    frame = pd.DataFrame(scores,index=test.index)
    require(np.isfinite(frame).all().all(),"Nonfinite scores")
    replay = pd.read_parquet(CACHE/"holdout_predictions.parquet").set_index("Id")
    np.testing.assert_allclose(frame.loc[fixed_ids,"final"],replay.loc[fixed_ids,"probability"],rtol=0,atol=1e-12)
    frame["balanced"] = frame.index.isin(fixed_ids)
    frame["end"] = test.end
    frame["Response"] = test.Response
    frame.to_parquet(SCORES)
    pd.DataFrame(log).to_csv(OUT/"test_cost.csv",index=False)
    save("test_end.json",dict(utc=now(),scores_sha256=sha(SCORES),lock=sha(LOCK)))


def rules(lock,key):
    if key=="final":
        return [("fixed",lock["final_threshold"])]
    return [("fixed",.5),("val_mcc",lock["models"][key]["threshold"])]


def load():
    import json
    state = json.loads((OUT/"test_end.json").read_text())
    require(state["scores_sha256"]==sha(SCORES) and state["lock"]==sha(LOCK),"Scores/lock mismatch")
    return read_lock(),pd.read_parquet(SCORES)


def summarize():
    lock,frame = load()
    metrics,top,sens = [],[],[]
    y = frame.Response.to_numpy()
    tie = np.random.default_rng(lock["tie_seed"]).permutation(len(y))
    for key in ["final",*lock["models"]]:
        m = lock["models"].get(key,dict(group="final",seed=42))
        iden = dict(model=key,group=m["group"],seed=m["seed"])
        p = frame[key].to_numpy()
        for row in budget(y,p,tie,lock["budgets"]):
            top.append(dict(**iden,**row))
        for protocol,idx in [("natural",np.arange(len(y))),("balanced",np.flatnonzero(frame.balanced))]:
            rank = ranking(y[idx],p[idx])
            for rule,t in rules(lock,key):
                metrics.append(dict(**iden,protocol=protocol,rule=rule,threshold=t,
                                    **report(y[idx],p[idx],t),**rank))
        for seed in lock["seeds"]:
            idx = sample_good(y,np.random.default_rng(10000+seed))
            rank = ranking(y[idx],p[idx])
            for rule,t in rules(lock,key):
                sens.append(dict(**iden,negative_seed=10000+seed,rule=rule,threshold=t,
                                 **report(y[idx],p[idx],t),**rank))
    for name,rows,keys,cols in [
        ("metrics",metrics,["group","protocol","rule"],["precision","recall","f1","mcc","auc","ap","accuracy","balanced_accuracy"]),
        ("budget",top,["group","budget"],["hits","precision","recall","lift"]),
        ("sensitivity",sens,["model","rule"],["precision","recall","f1","mcc","auc","ap"])]:
        df = pd.DataFrame(rows)
        df.to_csv(OUT/(name+".csv"),index=False)
        grouped = df.groupby(keys)[cols].agg(["mean","std"])
        grouped.columns = ["_".join(c) for c in grouped.columns]
        grouped.to_csv(OUT/(name+"_summary.csv"))


if __name__=="__main__":
    evaluate()
    summarize()

