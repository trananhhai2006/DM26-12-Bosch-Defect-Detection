"""Read-only acceptance checks. Never fit models or choose thresholds on Holdout."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from stage4 import OUT,LOCK,sha,threshold,read_lock,variants
from stage4_evaluate import load,budget
from stage4_ci import replicates
from course_data import COURSE


def test_validation_threshold_against_exhaustive_tied_scores():
    rng = np.random.default_rng(13)
    for _ in range(10):
        y = rng.integers(0,2,24)
        p = rng.integers(0,6,24)/5
        best = max((metrics.matthews_corrcoef(y,p>=t),metrics.recall_score(y,p>=t),t)
                   for t in np.unique(p))
        assert threshold(y,p)==best[2]


def test_lock_precedes_scoring_and_hashes():
    lock = read_lock()
    start,end = [json.loads((OUT/f"test_{k}.json").read_text()) for k in ["start","end"]]
    assert lock["utc"]<start["utc"]<end["utc"]
    assert start["lock"]==end["lock"]==sha(LOCK)
    assert len(lock["models"])==25
    spec = json.loads(Path("results/stage3/past_lock.json").read_text())
    groups = variants(spec["columns"])
    assert [len(c) for c in groups.values()]==[17,5,13,16,12]
    v = pd.read_csv(OUT/"validation.csv",float_precision="round_trip").query("rule=='val_mcc'").set_index("model")
    assert v.n.eq(234178).all()
    for key,m in lock["models"].items():
        assert sha(OUT/"models"/(key+".txt"))==m["sha256"]
        assert m["columns"]==groups[m["group"]]
        assert v.at[key,"threshold"]==m["threshold"]
    for seed in lock["seeds"]:
        assert len({m["fit_id_sha256"] for m in lock["models"].values() if m["seed"]==seed})==1
    assert len({m["fit_id_sha256"] for m in lock["models"].values()})==5


def test_scores_and_thresholds():
    lock,d = load()
    assert d.index.is_unique and len(d)==236634 and d.balanced.sum()==1928
    assert d.Response.sum()==d.loc[d.balanced,"Response"].sum()==964
    rows = pd.read_csv(OUT/"metrics.csv",float_precision="round_trip")
    assert len(rows)==102
    for r in rows.itertuples():
        assert r.threshold==(.5 if r.rule=="fixed" else lock["models"][r.model]["threshold"])
        part = d if r.protocol=="natural" else d[d.balanced]
        pred = part[r.model]>=r.threshold
        y = part.Response
        tp = int((pred & y.eq(1)).sum())
        assert (r.tp,r.fp,r.fn,r.tn)==(tp,pred.sum()-tp,y.sum()-tp,len(y)-pred.sum()-y.sum()+tp)
    assert not ((rows.group!="final") & (rows[["precision","recall","f1"]].min(axis=1)>=.7)).any()


def test_weighted_ranks_with_ties_and_one_class():
    y = np.array([0,1,0,1,1,0,0,0])
    p = np.array([.6,.6,.2,.2,.3,.3,.6,.4])
    b = np.repeat(np.arange(4),2)
    w = np.array([[1,1,1,1],[0,2,1,1],[1,0,3,0],[0,0,0,4]])
    tie = np.arange(8)[::-1]
    _,d = next(replicates(y,p,tie,b,w,[("fixed",.5)],[.5]))
    assert list(d.index)==[0,1,2]
    for i,row in d.iterrows():
        idx = np.repeat(np.arange(8),w[i,b])
        a,s = y[idx],p[idx]
        expected = [metrics.roc_auc_score(a,s),metrics.average_precision_score(a,s),
                    metrics.matthews_corrcoef(a,s>=.5)]
        np.testing.assert_allclose([row.auc,row.ap,row.mcc],expected)
        top = next(budget(a,s,tie[idx],[.5]))
        assert top["recall"]==row["recall@0.5"]


def test_ci_point_estimates_and_pairing():
    ci = pd.read_csv(OUT/"intervals.csv")
    assert ci.excluded.max()==0 and ci.blocks.eq(12).all()
    assert (ci.low<=ci.high).all()
    z = ci.query("comparison=='absolute'").pivot(index=["protocol","model","rule"],columns="statistic",values="estimate")
    stats = ["precision","recall","f1","mcc","accuracy","balanced_accuracy","auc","ap"]
    rows = pd.read_csv(OUT/"metrics.csv").set_index(["protocol","model","rule"])
    np.testing.assert_allclose(z.loc[rows.index,stats],rows[stats],atol=1e-12,rtol=0)
    for r in pd.read_csv(OUT/"budget.csv").itertuples():
        for metric in ["precision","recall"]:
            np.testing.assert_allclose(z.at[("natural",r.model,"fixed"),metric+"@"+str(r.budget)],getattr(r,metric))
    for r in ci.query("comparison!='absolute'").itertuples():
        ref = ("final","fixed") if r.comparison=="minus_final" else ("full_mean",r.rule)
        delta = z.at[(r.protocol,r.model,r.rule),r.statistic]-z.at[(r.protocol,*ref),r.statistic]
        assert abs(delta-r.estimate)<1e-12


def test_course_study():
    lock = json.loads((COURSE/"lock.json").read_text())
    end = json.loads((COURSE/"completed.json").read_text())
    assert lock["time"]<end["time"] and end["lock"]==sha(COURSE/"lock.json")
    assert end["scores"]==sha(COURSE/"scores.parquet")
    q = pd.read_csv(COURSE/"fields.csv")
    assert len(q)==428 and q.fit_missing_pct.max()<=95
    d = pd.read_parquet(COURSE/"scores.parquet")
    assert d.Response.equals(load()[1].Response)
    cases = pd.read_csv(COURSE/"cases.csv")
    assert len(cases)==cases.Id.nunique()==20
    np.testing.assert_array_equal(d.loc[cases.Id,"Response"],cases.Response)
    m = pd.read_csv(COURSE/"metrics.csv",float_precision="round_trip")
    for r in m.itertuples():
        assert r.threshold==lock["thresholds"][r.model]
        np.testing.assert_allclose(metrics.matthews_corrcoef(d.Response,d[r.model]>=r.threshold),r.mcc)
    budgets = pd.read_csv(COURSE/"budget.csv")
    assert len(budgets)==18
    for r in budgets.itertuples():
        order = np.lexsort((np.random.default_rng(2026).permutation(len(d)),-d[r.model]))
        assert r.k==int(r.budget*len(d)) and d.Response.iloc[order[:r.k]].sum()==r.hits

