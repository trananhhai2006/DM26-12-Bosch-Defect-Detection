"""Task 04 checks, using frozen evidence and no fitting."""
from pathlib import Path
import sys,json
from zipfile import ZipFile
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from t04_fit import OUT,LOCK,screen,fair_cut,SEEDS,sha
from t04_precision import exact_screen
from t04_evaluate import read,SCORE
from stage4 import threshold
from stage4_evaluate import load


def test_rebuild_and_rank():
    q=pd.read_csv(OUT/"precision_audit.csv")
    assert len(q)==2875 and q.match.all() and q.coverage_ok.all()
    assert q.decision.value_counts().to_dict()==dict(KEEP=2315,DUPLICATE=428,ALL_NAN=11,CONSTANT=121)
    r=pd.read_csv(OUT/"ranking_checks.csv",index_col=0)
    assert r.shape==(2315,22) and r.all().all()
    b=pd.read_csv(OUT.parent/"data_preparation/v4_history_1_1/competition_fixed/competition_ranking.csv")
    assert b.feature.equals(pd.read_csv(OUT/"ranking_rebuilt.csv").feature)
    assert pd.read_csv(OUT/"alignment30.csv").mismatch.sum()==0
    replay=pd.read_csv(OUT/"replay22.csv")
    assert len(replay)==22 and replay.match.all()
    assert pd.read_csv(OUT/"reproducibility.csv").match.all()


def test_filter_boundaries():
    x=pd.DataFrame(dict(a=[1.,2.,3.],b=[1.,2.,4.],c=[1.,1.,2.],d=[np.nan,np.nan,5.],e=[1.,2.00000001,3.]))
    assert screen(x.iloc[:2]).status.tolist()==["KEEP","DUPLICATE","CONSTANT","ALL_NAN","DUPLICATE"]
    assert exact_screen(x.iloc[:2]).decision.tolist()==["KEEP","DUPLICATE","CONSTANT","ALL_NAN","KEEP"]
    assert screen(x).status.tolist()[:4]==["KEEP"]*4


def test_lock_and_validation():
    lock=read()
    start=json.loads((OUT/"test_start.json").read_text())
    end=json.loads((OUT/"test_end.json").read_text())
    assert start["lock"]==sha(LOCK) and lock["utc"]<start["utc"]<end["utc"]
    assert sha(SCORE)==end["scores"]
    r=pd.read_csv(OUT/"rolling.csv")
    assert len(r)==18 and (r["last"]<r["first"]).all()
    obj=r.groupby("model")[["auc","balanced_min","ap"]].mean()@[.5,.4,.1]
    assert obj.idxmax()==lock["selected"]
    v=pd.read_parquet(OUT/"validation.parquet")
    for key,m in lock["models"].items():
        assert len(m["columns"])==99 and not set(m["columns"])&{"Id","split","Response","start","end"}
        for ext,label in [(".txt","sha256"),(".joblib","iso")]:
            assert sha(OUT/"models"/(key+ext))==m[label]
        assert m["cuts"]["val_mcc"]==threshold(v.Response.values,v[key].values)
        assert m["cuts"]["equal"]==fair_cut(v.Response.values,v[key].values)


def test_scores_and_budgets():
    _,old=load()
    new=pd.read_parquet(SCORE)
    assert old.Response.equals(new.Response)
    assert new.loc[new.outside,"Response"].sum()==842
    c=pd.read_parquet(OUT.parent/"course/scores.parquet")
    assert new.Response.equals(c.Response)
    frame=pd.concat([new,old.drop(columns=["end","Response"]),c.drop(columns="Response")],axis=1)
    table=pd.read_csv(OUT/"metrics.csv",float_precision="round_trip")
    budget=pd.read_csv(OUT/"budget.csv")
    assert len(table)==192 and len(budget)==102
    tie=np.random.default_rng(2026).permutation(len(frame))
    for protocol,mask in [("balanced",frame.balanced.values),("natural",np.ones(len(frame),bool))]:
        df=frame[mask]
        y=df.Response.values
        for row in table[table.protocol==protocol].itertuples():
            sub={"all":slice(None),"missing":df.outside.values,"present":~df.outside.values}[row.cohort]
            values=df[row.model].values[sub]>=row.threshold
            assert np.bincount(y[sub].astype(int)*2+values,minlength=4).tolist()==[row.tn,row.fp,row.fn,row.tp]
        for name,group in budget[budget.protocol==protocol].groupby("model"):
            order=np.lexsort((tie[mask],-df[name].values))
            hits=y[order].cumsum()
            for row in group.itertuples():
                assert row.k==int(row.budget*len(y)) and hits[row.k-1]==row.hits
                np.testing.assert_allclose([row.precision,row.recall],[row.hits/row.k,row.hits/964])


def test_intervals():
    a=pd.read_csv(OUT/"intervals.csv")
    assert len(a)==1288 and (a.low<=a.high).all() and a.blocks.eq(12).all()
    m=pd.read_csv(OUT/"metrics_summary.csv").query("cohort=='all' and group=='upgrade'")
    for row in m.itertuples():
        q=a.query("model=='upgrade_mean' and protocol==@row.protocol and rule==@row.rule and contrast=='absolute'")
        for metric in ["precision","recall","f1","auc","ap","mcc"]:
            assert np.isclose(q.set_index("metric").at[metric,"estimate"],getattr(row,metric+"_mean"))


def test_documents():
    from xml.etree import ElementTree as et
    for name in ["Bao_cao_DM26_12.docx","Thuyet_trinh_DM26_12.pptx"]:
        with ZipFile(OUT/name) as z:
            assert z.testzip() is None
            for k in z.namelist():
                if k.endswith(".xml"):et.fromstring(z.read(k))
            if name.endswith("pptx"):
                assert len([n for n in z.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")])==11
            else:
                root=et.fromstring(z.read("word/document.xml"))
                assert len(root.findall(".//{*}pageBreakBefore"))==18
                assert len(root.findall(".//{*}drawing"))==9


