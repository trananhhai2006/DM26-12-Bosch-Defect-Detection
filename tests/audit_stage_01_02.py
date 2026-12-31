"""Read-only audit. Run with python tests/audit_stage_01_02.py from repository root."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

prep = Path("results/data_preparation")
fixed = Path("results/modeling/competition_fixed")
test = fixed.parent / "competition_holdout"
history = prep / "v4_history_1_1/competition_fixed"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def functions(file, *names, **context):
    # Isolate pure functions from optional training imports and module entry points.
    path = Path("src") / (file + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    scope = dict(np=np, pd=pd, need=check, require=check, **context)
    exec(compile(tree, str(path), "exec"), scope)
    return SimpleNamespace(**{k: scope[k] for k in names})


def population():
    ds = functions("data_splitting", "sample_good")
    folder = prep / "data_splitting"
    manifest = pd.read_csv(folder / "01_split_manifest.csv").set_index("Id", verify_integrity=True)
    labels = pd.read_csv(next(Path("results/data_understanding").glob("*/missing_per_product.csv")),
                         usecols=["Id", "Response"]).set_index("Id", verify_integrity=True)
    check(set(labels.index) == set(manifest.index[manifest.source == "train"]), "train IDs")
    print("Unique IDs", len(manifest), "labels", len(labels))
    rng = np.random.default_rng(42)
    summary = pd.read_csv(prep / "balanced_1_1/balance_summary.csv").set_index("split")
    parts = []
    for split, row in summary.iterrows():
        ids = pd.read_csv(folder / "ids" / (split + ".csv")).Id
        expected = manifest.index[manifest.split == split]
        check(ids.is_unique and set(ids) == set(expected), split)
        y = labels.loc[ids, "Response"].to_numpy()
        keep = ds.sample_good(y, rng)
        check([len(y), len(keep), *np.bincount(y[keep])] ==
              [row.original_rows, row.balanced_rows, row.good, row.defect], split)
        parts.append(pd.Series(split, index=ids.iloc[keep]))
        print(split, len(ids), len(keep), np.bincount(y[keep]))
    check(pd.concat(parts).index.is_unique, "RUS overlap")
    active = manifest.split.map(dict(fit=0, validation=1, holdout=2)).dropna().sort_index()
    print("ID cohort reversals", (active.diff() < 0).sum())
    order = manifest.split.sort_index()
    following = order.shift(-1)
    for frame in [order, pd.concat(parts)]:
        fit = frame.index[frame == "fit"]
        later = following.loc[fit].isin(["validation","holdout"])
        print("Fit s5 next in later cohort", later.sum(), "of", len(fit),
              following.loc[fit].value_counts().to_dict(),
              "example IDs", later[later].index[:3].tolist())
    b = pd.read_csv(folder / "03_boundaries.csv")
    check((b.earlier_retained_last_max < b.cutoff_date).all(), "purge")
    w = pd.read_csv(history / "woe_fixed_audit.csv")
    check((w.max_end < w.min_start).all() and w.validation_labels_used.eq(0).all(), "WoE")
    print("WoE margins", (w.min_start - w.max_end).tolist())


def artifacts():
    key = "no_membership_top30"
    raw = (fixed / (key + ".txt")).read_bytes()
    info = json.loads((test / "00_summary.json").read_text())
    digest = lambda data: hashlib.sha256(data).hexdigest()
    print("SHA256 raw / LF", digest(raw), digest(raw.replace(b"\r\n", b"\n")))
    lf = raw.replace(b"\r\n",b"\n")
    body, footer, end = lf.rsplit(b"\n",2)
    mixed = b"\r\n".join([body, footer, end])
    print("SHA256 with CRLF around footer", digest(mixed))
    check(info["model_sha256"] in (digest(raw),digest(mixed)), "unexplained SHA mismatch")
    lines = raw.decode().splitlines()
    names = next(x for x in lines if x.startswith("feature_names=")).split("=")[1].split()
    check(sum(x.startswith("Tree=") for x in lines) == 140, "trees")
    check(len(names) == 30 and names == json.loads((fixed / "sets.json").read_text())[key], "names")
    quality = pd.read_csv(history / "feature_quality_audit.csv")
    print(quality.status.value_counts().to_dict())
    rank = pd.read_csv(history / "competition_ranking.csv", float_precision="round_trip")
    check(set(quality.feature[quality.status == "KEEP"]) == set(rank.feature), "quality")
    score = (.2*rank.weighted_mi_nats.rank(pct=True) + .3*rank.gain.rank(pct=True)
             + .2*rank.temporal_median_lift.fillna(1).rank(pct=True)
             + .1*rank.temporal_auc.fillna(.5).rank(pct=True)
             + .2*rank.outside_temporal_auc.fillna(.5).rank(pct=True))
    print("rank max error", abs(score-rank.score_improved).max())
    np.testing.assert_allclose(score, rank.score_improved, rtol=0, atol=1e-12)
    ordered = rank.assign(score=score).sort_values(["score","gain","column_index"],
                                                  ascending=[False,False,True])
    check([c for c in ordered.feature if c not in ("R1__SeriesTrainLen","R1__SeriesTestLen")][:30] == names, "ranking")
    gain = pd.read_csv(fixed / "gain.csv").query("model == @key").set_index("feature").gain
    totals = np.zeros(len(names))
    for line in lines:
        if line.startswith("split_feature="):
            indices = np.fromstring(line.split("=")[1], sep=" ", dtype=int)
        if line.startswith("split_gain="):
            np.add.at(totals, indices, np.fromstring(line.split("=")[1], sep=" "))
    np.testing.assert_allclose(totals,gain.loc[names],rtol=1e-5)
    print("gain share", gain.idxmax(), gain.max()/gain.sum(), "inter", gain[gain.index.str.startswith("R")].sum()/gain.sum())
    val = pd.read_csv(fixed / "model_comparison.csv").query("cohort == 'all'").set_index("model")
    check(val.min_pr.idxmax() == key and val.threshold.eq(.5).all(), "validation")
    print("trials", len(val))
    saved = pd.read_csv(test / "test_metrics.csv").iloc[0]
    for name in ["precision","recall","f1","mcc","auc","ap","tn","fp","fn","tp","threshold"]:
        np.testing.assert_allclose(saved[name], info[name], atol=1e-12, rtol=0)
    for row in [val.loc[key], saved]:
        a,b,c,d = map(float, [row.tn,row.fp,row.fn,row.tp])
        metrics = [d/(d+b),d/(d+c),2*d/(2*d+b+c),
                   (a*d-b*c)/np.sqrt((d+b)*(d+c)*(a+b)*(a+c)),(a+d)/(a+b+c+d)]
        np.testing.assert_allclose(metrics, [row.precision,row.recall,row.f1,row.mcc,row.accuracy], atol=1e-12, rtol=0)
        print("P R F1 MCC Acc", metrics)
    paths = [history/"clean_candidates.parquet", test/"test_features30.parquet", test/"test_predictions.parquet"]
    if all(p.exists() for p in paths):
        before, after, pred = [pd.read_parquet(p) for p in paths]
        check(after.Id.equals(pred.Id) and list(after.columns) == ["Id"]+names, "test alignment")
        combined = pd.concat([before, after], ignore_index=True)
        check(combined.Id.is_unique and len(before)==11606 and len(after)==1928, "IDs")
        x = combined[names].astype("float32")
        x = x.mask(x == 0, 0).fillna(np.float32(np.nan))
        hashes = pd.util.hash_pandas_object(x,index=False)
        for i,j in [(0,1),(0,2),(1,2)]:
            groups = [hashes[:10182], hashes[10182:11606], hashes[11606:]]
            print("shared vector hashes", i,j,len(set(groups[i]) & set(groups[j])))
        import lightgbm as lgb
        from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
        model = lgb.Booster(model_file=str(fixed/(key+".txt")))
        p = model.predict(x.iloc[11606:], validate_features=True)
        np.testing.assert_allclose(p,pred.probability,rtol=0,atol=1e-12)
        y = pd.read_parquet(prep/"balanced_1_1/datasets/holdout.parquet").set_index("Id").loc[after.Id,"Response"]
        np.testing.assert_array_equal(confusion_matrix(y,p>=.5),[[a,b],[c,d]])
        np.testing.assert_allclose([roc_auc_score(y,p),average_precision_score(y,p)],[saved.auc,saved.ap])
    else:
        print("BLOCKED vectors/replay", [p.name for p in paths if not p.exists()])


def probes():
    af = functions("advanced_feature_engineering", "competition_neighbors", "bosch_series",
                   "sensor_history", "reference_sort_views", bm=SimpleNamespace(need=check),
                   R3_SENSORS=["L3_S33_F3857"])
    ids = np.array([1,2,3])
    def neighbor(t, selected):
        return list(af.competition_neighbors(ids,np.lexsort((ids,t)),selected,boundary=9999999))[1]
    t = np.array([1.,2.,3.])
    check(neighbor(t,[0])[0] == -1 and neighbor([1.,4.,3.],[0])[0] == -2, "future start")
    check(neighbor(t,[0,2])[0] == neighbor(t,[0])[0], "projection")
    check(af.bosch_series(ids,np.array([1.,1.,2.]))[1][0] == 2, "ties")
    check(af.bosch_series(ids,t)[1][0] == 1, "series")
    def sort_probe(value, label):
        frames = {}
        dates = pd.DataFrame(dict(Id=ids,start=t,end=[2.,5.5,7.]))
        def read(path, **kwargs):
            return dates if path.name.startswith("train") else dates.iloc[:0]
        def numeric(path, usecols, **kwargs):
            df = pd.DataFrame(dict(Id=ids,L3_S33_F3857=[10.,value,4.],Response=[0,label,1]))
            return [df[usecols] if path.name.startswith("train") else df[usecols].iloc[:0]]
        def save(df,path,**kwargs):
            frames[path.stem] = df.copy()
        with patch.object(pd,"read_parquet",read), patch.object(pd,"read_csv",numeric), patch.object(pd.DataFrame,"to_parquet",save):
            af.reference_sort_views(Path("."),Path("."),dates.iloc[:1])
        return frames
    original = sort_probe(3,0)
    for k,frame in sort_probe(3,1).items():
        pd.testing.assert_frame_equal(original[k],frame)
    col = "s5_next_L3_S33_F3857_diff"
    check(original["R3neighbor5"][col][0]==7 and sort_probe(9,0)["R3neighbor5"][col][0]==1, "future sensor")
    check(original["R3sort2"].s5_next_EndDiff[0]==-3, "truncate")
    print("R3 -1 -> -2, series 2 -> 1, sensor 7 -> 1, Response invariant")
    times = np.array([0,10,20,30,40,100,100,110.])
    def means(v):
        return [s[1][5] for s in af.sensor_history(times,np.array(v,float),np.ones(8,bool),[100,500],5)]
    check(means(range(1,9)) == means([1,2,3,4,5,6,99,100]) == [3,3], "history")
    check(np.isnan(means([np.nan,2,3,4,5,6,7,8])).all(), "min count")
    fe = functions("feature_engineering","date_block","row_station_stats","stack",FOCUS_DATE={},FOCUS=[])
    stations = ["L0_S0","L3_S33"]
    info = dict(stations=stations,date=[],date_groups={stations[0]:[0],stations[1]:[1]}, lines=["L0","L3"])
    cols,values,*_ = fe.date_block(np.array([[1.,4.],[7.,np.nan]]),info)
    np.testing.assert_equal(values[:,cols.index("fe__date__L3_S33__start_since_product_first")],[3.,np.nan])
    def te(y):
        ce = functions("categorical_encoding","fit_te","te_maps",
                       get_fit_time_labels=lambda *_:(t,t,np.array(y)))
        args = SimpleNamespace(te_folds=2,te_min_history=2,te_alpha=1)
        return ce.fit_te({"split":{"purge_margin_date_units":0}},args,np.zeros((4,1),int),[2])["fold_maps"][1][0]
    t = np.arange(4)
    np.testing.assert_equal(te([0,1,0,0]), te([0,1,1,1]))
    print("History [3,3], Route [3,NaN], forward TE invariant")


def selection_probe():
    # Stop at the first ranking routine. No LightGBM fit or file output.
    class Captured(Exception):
        pass

    n = 11606
    meta = pd.DataFrame(dict(Id=np.arange(n), split=np.where(np.arange(n)<10182,"fit","validation"),
                             Response=np.arange(n)%2, outside=False, start=np.arange(n), end=np.arange(n)))
    mock = SimpleNamespace(fixed_inputs=lambda root: SimpleNamespace(folder=root, meta=meta, cats=[]))
    def capture(x, y, *args):
        check(x.shape==(10182,2315) and (x==0).all(), "non-Fit data in ranking")
        np.testing.assert_array_equal(y,np.arange(10182)%2)
        raise Captured
    fs = functions("feature_selection","rank_competition_fixed",rank_univariate=capture)
    def read(*args):
        values = np.zeros((n,2315),dtype=np.int8)
        values[10182:] = 99
        return pd.DataFrame(values,columns=[str(i) for i in range(2315)]).assign(Id=meta.Id)
    meta.loc[10182:,"Response"] = 99
    with patch.dict("sys.modules", {"v4_modeling":mock}), patch.object(pd,"read_parquet",read):
        try:
            fs.rank_competition_fixed(Path("."))
        except Captured:
            print("Ranking input excludes Validation sentinels")
        else:
            raise AssertionError("ranking was not reached")


if __name__ == "__main__":
    probes()
    selection_probe()
    population()
    artifacts()
