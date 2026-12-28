"""Tests for the acceptance pipeline and shared sampling/temporal contracts."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import acceptance as ac
import advanced_feature_engineering as af
import v4_modeling as vm
import v5_modeling as v5


@pytest.fixture
def work_dir():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


def test_nominal_extremes_missing_unknown_and_zero():
    levels = {"c": [-2147483648., 0., 16777216., 16777217.]}
    frame = pd.DataFrame({"c": [np.nan, -1., *levels["c"]]})
    np.testing.assert_array_equal(ac.nominal(frame, levels).c, np.arange(6))


def test_raw_tokens(work_dir):
    raw = work_dir / "data/raw"
    raw.mkdir(parents=True)
    (raw/"train_categorical.csv").write_text("Id,c\n1,T0\n2,T-2147483648\n3,T16777217\n4,\n")
    rows = pd.DataFrame({"Id": [3, 2, 4, 1]})
    values = ac.matrix(work_dir, rows, modes=["categorical"])
    np.testing.assert_equal(values.c.to_numpy(), [16777217, -2147483648, np.nan, 0])
    with pytest.raises(ValueError):
        ac.matrix(work_dir, rows.assign(Id=[3, 2, 4, 7]), modes=["categorical"])


def test_holdout_replays_the_whole_stream(work_dir):
    rng = np.random.default_rng(42)
    info = {"active": {}}
    for part in ("fit", "validation", "holdout"):
        y = np.array([0]*49 + [1]*7)
        path = work_dir / (part+".parquet")
        info["active"][part] = path
        pd.DataFrame({"Response": y}).to_parquet(path)
        expected = np.sort(np.r_[rng.choice(49, 7, replace=False), np.arange(49, 56)])
    np.testing.assert_array_equal(vm.holdout_indices(info, y), expected)
    for bad in ([0, 1, 2], [1, 1, 0], [0, 0]):
        with pytest.raises(ValueError):
            ac.ds.sample_good(bad, rng)


def test_all_forecasts_retained_and_purged():
    original = pd.DataFrame(dict(start_date=np.repeat(np.arange(12), 2)))
    original["end_date"] = original.start_date + 1
    sample = original.iloc[[0, 1, 4, 6, 7, 11, 12, 18, 19, 21, 22]]
    blocks = vm.forecast_blocks(original, sample, 4, 0)
    np.testing.assert_array_equal(np.concatenate([q for _, q in blocks]), np.arange(3, len(sample)))
    for h, q in blocks:
        assert sample.end_date.iloc[h].max() < sample.start_date.iloc[q].min()
        assert not np.intersect1d(h, q).size


def test_real_weighted_and_balanced_arrow_training(work_dir):
    y = np.r_[np.zeros(180), np.ones(20)]
    x = pa.table({"x": np.arange(len(y), dtype=np.float32) % 7})
    params = vm.defaults("lightgbm", SimpleNamespace(seed=42, threads=1))
    params.update(min_data_in_leaf=5, bagging_fraction=1.)
    def fit(balance, weight):
        return vm.train_model("lightgbm", x, y, x, None, ["x"], [], params, weight,
                              3, 0, work_dir/"model.txt", balance=balance)[0].mean()
    assert fit(False, 1.) == pytest.approx(.1, abs=.01)
    assert fit(False, np.where(y, 9., 1.)) == pytest.approx(.5, abs=.01)
    assert fit(True, 9.) == pytest.approx(.5, abs=.04)
    with pytest.raises(ValueError):
        fit(False, np.ones(5))


def test_relative_dates_and_tied_stations():
    x = pd.DataFrame({"L0_S0_D0": [1.], "L0_S0_D1": [1.2], "L0_S1_D2": [1.],
                      "L0_S2_D3": [2.], "L1_S3_D4": [np.nan]})
    def build(shift):
        return ac.date_features(x+shift, np.array([1.+shift]), np.array([2.+shift]))
    a = build(0)
    pd.testing.assert_frame_equal(a, build(50))
    assert tuple(a.loc[0, ["ties", "duration", "stations", "span_L0_S0"]]) == (1, 100, 3, 20)


def test_graph_ties_and_no_validation_edges():
    t = pd.DataFrame(dict(edge=["L0_S0+L0_S1>L2_S2", "L2_S2>L3_S3", "L0_S1>L3_S3"],
                          reference=[2, 3, 0]))
    np.testing.assert_allclose(af.station_betweenness(t, 4), [0, 0, 1, 0])


def test_sequence_uses_actual_product_paths():
    paths = [np.array([1, 1, 2, -1]), np.array([-1, -1, 2, 3])]
    patterns = set.union(*(af.observed_patterns(p) for p in paths))
    assert patterns == {(3, 4), (4, 8)}
    assert (3, 4, 8) in af.observed_patterns(np.array([1, 1, 2, 3]))


def test_threshold_lock_and_specialist_exclusion():
    y = np.array([0, 1, 0, 1])
    s = np.array([.1, .7, .7, .9])
    frozen = ac.freeze(y, {"base": s, "specialist": y})
    assert frozen["winner"] == "base"
    t = frozen["points"]["base"]["threshold"]
    for labels in (y, 1-y):
        row = ac.performance(labels, s, t)
        assert row["tp"] + row["fp"] == 3
        assert row["tn"] + row["fn"] == 1


def test_mix_is_replayable():
    a = np.linspace(.1, .9, 120)
    scores = {"a": a, "b": 1-a}
    y = (a > .6).astype(int)
    params = v5.stack_fit(scores, y, list(scores), np.ones(len(y), bool))
    assert params["oof_rows"] == 120
    assert np.all(np.diff(v5.compose("stack", scores, {"stack": params}, None)) > 0)


def test_fixed_archive_requires_verified_features(work_dir):
    import feature_selection as fs
    path = work_dir/"list.json"
    assert fs.archived_columns(path, "missing") is None
    cols = ["c"+str(i) for i in range(700)]
    fs.put_json(path, {"top_700_ordinal":{"features":cols}})
    assert fs.archived_columns(path,fs.sha(path)) == cols
    with pytest.raises(ValueError, match="Unknown original"):
        fs.archived_columns(path,"bogus")
    fs.put_json(path, {"top_700_ordinal":{"features":["c"]*700}})
    with pytest.raises(ValueError, match="Broken original"):
        fs.archived_columns(path,fs.sha(path))


def test_fixed_history_strict_time():
    t = np.array([0,1,2,3,4,5,5,6])
    x = np.array([1.,2.,3.,4.,5.,900.,800.,700.])
    count,mean,_,_,_ = next(af.sensor_history(t,x,np.ones(len(t),bool),[5],5))
    assert count[5]==count[6]==5 and mean[5]==mean[6]==3
    assert np.isnan(mean[4])
    x[-1] = 1e6
    assert next(af.sensor_history(t,x,np.ones(len(t),bool),[5],5))[1][5]==3
    _,grouped,_ = af.grouped_history(t,np.ones(len(t)),[5],[1],[5])
    assert grouped[0][0]==5


def test_fixed_no_resampling(monkeypatch):
    def fail(*args):
        pytest.fail("Fixed training sampled rows")
    monkeypatch.setattr(v5,"sample_indices",fail)
    args = SimpleNamespace(threads=1,forest_negatives=1,forest_depth=4,trees=3)
    y = np.arange(200)%3==0
    x = np.arange(400).reshape(200,2)
    h = np.arange(155)
    _,reg = v5.train_new("extratrees",x,y,h,x[155:],["a","b"],[],args,42,fixed=True)
    assert reg["train_rows"]==155 and reg["train_defects"]==y[:155].sum()


@pytest.fixture(scope="module")
def fixed_run():
    root = Path(__file__).resolve().parents[1]
    v4 = root/"results/modeling"/vm.vf.REVIEW
    v5dir = v4.parent/"v5_history_1_1"
    if not (v5dir/"00_summary.json").exists():
        pytest.skip("Run V4/V5 --fixed-history before artifact checks")
    d = vm.fixed_inputs(root)
    assert vm.artifacts(v4)["feature_hash"]==d.params_hash
    vm.artifacts(v5dir)
    state = vm.bm.read_json(v5dir/"stack.json")
    assert state["v4_sha"]==vm.sha(v4/"00_summary.json")
    return d,v4,v5dir,state


def test_fixed_manifest_history(fixed_run):
    d,_,_,_ = fixed_run
    ids = pd.read_parquet(d.folder/"membership.parquet")
    assert ids.Id.is_unique and ids.groupby("split").size().to_dict()==dict(fit=10182,validation=1424,holdout=1928)
    assert list(ids.Id[:11606])==list(d.meta.Id)
    assert len(d.history)==318 and len(d.ranks["top700"])==700
    assert not {"Id","Response","split","start","end"} & set(d.frame)
    frozen = pd.read_parquet(d.folder/"history_fit-only.parquet")
    online = d.frame[d.history]
    np.testing.assert_allclose(frozen.iloc[:10182],online.iloc[:10182],equal_nan=True)
    assert not online.iloc[10182:].isna().all().any()
    missing = online.iloc[10182:].loc[d.meta.outside].isna().all()
    assert all("L3_S32" in c for c in missing.index[missing])


def test_fixed_graph_sequence_used(fixed_run):
    d,v4,_,_ = fixed_run
    gain = pd.read_csv(v4/"gain.csv")
    for trial in ("full","screened"):
        used = gain[(gain.model==trial)&(gain.gain>0)]
        assert {"graph","sequence","history"}<=set(used.group)
    assert vm.bm.read_json(d.folder/"mining.json")["warmup"]>0
    assert af.observed_patterns(np.array([0,0,2,3,-1]))=={(3,4),(4,8),(3,4,8)}


def test_fixed_completed_only(fixed_run):
    d,_,dest,state = fixed_run
    cols = state["completed_only"]["columns"]
    assert len(cols)==986 and cols[:700]==d.ranks["top700"]
    assert all("__product_started__" not in c and "__start__" not in c for c in cols[700:])
    valid = pd.read_parquet(dest/"validation.parquet")
    x = d.frame.iloc[10182:][cols].to_numpy(dtype=np.float32)
    score = vm.predict_model("lightgbm",dest/"completed_only.txt",x,cols,
                             [j for j,c in enumerate(cols) if c in d.cats],dict(num_threads=2))
    np.testing.assert_allclose(score,valid.completed_only)
    observed = pd.read_csv(dest/"metrics.csv")
    subset = observed[observed.model=="completed_only"].reset_index(drop=True)
    expected = vm.fixed_metrics(valid,dict(completed_only=score),dict(completed_only=len(cols)))
    pd.testing.assert_frame_equal(subset,expected,check_dtype=False,check_like=True)


def test_fixed_history_start_alignment(fixed_run):
    d,_,_,_ = fixed_run
    ref = vm.vf.active_telemetry(Path(__file__).resolve().parents[1])
    times = np.sort(ref.start.to_numpy())
    counts = np.searchsorted(times,d.meta.start)-np.searchsorted(times,d.meta.start-500)
    np.testing.assert_array_equal(d.frame["hist__product_started__count_w5"],counts)
    assert d.meta.end.iloc[:10182].max()<d.meta.start.iloc[10182:].min()


def test_fixed_folds_and_meta(fixed_run):
    d,_,dest,state = fixed_run
    fit = pd.read_parquet(dest/"oof.parquet")
    assert fit.Id.equals(d.meta.Id.iloc[:10182])
    warm,blocks = vm.vf.temporal_blocks(fit.start.to_numpy(),fit.end.to_numpy(),len(fit),4,0)
    assert np.array_equal(warm,np.flatnonzero(fit.fold==0))
    for i,(h,q) in enumerate(blocks,1):
        assert np.array_equal(q,np.flatnonzero(fit.fold==i))
        assert fit.end.iloc[h].max()<fit.start.iloc[q].min()
        detail = state["folds"][i-1]
        assert len(h)==detail["train"] and fit.outside.iloc[h].sum()==detail["outside"]
        assert len(set(detail["ranked700"]))==700
    assert (fit.meta_forward.notna()==(fit.fold>=2)).all()
    mask = fit.meta_forward.notna()
    cut = v5.operating_points(v5.scan_thresholds(fit.Response[mask],fit.meta_forward[mask]))["balanced"]
    assert state["oof_cut"]["value"]==cut["threshold"]
    for k,e in state["ensembles"].items():
        if e["type"]=="stack":
            m = (fit.fold>0)&(fit.outside if "outside" in k else True)
            ref = v5.stack_fit(fit,fit.Response.to_numpy(),e["members"],m.to_numpy())
            np.testing.assert_allclose(ref["coef"],e["coef"])


def test_fixed_replay_every_model(fixed_run):
    d,v4,dest,state = fixed_run
    val = pd.read_parquet(v4/"validation.parquet")
    for key,cols in vm.bm.read_json(v4/"sets.json").items():
        frame = d.frame
        nominal = d.cats
        if key=="acceptance160":
            frame = pd.read_parquet(d.folder/"prior160.parquet")
            nominal = d.source["prior_cat"]
        elif key=="fit_only":
            frame = pd.concat([d.frame[d.ranks["top700"]],pd.read_parquet(d.folder/"history_fit-only.parquet")],axis=1)
        ix = [i for i,c in enumerate(cols) if c in nominal]
        x = frame.iloc[10182:][cols].to_numpy(dtype=np.float32)
        score = vm.predict_model("lightgbm",v4/(key+".txt"),x,cols,ix,dict(num_threads=2))
        np.testing.assert_allclose(score,val[key])
    current = pd.read_parquet(dest/"validation.parquet")
    pred = dict(global_lgb=val.screened.to_numpy(),top700_history=val.top700_history.to_numpy())
    for key,reg in state["models"].items():
        ext = ".joblib" if reg["backend"]=="extratrees" else ".txt"
        x = d.frame.iloc[10182:][reg["columns"]].to_numpy(dtype=np.float32)
        pred[key] = v5.predict_new(reg,dest/(key+ext),x)
    cols = d.ranks["ranked700"]+d.history
    x = d.frame.iloc[10182:][cols].to_numpy(dtype=np.float32)
    pred["rank_history_lgb"] = vm.predict_model("lightgbm",dest/"rank_history_lgb.txt",x,cols,
                                   [j for j,c in enumerate(cols) if c in d.cats],dict(num_threads=2))
    for key in [*pred,*state["ensembles"]]:
        actual = v5.compose(key,pred,state["ensembles"],~val.outside.to_numpy())
        np.testing.assert_allclose(actual,current[key])


@pytest.mark.parametrize("index",[1,2])
def test_fixed_metrics_all_windows(fixed_run,index):
    from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,matthews_corrcoef
    folder = fixed_run[index]
    val = pd.read_parquet(folder/"validation.parquet")
    stats = pd.read_csv(folder/"metrics.csv",float_precision="round_trip")
    assert len(stats)==8*stats.model.nunique()
    for row in stats.itertuples():
        sub = val[val.start.between(row.start_min,row.start_max)]
        if row.cohort=="outside":
            sub = sub[sub.outside]
        assert len(sub)==row.n
        y = sub.Response
        p = sub[row.model.removesuffix("_oof")]
        label = p>=getattr(row,"threshold",.5)
        assert list(confusion_matrix(y,label).ravel())==[row.tn,row.fp,row.fn,row.tp]
        scores = precision_recall_fscore_support(y,label,average="binary",zero_division=0)[:3]
        np.testing.assert_allclose(scores,[row.precision,row.recall,row.f1])
        np.testing.assert_allclose([matthews_corrcoef(y,label),vm.roc_auc_score(y,p),vm.average_precision_score(y,p)],
                                   [row.mcc,row.auc,row.ap],atol=1e-12)

