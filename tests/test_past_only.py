"""Mechanism tests on generated inputs and, when available, actual Bosch Train."""
from collections import Counter, deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from past_only import INPUT, ROUTE, SENSORS, transform
from stage3_source import CACHE, sample


@pytest.fixture(scope="module",params=["synthetic","bosch"])
def rows(request):
    if request.param=="bosch":
        path = CACHE/"train.parquet"
        if not path.exists():
            pytest.skip("Bosch cache missing. Run src/stage3_source.py")
        source = pd.read_parquet(path,columns=INPUT+["Response","split"])
        # Dense complete intervals, including boundary-crossers and ties.
        t = source.end
        return source.loc[(t<=10)|t.between(1040,1050)|t.between(1400,1410)].copy()
    rng = np.random.default_rng(9)
    end = np.repeat(np.arange(180)/50,3)
    n = len(end)
    data = pd.DataFrame(dict(Id=rng.permutation(n),start=(end*5).astype(int)/5,
                             end=end,s33=end,Response=np.arange(n)%5==0,
                             split=np.repeat(["fit","validation","holdout"],n//3)))
    data["Response"] = data.Response.astype(int)
    for c in SENSORS:
        data[c] = rng.normal(size=n).round(5)
        data.loc[rng.random(n)<.15,c] = np.nan
    return data


def same(a,b):
    pd.testing.assert_frame_equal(a.sort_index(),b.sort_index(),check_exact=True)


def test_mutate_future(rows):
    changed = rows.copy()
    after = rows.end>rows.end.median()
    changed.loc[after,["start","end","s33"]] += 100
    changed.loc[after,SENSORS] = 1234.
    changed.loc[after,"Id"] += 10000000
    changed.loc[after,"Response"] = 1-rows.loc[after,"Response"]
    ids = rows.Id[~after]
    same(transform(rows).loc[ids],transform(changed).loc[ids])


def test_append_future(rows):
    early = rows[rows.end<=rows.end.median()]
    same(transform(early),transform(rows).loc[early.Id])


def test_flip_evaluation_labels(rows):
    altered = rows.copy()
    mask = altered.split.isin(["validation","holdout"])
    altered.loc[mask,"Response"] = 1-altered.Response[mask]
    same(transform(rows),transform(altered))


def test_fit_is_fixed(rows):
    # There is no fit-dependent scaler, vocabulary, imputation or selection.
    cut = rows.end[rows.split=="fit"].max()
    changed = rows.copy()
    changed.loc[rows.end>cut,SENSORS+["s33"]] = np.nan
    ids = rows.Id[rows.split=="fit"]
    same(transform(rows).loc[ids],transform(changed).loc[ids])
    same(transform(rows).loc[ids],transform(rows[rows.end<=cut]).loc[ids])


def test_rus_only_projects(rows):
    assert set(rows.split)>={"fit","validation","holdout"}
    a,b = (transform(rows).loc[sample(rows,k).Id] for k in [42,73])
    common = a.index.intersection(b.index)
    assert 0<len(common)<len(a)
    same(a.loc[common],b.loc[common])


def test_unfinished_excluded(rows):
    # Products that have already started but are still in progress cannot contribute.
    cut = rows.end.value_counts().idxmax()
    unfinished = (rows.start<=cut)&(rows.end>cut)
    if not unfinished.any():
        cut = rows.end.min()
        unfinished = (rows.start<=cut)&(rows.end>cut)
    assert unfinished.any()
    ids = rows.Id[rows.end==cut]
    same(transform(rows).loc[ids],transform(rows[~unfinished]).loc[ids])


def test_simultaneous(rows):
    t = rows.end.value_counts().idxmax()
    ids = rows.Id[rows.end==t]
    assert len(ids)>1
    changed = rows.copy()
    others = rows.Id.isin(ids.iloc[1:])
    changed.loc[others,SENSORS] = 999
    changed.loc[others,"s33"] = np.nan
    changed.loc[others,"start"] = t
    same(transform(rows).loc[[ids.iloc[0]]],transform(changed).loc[[ids.iloc[0]]])
    same(transform(rows),transform(rows.sample(frac=1,random_state=77)))


def replay(rows):
    """Independent sequential oracle. Emit a complete tick before committing it."""
    windows = {(c,w):deque() for c in [*SENSORS,"duration"] for w in [100]}
    windows[SENSORS[1],500] = deque()
    sums = Counter()
    starts = Counter()
    last = None
    output = {}
    for end,block in rows.sort_values("end").groupby("end",sort=False):
        t = round(end*100)
        for key,q in windows.items():
            while q and q[0][0]<t-key[1]:
                sums[key] -= q.popleft()[1]
        pending = []
        for r in block.itertuples():
            s = round(r.start*100)
            seen = pd.notna(r.s33)
            result = {ROUTE:r.s33-r.start,"past__completed_same_start":starts[s],
                      "past__S33_completion_gap":(t-last)/100 if seen and last is not None else np.nan}
            events = {}
            for key,q in windows.items():
                c,w = key
                v = (t-s) if c=="duration" else getattr(r,c)*1e6
                scale = 100 if c=="duration" else 1e6
                if np.isfinite(v):
                    events[key] = round(v)
                mu = sums[key]/len(q) if len(q)>=5 and key in events else np.nan
                if w==100:
                    result[f"past__{c}__delta_w1" if c!="duration" else "past__duration_delta_w1"] = (events.get(key,np.nan)-mu)/scale
                if c=="duration":
                    result["past__duration_mean_w1"] = mu/scale
                elif c in SENSORS[:3]:
                    result[f"hist__{c}__mean_w{w//100}"] = mu/scale
            pending.append((s,seen,events))
            output[r.Id] = result
        for s,seen,events in pending:
            starts[s] += 1
            if seen:
                last = t
            for key,v in events.items():
                windows[key].append((t,v))
                sums[key] += v
    return pd.DataFrame.from_dict(output,orient="index",dtype=np.float32).rename_axis("Id")


def test_replay(rows):
    x = transform(rows)
    oracle = replay(rows)
    assert set(x)==set(oracle) and len(x.columns)==17
    same(x,oracle[x.columns])


def test_missing_and_cold_start(rows):
    x = transform(rows)
    first = x.loc[rows.Id[rows.end==rows.end.min()]]
    assert first.drop(columns=[ROUTE,"past__completed_same_start"]).isna().all().all()
    assert first.past__completed_same_start.eq(0).all()
    absent = rows[SENSORS[0]].isna()
    assert absent.any() and x.loc[rows.Id[absent],"hist__L3_S33_F3857__mean_w1"].isna().all()
    assert x.loc[rows.Id[rows.s33.isna()],ROUTE].isna().all()


def test_left_boundary_and_minimum():
    r = pd.DataFrame(dict(Id=range(8),start=0.,end=[0,.1,.2,.3,.4,1.,1.,1.01],s33=np.nan))
    for c in SENSORS:
        r[c] = np.arange(8,dtype=float)
    x = transform(r)
    assert np.isnan(x.loc[4,"hist__L3_S33_F3857__mean_w1"])
    assert x.loc[5,"hist__L3_S33_F3857__mean_w1"]==2
    assert x.loc[7,"hist__L3_S33_F3857__mean_w1"]==3.5
    assert x[ROUTE].isna().all()


def test_full_bosch_prefix_and_sampling():
    """Compare actual exported features against recomputation without any later rows."""
    paths = [CACHE/name for name in ("train.parquet","past_natural.parquet","past_rus42.parquet")]
    if not all(p.exists() for p in paths):
        pytest.skip("Requires the complete Stage 3 Train projection and Past-only exports")
    rows = pd.read_parquet(paths[0],columns=INPUT+["split","Response"])
    natural = pd.read_parquet(paths[1])
    balanced = pd.read_parquet(paths[2])
    assert natural.shape==(1183165,17)
    assert set(natural.index)==set(rows.Id[rows.end.notna()])
    same(natural.loc[sample(rows).Id],balanced)
    # Include purged rows as context only after completion. Neither future
    # feature values nor an evaluation label is available to this prefix.
    cut = rows.end[rows.split=="fit"].max()
    prefix = rows.loc[rows.end<=cut,INPUT]
    same(natural.loc[prefix.Id],transform(prefix))
    # Strictly past full-stream rolling mean by tick for each of the four
    # retained histories, independently using pandas time-based rolling.
    stream = rows.set_index("Id").loc[natural.index]
    ticks = pd.to_timedelta(np.rint(stream.end.to_numpy()*100),unit="s")
    for c,w in [(SENSORS[0],1),(SENSORS[1],1),(SENSORS[2],1),(SENSORS[1],5)]:
        a = pd.Series(stream[c].to_numpy(),index=ticks)
        mean = a.rolling(f"{100*w}s",closed="left",min_periods=5).mean()
        # Some rolling backends include preceding ties. A single lookup per
        # timestamp explicitly broadcasts the first row's pre-group state.
        expected = mean[~mean.index.duplicated()].reindex(ticks).where(a.notna())
        np.testing.assert_allclose(natural[f"hist__{c}__mean_w{w}"],expected,
                                   atol=1e-7,rtol=1e-6,equal_nan=True)


def test_legacy_stream_explains_history_difference():
    if not all((CACHE/f).exists() for f in ("train.parquet","final30.parquet","membership.parquet")):
        pytest.skip("Requires Stage 3 source projection and Final replay")
    rows = pd.read_parquet(CACHE/"train.parquet",columns=INPUT+["split"])
    legacy = transform(rows[rows.split.isin(["fit","validation"])])
    original = pd.read_parquet(CACHE/"final30.parquet")
    members = pd.read_parquet(CACHE/"membership.parquet")
    ids = members.Id[members.split.isin(["fit","validation"])]
    cols = original.columns.intersection(legacy.columns)
    assert len(cols)==5
    np.testing.assert_allclose(legacy.loc[ids,cols],original.loc[ids,cols],rtol=0,atol=1e-7,equal_nan=True)

