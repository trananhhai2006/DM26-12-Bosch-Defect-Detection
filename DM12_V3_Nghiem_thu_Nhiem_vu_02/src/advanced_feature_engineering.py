# -*- coding: utf-8 -*-
"""Bosch V3: strictly past cross-product context + controlled model ablation.

Requires the existing src/baseline_modeling.py and frozen model_ready_dataset /
data_splitting outputs. Default: build history on Fit + earlier unlabeled
Validation telemetry, then train LightGBM baseline/context/full with identical
parameters, full natural rows, and no resampling. No Holdout/Test model matrices
or labels are opened. Raw train_date.csv is streamed; rows outside the active ID
sets are discarded before any feature computation.

Historical availability is an assumption: 'completed' means last recorded Date
ONLY, not actual completion, measurement availability or label availability.
No Response-derived history, future neighbors, Id differences, or raw absolute
timestamps as predictors. Source data are retrospective, not deployment-ready.
"""
import argparse
import gc
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import baseline_modeling as bm
except ImportError as exc:
    raise SystemExit("Keep baseline_modeling.py in the same src directory.") from exc

STAGE = "advanced_feature_engineering"
VERSION = 2
FOCUS = ("L1_S24", "L1_S25", "L3_S29", "L3_S30", "L3_S32", "L3_S33", "L3_S38")
PREFERRED_SENSORS = ("L3_S32_F3850", "L1_S24_F1723", "L1_S24_F1604",
                     "L1_S24_F1844", "L1_S24_F1846", "L1_S24_F1632",
                     "L1_S24_F1695", "L3_S29_F3407", "L3_S30_F3704",
                     "L3_S33_F3859", "L3_S33_F3865", "L3_S38_F3956")
CAT_FOCUS = ("L3_S32_F3854", "L3_S32_F3851", "L1_S24_F1585")
need, log, sha, js, put_json, csv = bm.need, bm.log, bm.sha, bm.read_json, bm.put_json, bm.csv
DATE_RE = re.compile(r"(L\d+_S\d+)_D\d+")
SENSOR_RE = re.compile(r"(L\d+_S\d+)_F\d+")
SECTIONS = ("baseline", "context", "full")
FAMILY_SENSOR = "sensor_history"
FAMILY_CAT = "category_history"


def fingerprint(path):
    st = path.stat()
    return [str(path.resolve()), st.st_size, st.st_mtime_ns]


def verify_split(info, split, raw_date):
    p = split / "00_summary.json"
    s = js(p)
    need(s["status"] == "DONE" and s["checks_failed"] == 0, "Data splitting is not DONE")
    config = info["summary"]["configuration"]
    # model_ready_dataset stores the path-keyed lineage emitted by
    # categorical_encoding.read_inputs, not the temporary logical-name map.
    lineage = config["upstream_file_hashes"]
    recorded = lineage.get(str(p.resolve()))
    legacy = lineage.get("split_summary_sha256")
    need(recorded is not None or legacy is not None,
         "Split summary hash is absent from model-ready lineage: " + str(p.resolve()))
    actual = sha(p)
    need(all(h == actual for h in (recorded, legacy) if h is not None),
         "Model-ready dataset belongs to a different split snapshot")
    sig = fingerprint(raw_date)
    need(sig == s["configuration"]["source_fingerprints"]["train_date"]
         == config["source_fingerprints"]["train_date"], "Raw train Date fingerprint changed")
    mp = split / "06_output_manifest.csv"
    need(sha(mp) == s["output_manifest_sha256"], "Split manifest hash mismatch")
    tracked_manifest = lineage.get(str(mp.resolve()))
    need(tracked_manifest is None or tracked_manifest == sha(mp),
         "Split output manifest differs from model-ready lineage")
    m = pd.read_csv(mp, dtype={"relative_path": str, "sha256": str})
    need(m.relative_path.is_unique, "Duplicate split manifest entries")
    m = m.set_index("relative_path")
    targets = {}
    hashes = {str(p): sha(p), str(mp): sha(mp)}
    for g in bm.ACTIVE:
        path = bm.verified(split, m, f"ids/{g}.csv")
        v = pd.read_csv(path, dtype={"Id": "int64"})
        need(list(v.columns) == ["Id"] and v.Id.is_unique and
             len(v) == s["split_rows"][g] == info["schema"]["split_rows"][g],
             "Frozen ID count mismatch: " + g)
        targets[g] = np.sort(v.Id.to_numpy())
        need(s["split_defects"][g] == info["schema"]["split_defects"][g],
             "Frozen defect count mismatch: " + g)
        hashes[str(path)] = sha(path)
    return s, sig, targets, hashes


def station_key(st):
    return tuple(map(int, re.findall(r"\d+", st)))


def scan_dates(path, ids, split_summary, fit_n, chunk):
    """Only retain active products. Float64 raw Date for exact tie comparisons."""
    header = list(pd.read_csv(path, nrows=0).columns)
    date_cols = [c for c in header if c != "Id"]
    need(header.count("Id") == 1 and date_cols and all(DATE_RE.fullmatch(c) for c in date_cols),
         "Unexpected raw Date header")
    stations = sorted({DATE_RE.fullmatch(c).group(1) for c in date_cols}, key=station_key)
    need(len(stations) <= 127, "Too many stations for exact route key")
    by = {st: [i for i, c in enumerate(date_cols) if DATE_RE.fullmatch(c).group(1) == st]
          for st in stations}
    focus = [st for st in FOCUS if st in by]
    n = len(ids)
    ix = pd.Index(ids)
    seen = np.zeros(n, bool)
    start = np.empty(n, np.float64)
    end = np.empty(n, np.float64)
    st_start = {st: np.full(n, np.nan) for st in focus}
    st_end = {st: np.full(n, np.nan) for st in focus}
    route = np.zeros((n, len(stations)), np.uint8)
    total = 0
    log("Streaming raw train_date.csv; discard non-Fit/Validation rows before statistics")
    for i, df in enumerate(pd.read_csv(path, usecols=["Id", *date_cols],
                              dtype={"Id": "int64", **dict.fromkeys(date_cols, "float64")},
                              chunksize=chunk), 1):
        total += len(df)
        pos = ix.get_indexer(df.Id.to_numpy())
        use = pos >= 0
        if use.any():
            k = pos[use]
            need(len(np.unique(k)) == len(k) and not seen[k].any(), "Repeated active Date Id")
            x = df.loc[use, date_cols].to_numpy(np.float64, copy=False)
            need(not np.isinf(x).any(), "Infinity in active raw Date")
            firsts = np.full((len(k), len(stations)), np.inf)
            lasts = np.full_like(firsts, -np.inf)
            for j, st in enumerate(stations):
                a = x[:, by[st]]
                valid = np.isfinite(a)
                firsts[:, j] = np.min(a, axis=1, where=valid, initial=np.inf)
                lasts[:, j] = np.max(a, axis=1, where=valid, initial=-np.inf)
                if st in st_start:
                    st_start[st][k] = np.where(np.isfinite(firsts[:, j]), firsts[:, j], np.nan)
                    st_end[st][k] = np.where(np.isfinite(lasts[:, j]), lasts[:, j], np.nan)
            start[k] = firsts.min(axis=1)
            end[k] = lasts.max(axis=1)
            # Exact ordered station keys, encoding simultaneous starts as tied.
            order = np.argsort(firsts, axis=1, kind="stable")
            t = np.take_along_axis(firsts, order, axis=1)
            ok = np.isfinite(t)
            tied = np.zeros_like(ok)
            tied[:, 1:] = ok[:, 1:] & ok[:, :-1] & (t[:, 1:] == t[:, :-1])
            route[k] = np.where(ok, order + 1 + 128 * tied, 0).astype(np.uint8)
            seen[k] = True
            del x, firsts, lasts, order, t, ok, tied
        if i == 1 or i % 30 == 0:
            log(f"Date scan: {total:,} raw rows, {seen.sum():,}/{n:,} active")
    need(total == split_summary["train_rows"] and seen.all(), "Date scan row/ID accounting failed")
    need(np.isfinite(start).all() and np.isfinite(end).all() and (end >= start).all(),
         "Active products must have finite ordered Date bounds")
    a, b = split_summary["fit_validation_cutoff"], split_summary["validation_holdout_cutoff"]
    margin = split_summary["purge_margin_date_units"]
    need((start[:fit_n] < a).all() and (end[:fit_n] < a - margin).all() and
         ((start[fit_n:] >= a) & (start[fit_n:] < b)).all() and (end[fit_n:] < b-margin).all()
         and end[:fit_n].max() < start[fit_n:].min(), "Date boundaries contradict frozen purged split")
    for st in focus:
        x, y = st_start[st], st_end[st]
        q = np.isfinite(x)
        need(np.array_equal(q, np.isfinite(y)) and
             ((start[q] <= x[q]) & (x[q] <= y[q]) & (y[q] <= end[q])).all(),
             "Invalid station Date bounds: " + st)
    # IDs for exact equality groups, never exposed as model predictors. The
    # assigned integer itself is arbitrary; adding future routes cannot change
    # whether two existing route keys are equal.
    key = np.ascontiguousarray(route).view(np.dtype((np.void, route.shape[1]))).ravel()
    _, codes = np.unique(key, return_inverse=True)
    codes = codes.reshape(-1).astype(np.int64)
    return dict(start=start, end=end, st_start=st_start, st_end=st_end,
                route=codes, stations=stations, focus=focus,
                raw_rows_scanned=total, date_columns=len(date_cols))


def plain_index(ref_time):
    return np.sort(np.asarray(ref_time, np.float64))


def plain_counts(sorted_time, query, windows):
    """[query-window, query), excluding all events tied at query."""
    q = np.asarray(query, np.float64)
    valid = np.isfinite(q)
    t = sorted_time
    h = np.searchsorted(t, q[valid], side="left")
    gap = np.full(len(q), np.nan)
    observed = h > 0
    dest = np.flatnonzero(valid)
    if observed.any():
        gap[dest[observed]] = q[valid][observed] - t[h[observed]-1]
    counts = []
    for w in windows:
        c = np.full(len(q), np.nan)
        c[valid] = h - np.searchsorted(t, q[valid]-w, side="left")
        counts.append(c)
    return gap, counts


PAIR = np.dtype([("group", np.int64), ("time", np.float64)])


def pair(group, t):
    a = np.empty(len(t), dtype=PAIR)
    a["group"], a["time"] = group, t
    return a


def grouped_history(ref_time, ref_group, query, query_group, windows):
    """Past same-group counts/gaps; group label is equality-only, not a feature."""
    t = np.asarray(ref_time, np.float64)
    g = np.asarray(ref_group, np.int64)
    keep = np.isfinite(t) & (g >= 0)
    a = pair(g[keep], t[keep])
    a.sort(order=["group", "time"])
    q = np.asarray(query, np.float64)
    qg = np.asarray(query_group, np.int64)
    ok = np.isfinite(q) & (qg >= 0)
    qq, gg = q[ok], qg[ok]
    high = np.searchsorted(a, pair(gg, qq), side="left")
    first = np.searchsorted(a, pair(gg, np.full(len(qq), -np.inf)), side="left")
    n_prior = high-first
    gap = np.full(len(q), np.nan)
    dest = np.flatnonzero(ok)
    ix = n_prior > 0
    if ix.any():
        gap[dest[ix]] = qq[ix] - a["time"][high[ix]-1]
    values = []
    for w in windows:
        low = np.searchsorted(a, pair(gg, qq-w), side="left")
        c = np.full(len(q), np.nan)
        c[ok] = high-low
        values.append(c)
    total = np.full(len(q), np.nan)
    total[ok] = n_prior
    return gap, values, total


def sensor_history(t, v, ref_mask, windows, min_history=5):
    """Observed readings of previously completed products only.

    Prefix sums in float64. All tied timestamps are excluded, including self.
    Undefined statistics remain NaN; count 0 is a meaningful observed history.
    """
    q = np.isfinite(t) & np.isfinite(v)
    ref = q & ref_mask
    ii = np.flatnonzero(ref)
    idx = ii[np.argsort(t[ii], kind="stable")]
    ts = t[idx]
    x = v[idx].astype(np.float64)
    csum = np.r_[0., np.cumsum(x, dtype=np.float64)]
    csum2 = np.r_[0., np.cumsum(x*x, dtype=np.float64)]
    query = t[q]
    hi = np.searchsorted(ts, query, side="left")
    for w in windows:
        lo = np.searchsorted(ts, query-w, side="left")
        count = hi-lo
        mu = np.divide(csum[hi]-csum[lo], count, out=np.full(len(count), np.nan), where=count>0)
        second = np.divide(csum2[hi]-csum2[lo], count, out=np.full(len(count), np.nan), where=count>0)
        std = np.sqrt(np.maximum(second-mu*mu, 0.))
        delta = v[q]-mu
        z = np.divide(delta, std, out=np.full(len(count), np.nan), where=std>1e-8)
        z = np.clip(z, -20., 20.)
        enough = count >= min_history
        for a in (mu, std, delta, z):
            a[~enough] = np.nan
        out = []
        for a in (count, mu, std, delta, z):
            r = np.full(len(t), np.nan)
            r[q] = a
            out.append(r)
        yield out


class History:
    """Column-major disk-backed feature store; never concatenates wide RAM arrays."""
    def __init__(self, path, n, fit_n, capacity):
        self.n, self.fit_n, self.capacity = n, fit_n, capacity
        self.data = np.memmap(path, dtype=np.float32, mode="w+", shape=(capacity, n))
        self.names, self.specs, self.quality = [], [], []

    def add(self, name, family, a, description):
        need(name.startswith("hist__") and name not in self.names and len(self.names) < self.capacity,
             "History column collision/capacity exceeded")
        x = np.asarray(a, np.float32)
        need(x.shape == (self.n,) and not np.isinf(x).any(), "Invalid history feature: "+name)
        i = len(self.names)
        self.data[i] = x
        self.names.append(name)
        q = x[:self.fit_n]
        observed = q[np.isfinite(q)]
        # No validation-derived filtering. Constant observed + variable missingness
        # remains useful; only globally constant within Fit or all-missing is removed.
        keep = bool(len(observed) > 0 and
                    (len(observed) < len(q) or observed.min() != observed.max()))
        self.specs.append(dict(feature=name, family=family, index=i, included=keep,
                               description=description, dtype="float32"))
        for g, v in (("fit", q), ("validation", x[self.fit_n:])):
            good = v[np.isfinite(v)]
            self.quality.append(dict(feature=name, family=family, split=g, rows=len(v),
                  observed=len(good), missing_pct=100*(1-len(good)/len(v)),
                  mean=float(good.mean(dtype=np.float64)) if len(good) else None,
                  std=float(good.std(dtype=np.float64)) if len(good) else None,
                  included_by_fit=keep))

    def close(self):
        if self.data is not None:
            self.data.flush()
            self.data._mmap.close()
            self.data = None


def win_name(w):
    return format(w, ".8g").replace(".", "p").replace("-", "m").replace("+", "")


def add_counts(wr, prefix, family, gap, counts, windows, detail):
    wr.add(prefix+"__gap", family, gap, detail+"; elapsed anonymous Date since latest strictly earlier reference")
    for w, c in zip(windows, counts):
        wr.add(prefix+"__count_w"+win_name(w), family, c,
               detail+f"; count in [query-{w:g}, query)")


def feature_plan(info, max_sensors):
    spec = info["spec"]
    numeric = [q["model_column"] for q in spec if q["family"] == "numeric_raw"
               and q["dtype"] == "float32" and SENSOR_RE.fullmatch(q["model_column"])]
    # Manual sensor priorities from earlier EDA/baseline reports, then frozen
    # selection order. No new label screening; past Validation was already reused.
    selected = [f for f in PREFERRED_SENSORS if f in numeric]
    for st in FOCUS:
        fallback = [f for f in numeric if f.startswith(st+"_") and f not in selected]
        if not any(f.startswith(st+"_") for f in selected) and fallback:
            selected.append(fallback[0])
    selected.extend(f for f in numeric if f not in selected)
    cats = [f for f in CAT_FOCUS if f in info["schema"]["categorical_columns"]]
    return selected[:max_sensors], cats


def generate_history(wr, date, sensors, categorical, input_col, fit_n, args):
    end, start, route = date["end"], date["start"], date["route"]
    n = len(end)
    reference = np.ones(n, bool) if args.history_mode == "online" else np.arange(n) < fit_n
    windows = args.windows
    refend = plain_index(end[reference])
    for name, t, q in (("product_completed", end, end), ("product_started", start, start)):
        gap, cnt = plain_counts(plain_index(t[reference]), q, windows)
        add_counts(wr, "hist__"+name, "production_density", gap, cnt, windows,
                   "Active product last recorded Date" if name.endswith("completed") else "Active product first recorded Date")
    # Among recorded starts at a station; not a proven physical queue or idle time.
    for st in date["focus"]:
        log("History station "+st)
        t = date["st_start"][st]
        valid = np.isfinite(t)
        gap, cnt = plain_counts(plain_index(t[valid & reference]), t, windows)
        add_counts(wr, "hist__"+st+"__start", "station_history", gap, cnt, windows,
                   f"Earlier recorded first Date at {st}")
        # For final-record features, previous *product* completions with the same
        # observed station; not using partial future rows or their sensor values.
        q = np.where(valid, end, np.nan)
        gap, cnt = plain_counts(plain_index(end[valid & reference]), q, windows)
        add_counts(wr, "hist__"+st+"__completed", "station_history", gap, cnt, windows,
                   f"Earlier completed active product with observed {st}")
    log("History exact tied-start route cohorts")
    gap, cnt, _ = grouped_history(end[reference], route[reference], end, route, windows)
    add_counts(wr, "hist__route", "route_history", gap, cnt, windows,
               "Earlier completed active products with identical observed ordered station route")
    _, all_count = plain_counts(refend, end, windows)
    for w, c, denom in zip(windows, cnt, all_count):
        share = np.divide(c, denom, out=np.full(n, np.nan), where=denom>0)
        wr.add("hist__route__share_w"+win_name(w), "route_history", share,
               "Same observed route fraction among strictly earlier completed active products")
    for f in categorical:
        log("History category "+f)
        code = input_col(f)
        known = np.isfinite(code) & (code >= 2)
        group = np.where(known, code, -1).astype(np.int64)
        # Reserved missing/unseen codes are not treated as true categories.
        keep = known & reference
        q = np.where(known, end, np.nan)
        gap, cnt, _ = grouped_history(end[keep], group[keep], q, group, windows)
        add_counts(wr, "hist__"+f+"__same_category", FAMILY_CAT, gap, cnt, windows,
                   "Earlier completed observed products with same frozen known nominal code")
        _, den = plain_counts(plain_index(end[keep]), q, windows)
        for w, c, d in zip(windows, cnt, den):
            v = np.divide(c, d, out=np.full(n, np.nan), where=d>0)
            wr.add("hist__"+f+"__category_share_w"+win_name(w), FAMILY_CAT, v,
                   "Same known category fraction among earlier completed products with known code")
    for f in sensors:
        log("History sensor "+f)
        v = input_col(f)
        for w, values in zip(args.sensor_windows, sensor_history(end, v, reference, args.sensor_windows, args.min_history)):
            for metric, x in zip(("count","mean","std","delta","z_clipped"), values):
                wr.add("hist__"+f+"__"+metric+"_w"+win_name(w), FAMILY_SENSOR, x,
                       f"{metric} over prior completed active products with observed {f}; "
                       f"[completion-{w:g}, completion), min {args.min_history} history for stats")
    wr.data.flush()


def write_history(stage, wr, ids, batch):
    paths = {}
    schema = pa.schema([pa.field("Id", pa.int64(), nullable=False)] +
                       [pa.field(f, pa.float32()) for f in wr.names])
    for g, offset in (("fit", 0), ("validation", wr.fit_n)):
        ix = ids[g]
        p = stage/"history"/(g+".parquet")
        with pq.ParquetWriter(p, schema, compression="zstd") as out:
            for lo in range(0, len(ix), batch):
                hi = min(len(ix), lo+batch)
                cols = [pa.array(ix[lo:hi], type=pa.int64())]
                cols += [pa.array(wr.data[j,offset+lo:offset+hi], type=pa.float32(), from_pandas=True)
                         for j in range(len(wr.names))]
                out.write_table(pa.Table.from_arrays(cols, schema=schema))
        # Verify all IDs, schema, and values, in bounded batches.
        with pq.ParquetFile(p) as file:
            need(file.schema_arrow.equals(schema, check_metadata=False), "History schema mismatch")
            lo = 0
            for b in file.iter_batches(batch_size=batch):
                hi = lo+len(b)
                need(np.array_equal(b.column(0).to_numpy(), ix[lo:hi]), "History Id mismatch")
                for j in range(len(wr.names)):
                    x = b.column(j+1).to_numpy(zero_copy_only=False)
                    need(np.array_equal(x, wr.data[j,offset+lo:offset+hi], equal_nan=True),
                         "History parquet roundtrip mismatch: "+wr.names[j])
                lo = hi
            need(lo == len(ix), "History row count mismatch")
        paths[g] = p
    return paths


def build_augmented(base, base_info, history_paths, selected, work, args):
    cols = [s["feature"] for s in selected]
    info = dict(base_info)
    info["cols"] = base_info["cols"] + cols
    if not cols:
        return base, info
    width = len(base_info["cols"])
    matrices = {}
    try:
        for g in bm.ACTIVE:
            source = base[g]
            dst = np.memmap(work/(g+"_aug.bin"), mode="w+", dtype=np.float32,
                            shape=(len(source), width+len(cols)))
            matrices[g] = dst
            lo = 0
            with pq.ParquetFile(history_paths[g]) as file:
                for b in file.iter_batches(columns=cols, batch_size=args.read_rows):
                    hi = lo+len(b)
                    dst[lo:hi,:width] = source[lo:hi]
                    for j in range(len(cols)):
                        dst[lo:hi,width+j] = b.column(j).to_numpy(zero_copy_only=False)
                    lo = hi
            need(lo == len(source), "Augmented matrix row count mismatch")
            dst.flush()
        return matrices, info
    except BaseException:
        for a in matrices.values():
            a._mmap.close()
        raise


def numeric_self_tests():
    """Small deterministic tests independent of Bosch and model backends."""
    checks = []
    def check(name, v):
        need(bool(v), "Self-test failed: "+name)
        checks.append(name)
    t = np.array([0.,1.,1.,2.,5.])
    g, c = plain_counts(plain_index(t), t, [1.,10.])
    check("strict_ties_and_self_excluded", np.array_equal(c[1], [0,1,1,3,4]))
    check("left_inclusive_window", np.array_equal(c[0], [0,1,1,2,0]))
    check("gap_is_strictly_positive", np.isnan(g[0]) and np.all(g[1:] > 0))
    gr = np.array([2,2,8,2,8])
    gap, counts, prior = grouped_history(t, gr, t, gr, [10.])
    check("group_history_exact", np.array_equal(prior,[0,1,0,2,1]) and np.array_equal(prior,counts[0]))
    check("unseen_group_missing_gap", np.isnan(gap[2]))
    _, c2, _ = grouped_history(t,gr,t,np.full(5,-1),[1.])
    check("invalid_group_not_counted", np.isnan(c2[0]).all())
    x=np.array([1.,2.,20.,4.,100.])
    a = list(sensor_history(t,x,np.ones(5,bool),[10.],1))[0]
    check("Rolling_mean_excludes_same_time", np.allclose(a[1], [np.nan,1,1,23/3,27/4],equal_nan=True))
    check("Rolling_count",np.array_equal(a[0], [0,1,1,3,4]))
    future=np.r_[t,6.,7.]
    changed=np.r_[x,-999.,999.]
    z=list(sensor_history(future,changed,np.ones(7,bool),[10.],1))[0]
    check("future_append_invariance",all(np.array_equal(m,n[:5],equal_nan=True) for m,n in zip(a,z)))
    altered=x.copy();altered[-1]=-9999
    z=list(sensor_history(t,altered,np.ones(5,bool),[10.],1))[0]
    check("future_value_invariance",all(np.array_equal(m[:4],n[:4],equal_nan=True) for m,n in zip(a,z)))
    mask=np.arange(5)<2
    z=list(sensor_history(t,x,mask,[10.],1))[0]
    check("fit_only_reference",np.array_equal(z[0],[0,1,1,2,2]))
    z=list(sensor_history(t,x,np.ones(5,bool),[10.],5))[0]
    check("small_history_stats_missing",np.isnan(z[1]).all())
    # Group result invariant to arbitrary future-only group IDs and future rows.
    _,z,_=grouped_history(future,np.r_[gr,99,2],future,np.r_[gr,99,2],[10.])
    check("group_future_append_invariance",np.array_equal(z[0][:5],counts[0]))
    # Arbitrary row reordering cannot change group counts or prior mean.
    perm=np.array([4,2,0,3,1])
    zz=list(sensor_history(t[perm],x[perm],np.ones(5,bool),[10.],1))[0]
    check("row_order_not_time_proxy",all(np.allclose(m,n[np.argsort(perm)],equal_nan=True) for m,n in zip(a,zz)))
    log(f"History self-tests: {len(checks)}/{len(checks)} PASS")
    return checks


def make_advanced_plots(stage, specs, comp, budgets, thresholds, y, scores, winner, imp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    files=[]
    def save(fig,name):
        fig.tight_layout();fig.savefig(stage/name,dpi=150,bbox_inches="tight")
        plt.close(fig);files.append(name)
    q=pd.DataFrame(specs).groupby("family").included.agg(["size","sum"])
    fig,ax=plt.subplots(figsize=(9,4.5))
    xx=np.arange(len(q))
    ax.barh(xx,q["size"],color="#b8c2cc",label="Generated")
    ax.barh(xx,q["sum"],color="#297b99",label="Fit-eligible")
    ax.set(yticks=xx,yticklabels=q.index,xlabel="History columns",title="Past-only cross-product feature families")
    ax.legend();save(fig,"P01_history_feature_families.png")
    if not len(comp):return files
    q=comp.sort_values("validation_ap")
    fig,ax=plt.subplots(figsize=(9,max(4,.5*len(q)+1.8)))
    ax.barh(q.trial,q.validation_ap,color=["#318D72" if t==winner else "#2874A0" for t in q.trial])
    ax.axvline(y.mean(),ls="--",color="#B44",label="Natural Validation prevalence")
    ax.set(xlabel="Average Precision",title="Full-Fit history feature ablation: Validation AP")
    ax.legend();save(fig,"P02_ablation_AP.png")
    fig,ax=plt.subplots(figsize=(8,5))
    for name,p in scores.items():
        precision,recall,_=precision_recall_curve(y,p)
        ax.plot(recall,precision,label=name)
    ax.axhline(y.mean(),ls="--",color="#555")
    ax.set(xlabel="Recall",ylabel="Precision",title="History ablation: natural Validation PR curves",xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=8);save(fig,"P03_precision_recall_curves.png")
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,key in zip(axs.ravel(),("precision","recall","f1","mcc")):
        for trial,q in budgets.groupby("trial",sort=False):
            ax.plot(q.requested_budget_pct,q[key],marker="o",ms=3,label=trial)
        ax.axhline(.7,color="#B44",ls="--",lw=1)
        ax.set_xscale("log");ax.set(xlabel="Inspection budget (%)",ylabel=key.upper());ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7);fig.suptitle("Validation inspection budget trade-offs")
    save(fig,"P04_budget_tradeoffs.png")
    t=thresholds[(thresholds.trial==winner)&(thresholds.rule=="max_validation_mcc")].iloc[0]
    counts=np.array([[int(t.tn),int(t.fp)],[int(t.fn),int(t.tp)]])
    fig,ax=plt.subplots(figsize=(5.5,4.5));ax.imshow(np.log1p(counts),cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{counts[i,j]:,}",ha="center",va="center",color="white" if counts[i,j]==counts.max() else "black")
    ax.set_xticks([0,1],["Predicted good","Predicted defect"]);ax.set_yticks([0,1],["Actual good","Actual defect"])
    ax.set_title("Validation: selected model max-MCC threshold")
    save(fig,"P05_winner_confusion_matrix.png")
    if len(imp):
        q=imp[imp.trial==winner].nlargest(20,"importance").sort_values("importance")
        if len(q):
            fig,ax=plt.subplots(figsize=(11,max(4,len(q)*.37+1)))
            ax.barh(q.feature,q.importance,color=["#318D72" if x.startswith("hist__") else "#2874A0" for x in q.feature])
            ax.set(xlabel="Backend-specific importance",title="Selected model: new history (green) vs original (blue)")
            save(fig,"P06_winner_feature_importance.png")
    return files


def run(args):
    started = time.time()
    tests = numeric_self_tests()
    root = args.root.resolve()
    prep = root/"results/data_preparation"
    ready = (args.ready_dir or prep/"model_ready_dataset").resolve()
    split = (args.split_dir or prep/"data_splitting").resolve()
    raw = (args.raw_dir or root/"data/raw").resolve()
    raw_date = raw/"train_date.csv"
    out = (args.output_dir or root/"results/modeling"/STAGE).resolve()
    for p in (ready,split,raw,prep.resolve(),(root/"results/data_understanding").resolve()):
        need(not (out==p or out.is_relative_to(p) or p.is_relative_to(out)), "Output overlaps upstream data")
    info = bm.read_contract(ready)
    split_summary, sig, targets, split_hash = verify_split(info, split, raw_date)
    sensors, cats = feature_plan(info,args.max_sensors)
    modules, versions = ({},{}) if args.features_only else bm.backend_imports(args.models)
    conf = dict(version=VERSION, source_hashes={**info["hashes"],**split_hash},
                raw_date_fingerprint=sig, history_mode=args.history_mode, windows=args.windows,
                sensor_windows=args.sensor_windows, min_history=args.min_history, sensors=sensors,
                categories=cats, max_sensors=args.max_sensors, backend_versions=versions,
                feature_sets=args.feature_sets, models=[] if args.features_only else args.models,
                positive_weight=args.positive_weight, iterations=args.iterations, early_stopping=args.early_stopping,
                threads=args.threads, learning_rate=args.learning_rate, max_bin=args.max_bin,
                seed=args.seed, xgb_device=args.xgb_device, budgets=args.budgets,
                read_rows=args.read_rows, date_chunksize=args.date_chunksize, features_only=args.features_only,
                tables_only=args.tables_only, cat_ram_limit=args.cat_ram_limit,
                predict_rows=args.predict_rows, log_period=args.log_period)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        old_path=out/"00_summary.json"
        need(old_path.is_file() and js(old_path).get("stage")==STAGE, "Refusing to replace unrelated output")
        if not args.force:
            old=js(old_path)
            if old["status"]=="DONE" and old["configuration"]==conf:
                om=bm.manifest(out,old)
                for f in om.index:
                    bm.verified(out,om,f)
                log("Existing complete outputs verified")
                print(json.dumps(old,indent=2,ensure_ascii=False));return "DONE"
            raise FileExistsError("Existing different/partial output: use --force to back up and rebuild")
    fn,vn=len(targets["fit"]),len(targets["validation"])
    n=fn+vn
    w=len(args.windows)
    capacity=(2+2*len(FOCUS))*(1+w)+(1+2*w)*(1+len(cats))+5*len(sensors)*len(args.sensor_windows)
    k=len(info["cols"])
    disk=4*n*(2*k+3*capacity)+512*1024**2
    need(shutil.disk_usage(out.parent).free>=disk,
         f"Need approximately {disk/1024**3:.2f} GiB free scratch/output disk")
    stage=Path(tempfile.mkdtemp(prefix=".advanced_fe_",dir=out.parent))
    work=stage/"_work";work.mkdir();(stage/"history").mkdir();(stage/"models").mkdir()
    base={};wr=None;aug=None
    checks=[dict(check=t,status="PASS") for t in tests]
    def check(name,cond):
        need(bool(cond),"Integrity check failed: "+name)
        checks.append(dict(check=name,status="PASS"))
    try:
        log(f"Frozen baseline {k} features; {fn:,} Fit / {vn:,} Validation")
        base, labels, ids = bm.load_active(info,work,args)
        check("frozen_split_ids",all(np.array_equal(ids[g],targets[g]) for g in bm.ACTIVE))
        both_ids=np.concatenate([ids[g] for g in bm.ACTIVE])
        date=scan_dates(raw_date,both_ids,split_summary,fn,args.date_chunksize)
        check("raw_date_active_id_coverage_and_purged_chronology",True)
        wr=History(work/"history.bin",n,fn,capacity)
        col_index={f:j for j,f in enumerate(info["cols"])}
        def input_col(f):
            j=col_index[f]
            return np.concatenate([base[g][:,j] for g in bm.ACTIVE])
        generate_history(wr,date,sensors,cats,input_col,fn,args)
        check("history_feature_names_unique_no_raw_Id_Date_Response_or_label_history",
              len(wr.names)==len(set(wr.names)) and not set(wr.names)&set(info["cols"]))
        specs=list(wr.specs)
        full=[s for s in specs if s["included"]]
        context=[s for s in full if s["family"] not in (FAMILY_SENSOR,FAMILY_CAT)]
        check("feature_filter_fit_only",len(full)>0)
        log(f"History columns: {len(specs)} generated, {len(full)} Fit-eligible; {len(context)} context-only")
        paths=write_history(stage,wr,ids,args.read_rows)
        check("history_parquet_full_roundtrip",True)
        csv(stage/"01_history_feature_schema.csv",specs)
        csv(stage/"02_history_quality.csv",wr.quality)
        put_json(stage/"03_feature_sets.json",{
            "baseline":info["cols"],
            "context":info["cols"]+[s["feature"] for s in context],
            "full":info["cols"]+[s["feature"] for s in full],
            "scope":"RETROSPECTIVE_VALIDATION_ONLY",
            "history_mode":args.history_mode,"filter_fit_only":True,
            "raw_absolute_Date_is_predictor":False,"Id_is_predictor":False,
            "Response_history_used":False,
            "history_partitions":{g:p.relative_to(stage).as_posix() for g,p in paths.items()},
            "history_feature_order":wr.names,
            "base_feature_order":info["cols"],"native_categorical_positions":info["cats"],
            "native_categorical_columns":info["schema"]["categorical_columns"],
            "date_stations":date["stations"],"history_focus_stations":date["focus"],
            "route_key":"exact station-start order with ties; grouping only; no key predictor"})
        wr.close();wr=None;(work/"history.bin").unlink()
        raw_rows=date["raw_rows_scanned"];date_columns=date["date_columns"];focus=date["focus"]
        del date;gc.collect()
        results=[];budgets=[];thresholds=[];importance=[];failures=[];scores={};registry={}
        tie=np.random.default_rng(args.seed+29).permutation(vn)
        sets={"baseline":[],"context":context,"full":full}
        if not args.features_only:
            for section in args.feature_sets:
                aug, mi=build_augmented(base,info,paths,sets[section],work,args)
                try:
                    for backend in args.models:
                        trial=f"{backend}__{section}"
                        log(f"Training {trial}: {len(mi['cols'])} columns, full natural Fit")
                        mp=stage/"models"/(trial+bm.EXT[backend])
                        tic=time.time()
                        try:
                            pred,gain,meta=bm.train_one(backend,modules[backend],aug["fit"],labels["fit"],
                                      aug["validation"],labels["validation"],mi,args,args.positive_weight,mp)
                            row,bb,tt=bm.score_diagnostics(labels["validation"],pred,trial,args,tie)
                            bm.validate_metric_rows(labels["validation"],pred,bb,tt)
                            row.update(backend=backend,feature_set=section,model_columns=len(mi["cols"]),
                                       new_columns=len(sets[section]),fit_rows=fn,fit_defects=int(labels["fit"].sum()),
                                       positive_weight=args.positive_weight,best_iterations=meta["best_iterations"],
                                       seconds=round(time.time()-tic,2))
                            results.append(row);budgets.extend(bb);thresholds.extend(tt);scores[trial]=pred
                            registry[trial]=dict(backend=backend,backend_version=versions[backend],model_path=mp.relative_to(stage).as_posix(),
                                model_sha256=sha(mp),model_columns=mi["cols"],categorical_positions=mi["cats"],
                                feature_set=section,positive_weight=args.positive_weight,**meta)
                            if gain is not None:
                                importance.extend(dict(trial=trial,feature=f,importance=float(a))
                                                  for f,a in zip(mi["cols"],gain))
                            check(trial+"_metrics_and_saved_model",True)
                            log(f"{trial}: AP={row['validation_ap']:.8f}; MCC={row['max_validation_mcc']:.6f}")
                        except Exception as e:
                            log(f"FAILED {trial}: {e}")
                            failures.append(dict(trial=trial,error=type(e).__name__+": "+str(e)))
                            if mp.exists():mp.unlink()
                        finally:gc.collect()
                finally:
                    if aug is not base:
                        for x in aug.values():x._mmap.close()
                        for g in bm.ACTIVE:(work/(g+"_aug.bin")).unlink()
                    aug=None
        expected=0 if args.features_only else len(args.feature_sets)*len(args.models)
        status="DONE" if len(results)==expected and not failures else "PARTIAL"
        comp=pd.DataFrame(results)
        bb=pd.DataFrame(budgets);tt=pd.DataFrame(thresholds)
        imp=pd.DataFrame(importance,columns=["trial","feature","importance"])
        winner=None;plots=[];delta=[]
        if len(comp):
            comp=comp.sort_values(["validation_ap","max_validation_mcc","trial"],ascending=[False,False,True])
            winner=comp.iloc[0].trial
            for r in comp.itertuples():
                control=comp[(comp.backend==r.backend)&(comp.feature_set=="baseline")]
                if len(control):
                    b=control.iloc[0]
                    delta.append(dict(trial=r.trial,backend=r.backend,feature_set=r.feature_set,
                          baseline_ap=float(b.validation_ap),validation_ap=r.validation_ap,
                          delta_ap=r.validation_ap-float(b.validation_ap),
                          relative_ap_change_pct=100*(r.validation_ap/float(b.validation_ap)-1),
                          delta_max_mcc=r.max_validation_mcc-float(b.max_validation_mcc)))
            pred_path=stage/"07_validation_predictions.parquet"
            pq.write_table(pa.table({"Id":ids["validation"],"Response":labels["validation"],**scores}),
                           pred_path,compression="zstd")
            pv=pq.read_table(pred_path)
            check("validation_predictions_roundtrip",
                  np.array_equal(pv["Id"].to_numpy(),ids["validation"]) and
                  np.array_equal(pv["Response"].to_numpy(),labels["validation"]) and
                  all(np.array_equal(pv[name].to_numpy(),p) for name,p in scores.items()))
            del pv
        if not args.tables_only:
            plots=make_advanced_plots(stage,specs,comp,bb,tt,labels["validation"],scores,winner,imp)
        csv(stage/"04_model_comparison.csv",comp if len(comp) else [],columns=None if len(comp) else ["trial","validation_ap"])
        csv(stage/"05_validation_budget_metrics.csv",bb if len(bb) else [],columns=None if len(bb) else ["trial","requested_budget_pct"])
        csv(stage/"06_validation_threshold_metrics.csv",tt if len(tt) else [],columns=None if len(tt) else ["trial","rule"])
        csv(stage/"08_feature_importance.csv",imp)
        csv(stage/"10_ablation_delta.csv",delta,columns=["trial","backend","feature_set","baseline_ap","validation_ap",
              "delta_ap","relative_ap_change_pct","delta_max_mcc"])
        csv(stage/"11_failed_trials.csv",failures,columns=["trial","error"])
        put_json(stage/"12_model_registry.json",dict(scope="RETROSPECTIVE_ONLY",
                 validation_selected=True, scores_not_calibrated=True, validation_predictions_are_not_OOF=True,
                 provisional_winner=winner, models=registry, history_mode=args.history_mode,
                 holdout_evaluated=False,test_evaluated=False))
        check("upstream_active_hashes_unchanged",all(sha(Path(p))==h for p,h in conf["source_hashes"].items()))
        check("raw_date_fingerprint_unchanged",fingerprint(raw_date)==sig)
        check("full_natural_populations_preserved",fn==len(labels["fit"]) and vn==len(labels["validation"]))
        csv(stage/"13_validation_checks.csv",checks)
        report=f"""# Advanced Feature Engineering — Bosch V3

Status: **{status}**

- Frozen {k} original model columns; {len(specs)} new candidates, {len(full)} retained by Fit-only quality
  ({len(context)} temporal/density/route, {len(full)-len(context)} sensor/category history).
- Focus stations/sensors were manually prioritized using earlier EDA and baseline evidence;
  those earlier experiments reused Validation. New history eligibility uses Fit values only.
- Natural Fit {fn:,}, Validation {vn:,}; no resampling, no new label-based feature screening.
- Reference mode: **{args.history_mode}**. Online means earlier unlabeled active telemetry from Fit and
  Validation is available; fit-only means even Validation may only consult prior Fit events.
- Strictly earlier timestamps, including ties: previous completion references require
  last recorded Date < current last recorded Date. Earlier station/product start counts use
  first recorded Date < current first recorded Date. Equal timestamps are excluded.
- Windows are anonymous Date units, not seconds or minutes. Exact route keys are grouping-only,
  not predictors; real lot and machine IDs are not available. Sensor values from previous products
  enter history only after their last recorded Date; recorded Date is not verified availability.
- No target/Response history, no Id-distance features, no next-product features. Raw train Date CSV
  streamed ({raw_rows:,} rows), inactive IDs discarded before feature statistics. Holdout/Test
  model matrices and labels not opened. Prior full-Train EDA already explored internal Holdout.
- Historical references omit purged, undated, Holdout and Test products; this is restricted
  observed-cohort history, not the complete physical production stream.
- Model trials: {len(results)}/{expected}; failures {len(failures)}. Winner by selected Validation
  AP: {winner or 'none (features-only or failed)'}. Scores are not calibrated, not OOF; threshold
  and feature-set selection remain provisional. No claim of deployment safety or target attainment.

See 04_model_comparison.csv, 05_validation_budget_metrics.csv, 06_validation_threshold_metrics.csv,
10_ablation_delta.csv, and 12_model_registry.json. Reuse original matrices + ID-keyed history.
"""
        (stage/"ADVANCED_FEATURE_ENGINEERING_REPORT.md").write_text(report,encoding="utf-8")
        for x in base.values():x._mmap.close()
        base={};gc.collect();shutil.rmtree(work)
        manifest=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
                  for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",manifest)
        summary=dict(status=status,stage=STAGE,base_model_columns=k,history_candidates=len(specs),
                     history_fit_eligible=len(full),context_fit_eligible=len(context),full_model_columns=k+len(full),
                     fit_rows=fn,fit_defects=int(labels["fit"].sum()),validation_rows=vn,
                     validation_defects=int(labels["validation"].sum()),raw_date_rows_scanned=raw_rows,
                     raw_date_columns=date_columns,focus_stations=focus,sensor_features=sensors,
                     category_features=cats,history_mode=args.history_mode,history_only_uses_strict_past=True,
                     response_history_used=False,raw_absolute_date_is_predictor=False,
                     validation_unlabeled_past_used_as_reference=args.history_mode=="online",
                     holdout_model_data_loaded=False,holdout_evaluated=False,test_model_data_loaded=False,
                     test_evaluated=False,prediction_horizon_verified=False,semantic_leakage_status="NOT_DETERMINED",
                     trials_attempted=expected,trials_completed=len(results),trials_failed=len(failures),
                     provisional_winner=winner,selected_validation_ap=float(comp.iloc[0].validation_ap) if winner else None,
                     selected_validation_max_mcc=float(comp.iloc[0].max_validation_mcc) if winner else None,
                     checks_passed=len(checks),checks_failed=0,plots=plots,configuration=conf,
                     output_manifest_sha256=sha(stage/"09_output_manifest.csv"),seconds=round(time.time()-started,2))
        put_json(stage/"00_summary.json",summary)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup already exists")
            out.rename(backup)
        try:stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        log(f"{status}: {len(checks)} checks; output {out}")
        print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
        return status
    finally:
        if wr is not None:wr.close()
        if aug is not None and aug is not base:
            for x in aug.values():x._mmap.close()
        for x in base.values():x._mmap.close()
        gc.collect()
        if stage.exists():shutil.rmtree(stage)


def parse_windows(s):
    v=sorted(set(float(x) for x in s.split(",") if x.strip()))
    need(v and len(v)<=6 and all(math.isfinite(x) and x>0 for x in v),"Invalid positive windows")
    need(len({win_name(x) for x in v})==len(v),"Window name collision")
    return v


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--ready-dir",type=Path);p.add_argument("--split-dir",type=Path)
    p.add_argument("--raw-dir",type=Path);p.add_argument("--output-dir",type=Path)
    p.add_argument("--history-mode",choices=["online","fit-only"],default="online")
    p.add_argument("--windows",default="0.1,1,5")
    p.add_argument("--sensor-windows",default="1,5")
    p.add_argument("--max-sensors",type=int,default=12)
    p.add_argument("--min-history",type=int,default=5)
    p.add_argument("--feature-sets",default="baseline,context,full")
    p.add_argument("--models",default="lightgbm",help="lightgbm,xgboost,catboost,histgb; sequential")
    p.add_argument("--positive-weight",type=float,default=5.)
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--early-stopping",type=int,default=40)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--learning-rate",type=float,default=.06)
    p.add_argument("--max-bin",type=int,default=127)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--xgb-device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--cat-ram-limit",default="4gb")
    p.add_argument("--budgets",default="0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,1,2,3,5,10,20,30,50,70,100")
    p.add_argument("--read-rows",type=int,default=10000)
    p.add_argument("--date-chunksize",type=int,default=2500)
    p.add_argument("--predict-rows",type=int,default=25000)
    p.add_argument("--log-period",type=int,default=25)
    p.add_argument("--features-only",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--tables-only",action="store_true")
    p.add_argument("--force",action="store_true",help="Back up prior same-stage output")
    a=p.parse_args()
    try:
        if a.self_test:numeric_self_tests();return
        a.windows=parse_windows(a.windows);a.sensor_windows=parse_windows(a.sensor_windows)
        a.feature_sets=list(dict.fromkeys(x.strip() for x in a.feature_sets.split(",") if x.strip()))
        a.models=list(dict.fromkeys(x.strip().lower() for x in a.models.split(",") if x.strip()))
        a.budgets=sorted(set(float(x) for x in a.budgets.split(",") if x.strip()))
        need(a.feature_sets and set(a.feature_sets)<=set(SECTIONS),"Invalid feature sets")
        need(a.models and set(a.models)<=set(bm.BACKENDS),"Invalid model list")
        need(a.budgets and all(math.isfinite(x) and 0<x<=100 for x in a.budgets),"Invalid budgets")
        need(0<=a.max_sensors<=24 and min(a.min_history,a.iterations,a.early_stopping,a.threads,
             a.read_rows,a.predict_rows,a.date_chunksize,a.log_period)>0 and a.seed>=0 and
             16<=a.max_bin<=255 and math.isfinite(a.learning_rate) and 0<a.learning_rate<=1 and
             math.isfinite(a.positive_weight) and 0<a.positive_weight<=1e5,"Invalid parameters")
        if run(a)=="PARTIAL":raise SystemExit(3)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as e:
        log("FAILED: "+str(e));raise SystemExit(2) from e


RESEARCH_DIR = Path(__file__).resolve().parents[1] / "results/data_understanding/station_production_flow"
REFERENCE_12 = ["L1_S24_F1604","L1_S24_F1723","L1_S24_F1844","L1_S24_F1846",
                "L3_S29_F3407","L3_S29_F3327","L3_S30_F3704","L3_S30_F3829",
                "L3_S33_F3859","L3_S33_F3865","L3_S34_F3876","L3_S34_F3878"]


def strict_frequency(keys, time):
    """Counts from prior completion groups. A whole time tie gets the same count."""
    order = np.lexsort((time, keys))
    k, t = keys[order], time[order]
    ix = np.arange(len(t), dtype=np.int32)
    begin = np.r_[True, k[1:] != k[:-1]]
    group = np.maximum.accumulate(np.where(begin, ix, 0))
    tick = np.maximum.accumulate(np.where(begin | np.r_[True, t[1:] != t[:-1]], ix, 0))
    result = np.empty(len(t), np.int32)
    result[order] = tick-group
    return result


def _flow_groups(pos, starts, order, book, summary):
    """One 52-bit set per simultaneous group. No arbitrary directed edge inside a tie."""
    edges = np.empty((len(pos)*starts.shape[1], 3), np.int32)
    n = 0
    for r in range(len(pos)):
        dest, prev, then = pos[r], np.int64(0), -1
        j = 0
        route = np.uint64(14695981039346656037)
        while j < starts.shape[1]:
            tick = starts[r, order[r, j]]
            if tick < 0:
                break
            mask = np.int64(0)
            while j < starts.shape[1] and starts[r, order[r, j]] == tick:
                mask |= np.int64(1) << order[r, j]
                j += 1
            route = (route ^ np.uint64(mask))*np.uint64(1099511628211)
            if prev:
                key = (prev, mask)
                if key not in book:
                    book[key] = len(book)
                edges[n, 0], edges[n, 1], edges[n, 2] = dest, book[key], tick-then
                n += 1
            else:
                summary[dest, 0] = mask
            summary[dest, 3] |= np.uint64(mask)
            prev, then = mask, tick
        summary[dest, 1] = prev
        summary[dest, 2] = route
    return edges[:n].copy()


def flow_review():
    from numba import njit, types
    from numba.typed import Dict
    import data_understanding as du
    rows, train, review = du.review_context()
    cache = du.EDA / "station_analysis/cache/station_timestamps.parquet"
    stream = pq.ParquetFile(cache)
    stations = sorted([k[:-6] for k in stream.schema.names if k.endswith("_first")], key=station_key)
    need([station_key(s)[1] for s in stations] == list(range(52)), "Unexpected station ids")
    take = np.full(len(train), -1, np.int32)
    take[np.searchsorted(train, rows.Id)] = review.all_rows
    first, end = rows.start.to_numpy(), rows.end.to_numpy()
    summary = np.zeros((len(rows), 4), np.uint64)
    book = Dict.empty(key_type=types.UniTuple(types.int64, 2), value_type=types.int64)
    events, at = [], 0
    build = njit(_flow_groups)
    columns = ["Id"] + [s+"_"+k for k in ("first", "last") for s in stations]
    for batch in stream.iter_batches(batch_size=16000, columns=columns, use_threads=False):
        stop = at + len(batch)
        need(np.array_equal(batch.column(0).to_numpy(), train[at:stop]), "Misaligned station cache")
        valid = take[at:stop] >= 0
        pos = take[at:stop][valid]
        at = stop
        x = batch.to_pandas().iloc[valid, 1:].to_numpy()
        starts, ends = x[:, :52], x[:, 52:]
        need(np.array_equal(np.rint(np.nanmin(starts, axis=1)*100), first[pos]) and
             np.array_equal(np.rint(np.nanmax(ends, axis=1)*100), end[pos]), "Stale timestamp cache")
        times = np.where(np.isfinite(starts), np.rint(100*starts), -1).astype(np.int32)
        order = np.argsort(starts, axis=1, kind="stable").astype(np.int32)
        events.append(build(pos, times, order, book, summary))
    need(at == len(train) and (summary[:, 3] > 0).all(), "Missing station observations")
    maps = {i: key for key, i in book.items()}
    counts = np.zeros((len(maps), 7), np.int64)
    for e in events:
        i, code, gap = e.T
        val = ~review.fit[i]
        masks = [review.window[i] == 0, ~val, val, ~val & review.outside[i], val & review.outside[i]]
        for j, mask in enumerate(masks):
            counts[:, j] += np.bincount(code[mask], minlength=len(maps))
        for j, mask in enumerate(masks[-2:], 5):
            counts[:, j] += np.bincount(code[mask & (review.outcome[i, 0] == 1)], minlength=len(maps))
    def decode(bits):
        return "+".join(st for i, st in enumerate(stations) if bits & (1 << i))
    table = pd.DataFrame(counts, columns=["reference","fit","validation","outside_fit","outside_val",
                                          "bad_outside_fit","bad_outside_val"])
    table["edge"] = [decode(maps[i][0])+">"+decode(maps[i][1]) for i in range(len(maps))]
    min_count = np.full(len(rows), np.inf, np.float32)
    duration = np.zeros(len(rows), np.float32)
    total = np.zeros(len(rows), np.int32)
    duration_sum = np.zeros(len(maps))
    for e in events:
        i, code, gap = e.T
        np.minimum.at(min_count, i, counts[code, 0])
        np.maximum.at(duration, i, gap/100.)
        np.add.at(total, i, 1)
        duration_sum += np.bincount(code, weights=gap/100., minlength=len(maps))
    del events
    table["mean_elapsed"] = duration_sum/(counts[:, 1]+counts[:, 2])
    table.to_parquet(RESEARCH_DIR / "transition_counts.parquet", index=False)
    route = pd.DataFrame(summary, columns=["prefix","suffix","route","stations"])
    route["Id"] = rows.Id
    route["lines"] = np.zeros(len(rows), np.int8)
    for line in range(4):
        bits = sum(1 << i for i, st in enumerate(stations) if st.startswith(f"L{line}_"))
        has = (route.stations.to_numpy() & bits) != 0
        route["lines"] += has.astype(np.int8)*(1 << line)
        review.signal(f"line/L{line}", "line", f"L{line}", has, binary=True)
    for j, st in enumerate(stations):
        has = (summary[:, 3] & (1 << j)) != 0
        review.signal("station/"+st, "station", st, has, binary=True)
    for key in ("prefix", "suffix", "route", "stations", "lines"):
        values = route[key].to_numpy()
        _, code = np.unique(values, return_inverse=True)
        freq = np.bincount(code[review.window == 0], minlength=code.max()+1)[code]
        status = "UNVERIFIED" if key == "prefix" else "RETROSPECTIVE_ONLY"
        review.signal(key+"/rarity", "flow", "plant", -np.log1p(freq), status)
        review.signal(key+"/unseen", "flow", "plant", freq == 0, status, binary=True)
        if key in ("prefix", "route"):
            previous = strict_frequency(values, end)
            review.signal(key+"/prior_count", "flow", "plant", previous, status)
            route[key+"_prior"] = previous
    route["edges"] = total
    route["max_elapsed"] = np.where(total, duration, np.nan)
    route["min_frequency"] = np.where(total, min_count, np.nan)
    for key in ("max_elapsed", "edges", "min_frequency"):
        review.signal("transition/"+key, "flow", "plant", route[key].to_numpy(), "RETROSPECTIVE_ONLY")
    gap, counts = plain_counts(plain_index(end), end, [10, 100, 500])
    for w, vals in zip((.1, 1, 5), counts):
        review.signal(f"throughput/{w}", "throughput", "plant", vals, "AS_OF")
    review.signal("throughput/shift", "throughput", "plant",
                  np.log1p(counts[1])-np.log1p((counts[2]-counts[1])/4), "AS_OF")
    review.signal("throughput/gap", "throughput", "plant", gap/100, "AS_OF")
    route.to_parquet(RESEARCH_DIR / "active_routes.parquet", index=False)
    review.save(RESEARCH_DIR / "flow_signals.parquet")
    log(f"Transitions {len(table)}, routes {route.route.nunique()}")


def _check_equal_column(pairs, representative, value, present, stamp):
    for j in range(len(pairs)):
        i = pairs[j, 0]
        value[i], present[i] = pairs[j, 1], stamp
    for j in range(len(pairs)):
        i, v = pairs[j, 0], pairs[j, 1]
        r = representative[i]
        if present[r] != stamp or value[r] != v:
            raise ValueError("Row signature collision")


def duplicate_review():
    """All signatures are label-free. Conflict counts are audit outcomes only."""
    import data_understanding as du
    from numba import njit
    check = njit(_check_equal_column)
    rows, train, review = du.review_context()
    n, end = len(rows), rows.end.to_numpy()
    part = rows.part.to_numpy()
    keys, masks, nonempty, audit = {}, {}, {}, []
    flags = pd.DataFrame({"Id": rows.Id})
    for kind in du.WIDTH:
        with np.load(du.COLUMNS / f"active_{kind}.npz") as z:
            need(np.array_equal(z["ids"], rows.Id), "Stale signature Ids")
            keys[kind], masks[kind], count = z["signature"], z["pattern"], z["observed"]
        nonempty[kind] = count > 0
        _, first, group = np.unique(keys[kind], return_index=True, return_inverse=True)
        ref = first[group].astype(np.int32)
        need(np.array_equal(count[ref], count), "Signature count mismatch")
        value = np.zeros(n, np.int32)
        present = np.zeros(n, np.int32)
        columns = du.sparse_columns(kind, rows, train)
        for j, pair in enumerate(columns.values(), 1):
            check(pair, ref, value, present, j)
        del columns, pair, ref, value, present
        log("Verified literal equality "+kind)
    for label, cols in (("cross", keys.copy()), ("missing", masks)):
        keys[label] = pd.factorize(pd.MultiIndex.from_arrays(list(cols.values())))[0]
        nonempty[label] = np.ones(n, bool)
    for name in ("start","end"):
        keys[name] = rows[name].to_numpy()
        nonempty[name] = np.ones(n, bool)
    for name, key in keys.items():
        valid = nonempty[name]
        idx = np.flatnonzero(valid)
        _, code = np.unique(key[idx], return_inverse=True)
        past = np.full(n, np.nan, np.float32)
        past[idx] = strict_frequency(code, end[idx])
        review.signal(name+"/prior_duplicates", "prior_duplicates", "plant", past, "AS_OF")
        size, freq = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
        for k, which in enumerate(("fit","validation")):
            loc = part[idx] == k
            sub = idx[loc]
            count = np.bincount(code[loc], minlength=code.max()+1)
            size[sub] = count[code[loc]]
            freq[sub] = size[sub]/len(sub)
            if not k:
                prior = count
            bad = np.bincount(code[loc], weights=review.outcome[sub, 0], minlength=len(count))
            conflicts = (bad > 0) & (bad < count)
            pairs = (count == 2) & conflicts
            # Sorted Id within each partition. Never exported as a per-row feature.
            _, first = np.unique(code[loc], return_index=True)
            pair_first = sub[first[pairs[code[loc][first]]]]
            audit.append(dict(kind=name, split=which, groups=(count > 1).sum(),
                              members=(size[sub] > 1).sum(), conflicts=conflicts.sum(),
                              conflict_pairs=pairs.sum(), smaller_id_bad=review.outcome[pair_first, 0].sum(),
                              past_matches=(past[sub] > 0).sum(), shared_fit=(prior[code[loc]] > 0).sum()))
        flags[name+"_size"] = size
        for key2, vec in (("size", size), ("frequency", freq), ("pair", size == 2), ("repeat", size > 1)):
            review.signal(name+"/"+key2, "duplicates", "plant", vec, "RETROSPECTIVE_ONLY",
                          binary=key2 in ("pair", "repeat"))
    for name in ("date", "cross", "missing", "categorical"):
        review.signal("numeric_pair/also_"+name, "duplicates", "plant",
                      (flags.numeric_size.to_numpy() == 2) & (flags[name+"_size"].to_numpy() == 2),
                      "RETROSPECTIVE_ONLY", binary=True)
    pd.DataFrame(audit).to_parquet(RESEARCH_DIR / "duplicate_audit.parquet", index=False)
    flags.to_parquet(RESEARCH_DIR / "retrospective_groups.parquet", index=False)
    review.save(RESEARCH_DIR / "duplicate_signals.parquet")


def _nearest(x, order, lo, hi, minimum, route, require_route):
    """Bounded groups, no pairwise matrix. Compare jointly observed cells only."""
    n, width = x.shape
    result = np.full((n, 6), np.nan, np.float32)
    observed = np.zeros(n, np.int32)
    for i in range(n):
        for col in range(width):
            observed[i] += int(np.isfinite(x[i, col]))
    for i in range(n):
        if observed[i] < minimum:
            continue
        best, common_best, best_match, near, eligible, mask = np.inf, 0, 0., 0, 0, -1.
        for j in range(lo[i], hi[i]):
            k = order[j]
            if i == k or observed[k] < minimum or (require_route and route[i] != route[k]):
                continue
            common, delta, equal = 0, 0., 0
            for col in range(width):
                a, b = x[i, col], x[k, col]
                if np.isfinite(a) and np.isfinite(b):
                    common += 1
                    delta += abs(a-b)
                    equal += int(a == b)
            union = observed[i]+observed[k]-common
            if common < minimum or 2*common < union:
                continue
            d = delta/common
            eligible += 1
            near += int(d <= .1)
            mask = max(mask, common/union)
            if d < best or (d == best and common > common_best):
                best, common_best, best_match = d, common, equal/common
        if eligible:
            result[i, 0] = best
            result[i, 1] = common_best
            result[i, 2] = best_match
            result[i, 3] = near/eligible
            result[i, 4] = mask
            result[i, 5] = eligible
    return result


def neighbour_bounds(t, backwards, window=10, limit=64):
    """All peers at a start tick, or up to limit earlier completions, including
    the entire boundary tie. Never split a time tie using Id or file order.
    """
    order = np.argsort(t, kind="stable")
    time = t[order]
    left = np.searchsorted(time, t, side="left")
    if not backwards:
        hi = np.searchsorted(time, t, side="right")
        return order, left, hi
    low_tick = time[np.maximum(left-limit, 0)]
    lo = np.searchsorted(time, np.maximum(t-window, low_tick), side="left")
    return order, lo, left


def _local_history(x, order, time, window):
    """One robust reference per completed tick. No arbitrarily split ties."""
    n = len(x)
    out = np.full((n, 6), np.nan, np.float32)
    values, t = x[order].astype(np.float64), time[order]
    i, total, second = 0, 0., 0.
    while i < n:
        j = i+1
        while j < n and t[j] == t[i]:
            j += 1
        if i >= 5:
            a = max(0, i-window)
            while a > 0 and t[a-1] == t[a]:
                a -= 1
            block = values[a:i]
            median = np.median(block)
            mad = np.median(np.abs(block-median))*1.4826
            local = block.std()
            mu = total/i
            scale = np.sqrt(max(0., second/i-mu*mu))
            den = mad if mad > 1e-8 else local
            if den <= 1e-8:
                den = scale
            for k in range(i, j):
                r = order[k]
                v = values[k]
                rank = 0.
                for h in range(a, i):
                    rank += (values[h] < v)+.5*(values[h] == v)
                out[r, 0] = rank/len(block)
                out[r, 1] = abs(v-median)/den if den > 1e-8 else np.nan
                out[r, 2] = abs(v-mu)/scale if scale > 1e-8 else np.nan
                out[r, 3] = abs(median-mu)/scale if scale > 1e-8 else np.nan
                out[r, 4] = mad
                out[r, 5] = t[i]-t[i-1]
        for k in range(i, j):
            total += values[k]
            second += values[k]**2
        i = j
    return out


def _robust_scale(x, warm):
    train = x[warm]
    if not len(train):
        return np.nan, np.nan
    center = np.median(train)
    scale = np.median(np.abs(train-center))*1.4826
    if scale <= 1e-8:
        scale = np.std(train)
    return center, scale if scale > 1e-8 else 1.


def _review_sparse(review, key, family, st, ids, x, status):
    """Keep absent sensors undefined. AP always includes every eligible product."""
    from feature_selection import early_bins
    finite = np.isfinite(x)
    index = ids[finite]
    code, cuts = early_bins(x[finite], review.window[index] == 0)
    t = review.table(index, code, len(cuts)+2)
    review.evaluate(key, family, st, t, status, cuts=json.dumps(cuts.tolist()))


def _station_matrix(cols, fields, rows, review, kind):
    keep = np.zeros(len(rows), bool)
    for key in fields:
        keep[cols[key][:, 0]] = True
    ids = np.flatnonzero(keep).astype(np.int32)
    where = np.cumsum(keep, dtype=np.int32)-1
    x = np.full((len(ids), len(fields)), np.nan, np.float32)
    for j, f in enumerate(fields):
        p = cols[f]
        k = np.asarray(p[:, 0])
        values = p[:, 1].astype(np.float64)
        if kind == "date":
            values -= rows.start.to_numpy()[k]
        center, scale = _robust_scale(values, review.window[k] == 0)
        x[where[k], j] = (values-center)/scale
    return ids, x


def similarity_review():
    import data_understanding as du
    from numba import njit
    nearest = njit(_nearest)
    rows, train, review = du.review_context()
    routes = pd.read_parquet(RESEARCH_DIR / "active_routes.parquet", columns=["Id", "route"])
    need(np.array_equal(routes.Id, rows.Id), "Route alignment")
    start, end = rows.start.to_numpy(), rows.end.to_numpy()
    route = routes.route.to_numpy()
    summaries = np.full((len(rows), 52), np.nan, np.float32)
    details = []
    comparisons = {"Id": rows.Id}
    def compare(x, ids, st, family, minimum, modes):
        if not len(ids):
            return
        for label, ticks, limit, same_route in modes:
            previous = ticks > 0
            bounds = neighbour_bounds(end[ids] if previous else start[ids], previous, ticks, limit)
            status = "UNVERIFIED" if previous else "RETROSPECTIVE_ONLY"
            if same_route:
                status = "RETROSPECTIVE_ONLY"
            res = nearest(x, *bounds, minimum, route[ids], same_route)
            prefix = f"{st}/{label}"
            for j, attr in enumerate(("distance","common","sensor_exact_share","density","jaccard","neighbors")):
                _review_sparse(review, prefix+"/"+attr, family, st, ids, res[:, j], status)
            for name, cutoff in (("exact", 0.), ("near", .1)):
                flag = np.zeros(len(rows), bool)
                flag[ids] = res[:, 0] <= cutoff
                review.signal(prefix+"/"+name, family, st, flag, status, binary=True)
            good = np.isfinite(res[:, 0])
            taken = good & (~review.fit[ids]) & review.outside[ids]
            if family in ("cross_station", "reference12", "route_similarity"):
                comparisons[prefix+"/distance"] = res[:, 0].copy()
                comparisons[prefix+"/common"] = res[:, 1].copy()
            details.append(dict(station=st, family=family, context=label, dimensions=x.shape[1],
                                min_required=minimum, eligible=int(good.sum()), val_outside=int(taken.sum()),
                                mean_common=res[taken, 1].mean() if taken.any() else np.nan,
                                min_common=res[good, 1].min() if good.any() else np.nan))
    modes = [("same_start", 0, 0, False), ("past", 10, 24, False)]
    policy = pd.read_csv(du.PREP / "duplicate_constant_handling/01_feature_policy.csv")
    for kind in ("numeric", "date"):
        cols = du.sparse_columns(kind, rows, train)
        for st, group in policy[policy.modality == kind].groupby("station"):
            j = station_key(st)[1]
            if kind == "date" and j not in (42, 46):
                continue
            fields = group.feature.tolist()
            ids, x = _station_matrix(cols, fields, rows, review, kind)
            observed = np.isfinite(x).sum(axis=1)
            summaries[ids, j] = np.divide(np.nansum(np.abs(x), axis=1), observed,
                                           out=np.full(len(ids), np.nan), where=observed > 0)
            compare(x, ids, st, "station_similarity", min(3, len(fields)), modes)
            if j % 5 == 0 or j in (29, 30):
                log(f"Similarity {st}: {len(fields)} {kind}, {len(ids):,} rows")
            del x
        if kind == "numeric":
            fields = REFERENCE_12
            ids, values = _station_matrix(cols, fields, rows, review, kind)
            x = np.full((len(rows), len(fields)), np.nan, np.float32)
            x[ids] = values
            del values
            compare(x, review.all_rows, "reference12", "reference12", 5,
                    [modes[0], ("past_0.1",10,256,False), ("past_1",100,256,False), ("past_5",500,256,False)])
            del x
        del cols
    for line, a, b in [("L0",0,24),("L1",24,26),("L2",26,29),("L3",29,52)]:
        compare(summaries[:, a:b].copy(), review.all_rows, line, "line_similarity",
                1 if line in ("L1", "L2") else 2, modes)
    compare(summaries, review.all_rows, "plant", "cross_station", 4, modes)
    compare(summaries, review.all_rows, "route", "route_similarity", 4,
            [("same_start",0,0,True), ("past",500,128,True)])
    pd.DataFrame(comparisons).to_parquet(RESEARCH_DIR / "peer_distances.parquet", index=False)
    pd.DataFrame(details).to_parquet(RESEARCH_DIR / "similarity_support.parquet", index=False)
    review.save(RESEARCH_DIR / "similarity_signals.parquet")


def _sensor_delta(values, order, t):
    """Nearest measurement at the previous distinct completion tick of this sensor."""
    out = np.full(len(values), np.nan, np.float32)
    i, prev = 0, 0
    while i < len(order):
        j = i+1
        while j < len(order) and t[order[j]] == t[order[i]]:
            j += 1
        if i > 0:
            for r in range(i, j):
                d = np.inf
                for k in range(prev, i):
                    d = min(d, abs(values[order[r]]-values[order[k]]))
                out[order[r]] = d
        prev, i = i, j
    return out


def history_review():
    import data_understanding as du
    from numba import njit
    local, delta = njit(_local_history), njit(_sensor_delta)
    rows, train, review = du.review_context()
    end = rows.end.to_numpy()
    cols = du.sparse_columns("numeric", rows, train)
    profiles = pd.read_parquet(du.EDA / "numeric_analysis/active_profile.parquet")
    # One broadly observed sensor per station, plus two drift probes. Fixed before reading outcomes.
    anchors = set(profiles.sort_values(["fit_n", "feature"], ascending=[False, True])
                  .drop_duplicates("station").feature) | {"L3_S29_F3407", "L3_S30_F3704"}
    comparison = []
    for st, frame in profiles.groupby("station", sort=False):
        duplicate = st in ("L3_S29", "L3_S30")
        if duplicate:
            hashes = np.full(len(rows), 14695981039346656037, np.uint64)
            active = np.zeros(len(rows), bool)
        for j, key in enumerate(frame.feature, 1):
            pair = cols[key]
            idx = np.asarray(pair[:, 0])
            values = np.asarray(pair[:, 1], dtype=np.float64)/du.SCALE["numeric"]
            if duplicate:
                active[idx] = True
                token = (np.uint64(j) << np.uint64(32)) | pair[:, 1].astype(np.uint32).astype(np.uint64)
                hashes[idx] = (hashes[idx] ^ token)*np.uint64(1099511628211)
            t = end[idx]
            order = np.argsort(t, kind="stable")
            gap = delta(values, order, t)
            _review_sparse(review, "sensor_delta/"+key, "sensor_neighbor", st, idx, gap, "UNVERIFIED")
            if key in anchors and len(idx):
                res = local(values, order, t, 100)
                for i, label in enumerate(("local_rank","robust_z","expanding_z","regime_shift","mad","tick_gap")):
                    _review_sparse(review, label+"/"+key, "dynamic_history", st, idx, res[:, i], "UNVERIFIED")
                for window, stats in zip([10,100,500], sensor_history(t, values, np.ones(len(t), bool),
                                                                      [10,100,500], 5)):
                    _review_sparse(review, f"rolling_{window}/"+key, "rolling_z", st, idx,
                                   np.abs(stats[-1]), "UNVERIFIED")
        if duplicate:
            query = active & ~review.fit
            prior = np.full(len(rows), np.nan, np.float32)
            prior[active] = strict_frequency(hashes[active], end[active])
            hit = np.isin(hashes[query], hashes[active & review.fit])
            label = f"v4_seq_{st}_all_count_log"
            frozen = pd.read_parquet(du.PREP / "v4_features/validation.parquet", columns=["Id",label])
            need(np.array_equal(frozen.Id, rows.Id[~review.fit]), "V4 misalignment")
            actual = frozen[label].to_numpy()[active[~review.fit]]
            need(np.array_equal(hit, actual > 0), "V4 exact-history mismatch")
            comparison.append(dict(station=st, fields=len(frame), fit=(active & review.fit).sum(),
                                   validation=query.sum(), fixed_hit=hit.sum(),
                                   dynamic_hit=(prior[query] > 0).sum(), v4_zero=(actual == 0).sum()))
            review.signal("dynamic_exact/"+st, "station_exact", st, prior, "UNVERIFIED")
        if len(frame) > 30:
            log(f"History {st}, {len(frame)} sensors")
    pd.DataFrame(comparison).to_parquet(RESEARCH_DIR / "history_shift.parquet", index=False)
    review.save(RESEARCH_DIR / "history_signals.parquet")


def earlier_same_start(start, end):
    """For each row, all group members with strictly earlier completion."""
    stride = int(end.max())+1
    key = start.astype(np.int64)*stride
    complete = key+end
    order = np.argsort(complete, kind="stable")
    s = complete[order]
    return order, np.searchsorted(s, key), np.searchsorted(s, complete)


def peer_review():
    """Audit overlap of retrospective signals, and a past-only same-start variant."""
    import data_understanding as du
    from numba import njit
    from sklearn.metrics import average_precision_score
    rows, train, review = du.review_context()
    dist = pd.read_parquet(RESEARCH_DIR / "peer_distances.parquet")
    groups = pd.read_parquet(RESEARCH_DIR / "retrospective_groups.parquet")
    need(np.array_equal(rows.Id, dist.Id) and np.array_equal(rows.Id, groups.Id), "Peer alignment")
    names = REFERENCE_12
    source = du.sparse_columns("numeric", rows, train)
    ids, values = _station_matrix(source, names, rows, review, "numeric")
    x = np.full((len(rows), len(names)), np.nan, np.float32)
    x[ids] = values
    del values, source
    bounds = earlier_same_start(rows.start.to_numpy(), rows.end.to_numpy())
    prior = njit(_nearest)(x, *bounds, 5, review.all_rows, False)
    dist["reference12/same_start_past/distance"] = prior[:, 0]
    review.signal("reference12/same_start_past/distance", "same_start_past", "plant", prior[:, 0])
    plant = dist["plant/same_start/distance"].to_numpy() == 0
    numeric = groups.numeric_size.to_numpy() == 2
    other = groups.numeric_size.to_numpy() == 1
    ref = dist["reference12/same_start/distance"].to_numpy() <= .0861
    flags = {"plant_exact":plant, "numeric_pair":numeric, "near12":ref, "pair_and_plant":numeric & plant,
             "plant_without_pair":plant & ~numeric, "plant_singleton":plant & other,
             "plant_without_near12":plant & ~ref, "near12_without_plant":ref & ~plant,
             "plant_or_near12":plant | ref, "pair_or_plant":numeric | plant,
             "strict_near12":prior[:, 0] <= .0861}
    records = []
    for label, flag in flags.items():
        status = "UNVERIFIED" if label == "strict_near12" else "RETROSPECTIVE_ONLY"
        review.signal("overlap/"+label, "peer_overlap", "plant", flag, status, binary=True)
    for col in dist.columns:
        if not col.endswith("/distance"):
            continue
        # Direction is predeclared, no Validation optimization. Missing comes last.
        score = -dist[col].to_numpy()
        defined = np.isfinite(score)
        score = np.where(defined, score, -1e20)
        for w in range(5):
            mask = (review.window == w) & review.outside
            y = review.outcome[mask, 0]
            ap = average_precision_score(y, score[mask])
            records.append(dict(signal=col, window=w, n=len(y), defects=y.sum(), ap=ap,
                                ap_ratio=ap/y.mean(), coverage=defined[mask].mean()))
    pd.DataFrame(records).to_parquet(RESEARCH_DIR / "distance_ap.parquet", index=False)
    review.save(RESEARCH_DIR / "peer_signals.parquet")



def view_context(rows,ids,out):
    """Rehydrate the label-free, projected parts of the flow and peer audits."""
    import data_understanding as du
    r=pd.read_parquet(RESEARCH_DIR/"active_routes.parquet")
    peer=pd.read_parquet(RESEARCH_DIR/"peer_distances.parquet")
    need(np.array_equal(rows.Id,r.Id) and np.array_equal(rows.Id,peer.Id),"context order")
    end=rows.end.to_numpy()
    n=len(end)
    def save(name,values):
        frame=pd.DataFrame({k:np.asarray(v,np.float32) for k,v in values.items()},copy=False)
        frame.insert(0,"Id",rows.Id)
        frame.to_parquet(out/(name+".parquet"),compression="zstd",index=False)
        values.clear()
    a={}
    for key in peer.columns[1:]:
        prefix="retro_" if "same_start" in key or key.startswith("route/") else "peer_"
        name=prefix+key.replace("/","_").replace(".","p")
        a[name]=peer[key]
        if key.endswith("distance"):
            a[name+"_exact"]=peer[key]==0
            a[name+"_near"]=peer[key]<=.1
    for key in ("route_prior","edges","max_elapsed","min_frequency"):
        a["retro_"+key]=r[key]
    a["retro_route_rarity"]=-np.log1p(r.route_prior)
    del peer
    patterns=[]
    for kind,width in du.WIDTH.items():
        with np.load(du.COLUMNS/("active_"+kind+".npz")) as z:
            need(np.array_equal(z["ids"],rows.Id),"cache order")
            a["mask_"+kind+"_observed"]=z["observed"]
            a["mask_"+kind+"_missing_ratio"]=1-z["observed"]/width
            a["peer_"+kind+"_prior"]=strict_frequency(z["signature"],end)
            patterns.append(z["pattern"])
            a["mask_"+kind+"_pattern_prior"]=strict_frequency(patterns[-1],end)
    a["mask_joint_prior"]=strict_frequency(patterns[0]^patterns[1]^patterns[2],end)
    a["mask_prefix_prior"]=strict_frequency(r.prefix.to_numpy()^patterns[0],end)
    save("peers",a)
    gap,counts=plain_counts(plain_index(end),end,[10,100,500])
    for width,c in zip((10,100,500),counts): a[f"flow_throughput_{width}"]=c
    a["flow_density_shift"]=np.log1p(counts[1])-np.log1p((counts[2]-counts[1])/4)
    a["flow_gap"]=gap
    a["flow_prefix_count"]=r.prefix_prior
    a["flow_prefix_rarity"]=-np.log1p(r.prefix_prior)
    cache=pq.ParquetFile(du.EDA/"station_analysis/cache/station_timestamps.parquet")
    stations=sorted([k[:-6] for k in cache.schema.names if k.endswith("_first")],key=station_key)
    take=np.full(len(ids),-1,np.int32)
    take[np.searchsorted(ids,rows.Id)]=np.arange(n)
    second=np.zeros(n,np.uint64)
    totals=np.zeros((n,4),np.uint8)
    focus=(21,24,25,29,30,32,33,35,38)
    for i in focus:
        for key in ("offset","duration"): a[f"flow_S{i}_{key}"]=np.full(n,np.nan,np.float32)
    for key in ("transition","wait","prefix_duration"): a["flow_"+key]=np.full(n,np.nan,np.float32)
    at=0
    for batch in cache.iter_batches(batch_size=12000,columns=["Id"]+[k+"_"+v for v in ("first","last") for k in stations],use_threads=False):
        stop=at+len(batch)
        need(np.array_equal(batch.column(0).to_numpy(),ids[at:stop]),"timestamps")
        good=take[at:stop]>=0
        ix=take[at:stop][good]
        at=stop
        x=batch.to_pandas().iloc[good,1:].to_numpy()
        f,l=x[:,:52],x[:,52:]
        s=np.nanmin(f,axis=1)
        tie=f==s[:,None]
        e=np.max(np.where(tie,l,-np.inf),axis=1)
        t=np.min(np.where(f>s[:,None],f,np.inf),axis=1)
        second[ix]=np.sum((f==t[:,None]).astype(np.uint64) << np.arange(52,dtype=np.uint64),axis=1)
        t[~np.isfinite(t)]=np.nan
        a["flow_transition"][ix]=t-s
        a["flow_wait"][ix]=np.maximum(t-e,0)
        a["flow_prefix_duration"][ix]=e-s
        for i in focus:
            a[f"flow_S{i}_offset"][ix]=f[:,i]-s
            a[f"flow_S{i}_duration"][ix]=l[:,i]-f[:,i]
        for j,(lo,hi) in enumerate(((0,24),(24,26),(26,29),(29,52))):
            totals[ix,j]=np.isfinite(f[:,lo:hi]).sum(axis=1)
    for j in range(4): a[f"mask_line{j}_count"]=totals[:,j]
    a["mask_station_count"]=totals.sum(axis=1)
    a["flow_first_edge_prior"]=strict_frequency(r.prefix.to_numpy()*np.uint64(1099511628211)^second,end)
    save("flow",a)


def view_history(rows,ids,window,out):
    """W0 is an inner reference in every training fold. Never use outcomes."""
    from numba import njit
    from types import SimpleNamespace
    import data_understanding as du
    local,nearest=njit(_local_history),njit(_nearest)
    cols=du.sparse_columns("numeric",rows,ids)
    end=rows.end.to_numpy()
    n=len(end)
    for station in (21,24,25,29,30,32,33,35,38):
        path=out/f"station_{station}.parquet"
        if path.exists(): continue
        fields=[k for k in cols if f"_S{station}_" in k]
        if not fields: continue
        a={"Id":rows.Id}
        tag=f"S{station}_"
        active=np.zeros(n,bool)
        hashes=np.full(n,14695981039346656037,np.uint64)
        anchor=max(fields,key=lambda k:np.sum(window[cols[k][:,0]]==0))
        for j,key in enumerate(fields,1):
            p=cols[key]
            i=p[:,0]
            active[i]=True
            token=(np.uint64(j)<<np.uint64(32))|p[:,1].astype(np.uint32).astype(np.uint64)
            hashes[i]=(hashes[i]^token)*np.uint64(1099511628211)
        def put(key,i,v):
            a[key]=np.full(n,np.nan,np.float32)
            a[key][i]=v
        ix=np.flatnonzero(active)
        matches=strict_frequency(hashes[ix],end[ix])
        put("hist_match_"+tag,ix,matches)
        if station in (29,30):
            base=pd.read_parquet(du.PREP/"v4_features/validation.parquet",columns=["Id",f"v4_seq_L3_S{station}_all_count_log"])
            need(np.array_equal(base.Id,rows.Id[window==4]),"V4 validation ids")
            fixed=np.isin(hashes[ix[window[ix]==4]],hashes[ix[window[ix]!=4]])
            need(np.array_equal(fixed,base.iloc[:,1].to_numpy()[active[window==4]]>0),"fixed history")
            print(station,"fixed/dynamic",fixed.sum(),(matches[window[ix]==4]>0).sum(),flush=True)
        i,v=cols[anchor].T
        t=end[i]
        x=v.astype(float)/du.SCALE["numeric"]
        res=local(x,np.argsort(t,kind="stable"),t,100)
        for j,key in enumerate(("rank","robust","expanding","regime","mad","tick_gap")):
            put("hist_"+key+"_"+anchor,i,res[:,j])
        rolling=next(sensor_history(t,x,np.ones(len(i),bool),[100]))
        for key,stat in zip(("density","mean","std","delta","z"),rolling):
            put("hist_rolling_"+key+"_"+anchor,i,stat)
        del res,rolling
        # Accumulate statistics column by column even at wide stations.
        count=np.zeros(n,np.int16)
        sums=np.zeros(n); squares=np.zeros(n); largest=np.zeros(n)
        for key in fields:
            i,v=cols[key].T
            center,scale=_robust_scale(v,window[i]==0)
            if not np.isfinite(center): continue
            z=np.clip((v-center)/scale,-30,30)
            count[i]+=1
            sums[i]+=z
            squares[i]+=z*z
            largest[i]=np.maximum(largest[i],np.abs(z))
        good=count>0
        avg=sums[good]/count[good]
        put("num_mean_"+tag,good,avg)
        put("num_std_"+tag,good,np.sqrt(np.maximum(0,squares[good]/count[good]-avg**2)))
        put("num_absmax_"+tag,good,largest[good])
        a["mask_n_"+tag]=count
        if station in (29,30):
            probe=sorted(fields,key=lambda k:-np.sum(window[cols[k][:,0]]==0))[:8]
            i,x=_station_matrix(cols,probe,rows,SimpleNamespace(window=window),"numeric")
            bounds=neighbour_bounds(end[i],True,10,24)
            r=nearest(x,*bounds,3,np.zeros(len(i),np.uint64),False)
            for j,k in enumerate(("distance","common","exact_share","density","jaccard","neighbors")):
                put("peer_"+tag+k,i,r[:,j])
            del x,r,bounds
        frame=pd.DataFrame(a,copy=False)
        frame.to_parquet(path.with_suffix(".tmp"),index=False,compression="zstd")
        path.with_suffix(".tmp").replace(path)
        print(tag,anchor,len(fields),flush=True)
        a.clear()
        del frame


# ---------------------------------------------------------------------------
# B_full Extended Retrospective Data Mining (label-safe, chunked, reusable)
# ---------------------------------------------------------------------------
import data_understanding as du
EXT_ROOT = du.EDA / "station_production_flow"
EXT_BASE = du.ROOT / "results/modeling/mv_20261228_01"


def _ext_windows(rows):
    import feature_selection as fs
    return fs.review_windows(rows)


def _ext_quality_table(rows, win, values, name, family, availability="RETROSPECTIVE_ONLY",
                       outside_only=True):
    """Univariate quality of one candidate signal, Fit-W1..W3 selection + Validation diagnostic."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    y=rows.Response.to_numpy(); ext=rows.outside.to_numpy()
    mask=ext if outside_only else np.ones(len(rows),bool)
    s=np.asarray(values,dtype=np.float64)
    ok=mask&np.isfinite(s)
    rows_out=[]
    for tag,m in [("W0",ok&(win==0)),("W1",ok&(win==1)),("W2",ok&(win==2)),
                  ("W3",ok&(win==3)),("Val",ok&(win==4))]:
        scope=mask & (win=={"W0":0,"W1":1,"W2":2,"W3":3,"Val":4}[tag])
        missing=100*(1-m.sum()/scope.sum()) if scope.any() else np.nan
        if m.sum()<50 or y[m].sum()<5 or y[m].sum()==m.sum():
            rows_out.append(dict(signal=name,family=family,availability=availability,window=tag,
                                 n=int(m.sum()),bad=int(y[m].sum()),missing_pct=missing,
                                 ap=np.nan,ap_ratio=np.nan,lift=np.nan,roc=np.nan,ks=np.nan))
            continue
        yy=y[m]; ss=s[m]; base=float(yy.mean())
        order=np.argsort(-ss,kind="stable"); k=max(1,int(np.ceil(.1*len(yy))))
        lift=float(yy[order[:k]].mean()/base)
        ap=float(average_precision_score(yy,ss))
        from sklearn.metrics import roc_curve
        roc=float(roc_auc_score(yy,ss))
        fpr,tpr,_=roc_curve(yy,ss)
        rows_out.append(dict(signal=name,family=family,availability=availability,window=tag,
                             n=int(m.sum()),bad=int(yy.sum()),missing_pct=missing,
                             ap=ap,ap_ratio=ap/base,lift=lift,roc=roc,ks=float(np.max(np.abs(tpr-fpr)))))
    return rows_out



def _ext_matrix(rows, base, fold_id=4, return_indices=False):
    """
    Build compact feature representation from a specified fold.

    Each fold uses its own existing feature store.
    Matrix rows follow ViewFold.use, not the original rows order.
    """

    import gc
    import v5_modeling as v5

    base = Path(base)

    need(
        fold_id in (1, 2, 3, 4),
        f"Invalid fold: {fold_id}"
    )

    store = v5.ViewFold(
        rows,
        fold_id,
        EXT_BASE,
        store=base
    )

    available = set(store.spec["columns"])

    # Fixed sensor candidates
    sensor_candidates = (
        "L1_S24_F1844",
        "L1_S24_F1723",
        "L1_S24_F1604",
        "L1_S24_F1695",
        "L1_S24_F1846",
        "L3_S29_F3407",
        "L3_S30_F3704",
        "L3_S33_F3859",
        "L3_S33_F3865",
        "L3_S34_F3876",
        "L3_S30_F3829",
        "L1_S24_F1700"
    )

    sensors = [
        c for c in sensor_candidates
        if c in available
    ]

    # Missingness and coverage
    extra = [
        k for k in store.spec["columns"]
        if k.startswith((
            "mask_line",
            "mask_station",
            "mask_numeric_",
            "mask_categorical_",
            "observed_"
        ))
    ][:16]

    # Station interaction flags
    flags = [
        k for k in store.spec["columns"]
        if k.startswith("maskx_")
    ][:12]

    names = list(
        dict.fromkeys(sensors + extra + flags)
    )

    need(
        len(sensors) > 0,
        f"No sensors available in W{fold_id}"
    )

    need(
        len(names) > 0,
        f"Empty feature representation W{fold_id}"
    )

    use = np.asarray(
        store.use,
        dtype=np.int64
    ).copy()

    train_indices = np.asarray(
        store.tr,
        dtype=np.int64
    ).copy()

    test_indices = np.asarray(
        store.te,
        dtype=np.int64
    ).copy()

    need(
        np.array_equal(
            use,
            np.r_[train_indices, test_indices]
        ),
        "Invalid fold row order"
    )

    need(
        len(np.unique(use)) == len(use),
        "Duplicate fold row indices"
    )

    # Allocate once to reduce RAM
    X = np.empty(
        (len(use), len(names)),
        dtype=np.float32
    )

    for j, name in enumerate(names):

        col = store.column(name)

        need(
            len(col) == len(use),
            f"Invalid column length: {name}"
        )

        X[:, j] = col

        del col

    print(
        f"[EXT_MATRIX] W{fold_id}",
        f"rows={len(use):,}",
        f"train={len(train_indices):,}",
        f"test={len(test_indices):,}",
        f"sensors={len(sensors)}",
        f"masks={len(extra)}",
        f"flags={len(flags)}",
        f"features={len(names)}",
        f"RAM={X.nbytes / 1024**2:.2f} MiB",
        flush=True
    )

    del store
    gc.collect()

    if return_indices:

        return (
            names,
            X,
            use,
            train_indices,
            test_indices
        )

    # Backward compatibility with existing callers.
    # Do not silently return incorrectly aligned rows.
    need(
        np.array_equal(
            use,
            np.arange(len(rows))
        ),
        "Matrix is not aligned with rows. "
        "Use return_indices=True and align rows explicitly."
    )

    return names, X



def ext_association(rows, win, out, min_support=.005):
    """FP-Growth association rules on W0 outside cohort; OOT validated on W1-W3."""
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    from scipy.stats import fisher_exact
    path=out/"association_rules.parquet"
    if path.is_file(): return pd.read_parquet(path)
    routes=pd.read_parquet(EXT_ROOT/"active_routes.parquet")
    need(np.array_equal(routes.Id.to_numpy(),rows.Id.to_numpy()),"route alignment")
    w0=np.flatnonzero((win==0)&rows.outside.to_numpy())
    rng=np.random.default_rng(42); sample=rng.choice(w0,min(120000,len(w0)),replace=False)
    st=np.asarray(routes.stations.to_numpy(),dtype=np.uint64)
    items={f"S{j}":((st[sample]>>np.uint64(j))&np.uint64(1)).astype(np.uint8) for j in range(52)}
    names,X=_ext_matrix(rows,EXT_BASE)
    q0=np.nanquantile(X[w0],.75,axis=0)
    for j,k in enumerate(names[:12]):
        if k.startswith("L"): items["hi_"+k]=(X[sample,j]>=q0[j]).astype(np.uint8)
    for j,k in enumerate(names[12:28]):
        if k.startswith("mask"): items[k]=(X[sample,j]>0).astype(np.uint8)
    df=pd.DataFrame(items)
    df=df.loc[:,df.sum()>0]
    need(df.shape[1]>=50,"association items")
    freq=fpgrowth(df,min_support=min_support,use_colnames=True,max_len=3)
    if freq.empty: return pd.DataFrame()
    rules=association_rules(freq,metric="lift",min_threshold=1.15,num_itemsets=len(freq))
    rules=rules[rules.consequents.apply(len)==1].copy()
    if rules.empty: return pd.DataFrame()
    y=rows.Response.to_numpy().astype(bool); ext=rows.outside.to_numpy()
    oot=np.flatnonzero(np.isin(win,[1,2,3])&ext)
    a_str=rules.antecedents.apply(lambda z:"|".join(sorted(z))).to_numpy()
    c_str=rules.consequents.apply(lambda z:next(iter(z))).to_numpy()
    st_all=np.asarray(routes.stations.to_numpy(),dtype=np.uint64)
    def evaluate(ix):
        flags={}
        for s in set(a_str):
            mask=np.ones(len(ix),bool)
            for p in s.split("|"):
                if p.startswith("S"): mask&=(st_all[ix]>>np.uint64(int(p[1:])))&np.uint64(1)>0
                elif p.startswith("hi_"):
                    j=names.index(p[3:]); mask&=X[ix,j]>=q0[j]
                else:
                    j=names.index(p); mask&=X[ix,j]>0
            flags[s]=mask
        return flags
    f_oot=evaluate(oot)
    res=[]
    for i,r in enumerate(rules.itertuples()):
        a=a_str[i]; c=c_str[i]
        if c.startswith("S"): cm=(st_all[oot]>>np.uint64(int(c[1:])))&np.uint64(1)>0
        elif c.startswith("hi_"):
            j=names.index(c[3:]); cm=X[oot,j]>=q0[j]
        else:
            j=names.index(c); cm=X[oot,j]>0
        am=f_oot[a]; sel=am&cm; bad=y[oot]; base=float(bad.mean())
        if sel.sum()<30 or bad[sel].sum()<3: continue
        lift=float(bad[sel].mean()/base)
        p=float(fisher_exact([[int(bad[sel].sum()),int((~bad[sel]).sum())],
                              [int(bad[am&~cm].sum()),int((~bad[am&~cm]).sum())]],alternative="greater")[1])
        res.append(dict(antecedent=a,consequent=c,support=r.support,confidence=r.confidence,
                        lift=r.lift,leverage=r.leverage,conviction=r.conviction,
                        oot_n=int(sel.sum()),oot_bad=int(bad[sel].sum()),oot_lift=lift,oot_p=p))
    out_df=pd.DataFrame(res).sort_values(["oot_lift","support"],ascending=False).head(300)
    if len(out_df):
        from statsmodels.stats.multitest import multipletests
        out_df["q"]=multipletests(out_df.oot_p.to_numpy(),method="fdr_bh")[1]
    out_df.to_parquet(path,index=False)
    print("association",len(freq),len(rules),len(out_df),flush=True)
    return out_df


def station_betweenness(trans, size=52):
    """Brandes centrality on the undirected warm-up transition graph."""
    from collections import deque
    adj = [set() for _ in range(size)]
    for row in trans.itertuples():
        if row.reference <= 0:
            continue
        left, right = row.edge.split(">")
        def nodes(group):
            values = [int(re.fullmatch(r"(?:L\d+_)?S(\d+)", name).group(1))
                      for name in group.split("+")]
            need(all(0 <= a < size for a in values), "Station out of range")
            return values
        for a in nodes(left):
            for b in nodes(right):
                if a != b:
                    adj[a].add(b)
                    adj[b].add(a)
    central = np.zeros(size)
    for source in range(size):
        queue = deque([source])
        stack = []
        pred = [[] for _ in adj]
        count = np.zeros(size)
        count[source] = 1
        dist = np.full(size, -1)
        dist[source] = 0
        while queue:
            i = queue.popleft()
            stack.append(i)
            for j in adj[i]:
                if dist[j] < 0:
                    dist[j] = dist[i] + 1
                    queue.append(j)
                if dist[j] == dist[i] + 1:
                    pred[j].append(i)
                    count[j] += count[i]
        dependency = np.zeros(size)
        for j in reversed(stack):
            for i in pred[j]:
                dependency[i] += count[i] / count[j] * (1 + dependency[j])
            if j != source:
                central[j] += dependency[j]
    return central / max(1, (size - 1) * (size - 2))


def ext_graph(rows, win, out):
    """Sparse product-station / product-product(tie) / 52-node station-transition graphs."""
    routes=pd.read_parquet(EXT_ROOT/"active_routes.parquet")
    need(np.array_equal(routes.Id.to_numpy(),rows.Id.to_numpy()),"route alignment")
    trans=pd.read_parquet(EXT_ROOT/"transition_counts.parquet")
    between=station_betweenness(trans)
    st=np.asarray(routes.stations.to_numpy(),dtype=np.uint64)
    start=rows.start.to_numpy(); group_size=pd.Series(start).map(pd.Series(start).value_counts()).to_numpy()
    peer=pd.read_parquet(EXT_ROOT/"peer_distances.parquet")
    need(np.array_equal(peer.Id.to_numpy(),rows.Id.to_numpy()),"peer alignment")
    feats=pd.DataFrame({"Id":rows.Id.to_numpy(),
                        "graph_station_degree":np.array([int(bin(int(x)).count("1")) for x in st],np.int16),
                        "graph_tie_component":group_size.astype(np.int32),
                        "graph_same_start_dist":peer["reference12/same_start/distance"].to_numpy(np.float32),
                        "graph_plant_same_start_dist":peer["plant/same_start/distance"].to_numpy(np.float32),
                        "graph_route_same_start_dist":peer["route/same_start/distance"].to_numpy(np.float32),
                        "graph_past_dist":peer["plant/past/distance"].to_numpy(np.float32)})
    # Station betweenness aggregated per product via 52-bit vector
    central=np.zeros(len(st))
    for j,value in enumerate(between):
        central += value*((st>>np.uint64(j))&np.uint64(1))
    feats["graph_station_between"]=(central/np.maximum(1,feats.graph_station_degree)).astype(np.float32)
    feats.to_parquet(out/"graph_features.parquet",index=False)
    q=[]
    for c in feats.columns:
        if c=="Id":continue
        q.extend(_ext_quality_table(rows,win,feats[c].to_numpy(),c,"graph"))
    pd.DataFrame(q).to_parquet(out/"graph_signals.parquet",index=False)
    print("graph",len(st),len(q),flush=True)
    return feats


def ext_clustering(rows, win, out):
    """MiniBatchKMeans + DBSCAN on outside-F3850 compact representation."""
    from sklearn.cluster import MiniBatchKMeans, DBSCAN
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    names,X=_ext_matrix(rows,EXT_BASE)
    w0=np.flatnonzero((win==0)&rows.outside.to_numpy())
    med=np.nanmedian(X[w0],axis=0); mad=np.nanmedian(np.abs(X[w0]-med),axis=0)*1.4826
    mad=np.where(np.isfinite(mad)&(mad>1e-8),mad,1.)
    Xn=np.clip((X-med)/mad,-10,10).astype(np.float32)
    Xn[~np.isfinite(Xn)]=0.
    rng=np.random.default_rng(42); fit_ix=rng.choice(w0,min(180000,len(w0)),replace=False)
    y=rows.Response.to_numpy(); ext=rows.outside.to_numpy()
    record=[]; assign=pd.DataFrame({"Id":rows.Id.to_numpy()})
    for k in (8,16,32):
        km=MiniBatchKMeans(n_clusters=k,batch_size=4096,n_init=3,random_state=42).fit(Xn[fit_ix])
        lab=km.predict(Xn)
        assign[f"k{k}"]=lab.astype(np.int16)
        sub=rng.choice(np.flatnonzero(ext),4000,replace=False)
        sil=float(silhouette_score(Xn[sub],lab[sub])); db=float(davies_bouldin_score(Xn[sub],lab[sub]))
        ch=float(calinski_harabasz_score(Xn[sub],lab[sub]))
        for c in range(k):
            m=(lab==c)&ext
            if m.sum()<100:continue
            base=float(y[(win>=1)&(win<=3)&ext].mean())
            oot=m&(win>=1)&(win<=3)
            lift=float(y[oot].mean()/base) if oot.sum()>=50 and y[oot].sum()>=3 else np.nan
            record.append(dict(method="MiniBatchKMeans",k=k,cluster=c,silhouette=sil,davies_bouldin=db,
                               calinski_harabasz=ch,w0_n=int((m&(win==0)).sum()),w0_bad=int(y[m&(win==0)].sum()),
                               oot_n=int(oot.sum()),oot_bad=int(y[oot].sum()),oot_lift=lift))
    db_ix=rng.choice(w0,min(20000,len(w0)),replace=False)
    from sklearn.neighbors import NearestNeighbors
    d6=NearestNeighbors(n_neighbors=6,n_jobs=2).fit(Xn[db_ix]).kneighbors(Xn[db_ix])[0][:,-1]
    eps=float(np.quantile(d6,.90))
    db=DBSCAN(eps=eps,min_samples=60,n_jobs=2).fit_predict(Xn[db_ix])
    assign["dbscan"]=-1
    assign.loc[db_ix,"dbscan"]=db.astype(np.int16)
    record.append(dict(method="DBSCAN",k=int(len(set(db))-1*( -1 in db)),cluster=-1,
                       silhouette=np.nan,davies_bouldin=np.nan,calinski_harabasz=np.nan,
                       w0_n=int(len(db_ix)),w0_bad=int(y[db_ix].sum()),oot_n=0,oot_bad=0,
                       oot_lift=np.nan,eps=float(eps)))
    tab=pd.DataFrame(record); tab.to_parquet(out/"cluster_signals.parquet",index=False)
    assign.to_parquet(out/"cluster_assignments.parquet",index=False)
    print("clustering",len(km.cluster_centers_),len(db_ix),eps,flush=True)
    return tab


def ext_anomaly(rows, win, out):
    """IsolationForest + LOF + robust MAD anomaly on outside cohort."""
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    names,X=_ext_matrix(rows,EXT_BASE)
    w0=np.flatnonzero((win==0)&rows.outside.to_numpy())
    med=np.nanmedian(X[w0],axis=0); mad=np.nanmedian(np.abs(X[w0]-med),axis=0)*1.4826
    mad=np.where(np.isfinite(mad)&(mad>1e-8),mad,1.)
    Z=np.clip((X-med)/mad,-10,10).astype(np.float32); Z[~np.isfinite(Z)]=0.
    rng=np.random.default_rng(42); ix=rng.choice(w0,min(90000,len(w0)),replace=False)
    iso=IsolationForest(n_estimators=80,max_samples=4096,contamination="auto",random_state=42,n_jobs=2).fit(Z[ix])
    iso_score=-iso.score_samples(Z).astype(np.float32)
    sub=rng.choice(ix,min(40000,len(ix)),replace=False)
    lof=LocalOutlierFactor(n_neighbors=20,novelty=True,n_jobs=2).fit(Z[sub])
    lof_score=-lof.score_samples(Z).astype(np.float32)
    zs=np.abs(Z[:,:12]); mad_max=np.nanmax(zs,axis=1); mad_mean=np.nanmean(zs,axis=1)
    frame=pd.DataFrame({"Id":rows.Id.to_numpy(),"anom_iso":iso_score,"anom_lof":lof_score,
                        "anom_mad_max":mad_max.astype(np.float32),"anom_mad_mean":mad_mean.astype(np.float32)})
    frame.to_parquet(out/"anomaly_scores.parquet",index=False)
    q=[]
    for c in frame.columns:
        if c!="Id":q.extend(_ext_quality_table(rows,win,frame[c].to_numpy(),c,"anomaly"))
    pd.DataFrame(q).to_parquet(out/"anomaly_signals.parquet",index=False)
    print("anomaly",len(frame),len(q),flush=True)
    return frame


def ext_shift(rows, win, out):
    """PSI / KS / JS / Wasserstein across windows and CUSUM change points."""
    from scipy.stats import ks_2samp, wasserstein_distance
    from scipy.spatial.distance import jensenshannon
    names,X=_ext_matrix(rows,EXT_BASE)
    windows={t:np.flatnonzero(win==t) for t in range(5)}
    rng=np.random.default_rng(42)
    sample={t:rng.choice(ix,min(20000,len(ix)),replace=False) for t,ix in windows.items() if len(ix)}
    def psi(a,b):
        edges=np.quantile(a,[0,.1,.3,.5,.7,.9,1.]); edges=np.unique(edges)
        if len(edges)<3:return 0.
        pa=np.histogram(a,edges)[0]/len(a); pb=np.histogram(b,edges)[0]/len(b)
        pa=np.clip(pa,1e-6,None);pb=np.clip(pb,1e-6,None)
        return float(np.sum((pb-pa)*np.log(pb/pa)))
    rec=[]
    for j,k in enumerate(names):
        for t in range(4):
            if t+1 not in sample:continue
            a=X[sample[t],j]; b=X[sample[t+1],j]
            a=a[np.isfinite(a)];b=b[np.isfinite(b)]
            if len(a)<100 or len(b)<100:continue
            hist_a=np.histogram(a,bins=20,range=(np.quantile(np.r_[a,b],.01),np.quantile(np.r_[a,b],.99)))[0]+1
            hist_b=np.histogram(b,bins=20,range=(np.quantile(np.r_[a,b],.01),np.quantile(np.r_[a,b],.99)))[0]+1
            rec.append(dict(feature=k,period=f"W{t}>W{t+1}",psi=psi(a,b),
                            ks=float(ks_2samp(a,b).statistic),js=float(jensenshannon(hist_a/hist_a.sum(),hist_b/hist_b.sum())**2),
                            wasserstein=float(wasserstein_distance(a,b))))
    pd.DataFrame(rec).to_parquet(out/"shift_signals.parquet",index=False)
    # CUSUM on daily defect rate and on F3407 mean (anonymous Date units)
    days=np.rint(rows.start.to_numpy()/100.).astype(np.int32)
    y=rows.Response.to_numpy()
    tab=pd.DataFrame({"day":days,"y":y,"F3407":X[:,names.index("L3_S29_F3407")] if "L3_S29_F3407" in names else np.nan})
    daily=tab.groupby("day").agg(n=("y","size"),bad=("y","sum"),mean_f=("F3407","mean"))
    daily=daily[daily.n>=200]
    def cusum(v,threshold=3.):
        v=np.nan_to_num(v,nan=0.); mu=np.mean(v); sd=np.std(v)+1e-9; z=(v-mu)/sd
        c=0.;idx=[]
        for i,zi in enumerate(z):
            c=max(0.,c+zi)
            if c>threshold:
                idx.append(int(daily.index[i]));c=0.
        return idx
    cp=[]
    for col in ("bad","mean_f"):
        rr=daily[col]/(daily.n if col=="bad" else 1.)
        for d in cusum(rr.to_numpy()): cp.append(dict(series=col,change_point_date=d))
    pd.DataFrame(cp).to_csv(out/"change_points.csv",index=False)
    print("shift",len(rec),len(cp),flush=True)
    return pd.DataFrame(rec)


def observed_patterns(ticks):
    """Yield each contiguous one- to three-edge pattern once per product."""
    masks = {}
    for j, tick in enumerate(ticks.tolist()):
        if tick >= 0:
            masks[tick] = masks.get(tick, 0) | (1 << j)
    groups = [masks[t] for t in sorted(masks)]
    return {tuple(groups[i:i+w]) for w in (2, 3, 4) for i in range(len(groups)-w+1)}


def ext_sequence(rows, win, out, min_count=200):
    """Count observed paths per product. Screen on Fit, test on Validation."""
    from collections import defaultdict
    from scipy.stats import fisher_exact
    from statsmodels.stats.multitest import multipletests

    stream = pq.ParquetFile(du.EDA/"station_analysis/cache/station_timestamps.parquet")
    cols = sorted([c for c in stream.schema.names if c.endswith("_first")],
                  key=lambda c: station_key(c[:-6]))
    need([station_key(c[:-6])[1] for c in cols] == list(range(52)), "Unexpected stations")
    ids = pd.Index(rows.Id)
    outside = rows.outside.to_numpy()
    y = rows.Response.to_numpy()
    val = win == 4
    seen = np.zeros(len(rows), bool)
    counts = defaultdict(lambda: [0, 0, 0, 0])
    for batch in stream.iter_batches(batch_size=12000, columns=["Id"]+cols):
        frame = batch.to_pandas()
        ix = ids.get_indexer(frame.pop("Id"))
        use = (ix >= 0) & outside[ix]
        pos = ix[use]
        need(not seen[pos].any() and len(pos) == len(np.unique(pos)), "Repeated Id")
        seen[pos] = True
        times = np.rint(frame.to_numpy()[use] * 100)
        times = np.where(np.isfinite(times), times, -1).astype(np.int32)
        for i, ticks in zip(pos, times):
            offset = 2 if val[i] else 0
            for pattern in observed_patterns(ticks):
                cell = counts[pattern]
                cell[offset] += 1
                cell[offset+1] += int(y[i])
    need(np.array_equal(seen, outside), "Missing station timestamps")
    yy = y[outside & val]
    total, bad = len(yy), int(yy.sum())
    base = float(y[outside & ~val].mean())
    def decode(mask):
        return "+".join(c[:-6] for j, c in enumerate(cols) if mask & (1 << j))
    rec = []
    for pattern, (n, b, nv, bv) in counts.items():
        if n < min_count or b < 3:
            continue
        p = fisher_exact([[bv, nv-bv], [bad-bv, total-nv-bad+bv]], alternative="greater").pvalue
        rec.append(dict(pattern=" > ".join(map(decode, pattern)), ngram=len(pattern)-1,
                        fit_n=n, fit_bad=b, fit_lift=b/n/base, oot_n=nv, oot_bad=bv,
                        oot_lift=bv/nv/(bad/total) if nv else np.nan, oot_p=p))
    df = pd.DataFrame(rec)
    if len(df):
        df["q"] = multipletests(df.oot_p.to_numpy(), method="fdr_bh")[1]
        df = df.sort_values(["q", "fit_n"], ascending=[True, False])
    df.to_parquet(out/"sequence_patterns.parquet", index=False)
    print("sequence", len(counts), len(df), flush=True)
    return df


def ext_retro_groups(rows, win, out):
    """Multi-resolution same-start/same-end/same-station/batch retrospective group statistics."""
    peer=pd.read_parquet(EXT_ROOT/"peer_distances.parquet")
    groups=pd.read_parquet(EXT_ROOT/"retrospective_groups.parquet")
    need(np.array_equal(peer.Id.to_numpy(),rows.Id.to_numpy()),"peer alignment")
    start=rows.start.to_numpy(); end=rows.end.to_numpy(); y=rows.Response.to_numpy()
    w0=win==0
    feats=pd.DataFrame({"Id":rows.Id.to_numpy()})
    def group_stats(key,tag):
        s=pd.Series(key); cnt=s.map(s.value_counts()).to_numpy(np.float32)
        feats["retro_"+tag+"_size"]=cnt
        # Strict-rank within group by end Date (ties get same average rank); label-free
        tmp=pd.DataFrame({"g":key,"e":end}); tmp["r"]=tmp.groupby("g")["e"].rank(method="average",pct=True)
        feats["retro_"+tag+"_rank"]=tmp.r.to_numpy(np.float32)
        # Fit-W0 leave-one-out smoothed defect rate (for retrospective B only)
        tab=pd.DataFrame({"g":key[w0],"y":y[w0]}).groupby("g")["y"].agg(["sum","size"])
        need(w0.sum()>1,"Empty warmup")
        prior=(y[w0].sum()-w0*y)/(w0.sum()-w0.astype(int)); alpha=50.
        tot=s.map(tab["sum"]).fillna(0).to_numpy(np.float64); n=s.map(tab["size"]).fillna(0).to_numpy(np.float64)
        is_w0=w0.astype(float)
        loo=(tot-is_w0*y)/(n-is_w0+alpha)+alpha*prior/(n-is_w0+alpha)
        feats["retro_"+tag+"_loo_prior"]=loo.astype(np.float32)
    group_stats(start,"start")
    group_stats(end,"end")
    group_stats(np.floor(start/10.).astype(np.int64),"start_b10")
    group_stats(np.floor(start/50.).astype(np.int64),"start_b50")
    group_stats(np.floor(start/100.).astype(np.int64),"start_b100")
    group_stats(groups.start_size.to_numpy(),"start_exact_size")
    for k in ("reference12/same_start/distance","plant/same_start/distance","route/same_start/distance",
              "reference12/same_start/common","plant/same_start/common","route/same_start/common"):
        feats["retro_"+k.replace("/","_")]=peer[k].to_numpy(np.float32)
    feats.to_parquet(out/"retro_extended.parquet",index=False)
    q=[]
    for c in feats.columns:
        if c=="Id":continue
        q.extend(_ext_quality_table(rows,win,feats[c].to_numpy(),c,"retro_ext"))
    pd.DataFrame(q).to_parquet(out/"retro_extended_signals.parquet",index=False)
    print("retro_ext",len(feats.columns)-1,len(q),flush=True)
    return feats


def ext_batch(rows, win, out):
    """Inferred production batches: temporal proximity + line set + missing signature."""
    routes=pd.read_parquet(EXT_ROOT/"active_routes.parquet")
    groups=pd.read_parquet(EXT_ROOT/"retrospective_groups.parquet")
    need(np.array_equal(routes.Id.to_numpy(),rows.Id.to_numpy()),"route alignment")
    start=rows.start.to_numpy(); y=rows.Response.to_numpy(); w0=win==0
    key=(np.floor(start/10.).astype(np.int64).astype(str)+"|"+routes.lines.astype(str)+"|"+
         (groups.missing_size.to_numpy()//10).astype(str))
    s=pd.Series(key); size=s.map(s.value_counts()).to_numpy(np.float32)
    tab=pd.DataFrame({"g":key[w0],"y":y[w0]}).groupby("g")["y"].agg(["sum","size"])
    prior=float(y[w0].mean()); alpha=100.
    tot=s.map(tab["sum"]).fillna(0).to_numpy(float); n=s.map(tab["size"]).fillna(0).to_numpy(float)
    is_w0=w0.astype(float)
    loo=((tot-is_w0*y)/(n-is_w0+alpha)+alpha*prior/(n-is_w0+alpha)).astype(np.float32)
    feats=pd.DataFrame({"Id":rows.Id.to_numpy(),"batch_inferred_size":size,
                        "batch_inferred_loo_prior":loo,
                        "batch_route_prior":routes.route_prior.to_numpy(np.float32),
                        "batch_prefix_prior":routes.prefix_prior.to_numpy(np.float32)})
    feats.to_parquet(out/"batch_features.parquet",index=False)
    q=[]
    for c in feats.columns:
        if c!="Id":q.extend(_ext_quality_table(rows,win,feats[c].to_numpy(),c,"batch"))
    pd.DataFrame(q).to_parquet(out/"batch_signals.parquet",index=False)
    print("batch",len(np.unique(key)),len(q),flush=True)
    return feats


def ext_candidate_set(rows,out):
    """Curated B_full Extended feature proposal (no classifier trained)."""
    spec=bm.read_json(EXT_BASE/"W4"/"matrix.json")
    base=list(spec["sets"]["B_full"])
    q=pd.read_parquet(out/"extended_quality.parquet").set_index("signal")
    cl=pd.read_parquet(out/"cluster_signals.parquet")
    sig=cl[(cl.q<.05)&cl.oot_lift.notna()].sort_values("oot_lift",ascending=False)
    new=[]
    for name in ["retro_plant_same_start_common","retro_route_same_start_common",
                 "retro_reference12_same_start_common","retro_start_b50_rank",
                 "graph_past_dist","graph_tie_component","anom_iso","batch_inferred_loo_prior"]:
        if name not in q.index or q.loc[name]["status"]=="DROP":continue
        r=q.loc[name]
        new.append(dict(feature=name,source="extended_quality.parquet",status=r["status"],
                        availability="RETROSPECTIVE_ONLY",min_oot_ap_ratio=float(r.min_oot_ap_ratio),
                        min_oot_lift=float(r.min_oot_lift),val_lift=float(r.val_lift)))
    for _,r in sig.head(4).iterrows():
        new.append(dict(feature=f"cluster_k{int(r.k)}_c{int(r.cluster)}_flag",
                        source="cluster_assignments.parquet / cluster_signals.parquet",status="REVIEW",
                        availability="RETROSPECTIVE_ONLY",min_oot_ap_ratio=None,
                        min_oot_lift=float(r.oot_lift),val_lift=None,q=float(r.q)))
    ar=pd.read_parquet(out/"association_rules.parquet")
    top=ar[(ar.q<.05)&(ar.oot_lift>1.8)].sort_values("oot_lift",ascending=False).head(1)
    if len(top):
        t=top.iloc[0]
        new.append(dict(feature="assoc_"+t.antecedent.replace("|","_")+"__"+t.consequent,
                        source="association_rules.parquet",status="REVIEW",availability="RETROSPECTIVE_ONLY",
                        rule=t.antecedent+" -> "+t.consequent,oot_lift=float(t.oot_lift),q=float(t.q)))
    proposal=dict(base_experiment="mv_20261228_01/B_full",base_columns=base,base_count=len(base),
                  new_candidates=new,new_count=len(new),total=len(base)+len(new),
                  availability="RETROSPECTIVE_ONLY",prediction_horizon_verified=False,
                  holdout_used=False,trained=False,
                  split_designs=[
                    dict(name="Temporal_AS_OF",description="Giữ nguyên split V3 60/20/20 + purge; chỉ AS_OF"),
                    dict(name="Temporal_RETROSPECTIVE",description="Cùng split V3; thêm retro_* và tín hiệu cùng mốc trong phạm vi Fit+Val"),
                    dict(name="StratifiedRandom_Normal",description="Chuẩn bị đối chứng ngẫu nhiên phân tầng trên Fit+Val đã phê duyệt, không dùng Holdout"),
                    dict(name="StratifiedRandom_RETROSPECTIVE",description="Ngẫu nhiên phân tầng + RETROSPECTIVE; đánh giá inductive vs transductive"),
                    dict(name="GroupSplit_RETROSPECTIVE",description="Nhóm theo chữ ký trùng/start-group để chặn group leakage")])
    bm.put_json(out/"candidate_features.json",proposal)
    return dict(base=len(base),new=len(new))


def ext_audit(rows,out):
    """Statistical FDR, redundancy, availability and label-perturbation audit for extended mining."""
    from scipy.stats import spearmanr, fisher_exact
    from statsmodels.stats.multitest import multipletests
    out=Path(out); y=rows.Response.to_numpy(); ext=rows.outside.to_numpy()
    # 1. Cluster-lift BH-FDR (W1-W3 outside)
    cl=pd.read_parquet(out/"cluster_signals.parquet")
    q=cl[cl.oot_lift.notna()].copy()
    if len(q):
        comparison=ext & np.isin(_ext_windows(rows),[1,2,3])
        total,bad=int(comparison.sum()),int(y[comparison].sum())
        p=[]
        for b,n,t in zip(q.oot_bad.to_numpy(),q.oot_n.to_numpy(),q.oot_lift.to_numpy()):
            if not np.isfinite(t) or n<50: p.append(1.);continue
            p.append(float(fisher_exact([[int(b),int(max(0,n-b))],
                                         [int(bad-b),int(total-n-bad+b)]],alternative="greater")[1]))
        cl["oot_p"]=1.;cl.loc[q.index,"oot_p"]=p
        cl["q"]=multipletests(cl.oot_p.to_numpy(),method="fdr_bh")[1]
        cl.to_parquet(out/"cluster_signals.parquet",index=False)
    # 2. Redundancy vs existing B_full score (Validation outside diagnostic only)
    bfull=pd.read_parquet(EXT_BASE/"validation.parquet",columns=["Id","B_full"])
    bf=pd.Series(bfull.B_full.to_numpy(),index=bfull.Id).reindex(rows.Id).to_numpy()
    val=rows.part.to_numpy()==1
    red=[]
    for name in ("graph_features","anomaly_scores","cluster_assignments","retro_extended","batch_features"):
        p=out/(name+".parquet")
        if not p.is_file():continue
        d=pd.read_parquet(p)
        need(np.array_equal(d.Id.to_numpy(),rows.Id.to_numpy()),"extended Id alignment "+name)
        for c in d.columns:
            if c=="Id":continue
            s=pd.to_numeric(d[c],errors="coerce").to_numpy(float)
            m=val&ext&np.isfinite(s)&np.isfinite(bf)
            if m.sum()<1000 or np.nanstd(s[m])<1e-12:continue
            r=float(spearmanr(s[m],bf[m]).statistic)
            red.append(dict(feature=c,module=name,val_n=int(m.sum()),spearman_vs_bfull=r,
                            availability="RETROSPECTIVE_ONLY",status="REVIEW" if abs(r)<.9 else "DROP_REDUNDANT"))
    pd.DataFrame(red).to_parquet(out/"extended_redundancy.parquet",index=False)
    audit=dict(rows=int(len(rows)),holdout_labels_read=False,
               prediction_horizon_verified=False,qa_label_time_verified=False,
               label_perturbation_invariant=None,
               id_alignment_checked=len(red),
               availability={"AS_OF":[],"RETROSPECTIVE_ONLY":["retro_extended","batch_features","graph_features",
                             "cluster_assignments","anomaly_scores","association_rules","sequence_patterns"],
                             "FORBIDDEN":["Response","neighbor_response","Id_as_predictor","conflict_pair_flag"]},
               fdr_methods=["fisher_exact_one_sided","benjamini_hochberg"],
               notes="No perturbation test in this routine. Validation statistics are diagnostic only.")
    bm.put_json(out/"extended_audit.json",audit)
    return audit


def extended_mining(rows,out):
    """Orchestrate all missing retrospective mining directions with checkpoints."""
    import time,psutil
    from pathlib import Path
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    tic=time.perf_counter(); win=_ext_windows(rows)
    ext_association(rows,win,out); print("A assoc",round(time.perf_counter()-tic,1),flush=True)
    ext_graph(rows,win,out); print("B graph",round(time.perf_counter()-tic,1),flush=True)
    ext_clustering(rows,win,out); print("C cluster",round(time.perf_counter()-tic,1),flush=True)
    ext_anomaly(rows,win,out); print("D anomaly",round(time.perf_counter()-tic,1),flush=True)
    ext_shift(rows,win,out); print("E shift",round(time.perf_counter()-tic,1),flush=True)
    ext_sequence(rows,win,out); print("F sequence",round(time.perf_counter()-tic,1),flush=True)
    ext_retro_groups(rows,win,out); print("G retro",round(time.perf_counter()-tic,1),flush=True)
    ext_batch(rows,win,out); print("H batch",round(time.perf_counter()-tic,1),flush=True)
    # Consolidated quality table, Fit-W1..W3 stability + BH-FDR on outside cohort
    frames=[]
    for p in out.glob("*_signals.parquet"):
        d=pd.read_parquet(p)
        if "window" in d: frames.append(d)
    qual=pd.concat(frames,ignore_index=True)
    q_rows=[]
    for name,g in qual.groupby("signal"):
        oot=g[g.window.isin(["W1","W2","W3"])]
        val=g[g.window=="Val"]
        q_rows.append(dict(family=g.family.iloc[0],signal=name,
                           availability=g.availability.iloc[0],oot_ap=oot.ap.mean(),
                           min_oot_ap_ratio=oot.ap_ratio.min(),max_oot_lift=oot.lift.max(),
                           min_oot_lift=oot.lift.min(),oot_support=int(oot.n.max()),
                           val_ap=val.ap.iloc[0] if len(val) else np.nan,
                           val_lift=val.lift.iloc[0] if len(val) else np.nan))
    q=pd.DataFrame(q_rows)
    q["status"]=np.where((q.min_oot_ap_ratio>=1.05)&(q.min_oot_lift>1.02)&(q.oot_support>=500),"KEEP",
                 np.where((q.min_oot_ap_ratio>=1.01)|(q.val_lift>1.1),"REVIEW","DROP"))
    q=q.sort_values(["min_oot_ap_ratio","min_oot_lift"],ascending=False)
    q.to_parquet(out/"extended_quality.parquet",index=False)
    # Vietnamese-labelled summary plot
    top=q[q.status=="KEEP"].head(18)
    if len(top):
        fig,ax=plt.subplots(figsize=(10,max(4.5,len(top)*.32+1)))
        t=top.sort_values("min_oot_ap_ratio")
        ax.barh(t.signal,t.min_oot_ap_ratio,color="#2874A0")
        ax.axvline(1.,ls="--",c="k")
        ax.set(xlabel="AP/nền thấp nhất trên W1–W3 (ngoài F3850)",title="Chất lượng tín hiệu khai phá mới · Bosch V3")
        fig.tight_layout();fig.savefig(out/"P01_extended_quality.png",dpi=150);plt.close(fig)
    stats=dict(runtime_seconds=round(time.perf_counter()-tic,1),
               peak_mib=round(psutil.Process().memory_info().peak_wset/2**20,1),
               windows=int(len(np.unique(win))),rows=int(len(rows)),
               signals=int(len(q)),keep=int((q.status=="KEEP").sum()),
               review=int((q.status=="REVIEW").sum()),drop=int((q.status=="DROP").sum()))
    bm.put_json(out/"extended_summary.json",stats)
    ext_audit(rows,out)
    stats["candidate_set"]=ext_candidate_set(rows,out)
    bm.put_json(out/"extended_summary.json",stats)
    print("EXTENDED DONE",stats,flush=True)
    return stats



# Reference-only, retrospective Bosch experiments. Separate from the AS_OF feature store.
R5_SENSORS = ["L3_S30_F3514","L0_S9_F200","L3_S29_F3430","L0_S11_F314","L0_S0_F18","L3_S35_F3896","L0_S12_F350","L3_S36_F3918","L0_S0_F20","L3_S30_F3684","L1_S24_F1632","L0_S2_F48","L3_S29_F3345","L0_S18_F449","L0_S21_F497","L3_S29_F3433","L3_S30_F3764","L0_S1_F24","L3_S30_F3554","L0_S11_F322","L3_S30_F3564","L3_S29_F3327","L0_S2_F36","L0_S9_F180","L3_S33_F3855","L0_S0_F4","L0_S21_F477","L0_S5_F114","L0_S6_F122","L1_S24_F1122","L0_S9_F165","L0_S18_F439","L1_S24_F1490","L0_S6_F132","L3_S29_F3379","L3_S29_F3336","L0_S3_F80","L3_S30_F3749","L1_S24_F1763","L0_S10_F219"]
R3_SENSORS = ["L3_S32_F3850","L3_S33_F3855","L3_S33_F3857","L3_S33_F3859","L3_S33_F3865","L3_S33_F3867","L3_S33_F3869","L3_S33_F3871","L3_S33_F3873","L3_S34_F3876","L3_S34_F3878","L3_S34_F3880","L3_S34_F3882","L1_S24_F1723","L1_S24_F1846","L3_S38_F3952","L3_S30_F3494","L2_S27_F3129","L3_S30_F3754","L2_S26_F3069","L3_S30_F3744"]
FIT_SIZE = 690157


def competition_cache(root, out):
    """Keep labels only for IDs on the frozen Fit whitelist. Dates and signatures are transductive."""
    import hashlib
    raw = root/"data/raw"
    base = root/"results/data_understanding"
    cache = base/"cross_modality_analysis/cache"
    out.mkdir(parents=True,exist_ok=True)
    bm.need(shutil.disk_usage(out).free>2_000_000_000, "Disk space")
    ids = np.load(cache/"active_numeric.npz")["ids"][:FIT_SIZE].astype(np.int32)
    bm.need((np.diff(ids)>0).all(), "Fit order")
    # Feature coverage on the first 10k unlabeled records, including pandas' tie order.
    pilot = pd.read_csv(raw/"train_date.csv",nrows=10000).drop(columns="Id")
    counts = pilot.count().reset_index().sort_values(0,ascending=False)
    stations = counts["index"].str.split("_").str[1]
    chosen = counts["index"][~stations.duplicated()].tolist()
    date_names = [k for k in pilot if k in chosen]
    bm.need(len(date_names)==52, "R5 station columns")
    del pilot
    for split in ("train","test"):
        dst = out/(split+"_order.parquet")
        if dst.exists():
            continue
        z = np.load(base/f"date_analysis/cache/{split}_date_aggregates.npz")
        keys = z["ids"].astype(np.int32)
        n = len(keys)
        frame = pd.DataFrame(dict(Id=keys, start=z["first"], end=z["last"]))
        target = np.full(n,-1,np.int8)
        if split=="train":
            pos = np.searchsorted(keys,ids)
            bm.need(np.array_equal(keys[pos],ids),"Fit whitelist")
            target[pos] = -2
        signatures = np.empty(n, dtype="V16")
        with (raw/f"{split}_numeric.csv").open("rb", buffering=4<<20) as stream:
            header=next(stream).strip().split(b",")
            bm.need((header[-1]==b"Response")==(split=="train"),"header")
            for j,line in enumerate(stream):
                key,_,body = line.rstrip(b"\r\n").partition(b",")
                if int(key)!=keys[j]:
                    raise ValueError("Raw Id")
                if split=="train":
                    stop=body.rfind(b",")
                    if target[j]==-2:
                        target[j]=int(body[stop+1:])
                    body=body[:stop]
                signatures[j]=hashlib.blake2b(body,digest_size=16).digest()
        bm.need(j+1==n and (target>=-1).all(),"Raw coverage")
        frame["sig1"],frame["sig2"] = signatures.view("uint64").reshape(-1,2).T
        if split=="train":
            bm.need(np.isin(target[pos],[0,1]).all() and target[pos].sum()==5091,"Fit labels")
            pd.DataFrame(dict(Id=ids,Response=target[pos])).to_parquet(out/"fit_labels.parquet",index=False)
        print(split, "numeric signatures",flush=True)
        # First observed column in file order, not chronological minimum.
        first = np.full(n,-1,np.int16)
        first_t = np.full(n,np.nan,np.float32)
        sel = np.empty((n,52),np.float32)
        seen = 0
        for block in pd.read_csv(raw/f"{split}_date.csv", chunksize=6000,dtype=np.float32):
            sl=slice(seen,seen+len(block))
            bm.need(np.array_equal(block.pop("Id"),keys[sl]),"Date alignment")
            v=block.to_numpy()
            ok=np.isfinite(v)
            idx=ok.argmax(axis=1)
            first[sl]=np.where(ok.any(axis=1),idx,-1)
            first_t[sl]=v[np.arange(len(v)),idx]
            sel[sl]=block[date_names].to_numpy()
            seen+=len(block)
            if seen%300000==0:
                print(split,seen,flush=True)
        bm.need(seen==n,"date length")
        frame["first_col"]=pd.Series(first).where(first>=0).bfill().fillna(-1).astype(np.int16)
        frame["first_time"]=first_t
        reps=pd.DataFrame(sel,columns=date_names)
        frame["rep_start"]=reps.min(axis=1)
        if split=="train":
            reps.iloc[pos].reset_index(drop=True).assign(Id=ids).to_parquet(out/"fit_dates.parquet",index=False)
        tmp=dst.with_suffix(".tmp")
        frame.to_parquet(tmp,index=False)
        tmp.replace(dst)
        del sel,frame,reps,signatures
        gc.collect()



def competition_column(root, kind, name, n):
    cache=root/"results/data_understanding/cross_modality_analysis/cache"
    with np.load(cache/f"active_{kind}.npz") as z:
        j=list(z["names"]).index(name)
        lo,hi=z["offsets"][j:j+2]
    arr=np.load(cache/f"active_{kind}.npy",mmap_mode="r")[lo:hi]
    arr=arr[arr[:,0]<n]
    col=np.full(n,np.nan,np.float32)
    col[arr[:,0]]=arr[:,1]/dict(numeric=1e6,date=100,categorical=1)[kind]
    return col


def bosch_series(ids, start):
    """Statfactory getSeries, ordered by merged Id. Missing starts never match."""
    bm.need((np.diff(ids)>0).all(),"Id order")
    new=(np.diff(ids)!=1)|(start[1:]!=start[:-1])|~np.isfinite(start[1:])
    begin=np.r_[0,np.flatnonzero(new)+1].astype(np.int32)
    lengths=np.diff(np.r_[begin,len(ids)]).astype(np.int32)
    return begin,lengths,np.repeat(np.arange(len(begin),dtype=np.int32),lengths)


def competition_neighbors(values, order, selected, boundary=0, reverse=False, lag=1):
    """Signed current minus neighbor, or R's neighbor minus current."""
    rank=np.empty(len(order),np.int32)
    rank[order]=np.arange(len(order),dtype=np.int32)
    y=rank[selected]
    for direction in (-1,1):
        index=y+direction*lag
        valid=(index>=0)&(index<len(order))
        v=values[selected]-values[order[np.clip(index,0,len(order)-1)]]
        if reverse:
            v=-v
        v[~valid|~np.isfinite(v)]=boundary
        yield v


def competition_holdout_features(root):
    """Frozen retrospective features for independent holdout."""
    import shutil
    import inspect
    import v4_modeling as vm
    from types import SimpleNamespace

    d = vm.fixed_inputs(root)

    source = root/"results/modeling/kaggle_reproduction"
    dest = d.folder/"competition_holdout"
    dest.mkdir(exist_ok=True,parents=True)

    test = pd.read_parquet(
        root/"results/data_preparation/balanced_1_1/datasets/holdout.parquet",
        columns=["Id"]
    )

    bm.need(len(test)==1928,"Holdout size")
    bm.need(test.Id.is_unique,"Holdout duplicate IDs")
    bm.need(not test.Id.isin(d.meta.Id).any(),"Split overlap")

    target = pd.concat(
        [d.meta[["Id"]],test],
        ignore_index=True
    )

    # Reuse existing feature implementation without changing
    # its original Fit/Validation outputs.
    text = inspect.getsource(competition_fixed_1_1)

    text = text.replace(
        "def competition_fixed_1_1(root):",
        "def projected(root):"
    )

    text = text.replace(
        "d = vm.fixed_inputs(root)",
        "d = projection"
    )

    text = text.replace(
        'd.folder/"competition_fixed"',
        'd.folder/"competition_holdout"'
    )

    text = text.replace(
        "len(frame) == 11606",
        "len(frame) == len(target)"
    )

    scope = dict(globals())

    scope["projection"] = SimpleNamespace(
        meta=target,
        folder=d.folder
    )

    exec(compile(text,"holdout_projection","exec"),scope)

    print("STEP 1/3: R1-R4",flush=True)
    scope["projected"](root)

    print("STEP 2/3: Sort and neighbors",flush=True)

    for split in ("train","test"):
        name = split+"_order.parquet"
        shutil.copy2(source/name,dest/name)

    reference_sort_views(root,dest,target)

    print("STEP 3/3: R5 neighbor",flush=True)

    raw = pd.concat([
        pd.read_parquet(
            source/f"{s}_order.parquet",
            columns=["Id","rep_start"]
        )
        for s in ("train","test")
    ],ignore_index=True)

    ids = raw.Id.to_numpy()

    pos = pd.Index(ids).get_indexer(target.Id)

    bm.need((pos>=0).all(),"Missing IDs")
    bm.need((pos<1183747).all(),"Official test ID")

    order = np.lexsort(
        (ids,raw.rep_start.to_numpy())
    )

    prev,nxt = competition_neighbors(
        ids,order,pos,boundary=0
    )

    pd.DataFrame(dict(
        Id=target.Id,
        min_Id_prev=prev,
        min_Id_next=nxt
    )).to_parquet(dest/"R5.parquet",index=False)

    import json

    sets = json.loads(
        (root/"results/modeling/competition_fixed/sets.json")
        .read_text(encoding="utf-8")
    )

    columns = sets["no_membership_top30"]

    previous = pd.read_parquet(
        d.folder/"competition_fixed/clean_candidates.parquet"
    )

    result = pd.DataFrame({"Id":target.Id})

    groups = {}

    for c in columns:
        if not c.startswith("R"):
            continue

        group,key = c.split("__",1)

        if group not in groups:
            groups[group] = pd.read_parquet(
                dest/(group+".parquet")
            )

            bm.need(
                np.array_equal(groups[group].Id,target.Id),
                group+" alignment"
            )

        result[c] = groups[group][key].to_numpy()

        old = previous[c].to_numpy()
        new = result[c].iloc[:11606].to_numpy()

        bm.need(
            np.array_equal(old,new,equal_nan=True),
            c+" replay mismatch"
        )

        print(c,"REPLAY PASS",flush=True)

    bm.need(result.shape==(13534,26),"Projection shape")

    result.iloc[11606:].reset_index(drop=True).to_parquet(
        dest/"holdout_competition25.parquet",
        index=False
    )

    print("REPLAY: 25/25 PASS",flush=True)
    print("HOLDOUT ROWS: 1928",flush=True)
    print("HOLDOUT FEATURES: 25",flush=True)
    print("HOLDOUT COMPETITION COMPLETE",flush=True)


def competition_fixed_1_1(root):
    """Retrospective R1-R4 features for frozen Fit/Validation IDs."""
    import v4_modeling as vm

    d = vm.fixed_inputs(root)
    source = root/"results/modeling/kaggle_reproduction"
    dest = d.folder/"competition_fixed"
    dest.mkdir(exist_ok=True, parents=True)

    raw = pd.concat([
        pd.read_parquet(source/"train_order.parquet"),
        pd.read_parquet(source/"test_order.parquet")
    ], ignore_index=True)

    ids = raw.Id.to_numpy()
    start = raw.start.to_numpy()
    end = raw.end.to_numpy()
    ntrain = 1183747

    target = d.meta.Id.to_numpy()
    pos = pd.Index(ids).get_indexer(target)

    bm.need(raw.Id.is_unique, "Duplicate source IDs")
    bm.need((pos >= 0).all(), "Missing target IDs")
    bm.need((pos < ntrain).all(), "Unexpected test ID")
    bm.need(np.array_equal(ids[pos], target), "ID mismatch")

    order = np.argsort(ids)
    original = np.arange(len(ids), dtype=np.int32)

    rank = np.empty(len(ids), dtype=np.int32)
    rank[order] = original

    begin, lens, g = bosch_series(ids[order], start[order])
    gid = g[rank[pos]]

    def reduce_col(arr, op):
        return op.reduceat(arr[order], begin)[gid]

    def save(name, values):
        frame = pd.DataFrame(values)
        frame["Id"] = target
        bm.need(len(frame) == 11606, "Wrong row count")
        frame.to_parquet(dest/(name+".parquet"), index=False)
        print(name, frame.shape, flush=True)

    def append_pair(z, prefix, values, sort, **kwargs):
        z[prefix+"_prev"], z[prefix+"_next"] = (
            competition_neighbors(values, sort, pos, **kwargs)
        )

    a = reduce_col(end, np.fmin)
    b = reduce_col(end, np.fmax)
    train_count = reduce_col(
        (original < ntrain).astype(np.int32), np.add
    )

    save("R1", dict(
        StartDate=start[pos],
        MinEndDate=a,
        MaxEndDate=b,
        MinTime=a-start[pos],
        MaxTime=b-start[pos],
        SeriesLen=lens[gid],
        SeriesTrainLen=train_count,
        SeriesTestLen=lens[gid]-train_count,
        EndDatesSame=a==b,
        NumAllSame=np.logical_and.reduce([
            reduce_col(raw[k].to_numpy(), np.minimum) ==
            reduce_col(raw[k].to_numpy(), np.maximum)
            for k in ("sig1","sig2")
        ])
    ))

    first_time = np.round(
        raw.first_time.to_numpy().astype(float), 2
    )
    joost = np.lexsort((
        ids, first_time, raw.first_col.to_numpy()
    ))

    z = {}
    append_pair(z, "index", ids, original)
    append_pair(z, "station", ids, joost)
    z["start_time"] = first_time[pos]
    save("R2", z)

    duration = end-start
    z = dict(
        StartTime=start[pos],
        EndTime=end[pos],
        TotalTime=duration[pos]
    )

    for name, arr in (
        ("index", original),
        ("start", start),
        ("end", end),
        ("total", duration)
    ):
        sort = original if name == "index" else np.lexsort((ids, arr))
        append_pair(z, name, ids, sort, boundary=9999999)

    save("R3", z)

    z = {}
    for key, arr in (("start", start), ("stop", end)):
        for lag in (1, 2):
            append_pair(
                z, key+str(lag), arr, order,
                reverse=True, lag=lag, boundary=np.nan
            )

    append_pair(z, "magic12", ids, original, reverse=True)
    append_pair(
        z, "magic34", ids,
        np.lexsort((ids, start)), reverse=True
    )

    save("R4", z)

    print("FIXED R1-R4 COMPLETE", flush=True)


def competition_extended_fixed_1_1(root):
    """Restore existing retrospective feature groups on frozen 1:1 IDs."""
    import shutil
    import v4_modeling as vm

    d = vm.fixed_inputs(root)
    source = root/"results/modeling/kaggle_reproduction"
    dest = d.folder/"competition_fixed"
    dest.mkdir(parents=True, exist_ok=True)

    x = d.meta[["Id"]].copy().reset_index(drop=True)

    bm.need(len(x)==11606, "Fixed population size")
    bm.need(x.Id.is_unique, "Duplicate target IDs")
    bm.need((dest/"R2.parquet").exists(), "Run R1-R4 first")

    for split in ("train", "test"):
        name = split+"_order.parquet"
        shutil.copy2(source/name, dest/name)

    raw = pd.concat([
        pd.read_parquet(dest/"train_order.parquet",
                        columns=["Id","start"]),
        pd.read_parquet(dest/"test_order.parquet",
                        columns=["Id","start"])
    ], ignore_index=True)

    ids = raw.Id.to_numpy()
    order = np.argsort(ids)
    rank = np.empty(len(ids), np.int32)
    rank[order] = np.arange(len(ids), dtype=np.int32)

    pos = pd.Index(ids).get_indexer(x.Id)
    bm.need((pos>=0).all(), "Missing target IDs")
    bm.need((pos<1183747).all(), "Unexpected official test ID")
    bm.need(np.array_equal(ids[pos],x.Id), "Target alignment")

    begin, lengths, groups = bosch_series(
        ids[order], raw.start.to_numpy()[order]
    )
    x["series"] = groups[rank[pos]]

    del raw, ids, order, rank, begin, lengths, groups, pos
    gc.collect()

    print("STEP 1/3: Sort and neighbor features", flush=True)
    reference_sort_views(root, dest, x)
    gc.collect()

    print("STEP 2/3: Station series features", flush=True)
    reference_station_series(root, dest, x)
    gc.collect()

    print("STEP 3/3: CSR features", flush=True)
    reference_csr(root, dest, x)
    gc.collect()

    expected = {
        "R3sort2":84,
        "R3num":21,
        "R1stations":107,
        "R2csr":5
    }

    for j in range(6):
        expected[f"R3neighbor{j}"] = 84 if j==5 else 42

    total = 0
    for name, count in expected.items():
        frame = pd.read_parquet(dest/(name+".parquet"))
        bm.need(frame.shape==(11606,count+1), name+" shape")
        bm.need(frame.Id.is_unique, name+" duplicate IDs")
        bm.need(np.array_equal(frame.Id,x.Id), name+" ID order")
        total += count
        print(name, frame.shape, "PASS", flush=True)

    bm.need(total==511, "Feature count")
    print("EXTENDED FEATURES:", total, flush=True)
    print("FIXED EXTENDED COMPLETE", flush=True)


def competition_remaining_fixed_1_1(root):
    """Restore remaining feature families on frozen 1:1 IDs."""
    import hashlib
    import v4_modeling as vm

    d = vm.fixed_inputs(root)
    x = d.meta.reset_index(drop=True).copy()
    dest = d.folder/"competition_fixed"
    source = root/"results/modeling/kaggle_reproduction"
    base = root/"results/data_understanding"
    cache = base/"cross_modality_analysis/cache"

    n = len(x)
    fit = x.split.eq("fit").to_numpy()
    target = x.Id.to_numpy()

    bm.need(n==11606 and fit.sum()==10182, "Fixed split")
    bm.need(x.Id.is_unique, "Duplicate IDs")

    def save(name, values):
        frame = pd.DataFrame(values)
        bm.need(len(frame)==n, name+" rows")
        frame["Id"] = target
        frame.to_parquet(dest/(name+".parquet"),index=False)
        print(name,frame.shape,"PASS",flush=True)

    print("STEP 1/4: Numeric and categorical views",flush=True)

    station_count = np.zeros((n,52),np.int16)
    cat_count = np.zeros((n,52),np.int16)
    encoded_sum = np.zeros(n,np.float64)
    numeric_sum = np.zeros(n,np.float64)
    signs = np.zeros((n,3),np.int16)
    cat_sum = np.zeros(n,np.int32)
    numeric_kept = 0

    for kind in ("numeric","categorical"):
        with np.load(cache/f"active_{kind}.npz") as z:
            keys = z["ids"]
            names = z["names"]
            offsets = z["offsets"]

        pos = pd.Index(keys).get_indexer(target)
        bm.need((pos>=0).all(),kind+" missing IDs")
        bm.need(np.array_equal(keys[pos],target),kind+" alignment")

        lookup = np.full(len(keys),-1,np.int32)
        lookup[pos] = np.arange(n,dtype=np.int32)

        raw = np.load(cache/f"active_{kind}.npy",mmap_mode="r")
        seen = set()
        codes = set()

        for j,k in enumerate(names):
            s = int(k.split("_")[1][1:])
            a = raw[offsets[j]:offsets[j+1]]
            loc = lookup[a[:,0]]
            keep = loc>=0
            ids = loc[keep]
            v = a[keep,1]

            order = np.argsort(ids)
            ids,v = ids[order],v[order]
            ix = fit[ids]

            if kind=="categorical":
                cat_count[ids,s] += 1

            digest = hashlib.sha256(
                ids[ix].tobytes()+v[ix].tobytes()
            ).digest()

            if digest in seen:
                continue
            seen.add(digest)

            station_count[ids,s] += 1

            if kind=="numeric":
                numeric_kept += 1
                numeric_sum[ids] += v/1e6
                encoded_sum[ids] += v/1e6+2

                for j2,flag in enumerate((v>0,v<0,v==0)):
                    signs[ids[flag],j2] += 1
            else:
                levels = pd.unique(v[ix])
                num = pd.Index(levels).get_indexer(v)+1

                key = hashlib.sha256(
                    ids[ix].tobytes()+num[ix].tobytes()
                ).digest()

                if key not in codes:
                    codes.add(key)
                    cat_sum[ids] += num

        del raw
        gc.collect()
        print(kind,"COMPLETE",flush=True)

    r3 = dict(
        num_sum=numeric_sum,
        positive=signs[:,0],
        negative=signs[:,1],
        zero=signs[:,2],
        missing=numeric_kept-signs.sum(axis=1)
    )

    path = np.zeros(n,np.uint64)
    for j in range(52):
        path |= (station_count[:,j]>0).astype(np.uint64)<<j
        r3[f"S{j}"] = station_count[:,j]

    freq = pd.Series(path[fit]).value_counts()
    r3["path_count"] = pd.Series(path).map(freq).fillna(0).to_numpy()

    save("R3path",r3)
    save("R4enc",dict(
        num_plus2=encoded_sum,
        cat_factor_sum=cat_sum
    ))

    print("STEP 2/4: Station timestamps",flush=True)

    stat = base/"station_analysis/cache/station_timestamps.parquet"
    keys = pd.read_parquet(stat,columns=["Id"]).Id.to_numpy()
    loc = pd.Index(keys).get_indexer(target)
    bm.need((loc>=0).all(),"Station missing IDs")

    schema = pq.ParquetFile(stat).schema.names
    date = {}

    for j in range(52):
        for suffix in (["first","last"] if j in (24,25) else ["first"]):
            name = next(c for c in schema if c.endswith(f"_S{j}_{suffix}"))
            date[name] = pd.read_parquet(
                stat,columns=[name]
            )[name].to_numpy()[loc].astype(np.float32)

    save("R4date",date)

    print("STEP 3/4: Representative dates",flush=True)

    raw = pd.concat([
        pd.read_parquet(source/f"{s}_order.parquet",
                        columns=["Id","rep_start"])
        for s in ("train","test")
    ],ignore_index=True)

    ids = raw.Id.to_numpy()
    pos = pd.Index(ids).get_indexer(target)
    bm.need((pos>=0).all() and (pos<1183747).all(),"R5 IDs")

    rep_names = [
        c for c in pq.ParquetFile(
            source/"fit_dates.parquet"
        ).schema.names if c!="Id"
    ]
    bm.need(len(rep_names)==52,"R5 columns")

    order = np.lexsort((ids,raw.rep_start.to_numpy()))
    prev,nxt = competition_neighbors(ids,order,pos,boundary=0)

    rep = np.full((n,52),np.nan,np.float32)

    seen = 0
    for block in pd.read_csv(
        root/"data/raw/train_date.csv",
        usecols=["Id"]+rep_names,
        chunksize=40000
    ):
        loc = pd.Index(target).get_indexer(block.Id)
        keep = loc>=0
        rep[loc[keep]] = block.loc[keep,rep_names].to_numpy()
        seen += int(keep.sum())

    bm.need(seen==n,"R5 date coverage")

    station = np.array([
        int(k.split("_")[1][1:]) for k in rep_names
    ])
    ok = np.isfinite(rep)&(rep>=0)

    rep_frame = pd.DataFrame(rep,columns=rep_names)

    save("R5",dict(
        min_Id_prev=prev,
        min_Id_next=nxt,
        start_station=np.where(ok.any(axis=1),station[ok.argmax(axis=1)],-1),
        end_station=np.where(ok.any(axis=1),station[51-ok[:,::-1].argmax(axis=1)],-1),
        mindate=rep_frame.min(axis=1),
        maxdate=rep_frame.max(axis=1),
        min_time_station=np.where(ok.any(axis=1),station[np.where(ok,rep,np.inf).argmin(axis=1)],-1),
        max_time_station=np.where(ok.any(axis=1),station[np.where(ok,rep,-np.inf).argmax(axis=1)],-1)
    ))

    print("STEP 4/4: Purged train-only WoE",flush=True)

    lines = np.zeros((n,4),np.int16)
    keys = np.zeros(n,np.uint64)

    for j in range(52):
        lines[:,np.searchsorted([23,25,28],j)] += cat_count[:,j]
        keys |= (cat_count[:,j]>0).astype(np.uint64)<<j

    code = pd.factorize(keys)[0]
    total = lines.sum(axis=1)
    start = x.start.to_numpy()
    end = x.end.to_numpy()
    y = x.Response.to_numpy()

    cuts = np.unique(np.quantile(
        start[fit],[.25,.5,.75],method="higher"
    ))

    features = {
        k+"_"+s:np.full(n,np.nan,np.float32)
        for k in ("station","line","path")
        for s in ("min","max","mean","std")
    }

    audit = []

    def encode(current,lower):
        train = np.flatnonzero(fit&(end<lower))

        if not len(current) or len(np.unique(y[train]))<2:
            return

        bm.need(fit[train].all(),"WoE train-only")
        bm.need(end[train].max()<start[current].min(),"WoE purge")

        audit.append(dict(
            n_train=len(train),
            n_target=len(current),
            max_end=int(end[train].max()),
            min_start=int(start[current].min()),
            validation_labels_used=0
        ))

        for key,weights in (
            ("station",cat_count),
            ("line",lines),
            ("path",None)
        ):
            def freq(label):
                ix = train[y[train]==label]
                if weights is None:
                    return np.bincount(
                        code[ix],weights=total[ix],
                        minlength=int(code.max())+1
                    )
                return weights[ix].sum(axis=0)

            good,bad = freq(0),freq(1)
            if good.sum()==0 or bad.sum()==0:
                continue

            w = reference_woe(good,bad)

            if weights is None:
                avg = w[code[current]]
                stats = [avg,avg,avg,np.where(
                    (total[current]>1)&np.isfinite(avg),0.,np.nan
                )]
            else:
                valid = np.isfinite(w)
                if not valid.any():
                    continue

                a = weights[current][:,valid]
                v = w[valid]
                mass = a.sum(axis=1)
                avg = a@v/np.maximum(mass,1)
                sq = a@(v**2)

                sd = np.sqrt(
                    np.maximum(0,sq-mass*avg**2)/
                    np.maximum(mass-1,1)
                )

                stats = [
                    np.where(a>0,v,np.inf).min(axis=1),
                    np.where(a>0,v,-np.inf).max(axis=1),
                    np.where(mass>0,avg,np.nan),
                    np.where(mass>1,sd,np.nan)
                ]

            for suffix,values in zip(
                ("min","max","mean","std"),stats
            ):
                features[key+"_"+suffix][current] = np.where(
                    np.isfinite(values)&(total[current]>0),
                    values,np.nan
                )

    edges = np.r_[-np.inf,cuts,np.inf]

    for lo,hi in zip(edges[:-1],edges[1:]):
        current = np.flatnonzero(fit&(start>=lo)&(start<hi))
        encode(current,lo)

    valid = np.flatnonzero(~fit)
    encode(valid,start[valid].min())

    save("R6",features)
    pd.DataFrame(audit).to_csv(dest/"woe_fixed_audit.csv",index=False)

    expected = dict(R3path=58,R4enc=2,R4date=54,R5=8,R6=12)

    for name,count in expected.items():
        frame = pd.read_parquet(dest/(name+".parquet"))
        bm.need(frame.shape==(n,count+1),name+" shape")
        bm.need(np.array_equal(frame.Id,target),name+" IDs")

    print("REMAINING FEATURES:",sum(expected.values()),flush=True)
    print("FIXED REMAINING COMPLETE",flush=True)


def competition_features(root,out):
    import feature_selection as fs
    x=pd.read_parquet(out/"fit_labels.parquet")
    x["Id"]=x.Id.astype(np.int64)
    cache=root/"results/data_understanding/cross_modality_analysis/cache"
    for kind in ("numeric","date","categorical"):
        bm.need(np.array_equal(x.Id,np.load(cache/f"active_{kind}.npz")["ids"][:len(x)]),kind)
    raw=pd.concat([pd.read_parquet(out/f"{s}_order.parquet") for s in ("train","test")],ignore_index=True)
    ids=raw.Id.to_numpy()
    ntrain=1183747
    bm.need(len(ids)==2367495 and raw.Id.is_unique and (np.diff(ids[:ntrain])>0).all()
            and (np.diff(ids[ntrain:])>0).all(), "Order universe")
    pos=np.searchsorted(ids[:ntrain],x.Id)
    start,end=raw.start.to_numpy(),raw.end.to_numpy()
    bm.need(np.array_equal(ids[pos],x.Id) and np.isfinite(start[pos]).all(),"Fit keys")
    x["start"]=np.rint(start[pos]*100).astype(np.int32)
    x["end"]=np.rint(end[pos]*100).astype(np.int32)
    x["part"]=np.int8(0)
    x["outside"]=np.isnan(competition_column(root,"numeric","L3_S32_F3850",len(x)))
    x["fold"]=fs.review_windows(x)
    ref=pd.read_parquet(root/"results/modeling/mv_20261228_01/fit_oof.parquet",columns=list(x.columns))
    for f in (1,2,3):
        for k in ref:
            bm.need(np.array_equal(x.loc[x.fold==f,k],ref.loc[ref.fold==f,k]),f"OOF {f} {k}")
    order=np.argsort(ids)
    rank=np.empty(len(ids),np.int32)
    rank[order]=np.arange(len(ids),dtype=np.int32)
    loc=rank[pos]
    begin,lens,g=bosch_series(ids[order],start[order])
    gid=g[loc]
    x["series"]=gid
    x["position"]=loc-begin[gid]
    x["duplicate"]=pd.factorize(pd.MultiIndex.from_frame(raw.iloc[pos][["sig1","sig2"]]))[0].astype(np.int32)
    x["date_duplicate"]=np.load(cache/"active_date.npz")["signature"][:len(x)]
    def reduce_col(arr,op):
        return op.reduceat(arr[order],begin)[gid]
    a=reduce_col(end,np.fmin)
    b=reduce_col(end,np.fmax)
    train_count=reduce_col((np.arange(len(ids))<ntrain).astype(np.int32),np.add)
    magic=dict(StartDate=start[pos],MinEndDate=a,MaxEndDate=b,MinTime=a-start[pos],MaxTime=b-start[pos],
               SeriesLen=lens[gid],SeriesTrainLen=train_count,SeriesTestLen=lens[gid]-train_count,
               EndDatesSame=a==b,NumAllSame=np.logical_and.reduce([
                   reduce_col(raw[k].to_numpy(),np.minimum)==reduce_col(raw[k].to_numpy(),np.maximum)
                   for k in ("sig1","sig2")]))
    pd.DataFrame(magic).assign(Id=x.Id).to_parquet(out/"R1.parquet",index=False)
    x.to_parquet(out/"population.parquet",index=False)
    del rank,loc,lens,g,magic,reduce_col
    begin=gid=None
    def append_pair(z,prefix,values,sort,**kwargs):
        z[prefix+"_prev"],z[prefix+"_next"]=competition_neighbors(values,sort,pos,**kwargs)
    original=np.arange(len(ids),dtype=np.int32)
    z={}
    append_pair(z,"index",ids,original)
    first_time=np.round(raw.first_time.to_numpy().astype(float),2)
    joost=np.lexsort((ids,first_time,raw.first_col.to_numpy()))
    append_pair(z,"station",ids,joost)
    z["start_time"]=first_time[pos]
    pd.DataFrame(z).assign(Id=x.Id).to_parquet(out/"R2.parquet",index=False)
    del joost,z
    duration=end-start
    z=dict(StartTime=start[pos],EndTime=end[pos],TotalTime=duration[pos])
    for name,arr in (("index",original),("start",start),("end",end),("total",duration)):
        sort=original if name=="index" else np.lexsort((ids,arr))
        append_pair(z,name,ids,sort,boundary=9999999)
    pd.DataFrame(z).assign(Id=x.Id).to_parquet(out/"R3.parquet",index=False)
    z={}
    for key,arr in (("start",start),("stop",end)):
        for lag in (1,2):
            append_pair(z,key+str(lag),arr,order,reverse=True,lag=lag,boundary=np.nan)
    append_pair(z,"magic12",ids,original,reverse=True)
    append_pair(z,"magic34",ids,np.lexsort((ids,start)),reverse=True)
    pd.DataFrame(z).assign(Id=x.Id).to_parquet(out/"R4.parquet",index=False)
    z={}
    append_pair(z,"min_Id",ids,np.lexsort((ids,raw.rep_start.to_numpy())),boundary=0)
    rep=pd.read_parquet(out/"fit_dates.parquet")
    bm.need(np.array_equal(rep.pop("Id"),x.Id),"R5 keys")
    values=rep.to_numpy()
    station=np.array([int(k.split("_")[1][1:]) for k in rep])
    # Preserve the notebook's lexical relabeling, including S10 before S2.
    lexical=np.array(sorted(station,key=lambda j:"S"+str(j)))
    ok=values>=0
    z["start_station"]=np.where(ok.any(axis=1),lexical[ok.argmax(axis=1)],-1)
    z["end_station"]=np.where(ok.any(axis=1),lexical[51-ok[:,::-1].argmax(axis=1)],-1)
    z["mindate"]=rep.min(axis=1)
    z["maxdate"]=rep.max(axis=1)
    z["min_time_station"]=np.where(ok.any(axis=1),station[np.where(ok,values,np.inf).argmin(axis=1)],-1)
    z["max_time_station"]=np.where(ok.any(axis=1),station[np.where(ok,values,-np.inf).argmax(axis=1)],-1)
    pd.DataFrame(z).assign(Id=x.Id).to_parquet(out/"R5.parquet",index=False)
    print(x.groupby("fold").Response.agg(["size","sum"]),flush=True)



def reference_station_views(root,out,x):
    """Stream the prepared active columns. All dictionary decisions use W0 only."""
    import hashlib
    base=root/"results/data_understanding"
    src=base/"cross_modality_analysis/cache"
    n=len(x)
    fit=(x.fold==0).to_numpy()
    station_count=np.zeros((n,52),np.int16,order="F")
    cat_count=np.zeros_like(station_count)
    encoded_sum=np.zeros(n,np.float64)
    numeric_sum=np.zeros(n,np.float64)
    signs=np.zeros((n,3),np.int16)
    cat_sum=np.zeros(n,np.int32)
    logs=[]
    for kind in ("numeric","categorical"):
        with np.load(src/f"active_{kind}.npz") as z:
            bm.need(np.array_equal(z["ids"][:n],x.Id),"Column IDs")
            names,offsets=z["names"],z["offsets"]
        raw=np.load(src/f"active_{kind}.npy",mmap_mode="r")
        seen=set()
        codes=set()
        for j,k in enumerate(names):
            s=int(k.split("_")[1][1:])
            a=raw[offsets[j]:offsets[j+1]]
            a=a[a[:,0]<n]
            ids,v=a.T
            if kind=="categorical":
                cat_count[ids,s]+=1
            ix=fit[ids]
            digest=hashlib.sha256(a[ix].tobytes()).digest()
            dup=digest in seen
            seen.add(digest)
            dup2=False
            if not dup:
                station_count[ids,s]+=1
                if kind=="numeric":
                    numeric_sum[ids]+=v/1e6
                    encoded_sum[ids]+=v/1e6+2
                    for idx,flag in enumerate((v>0,v<0,v==0)):
                        signs[ids[flag],idx]+=1
                else:
                    levels=pd.unique(v[ix])
                    num=pd.Index(levels).get_indexer(v).astype(np.int32)+1
                    key=hashlib.sha256(ids[ix].tobytes()+num[ix].tobytes()).digest()
                    dup2=key in codes
                    codes.add(key)
                    if not dup2:
                        cat_sum[ids]+=num
            logs.append(dict(kind=kind,name=k,duplicate_raw=dup,duplicate_codes=dup2,observed_w0=int(ix.sum())))
        del raw
    pd.DataFrame(logs).to_csv(out/"dedup_W0.csv",index=False)
    r3=dict(num_sum=numeric_sum,positive=signs[:,0],negative=signs[:,1],zero=signs[:,2],
            missing=len([r for r in logs if r["kind"]=="numeric" and not r["duplicate_raw"]])-signs.sum(axis=1))
    path=np.zeros(n,np.uint64)
    for j in range(52):
        path|=(station_count[:,j]>0).astype(np.uint64)<<j
        r3[f"S{j}"]=station_count[:,j]
    r3["path_count"]=pd.Series(path).map(pd.Series(path).value_counts()).to_numpy()
    pd.DataFrame(r3).assign(Id=x.Id).to_parquet(out/"R3path.parquet",index=False)
    del station_count,r3
    stat=base/"station_analysis/cache/station_timestamps.parquet"
    keys=pd.read_parquet(stat,columns=["Id"]).Id.to_numpy()
    loc=np.searchsorted(keys,x.Id)
    bm.need(np.array_equal(keys[loc],x.Id),"Station keys")
    date={}
    for j in range(52):
        for suffix in (["first","last"] if j in (24,25) else ["first"]):
            name=next(c for c in pq.ParquetFile(stat).schema.names if c.endswith(f"_S{j}_{suffix}"))
            date[name]=pd.read_parquet(stat,columns=[name])[name].to_numpy()[loc].astype(np.float32)
    date=pd.DataFrame(date)
    bm.need(np.allclose(date.min(axis=1),x.start/100,atol=.001),"Station min")
    date.assign(Id=x.Id).to_parquet(out/"R4date.parquet",index=False)
    del date
    pd.DataFrame(dict(Id=x.Id,num_plus2=encoded_sum,cat_factor_sum=cat_sum)).to_parquet(out/"R4enc.parquet",index=False)
    np.save(out/"cat_count.npy",cat_count)


def reference_woe(good,bad):
    """Admin-magix WOE_IV. Replace a zero cell by 0.5, not the totals."""
    bm.need(good.sum()>0 and bad.sum()>0,"WoE history")
    return np.where(good+bad==0,np.nan,np.log((np.where(good==0,.5,good)/good.sum())/
                                             (np.where(bad==0,.5,bad)/bad.sum())))


def reference_nominal(root,out,x):
    # Non-null categorical measurements are the units for fitting WOE_IV.
    counts=np.load(out/"cat_count.npy",mmap_mode="r")
    n=len(x)
    lines=np.zeros((n,4),np.int16)
    keys=np.zeros(n,np.uint64)
    for j in range(52):
        lines[:,np.searchsorted([23,25,28],j)]+=counts[:,j]
        keys|=(counts[:,j]>0).astype(np.uint64)<<j
    code=pd.factorize(keys)[0]
    total=lines.sum(axis=1)
    start,end=x.start.to_numpy(),x.end.to_numpy()
    y=x.Response.to_numpy()
    edges=np.r_[np.quantile(start[x.fold==0],[.25,.5,.75],method="higher"),55607,68098,82524,99142]
    features={}
    logs=[]
    lower=-1
    for upper in edges:
        current=np.flatnonzero((start>=lower)&(start<upper))
        train=np.flatnonzero(end<lower)
        lower=upper
        if not len(train):
            continue
        bm.need(end[train].max()<start[current].min(),"WoE purge")
        logs.append(dict(n=len(train),max_end=end[train].max(),forecast=len(current),cut=start[current].min()))
        for key,weights in (("station",counts),("line",lines),("path",None)):
            def freq(label):
                ix=train[y[train]==label]
                if weights is None:
                    return np.bincount(code[ix],weights=total[ix],minlength=int(code.max())+1)
                return weights[ix].sum(axis=0)
            w=reference_woe(freq(0),freq(1))
            if weights is None:
                avg=w[code[current]]
                stats=[avg,avg,avg,np.where(total[current]>1,0.,np.nan)]
            else:
                a=weights[current]
                valid=np.isfinite(w)
                mass=a[:,valid].sum(axis=1)
                avg=a[:,valid]@w[valid]/np.maximum(mass,1)
                sq=a[:,valid]@(w[valid]**2)
                sd=np.sqrt(np.maximum(0,sq-mass*avg**2)/np.maximum(mass-1,1))
                stats=[np.where(a[:,valid]>0,w[valid],np.inf).min(axis=1),
                       np.where(a[:,valid]>0,w[valid],-np.inf).max(axis=1),
                       np.where(mass>0,avg,np.nan),np.where(mass>1,sd,np.nan)]
            for suffix,values in zip(("min","max","mean","std"),stats):
                k=key+"_"+suffix
                if k not in features:
                    features[k]=np.full(n,np.nan,np.float32)
                features[k][current]=np.where(np.isfinite(values)&(total[current]>0),values,np.nan)
    pd.DataFrame(logs).to_csv(out/"woe_scope.csv",index=False)
    pd.DataFrame(features).assign(Id=x.Id).to_parquet(out/"R6.parquet",index=False)



def reference_sort_views(root,out,x):
    """Culligan's six sort keys and 21 numeric sensors. Never shift target labels."""
    src=root/"data/raw"
    raw=pd.concat([pd.read_parquet(out/f"{s}_order.parquet",columns=["Id","start","end"])
                   for s in ("train","test")],ignore_index=True)
    ids=raw.Id.to_numpy()
    pos=np.searchsorted(ids[:1183747],x.Id)
    bm.need(np.array_equal(ids[pos],x.Id),"sort order")
    t=raw.start.to_numpy()
    e=raw.end.to_numpy()
    span=e-t
    original=np.arange(len(ids),dtype=np.int32)
    sorts=[original,np.lexsort((ids,t)),np.lexsort((ids,e,t)),np.lexsort((ids,e)),
           np.lexsort((ids,span)),np.argsort(ids)]
    neighbors={}
    extra={}
    for j,order in enumerate(sorts):
        rank=np.empty(len(order),np.int32)
        rank[order]=original
        for step,way in [(-1,"prev"),(1,"next")]:
            idx=rank[pos]+step
            valid=(idx>=0)&(idx<len(ids))
            at=order[idx.clip(0,len(order)-1)]
            neighbors[f"s{j}_{way}"]=(at,valid)
            for key,v in (("Id",ids),("Start",t),("End",e),("Duration",span)):
                delta=np.where(valid,v[pos]-v[at],np.nan)
                extra[f"s{j}_{way}_{key}Diff"]=np.trunc(delta).astype(np.float32)
                if key!="Id":
                    extra[f"s{j}_{way}_{key}"]=np.trunc(np.where(valid,v[at],np.nan)).astype(np.float32)
    pd.DataFrame(extra).assign(Id=x.Id).to_parquet(out/"R3sort2.parquet",index=False)
    del extra,sorts,raw
    # Only a 21-sensor projection, read without Response.
    values={}
    for split in ("train","test"):
        parts=pd.read_csv(src/f"{split}_numeric.csv",usecols=["Id"]+R3_SENSORS,chunksize=40000,dtype=np.float32)
        values[split]=pd.concat(parts,ignore_index=True)
    sensors=pd.concat(list(values.values()),ignore_index=True)
    del values
    bm.need(np.array_equal(sensors.pop("Id"),ids),"Sort3 ordering")
    sensors.iloc[pos].reset_index(drop=True).assign(Id=x.Id).to_parquet(out/"R3num.parquet",index=False)
    for j in range(6):
        z={}
        for direction in ("prev","next"):
            at,valid=neighbors[f"s{j}_{direction}"]
            for k in sensors:
                v=sensors[k].to_numpy()
                near=np.where(valid,v[at],np.nan)
                z[f"s{j}_{direction}_{k}"]=near
                # The original Index*Diff columns are overwritten on every sort.
                if j==5:
                    z[f"s{j}_{direction}_{k}_diff"]=v[pos]-near
        pd.DataFrame(z).assign(Id=x.Id).to_parquet(out/f"R3neighbor{j}.parquet",index=False)



def reference_csr(root,out,x):
    """Reproduce CSR indptr including the loss of real zero-valued dates."""
    frames=[]
    log=[]
    for split in ("train","test"):
        z=pd.read_parquet(out/f"{split}_order.parquet",columns=["Id","first_col","first_time"])
        todo=set(np.flatnonzero(z.first_time.to_numpy()==0))
        if todo:
            with (root/f"data/raw/{split}_date.csv").open("rb") as stream:
                next(stream)
                for i,line in enumerate(stream):
                    if i not in todo:
                        continue
                    key,*values=line.strip().split(b",")
                    bm.need(int(key)==z.at[i,"Id"],"CSR alignment")
                    j=next((k for k,v in enumerate(values) if v and float(v)!=0),None)
                    z.at[i,"first_time"]=np.nan if j is None else float(values[j])
                    z.at[i,"first_col"]=-1 if j is None else j
                    log.append(dict(split=split,Id=int(key),column=j))
                    todo.remove(i)
                    if not todo:
                        break
        bm.need(not todo,"Unresolved CSR entries")
        z["first_col"]=z.first_col.where(z.first_time.notna()).bfill()
        frames.append(z)
    raw=pd.concat(frames,ignore_index=True)
    ids=raw.Id.to_numpy()
    pos=np.searchsorted(frames[0].Id.to_numpy(),x.Id)
    bm.need(np.array_equal(ids[pos],x.Id),"CSR keys")
    t=raw.first_time.to_numpy().astype(float).round(2)
    order=np.lexsort((ids,t,raw.first_col.to_numpy()))
    z=pd.read_parquet(out/"R2.parquet")
    z["station_prev"],z["station_next"]=competition_neighbors(ids,order,pos)
    z["start_time"]=t[pos]
    pd.DataFrame(log).to_csv(out/"csr_corrections.csv",index=False)
    z.to_parquet(out/"R2csr.parquet",index=False)


def reference_station_series(root,out,x):
    """Unlabelled F# station set and start=end flags in station header order."""
    file=root/"results/data_understanding/station_analysis/cache/station_timestamps.parquet"
    keys=pd.read_parquet(file,columns=["Id"]).Id.to_numpy()
    pos=np.searchsorted(keys,x.Id)
    bm.need(np.array_equal(keys[pos],x.Id),"Station alignment")
    masks=np.zeros(len(keys),np.uint64)
    details={}
    for j in range(52):
        names=[k for k in pq.ParquetFile(file).schema.names if k.endswith((f"_S{j}_first",f"_S{j}_last"))]
        first,last=pd.read_parquet(file,columns=names).to_numpy().T
        masks|=np.isfinite(first).astype(np.uint64)<<j
        details[f"StartEndSame{j}"]=np.where(np.isfinite(first[pos]),first[pos]==last[pos],-1).astype(np.int8)
    a=pd.read_parquet(out/"train_order.parquet",columns=["Id","start"])
    b=pd.read_parquet(out/"test_order.parquet",columns=["Id","start"])
    bm.need(np.array_equal(keys,a.Id),"Series keys")
    buf=np.zeros(len(b),np.uint64)
    seen=0
    for block in pd.read_csv(root/"data/raw/test_date.csv",chunksize=6000,dtype=np.float32):
        sl=slice(seen,seen+len(block))
        bm.need(np.array_equal(block.pop("Id"),b.Id.to_numpy()[sl]),"Test order")
        st=np.array([int(k.split("_")[1][1:]) for k in block])
        first=np.flatnonzero(np.r_[True,st[1:]!=st[:-1]])
        bm.need(np.array_equal(st[first],np.arange(52)),"Station order")
        present=np.logical_or.reduceat(np.isfinite(block.to_numpy()),first,axis=1)
        buf[sl]=present.astype(np.uint64)@(np.uint64(1)<<np.arange(52,dtype=np.uint64))
        seen+=len(block)
    bm.need(seen==len(b),"Series test coverage")
    both=pd.concat([a,b],ignore_index=True)
    order=np.argsort(both.Id.to_numpy())
    begin,_,_=bosch_series(both.Id.to_numpy()[order],both.start.to_numpy()[order])
    v=np.r_[masks,buf][order]
    g=x.series.to_numpy()
    union=np.bitwise_or.reduceat(v,begin)[g]
    details["StationPathsSame"]=union==np.bitwise_and.reduceat(v,begin)[g]
    for j in range(52):
        details[f"StationUnion{j}"]=((union>>j)&1).astype(np.int8)
    details["StationPath"]=masks[pos]
    details["LinePath"]=sum((((masks[pos]>>lo)&((1<<(hi-lo))-1))>0).astype(np.uint8)<<j
                            for j,(lo,hi) in enumerate([(0,24),(24,26),(26,29),(29,52)]))
    pd.DataFrame(details).assign(Id=x.Id).to_parquet(out/"R1stations.parquet",index=False)


if __name__=="__main__":
    main()
