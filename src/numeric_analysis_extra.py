# -*- coding: utf-8 -*-
"""
BOSCH PRODUCTION LINE
NUMERIC ANALYSIS EXTRA

Run:
    python src/numeric_analysis_extra.py
"""

import argparse
import json
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)
from threadpoolctl import threadpool_limits


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

P = argparse.ArgumentParser()

P.add_argument("--root", type=Path, default=ROOT)
P.add_argument("--sample-rate", type=float, default=0.05)
P.add_argument("--chunksize", type=int, default=12000)
P.add_argument("--threads", type=int, default=4)
P.add_argument("--min-pair", type=int, default=100)
P.add_argument("--min-defects", type=int, default=10)
P.add_argument("--min-normal", type=int, default=30)
P.add_argument("--refresh-cache", action="store_true")

A = P.parse_args()

if not 0 < A.sample_rate <= 1:
    P.error("sample-rate must be in (0, 1]")

if min(
    A.chunksize,
    A.threads,
    A.min_pair,
    A.min_defects,
    A.min_normal,
) < 1:
    P.error("Invalid configuration")

ROOT = A.root.resolve()

RAW = ROOT / "data/raw"
BASE = ROOT / "results/data_understanding"

OUT = BASE / "numeric_analysis/extra"
CACHE = OUT / "cache"

CACHE.mkdir(parents=True, exist_ok=True)

NUM = RAW / "train_numeric.csv"
DATE = RAW / "train_date.csv"

SEED = 42


# =========================================================
# 2. UTILITIES
# =========================================================

def log(s):
    print(
        time.strftime("[%H:%M:%S]"),
        s,
        flush=True,
    )


def csv(d, name, index=False):
    d.to_csv(
        OUT / (name + ".csv"),
        index=index,
        encoding="utf-8-sig",
    )


def save_fig(name):
    plt.tight_layout()

    plt.savefig(
        OUT / (name + ".png"),
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def bar(d, label, val, name, title, n=25):

    d = (
        d.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[val])
        .head(n)
        .iloc[::-1]
    )

    if d.empty:
        return

    plt.figure(
        figsize=(11, max(4, 0.30 * len(d) + 1.5))
    )

    plt.barh(
        d[label],
        d[val],
        color="#2878a9",
    )

    plt.title(title)
    plt.xlabel(val)
    plt.grid(axis="x", alpha=0.2)

    save_fig(name)


def heat(d, name, title, vmin=-1, vmax=1):

    plt.figure(figsize=(12, 10))

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#dedede")

    plt.imshow(
        d,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
        interpolation="none",
    )

    if len(d) <= 40:
        plt.xticks(
            range(len(d.columns)),
            d.columns,
            rotation=90,
            fontsize=6,
        )

        plt.yticks(
            range(len(d.index)),
            d.index,
            fontsize=6,
        )

    plt.title(title)
    plt.colorbar()

    save_fig(name)


def fingerprint(path):

    s = path.stat()

    return [
        str(path.resolve()),
        s.st_size,
        s.st_mtime_ns,
    ]


def json_save(d, path):

    tmp = path.with_suffix(".tmp.json")

    tmp.write_text(
        json.dumps(d, indent=2),
        encoding="utf-8",
    )

    tmp.replace(path)


def parquet_save(d, path):

    tmp = path.with_suffix(".tmp.parquet")

    d.to_parquet(tmp, index=False)

    tmp.replace(path)


# =========================================================
# 3. NUMERIC SAMPLING AND CACHE
# =========================================================

def random_mask(ids):

    # Deterministic sampling by product Id.
    # Independent of CSV chunk size.

    x = ids.astype(np.uint64, copy=True)

    with np.errstate(over="ignore"):

        x += np.uint64(SEED) + np.uint64(
            0x9E3779B97F4A7C15
        )

        x = (
            x ^ (x >> np.uint64(30))
        ) * np.uint64(0xBF58476D1CE4E5B9)

        x = (
            x ^ (x >> np.uint64(27))
        ) * np.uint64(0x94D049BB133111EB)

        x ^= x >> np.uint64(31)

    return (
        (x >> np.uint64(11)).astype(float)
        * 2.0 ** -53
        < A.sample_rate
    )


def load_numeric():

    path = CACHE / "numeric_sample.parquet"
    mp = CACHE / "numeric_sample.json"

    sig = {
        "version": 2,
        "source": fingerprint(NUM),
        "rate": A.sample_rate,
        "seed": SEED,
    }

    if (
        path.exists()
        and mp.exists()
        and not A.refresh_cache
    ):

        m = json.loads(mp.read_text())

        if m["signature"] == sig:

            log("Reusing numeric sample cache")

            d = pd.read_parquet(path)

            if (
                len(d) != m["sample_rows"]
                or d.Id.duplicated().any()
            ):
                raise ValueError(
                    "Invalid cache. Use --refresh-cache"
                )

            return d, m

    F = [
        c
        for c in pd.read_csv(NUM, nrows=0)
        if re.fullmatch(r"L\d+_S\d+_F\d+", c)
    ]

    if not F:
        raise ValueError("No Bosch Numeric features")

    dtype = {c: "float32" for c in F}

    dtype.update(
        Id="int64",
        Response="int8",
    )

    parts = []

    total = 0
    defects = 0

    reader = pd.read_csv(
        NUM,
        usecols=["Id", "Response", *F],
        dtype=dtype,
        chunksize=A.chunksize,
        low_memory=False,
    )

    for i, c in enumerate(reader):

        y = c.Response.to_numpy()

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid Response")

        r = random_mask(c.Id.to_numpy())

        # Random sample + retain all defective products.
        keep = r | (y == 1)

        p = c.loc[keep].copy()
        p["_random"] = r[keep]

        parts.append(p)

        total += len(c)
        defects += int(y.sum())

        if i % 5 == 0:
            log(f"Numeric: {total:,} rows")

    d = pd.concat(parts, ignore_index=True)

    if (
        d.Id.duplicated().any()
        or not 0 < defects < total
    ):
        raise ValueError("Invalid IDs/classes")

    if fingerprint(NUM) != sig["source"]:
        raise RuntimeError("Source changed")

    m = {
        "signature": sig,
        "rows": total,
        "defects": defects,
        "sample_rows": len(d),
    }

    parquet_save(d, path)
    json_save(m, mp)

    return d, m


# =========================================================
# 4. STATION AND DATE CONTEXT
# =========================================================

def align(d, ids):

    if (
        d.Id.duplicated().any()
        or not pd.Index(ids).isin(d.Id).all()
    ):
        raise ValueError("Date/station cache ID mismatch")

    return d.set_index("Id").loc[ids]


def read_sample_parquet(path, cols, ids):

    pf = pq.ParquetFile(path)
    parts = []

    try:

        for i in range(pf.num_row_groups):

            d = pf.read_row_group(
                i,
                columns=cols,
            ).to_pandas()

            parts.append(d[d.Id.isin(ids)])

    finally:
        pf.close()

    return align(
        pd.concat(parts, ignore_index=True),
        ids,
    )


def context(ids, stations):

    timepath = (
        BASE
        / "station_analysis/cache/station_timestamps.parquet"
    )

    groups = {}

    for c in pd.read_csv(DATE, nrows=0):

        m = re.fullmatch(
            r"(L\d+_S\d+)_D\d+",
            c,
        )

        if m:
            groups.setdefault(m[1], []).append(c)

    if not groups:
        raise ValueError("No Date features")

    # Try existing timestamp cache first.
    if timepath.exists():

        mapping = {}

        for c in pq.read_schema(timepath).names:

            m = re.fullmatch(
                r"(L\d+_S\d+)_(first|first_time|first_ts|"
                r"first_timestamp|first_date|start|start_time|"
                r"start_ts|start_timestamp|start_date|min|"
                r"min_time|min_ts|min_date|tmin|t_min|"
                r"time_min|date_min)",
                c,
                re.I,
            )

            if m:
                mapping[m[1].upper()] = c

        if (
            set(groups) <= set(mapping)
            and "Id" in pq.read_schema(timepath).names
        ):

            d = read_sample_parquet(
                timepath,
                ["Id"] + [mapping[s] for s in groups],
                ids,
            )

            d.columns = list(groups)

            z = d.to_numpy(dtype=float)
            ok = np.isfinite(z)

            out = pd.DataFrame(
                ok,
                index=ids,
                columns=d.columns,
            ).reindex(
                columns=stations,
                fill_value=False,
            )

            start = np.min(
                np.where(ok, z, np.inf),
                axis=1,
            )

            start[~np.isfinite(start)] = np.nan

            log("Using station timestamp cache")

            return out.to_numpy(), start

    path = CACHE / "date_context.parquet"
    mp = CACHE / "date_context.json"

    sig = {
        "version": 2,
        "date": fingerprint(DATE),
        "numeric": fingerprint(NUM),
        "rate": A.sample_rate,
        "seed": SEED,
        "stations": stations,
    }

    if (
        path.exists()
        and mp.exists()
        and not A.refresh_cache
        and json.loads(mp.read_text()) == sig
    ):

        log("Reusing sampled Date cache")

        d = align(pd.read_parquet(path), ids)

    else:

        log(
            "No compatible timestamp cache. "
            "Scanning train_date.csv once"
        )

        dtype = {
            c: "float64"
            for cols in groups.values()
            for c in cols
        }

        dtype["Id"] = "int64"

        parts = []
        total = 0

        reader = pd.read_csv(
            DATE,
            usecols=list(dtype),
            dtype=dtype,
            chunksize=A.chunksize,
            low_memory=False,
        )

        for i, c in enumerate(reader):

            total += len(c)

            c = c[c.Id.isin(ids)]

            if len(c):

                v = {"Id": c.Id.to_numpy()}

                start = np.full(len(c), np.inf)

                for s, cols in groups.items():

                    z = c[cols].to_numpy()
                    ok = np.isfinite(z)

                    start = np.minimum(
                        start,
                        np.min(
                            np.where(ok, z, np.inf),
                            axis=1,
                        ),
                    )

                    if s in stations:
                        v[s] = ok.any(axis=1)

                for s in stations:
                    v.setdefault(s, False)

                start[~np.isfinite(start)] = np.nan

                v["product_start"] = start

                parts.append(pd.DataFrame(v))

            if i % 5 == 0:
                log(f"Date: {total:,} rows")

        d = align(
            pd.concat(parts, ignore_index=True),
            ids,
        )

        if fingerprint(DATE) != sig["date"]:
            raise RuntimeError("Date changed")

        parquet_save(
            d.rename_axis("Id").reset_index(),
            path,
        )

        json_save(sig, mp)

    return (
        d[stations].to_numpy(dtype=bool),
        d.product_start.to_numpy(dtype=float),
    )


# =========================================================
# 5. PAIRWISE CORRELATION
# =========================================================

def pair_corr(a):

    # Pairwise complete-case correlation.
    # Missing values are excluded, not imputed.
    # Block matrix operations reduce memory usage.

    x = np.array(
        a,
        dtype=np.float32,
        order="F",
        copy=True,
    )

    mask = np.isfinite(x)

    for j in range(x.shape[1]):

        ok = mask[:, j]
        v = x[ok, j].astype(float)

        if len(v):

            v -= v.mean()

            sd = np.sqrt(np.mean(v * v))

            x[ok, j] = v / sd if sd > 0 else v

        x[~ok, j] = 0

    m = mask.astype(np.float32, order="F")

    del mask

    n = x.shape[1]

    r = np.full((n, n), np.nan)

    count = np.zeros(
        (n, n),
        dtype=np.int32,
    )

    for i in range(0, n, 96):

        I = slice(i, min(n, i + 96))

        u = x[:, I]
        mu = m[:, I]

        for j in range(i, n, 96):

            J = slice(j, min(n, j + 96))

            v = x[:, J]
            mv = m[:, J]

            k = (mu.T @ mv).astype(float)
            k1 = np.maximum(k, 1)

            su = (u.T @ mv).astype(float)
            sv = (mu.T @ v).astype(float)

            vu = (
                ((u * u).T @ mv).astype(float)
                - su * su / k1
            )

            vv = (
                (mu.T @ (v * v)).astype(float)
                - sv * sv / k1
            )

            cov = (
                (u.T @ v).astype(float)
                - su * sv / k1
            )

            ok = (
                (k >= A.min_pair)
                & (vu > 1e-6)
                & (vv > 1e-6)
            )

            q = np.full(k.shape, np.nan)

            q[ok] = np.clip(
                cov[ok] / np.sqrt(vu[ok] * vv[ok]),
                -1,
                1,
            )

            r[I, J] = q
            r[J, I] = q.T

            count[I, J] = k.astype(int)
            count[J, I] = k.T.astype(int)

        log(f"Correlation: {min(n, i + 96)}/{n}")

    return r, count


# =========================================================
# 6. PEARSON, SPEARMAN, MISSING CORRELATION
# =========================================================

def correlations(x, F):

    log("1/5 Pearson, Spearman, missing-mask correlation")

    r, k = pair_corr(x)

    ranks = np.full(
        x.shape,
        np.nan,
        dtype=np.float32,
    )

    for j in range(len(F)):

        ok = np.isfinite(x[:, j])

        ranks[ok, j] = rankdata(x[ok, j])

    # Screening matrix using ranks calculated per feature.
    sp, _ = pair_corr(ranks)

    del ranks

    phi, _ = pair_corr(
        (~np.isfinite(x)).astype(np.float32)
    )

    for v, name in [
        (r, "01_pearson"),
        (k, "02_pair_support"),
        (sp, "03_spearman_screening"),
        (phi, "04_missing_phi"),
    ]:

        d = pd.DataFrame(
            v,
            index=F,
            columns=F,
        )

        csv(d, name, True)

        if name != "02_pair_support":

            heat(
                d,
                name,
                name + " (sample)",
            )

    i, j = np.triu_indices(len(F), 1)

    obs = np.isfinite(x).sum(0)

    f = np.array(F)

    p = pd.DataFrame({
        "a": f[i],
        "b": f[j],
        "support": k[i, j],
        "pearson": r[i, j],
        "spearman_screen": sp[i, j],
        "missing_phi": phi[i, j],
    })

    p["jaccard"] = p.support / np.maximum(
        obs[i] + obs[j] - p.support,
        1,
    )

    p["strength"] = (
        p[["pearson", "spearman_screen"]]
        .abs()
        .max(axis=1)
    )

    p = p.sort_values(
        "strength",
        ascending=False,
    )

    p["exact_spearman_sample"] = np.nan
    p["sample_duplicate_candidate"] = False

    # Exact Spearman for top 300 candidate pairs.
    for idx in p.head(300).index:

        a = x[:, i[idx]]
        b = x[:, j[idx]]

        ok = np.isfinite(a) & np.isfinite(b)

        if ok.sum() < A.min_pair:
            continue

        if np.std(a[ok]) > 0 and np.std(b[ok]) > 0:

            p.loc[idx, "exact_spearman_sample"] = (
                spearmanr(a[ok], b[ok]).statistic
            )

        p.loc[idx, "sample_duplicate_candidate"] = (
            np.array_equal(
                np.isfinite(a),
                np.isfinite(b),
            )
            and np.array_equal(a[ok], b[ok])
        )

    p["redundancy_candidate"] = (
        (p.strength >= 0.95)
        & (p.jaccard >= 0.95)
        & (p.support >= A.min_pair)
    )

    csv(
        p.head(5000),
        "05_top_correlated_pairs",
    )

    csv(
        p[p.redundancy_candidate],
        "06_redundancy_candidates",
    )

    q = (
        p.assign(abs_phi=p.missing_phi.abs())
        .sort_values("abs_phi", ascending=False)
        .head(2000)
    )

    csv(q, "07_missing_mask_pairs")

    bar(
        p.assign(pair=p.a + " / " + p.b),
        "pair",
        "strength",
        "04_top_correlation",
        "Strong correlations",
    )

    bar(
        q.assign(pair=q.a + " / " + q.b),
        "pair",
        "abs_phi",
        "05_top_missing_phi",
        "Missing mask association",
    )


# =========================================================
# 7. METRICS
# =========================================================

def rate(y, w):

    return (
        np.dot(y, w) / w.sum()
        if w.sum() > 0
        else np.nan
    )


def metric(y, x, w):

    if (
        y.sum() < A.min_defects
        or len(y) - y.sum() < A.min_normal
    ):
        return np.nan, np.nan, np.nan, np.nan

    auc = roc_auc_score(
        y,
        x,
        sample_weight=w,
    )

    ap = average_precision_score(
        y,
        x,
        sample_weight=w,
    )

    inv = average_precision_score(
        y,
        -x,
        sample_weight=w,
    )

    return (
        auc,
        max(auc, 1 - auc),
        ap,
        inv,
    )


def edges(x):

    x = x[np.isfinite(x)]

    q = (
        np.unique(
            np.quantile(
                x,
                np.linspace(0, 1, 11),
            )
        )[1:-1]
        if len(x)
        else []
    )

    return np.r_[-np.inf, q, np.inf]


def codes(x, e):

    c = np.full(len(x), -1, dtype=int)

    ok = np.isfinite(x)

    c[ok] = np.searchsorted(
        e[1:-1],
        x[ok],
        side="right",
    )

    return c


def mi(c, y, w):

    # Weighted discrete Mutual Information in nats.

    if not len(y):
        return np.nan

    _, c = np.unique(
        c,
        return_inverse=True,
    )

    t = np.bincount(
        2 * c + y,
        weights=w,
        minlength=2 * (c.max() + 1),
    ).reshape(-1, 2)

    t = t / t.sum()

    exp = (
        t.sum(0)[None, :]
        * t.sum(1)[:, None]
    )

    ok = t > 0

    return np.sum(
        t[ok] * np.log(t[ok] / exp[ok])
    )


def group(y, w):

    return {
        "sample_n": len(y),
        "sample_defects": int(y.sum()),
        "estimated_n": w.sum(),
        "estimated_defects": np.dot(y, w),
        "rate_pct": 100 * rate(y, w),
    }


# =========================================================
# 8. FEATURE RELEVANCE AND BINNING
# =========================================================

def relevance(x, y, w, r, F):

    log("2-3/5 Feature relevance, MI, numeric value bins")

    rows = []
    br = []

    base = rate(y, w)

    for j, f in enumerate(F):

        v = x[:, j]

        ok = np.isfinite(v)

        e = edges(v[r])

        c = codes(v, e)

        auc, best, ap, inv = metric(
            y[ok],
            v[ok],
            w[ok],
        )

        ma, mb, mp, mq = metric(
            y,
            (~ok).astype(float),
            w,
        )

        b = rate(y[ok], w[ok])

        rows.append({
            "feature": f,
            "observed_sample": ok.sum(),
            "observed_defects": y[ok].sum(),
            "observed_baseline_pct": 100 * b,
            "auc": auc,
            "auc_best": best,
            "ap_positive": ap,
            "ap_negative": inv,
            "ap_best": max(ap, inv),
            "ap_lift": (
                max(ap, inv) / b
                if b > 0
                else np.nan
            ),
            "missing_auc_best": mb,
            "missing_ap_lift": max(mp, mq) / base,
            "mi_observed": mi(
                c[ok], y[ok], w[ok]
            ),
            "mi_missing": mi(
                (~ok).astype(int), y, w
            ),
            "mi_all": mi(c, y, w),
        })

        for k in np.unique(c):

            m = c == k

            g = group(y[m], w[m])

            br.append({
                "feature": f,
                "bin": k,
                "lower": e[k] if k >= 0 else np.nan,
                "upper": (
                    e[k + 1] if k >= 0 else np.nan
                ),
                **g,
                "lift": g["rate_pct"] / (100 * base),
                "enough_support": (
                    y[m].sum() >= A.min_defects
                    and m.sum() - y[m].sum()
                    >= A.min_normal
                ),
            })

        if (j + 1) % 100 == 0:

            log(
                f"Feature relevance: {j + 1}/{len(F)}"
            )

    d = pd.DataFrame(rows).sort_values(
        "mi_all",
        ascending=False,
    )

    csv(d, "08_feature_relevance")

    for col, name, title in [
        ("mi_all", "06_mi", "Binned weighted MI"),
        ("auc_best", "07_auc", "Observed ROC-AUC"),
        ("ap_best", "08_ap", "Weighted AP"),
        ("ap_lift", "09_ap_lift", "Observed AP lift"),
        (
            "missing_ap_lift",
            "10_missing_ap",
            "Missing indicator AP lift",
        ),
    ]:

        bar(
            d.sort_values(col, ascending=False),
            "feature",
            col,
            name,
            title,
        )

    b = pd.DataFrame(br)

    csv(b, "09_numeric_bins")

    q = b[
        b.enough_support & (b.bin >= 0)
    ].sort_values(
        "lift",
        ascending=False,
    )

    csv(
        q.head(1000),
        "10_high_risk_bins",
    )

    bar(
        q.assign(
            label=q.feature + " / Q"
            + (q.bin + 1).astype(str)
        ),
        "label",
        "rate_pct",
        "11_bin_risk",
        "High risk numeric bins (weighted estimates)",
    )


# =========================================================
# 9. CONDITIONAL ANALYSIS BY STATION
# =========================================================

def conditional(x, y, w, F, flags, stations):

    log("4/5 Conditional numeric statistics")

    rows = []

    for j, f in enumerate(F):

        s = f.split("_F")[0]

        v = x[:, j]

        ok = np.isfinite(v)

        visited = flags[:, stations.index(s)]

        for label, m in [
            ("all", visited),
            ("normal", visited & (y == 0)),
            ("defect", visited & (y == 1)),
        ]:

            o = m & ok

            rows.append({
                "feature": f,
                "station": s,
                "class": label,
                **group(y[m], w[m]),
                "missing_pct": (
                    100 * w[m & ~ok].sum() / w[m].sum()
                    if w[m].sum()
                    else np.nan
                ),
                "observed_sample": o.sum(),
                "weighted_mean": (
                    np.average(v[o], weights=w[o])
                    if o.any()
                    else np.nan
                ),
                "sample_median_unweighted": (
                    np.median(v[o])
                    if o.any()
                    else np.nan
                ),
            })

    d = pd.DataFrame(rows)

    csv(d, "11_conditional_numeric")

    p = d.pivot(
        index="feature",
        columns="class",
        values="missing_pct",
    ).reset_index()

    n = d.pivot(
        index="feature",
        columns="class",
        values="sample_n",
    )

    p["difference_pp"] = p.defect - p.normal

    p["abs_difference_pp"] = p.difference_pp.abs()

    p["enough_support"] = p.feature.map(
        (n.defect >= A.min_defects)
        & (n.normal >= A.min_normal)
    )

    p = p.sort_values(
        "abs_difference_pp",
        ascending=False,
    )

    csv(
        p,
        "12_conditional_missing_difference",
    )

    bar(
        p[p.enough_support],
        "feature",
        "abs_difference_pp",
        "12_conditional_missing",
        "Missing difference given Date station",
    )


# =========================================================
# 10. TEMPORAL STABILITY
# =========================================================

def temporal(x, y, w, r, F, start):

    log("5/5 Temporal stability")

    if not np.isfinite(start[r]).any():

        csv(
            pd.DataFrame([{
                "status": "NO_USABLE_TIMESTAMPS"
            }]),
            "13_temporal_status",
        )

        return

    c = codes(
        start,
        edges(start[r]),
    )

    periods = sorted(set(c) - {-1})

    rows = []

    base = pd.DataFrame([
        {
            "period": k + 1,
            **group(y[c == k], w[c == k]),
        }
        for k in periods
    ])

    csv(
        base,
        "13_temporal_baseline",
    )

    csv(
        pd.DataFrame([{
            "excluded_sample": int((c < 0).sum()),
            "excluded_defects": int(y[c < 0].sum()),
        }]),
        "14_temporal_excluded",
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        base.period,
        base.rate_pct,
        "o-",
    )

    plt.ylabel("Weighted defect rate (%)")
    plt.xlabel("Chronological bin")

    save_fig("13_temporal_baseline")

    for j, f in enumerate(F):

        v = x[:, j]

        for k in periods:

            g = c == k

            m = g & np.isfinite(v)

            auc, best, ap, inv = metric(
                y[m],
                v[m],
                w[m],
            )

            b = rate(y[m], w[m])

            rows.append({
                "feature": f,
                "period": k + 1,
                "observed_sample": int(m.sum()),
                "observed_defects": int(y[m].sum()),
                "auc": auc,
                "ap_best": max(ap, inv),
                "ap_lift": (
                    max(ap, inv) / b
                    if b > 0
                    else np.nan
                ),
                "coverage_pct": (
                    100 * w[m].sum() / w[g].sum()
                ),
            })

        if (j + 1) % 100 == 0:
            log(f"Temporal: {j + 1}/{len(F)}")

    d = pd.DataFrame(rows)

    direction = (
        d.groupby("feature").auc.mean() >= 0.5
    )

    d["fixed_direction_auc"] = np.where(
        d.feature.map(direction),
        d.auc,
        1 - d.auc,
    )

    csv(d, "15_temporal_features")

    s = d.groupby(
        "feature",
        as_index=False,
    ).agg(
        valid_bins=("auc", "count"),
        mean_auc=("fixed_direction_auc", "mean"),
        min_auc=("fixed_direction_auc", "min"),
        std_auc=("fixed_direction_auc", "std"),
        min_coverage=("coverage_pct", "min"),
        max_coverage=("coverage_pct", "max"),
    )

    s["coverage_range_pp"] = (
        s.max_coverage - s.min_coverage
    )

    s = s.sort_values(
        ["valid_bins", "min_auc"],
        ascending=False,
    )

    csv(s, "16_temporal_summary")

    good = s[
        s.valid_bins >= min(3, len(periods))
    ]

    bar(
        good,
        "feature",
        "min_auc",
        "14_temporal_auc",
        "Minimum time-bin AUC (fixed direction)",
    )

    bar(
        s.sort_values(
            "coverage_range_pp",
            ascending=False,
        ),
        "feature",
        "coverage_range_pp",
        "15_temporal_coverage",
        "Temporal coverage change (percentage points)",
    )

    if len(good):

        p = d.pivot(
            index="feature",
            columns="period",
            values="fixed_direction_auc",
        ).reindex(
            good.feature.head(25)
        )

        heat(
            p,
            "16_temporal_heatmap",
            "Fixed-direction AUC over time",
            0,
            1,
        )


# =========================================================
# 11. MAIN
# =========================================================

def main():

    t = time.perf_counter()

    print("=" * 70)
    print("BOSCH NUMERIC ANALYSIS EXTRA")
    print("=" * 70)

    d, m = load_numeric()

    F = [
        c
        for c in d
        if re.fullmatch(r"L\d+_S\d+_F\d+", c)
    ]

    x = d[F].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    x[~np.isfinite(x)] = np.nan

    y = d.Response.to_numpy(dtype=int)

    r = d["_random"].to_numpy(dtype=bool)

    if not r.any():
        raise ValueError(
            "Sample empty. Increase --sample-rate"
        )

    # Correct unequal sampling probability.
    w = np.where(
        y == 1,
        1.0,
        1.0 / A.sample_rate,
    )

    log(f"Full products: {m['rows']:,}")
    log(f"Full defects: {m['defects']:,}")
    log(f"Random sample: {r.sum():,}")
    log(f"Risk sample: {len(y):,}")
    log(f"Numeric features: {len(F)}")

    log(
        f"Full defect rate: "
        f"{100 * m['defects'] / m['rows']:.6f}%"
    )

    with threadpool_limits(limits=A.threads):

        correlations(x[r], F)

        relevance(x, y, w, r, F)

        stations = sorted({
            f.split("_F")[0]
            for f in F
        })

        flags, start = context(
            d.Id.to_numpy(),
            stations,
        )

        conditional(
            x, y, w, F, flags, stations
        )

        temporal(
            x, y, w, r, F, start
        )

    elapsed = time.perf_counter() - t

    json_save({
        **m,
        "random_sample_rows": int(r.sum()),
        "weighted_baseline_pct": 100 * rate(y, w),
        "elapsed_seconds": round(elapsed, 2),
        "notes": [
            "Correlations use uniform random sample.",
            "Spearman full matrix is screening only.",
            "Top pairs have exact sample Spearman.",
            "Risk estimates use sampling weights.",
            "AP/AUC results are exploratory.",
            "Date station flags are observation proxies.",
            "Verify redundancy on full data before dropping.",
            "Temporal direction is exploratory.",
        ],
    }, OUT / "00_run_summary.json")

    print("=" * 70)

    log(f"Execution time: {elapsed:.2f} seconds")

    log(f"Output: {OUT}")

    print("NUMERIC ANALYSIS EXTRA COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()