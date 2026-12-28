# -*- coding: utf-8 -*-
"""
BOSCH PRODUCTION LINE
CATEGORICAL ANALYSIS

Run:
    python src/categorical_analysis.py
"""

import argparse
import json
import re
import time
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import (
    chi2_contingency,
    fisher_exact,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

P = argparse.ArgumentParser()

P.add_argument(
    "--root",
    type=Path,
    default=Path(__file__).resolve().parents[1],
)

P.add_argument("--chunksize", type=int, default=8000)
P.add_argument("--rare-count", type=int, default=100)
P.add_argument("--rare-share", type=float, default=0.001)
P.add_argument("--min-support", type=int, default=100)
P.add_argument("--min-defects", type=int, default=10)
P.add_argument("--refresh-cache", action="store_true")

A = P.parse_args() if __name__ == "__main__" else P.parse_args([])

if (
    min(
        A.chunksize,
        A.rare_count,
        A.min_support,
        A.min_defects,
    ) < 1
    or not 0 <= A.rare_share <= 1
):
    P.error("Invalid thresholds")

ROOT = A.root.resolve()

RAW = ROOT / "data/raw"

OUT = (
    ROOT
    / "results/data_understanding/categorical_analysis"
)

CACHE = OUT / "cache"

CACHE.mkdir(
    parents=True,
    exist_ok=True,
)

TRAIN = RAW / "train_categorical.csv"
TEST = RAW / "test_categorical.csv"
NUM = RAW / "train_numeric.csv"

VERSION = 1

RE = re.compile(
    r"^(L\d+_S\d+)_F\d+$"
)


# =========================================================
# 2. UTILITIES
# =========================================================

def log(s):

    print(
        time.strftime("[%H:%M:%S]"),
        s,
        flush=True,
    )


def fp(path):

    s = path.stat()

    return [
        str(path.resolve()),
        s.st_size,
        s.st_mtime_ns,
    ]


def save(df, name):

    df.to_csv(
        OUT / (name + ".csv"),
        index=False,
        encoding="utf-8-sig",
    )


def atomic_json(obj, path):

    tmp = path.with_suffix(".tmp.json")

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    tmp.replace(path)


def save_parquet(df, path):

    tmp = path.with_suffix(".tmp.csv")

    df.to_csv(
        tmp,
        index=False,
    )

    tmp.replace(path)


def features(path):

    h = list(
        pd.read_csv(path, nrows=0).columns
    )

    f = [
        c for c in h
        if RE.fullmatch(c)
    ]

    if (
        "Id" not in h
        or not f
        or len(h) != len(f) + 1
    ):
        raise ValueError(
            f"Unexpected categorical schema: {path}"
        )

    return f


# =========================================================
# 3. LOAD RESPONSE
# =========================================================

def labels():

    log(
        "Reading Train labels from train_numeric.csv"
    )

    # Only read Id and Response.
    # Numeric measurement columns are not loaded.

    d = pd.read_csv(
        NUM,
        usecols=["Id", "Response"],
        dtype={
            "Id": "int64",
            "Response": "int64",
        },
    )

    if (
        d.Id.duplicated().any()
        or not d.Response.isin([0, 1]).all()
    ):
        raise ValueError(
            "Duplicate Id or invalid Response"
        )

    return (
        d.set_index("Id")
        .Response
        .astype(np.int8)
    )


# =========================================================
# 4. CHUNKED CATEGORY FREQUENCY SCAN
# =========================================================

def scan(path, F, split):

    cache = CACHE / (
        split + "_category_counts.csv"
    )

    meta = CACHE / (
        split + "_metadata.json"
    )

    sig = {
        "version": VERSION,
        "source": fp(path),
        "features": F,
    }

    if split == "train":

        sig["labels"] = fp(NUM)

    # -----------------------------------------------------
    # Reuse previous category counts
    # -----------------------------------------------------

    if (
        cache.exists()
        and meta.exists()
        and not A.refresh_cache
    ):

        m = json.loads(
            meta.read_text(encoding="utf-8")
        )

        if m["signature"] == sig:

            log(
                "Reusing "
                + split
                + " category count cache"
            )

            return pd.read_csv(cache, dtype=dict(feature=str, category=str, count0=int, count1=int), keep_default_na=False), m

    lab = (
        labels()
        if split == "train"
        else None
    )

    # Store normal and defect counts for every category.

    counts = [
        defaultdict(lambda: [0, 0])
        for _ in F
    ]

    ids = []

    n = 0
    d = 0

    # Explicit string dtype avoids mixed-type warnings.

    dtype = {
        f: str for f in F
    }

    dtype["Id"] = "int64"

    log("Scanning " + str(path))

    reader = pd.read_csv(
        path,
        usecols=["Id", *F],
        dtype=dtype,
        keep_default_na=False,
        na_values=[""],
        chunksize=A.chunksize,
        low_memory=False,
    )

    for i, ch in enumerate(reader, 1):

        vid = ch.Id.to_numpy()

        ids.append(vid.copy())

        # Match labels by Id, not by CSV row position.

        if lab is not None:

            y = lab.reindex(vid)

            if y.isna().any():

                raise ValueError(
                    "Categorical Id absent from numeric labels"
                )

            y = y.to_numpy(dtype=np.int8)

            d += int(y.sum())

        else:

            y = np.zeros(
                len(ch),
                dtype=np.int8,
            )

        vals = ch[F].to_numpy(copy=False)

        for j in range(len(F)):

            col = vals[:, j]

            ok = pd.notna(col)

            if not ok.any():
                continue

            code, unique = pd.factorize(
                col[ok],
                sort=False,
            )

            totals = np.bincount(
                code,
                minlength=len(unique),
            )

            bad = np.bincount(
                code[y[ok] == 1],
                minlength=len(unique),
            )

            for cat, a, b in zip(
                unique,
                totals,
                bad,
            ):

                dest = counts[j][str(cat)]

                dest[0] += int(a - b)
                dest[1] += int(b)

        n += len(ch)

        if i == 1 or i % 5 == 0:

            log(
                f"{split}: {n:,} products, "
                f"chunk {i}"
            )

    # -----------------------------------------------------
    # Validate data integrity
    # -----------------------------------------------------

    if (
        not n
        or not pd.Index(
            np.concatenate(ids)
        ).is_unique
    ):
        raise ValueError(
            f"Empty input or duplicate Id: {split}"
        )

    if lab is not None:

        if (
            n != len(lab)
            or d != int(lab.sum())
            or not 0 < d < n
        ):
            raise ValueError(
                "Categorical Train and Numeric labels "
                "do not align"
            )

    if (
        fp(path) != sig["source"]
        or (
            lab is not None
            and fp(NUM) != sig["labels"]
        )
    ):
        raise RuntimeError(
            "Input changed during scan"
        )

    rows = [
        (f, k, v[0], v[1])
        for f, group in zip(F, counts)
        for k, v in group.items()
    ]

    table = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "category",
            "count0",
            "count1",
        ],
    )

    table = table.astype({
        "feature": str,
        "category": str,
        "count0": "int64",
        "count1": "int64",
    })

    m = {
        "signature": sig,
        "rows": n,
        "defects": d,
    }

    save_parquet(table, cache)

    atomic_json(m, meta)

    return table, m


# =========================================================
# 5. STATISTICAL FUNCTIONS
# =========================================================

def ratio(a, b):

    return a / b if b else np.nan


def entropy(n):

    n = np.asarray(
        n,
        dtype=float,
    )

    n = n[n > 0]

    if not len(n):
        return np.nan

    p = n / n.sum()

    return float(
        -np.sum(p * np.log(p))
    )


# Jensen-Shannon divergence

def js(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if not a.sum() or not b.sum():
        return np.nan

    a = a / a.sum()
    b = b / b.sum()

    m = (a + b) / 2

    def kl(p):

        ok = p > 0

        return np.sum(
            p[ok] * np.log(
                p[ok] / m[ok]
            )
        )

    return float(
        (kl(a) + kl(b)) / 2
    )


# Chi-square, Fisher exact,
# Cramer's V and Mutual Information

def assoc(tab):

    t = np.asarray(
        tab,
        dtype=np.int64,
    ).reshape(-1, 2)

    t = t[t.sum(1) > 0]

    empty = {
        "mi": np.nan,
        "cramers_v": np.nan,
        "chi2": np.nan,
        "p": np.nan,
        "p_method": "not_testable",
        "expected_lt5_pct": np.nan,
    }

    if not len(t) or not t.sum():
        return empty

    if (
        len(t) == 1
        or np.any(t.sum(0) == 0)
    ):

        return {
            **empty,
            "mi": 0.0,
        }

    p = t / t.sum()

    expected = (
        p.sum(0)[None, :]
        * p.sum(1)[:, None]
    )

    ok = p > 0

    mi = float(
        np.sum(
            p[ok]
            * np.log(p[ok] / expected[ok])
        )
    )

    chi, pval, _, e = chi2_contingency(
        t,
        correction=False,
    )

    low = float(
        100 * np.mean(e < 5)
    )

    method = "chi_square"

    if (
        t.shape == (2, 2)
        and np.any(e < 5)
    ):

        pval = float(
            fisher_exact(t)[1]
        )

        method = "fisher_exact"

    elif (
        e.min() < 1
        or low > 20
    ):

        pval = np.nan

        method = "sparse_not_tested"

    return {
        "mi": mi,
        "cramers_v": float(
            np.sqrt(chi / t.sum())
        ),
        "chi2": float(chi),
        "p": float(pval),
        "p_method": method,
        "expected_lt5_pct": low,
    }


# =========================================================
# 6. CATEGORICAL AVERAGE PRECISION
# =========================================================

def grouped_ap(tab):

    """
    Descriptive AP.

    Categories are ranked by their empirical
    Train defect rates.

    This is not independent model validation.
    """

    t = np.asarray(
        tab,
        dtype=np.int64,
    ).reshape(-1, 2)

    t = t[t.sum(1) > 0]

    if (
        not len(t)
        or not t[:, 1].sum()
        or not t[:, 0].sum()
    ):
        return np.nan

    r = t[:, 1] / t.sum(1)

    order = np.argsort(
        -r,
        kind="stable",
    )

    t = t[order]
    r = r[order]

    # Treat groups with tied defect rates together.

    end = np.r_[
        np.flatnonzero(r[:-1] != r[1:]),
        len(r) - 1,
    ]

    tp = np.cumsum(
        t[:, 1]
    )[end]

    nn = np.cumsum(
        t.sum(1)
    )[end]

    return float(
        np.sum(
            np.diff(np.r_[0, tp])
            / tp[-1]
            * (tp / nn)
        )
    )


# =========================================================
# 7. WILSON CI AND MULTIPLE TEST CORRECTION
# =========================================================

def wilson(k, n):

    if not n:
        return np.nan, np.nan

    p = k / n

    z = 1.95996398454

    d = 1 + z * z / n

    c = (
        p + z * z / (2 * n)
    ) / d

    h = (
        z
        * np.sqrt(
            p * (1 - p) / n
            + z * z / (4 * n * n)
        )
        / d
    )

    return (
        100 * max(0, c - h),
        100 * min(1, c + h),
    )


def bh(p):

    # Benjamini-Hochberg FDR correction.

    p = np.asarray(p, float)

    q = np.full(
        len(p),
        np.nan,
    )

    ix = np.flatnonzero(
        np.isfinite(p)
    )

    if len(ix):

        ix = ix[np.argsort(p[ix])]

        m = len(ix)

        q[ix] = np.minimum(
            1,
            np.minimum.accumulate(
                (
                    p[ix]
                    * m
                    / np.arange(1, m + 1)
                )[::-1]
            )[::-1],
        )

    return q


# =========================================================
# 8. CATEGORICAL FEATURE ANALYSIS
# =========================================================

def analyse(F, tr, te, mt, ms):

    log(
        "Computing exact statistics, "
        "category risk and drift"
    )

    n = mt["rows"]
    d = mt["defects"]
    nt = ms["rows"]

    baseline = d / n

    tg = {
        f: g.set_index("category")
        for f, g in tr.groupby(
            "feature",
            sort=False,
        )
    }

    sg = {
        f: g.set_index("category")
        for f, g in te.groupby(
            "feature",
            sort=False,
        )
    }

    blank = pd.DataFrame(
        columns=["count0", "count1"],
        dtype=np.int64,
    )

    rows = []
    cats = []

    for f in F:

        a = tg.get(f, blank)

        b = sg.get(f, blank)

        keys = sorted(
            set(a.index)
            | set(b.index)
        )

        tab = (
            a[["count0", "count1"]]
            .reindex(keys, fill_value=0)
            .to_numpy(dtype=np.int64)
        )

        ts = (
            b["count0"]
            .reindex(keys, fill_value=0)
            .to_numpy(dtype=np.int64)
        )

        ct = tab.sum(1)

        ot = int(ct.sum())

        dt = int(tab[:, 1].sum())

        os = int(ts.sum())

        mt0 = n - d - int(tab[:, 0].sum())

        mt1 = d - dt

        mtot = mt0 + mt1

        mst = nt - os

        if min(mt0, mt1, mst) < 0:

            raise ValueError(
                f"Invalid counts: {f}"
            )

        alltab = np.vstack([
            tab,
            [mt0, mt1],
        ])

        miss = np.array([
            [ot - dt, dt],
            [mt0, mt1],
        ])

        # Rare categories:
        # Count < rare-count OR observed share < rare-share.

        rare = (
            (ct > 0)
            & (
                (ct < A.rare_count)
                | (
                    ct / max(ot, 1)
                    < A.rare_share
                )
            )
        )

        unseen = (
            (ct == 0)
            & (ts > 0)
        )

        gone = (
            (ct > 0)
            & (ts == 0)
        )

        av = assoc(tab)

        aa = assoc(alltab)

        am = assoc(miss)

        ap = grouped_ap(tab)

        ap_all = grouped_ap(alltab)

        ap_m = grouped_ap(miss)

        k = int((ct > 0).sum())

        kt = int((ts > 0).sum())

        h = entropy(ct)

        obs = ratio(dt, ot)

        mr = ratio(mt1, mtot)

        station = RE.fullmatch(f)[1]

        rows.append({

            "feature": f,

            "line": station.split("_")[0],

            "station": station,

            "observed_train": ot,

            "missing_train": mtot,

            "missing_pct_train": 100 * mtot / n,

            "observed_test": os,

            "missing_test": mst,

            "missing_pct_test": 100 * mst / nt,

            "missing_drift_pp": 100 * (
                mst / nt - mtot / n
            ),

            "cardinality_train": k,

            "cardinality_test": kt,

            "quality": (
                "all_missing"
                if k == 0
                else "one_observed_value"
                if k == 1
                else "multiple_values"
            ),

            "entropy_nats": h,

            "normalized_entropy": (
                h / np.log(k)
                if k > 1
                else 0 if k == 1
                else np.nan
            ),

            "dominant_category_train": (
                keys[np.argmax(ct)]
                if ot
                else ""
            ),

            "dominant_share_pct": (
                100 * ratio(
                    int(ct.max()) if len(ct) else 0,
                    ot,
                )
            ),

            "rare_categories": int(rare.sum()),

            "rare_observed_pct": (
                100 * ratio(
                    int(ct[rare].sum()),
                    ot,
                )
            ),

            "unseen_categories_test": int(
                unseen.sum()
            ),

            "unseen_test_count": int(
                ts[unseen].sum()
            ),

            "unseen_test_observed_pct": (
                100 * ratio(
                    int(ts[unseen].sum()),
                    os,
                )
            ),

            "disappeared_train_categories": int(
                gone.sum()
            ),

            "js_observed": js(ct, ts),

            "js_including_missing": js(
                np.r_[ct, mtot],
                np.r_[ts, mst],
            ),

            "observed_defects": dt,

            "missing_defects": mt1,

            "observed_defect_rate_pct": 100 * obs,

            "missing_defect_rate_pct": 100 * mr,

            "missing_difference_pp": 100 * (
                ratio(mt1, d)
                - ratio(mt0, n - d)
            ),

            "ap_observed_in_sample": ap,

            "ap_observed_lift": ratio(ap, obs),

            "ap_all_in_sample": ap_all,

            "ap_all_lift": ap_all / baseline,

            "ap_missing_in_sample": ap_m,

            "ap_missing_lift": ap_m / baseline,

            "ap_gain_over_missing": ap_all - ap_m,

            **{
                f"observed_{key}": v
                for key, v in av.items()
            },

            **{
                f"all_{key}": v
                for key, v in aa.items()
            },

            **{
                f"missing_{key}": v
                for key, v in am.items()
            },
        })

        # -------------------------------------------------
        # Detailed statistics for every category
        # -------------------------------------------------

        for j, cat in enumerate(keys + [""]):

            missing = j == len(keys)

            c0, c1 = (
                (mt0, mt1)
                if missing
                else tab[j]
            )

            ctest = (
                mst
                if missing
                else ts[j]
            )

            size = int(c0 + c1)

            risk = 100 * ratio(
                int(c1),
                size,
            )

            lo, hi = wilson(
                int(c1),
                size,
            )

            cats.append({

                "feature": f,

                "line": station.split("_")[0],

                "station": station,

                "category": cat,

                "is_missing": missing,

                "train_count": size,

                "normal": int(c0),

                "defects": int(c1),

                "test_count": int(ctest),

                "train_share_pct": 100 * size / n,

                "test_share_pct": 100 * ctest / nt,

                "train_observed_share_pct": (
                    np.nan
                    if missing
                    else 100 * ratio(size, ot)
                ),

                "test_observed_share_pct": (
                    np.nan
                    if missing
                    else 100 * ratio(int(ctest), os)
                ),

                "defect_rate_pct": risk,

                "lift_global": risk / (
                    100 * baseline
                ),

                "lift_observed": (
                    ratio(risk, 100 * obs)
                    if not missing
                    else np.nan
                ),

                "ci_low": lo,

                "ci_high": hi,

                "rare_train": (
                    False
                    if missing
                    else bool(rare[j])
                ),

                "unseen_test": (
                    False
                    if missing
                    else bool(unseen[j])
                ),

                "disappeared_test": (
                    False
                    if missing
                    else bool(gone[j])
                ),

                "enough_support": (
                    size >= A.min_support
                    and c1 >= A.min_defects
                ),
            })

    r = pd.DataFrame(rows)

    c = pd.DataFrame(cats)

    # Correct p-values separately for each test family.

    for pre in [
        "observed",
        "all",
        "missing",
    ]:

        r[pre + "_q_bh"] = bh(
            r[pre + "_p"]
        )

    assert (
        r.observed_train + r.missing_train == n
    ).all()

    assert (
        r.observed_defects + r.missing_defects == d
    ).all()

    assert (
        r.observed_test + r.missing_test == nt
    ).all()

    return r, c


# =========================================================
# 9. VISUALIZATION UTILITIES
# =========================================================

def picture(name):

    plt.tight_layout()

    plt.savefig(
        OUT / (name + ".png"),
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def bar(
    r,
    col,
    label,
    name,
    title,
    absolute=False,
):

    t = r.dropna(
        subset=[col]
    ).copy()

    if absolute:

        t["score"] = t[col].abs()

    else:

        t["score"] = t[col]

    t = (
        t.sort_values(
            "score",
            ascending=False,
        )
        .head(25)
        .iloc[::-1]
    )

    if t.empty:
        return

    plt.figure(
        figsize=(
            11,
            max(4, 0.32 * len(t) + 1.5),
        )
    )

    plt.barh(
        t[label].astype(str),
        t[col],
        color="#2878a9",
    )

    plt.xlabel(col)

    plt.title(title)

    plt.grid(axis="x", alpha=0.2)

    picture(name)


def hist(x, name, title, xlabel):

    plt.figure(figsize=(10, 5))

    plt.hist(
        x.dropna(),
        bins=30,
        color="#2878a9",
    )

    plt.title(title)

    plt.xlabel(xlabel)

    plt.ylabel("Features")

    picture(name)


# =========================================================
# 10. EXPORT RESULTS AND CHARTS
# =========================================================

def report(r, c, mt, ms):

    log("Exporting tables and charts")

    save(
        r.sort_values(
            "all_mi",
            ascending=False,
        ),
        "01_feature_statistics",
    )

    save(
        c,
        "02_category_frequencies_and_risk",
    )

    save(
        c[c.rare_train],
        "03_rare_categories",
    )

    save(
        c[c.unseen_test],
        "04_unseen_test_categories",
    )

    save(
        c[c.disappeared_test],
        "05_disappeared_train_categories",
    )

    save(
        r[[
            "feature",
            "observed_mi",
            "all_mi",
            "missing_mi",
            "observed_cramers_v",
            "all_cramers_v",
            "missing_cramers_v",
            "observed_p",
            "observed_p_method",
            "observed_q_bh",
            "all_p",
            "all_p_method",
            "all_q_bh",
            "missing_p",
            "missing_p_method",
            "missing_q_bh",
            "observed_expected_lt5_pct",
        ]],
        "06_statistical_tests",
    )

    risk = (
        c[
            (~c.is_missing)
            & c.enough_support
        ]
        .sort_values(
            "defect_rate_pct",
            ascending=False,
        )
        .copy()
    )

    save(
        risk,
        "07_supported_category_risk",
    )

    save(
        r.sort_values(
            "js_including_missing",
            ascending=False,
        ),
        "08_train_test_drift",
    )

    save(
        r.sort_values(
            "ap_gain_over_missing",
            ascending=False,
        ),
        "09_feature_ranking",
    )

    # -----------------------------------------------------
    # Group statistics by Lines and Stations
    # -----------------------------------------------------

    for key in [
        "line",
        "station",
    ]:

        g = r.groupby(
            key,
            as_index=False,
        ).agg(

            features=("feature", "size"),

            all_missing=(
                "quality",
                lambda s: (s == "all_missing").sum(),
            ),

            one_value=(
                "quality",
                lambda s: (
                    s == "one_observed_value"
                ).sum(),
            ),

            multi_value=(
                "quality",
                lambda s: (
                    s == "multiple_values"
                ).sum(),
            ),

            missing_pct=(
                "missing_pct_train",
                "mean",
            ),

            unseen_total=(
                "unseen_categories_test",
                "sum",
            ),

            max_mi=(
                "all_mi",
                "max",
            ),
        )

        save(
            g,
            "10_summary_by_" + key,
        )

        bar(
            g,
            "features",
            key,
            "structure_" + key,
            "Categorical feature count by " + key,
        )

    # -----------------------------------------------------
    # Feature quality
    # -----------------------------------------------------

    q = r.quality.value_counts().reindex(
        [
            "all_missing",
            "one_observed_value",
            "multiple_values",
        ],
        fill_value=0,
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        q.index,
        q.values,
        color="#2878a9",
    )

    plt.ylabel("Features")

    plt.title("Observed cardinality groups")

    picture("01_quality")

    hist(
        r.cardinality_train,
        "02_cardinality",
        "Train cardinality",
        "Distinct observed categories",
    )

    hist(
        r.normalized_entropy,
        "03_entropy",
        "Normalized entropy",
        "Entropy / log(cardinality)",
    )

    hist(
        r.missing_pct_train,
        "04_missing",
        "Categorical missingness",
        "Missing (%)",
    )

    # -----------------------------------------------------
    # Ranking charts
    # -----------------------------------------------------

    charts = [

        (
            "rare_observed_pct",
            "05_rare_share",
            "Rare categories: observed share",
            False,
        ),

        (
            "unseen_test_observed_pct",
            "06_unseen",
            "Unseen Test categories: observed share",
            False,
        ),

        (
            "all_mi",
            "07_mi",
            "MI including missing (nats)",
            False,
        ),

        (
            "observed_mi",
            "08_observed_mi",
            "MI among observed values",
            False,
        ),

        (
            "missing_mi",
            "09_missing_mi",
            "MI of missing indicator",
            False,
        ),

        (
            "all_cramers_v",
            "10_cramers_v",
            "Cramer's V including missing",
            False,
        ),

        (
            "ap_gain_over_missing",
            "11_value_gain",
            "In-sample AP gain over missing flag",
            False,
        ),

        (
            "js_including_missing",
            "12_drift",
            "Train/Test JS divergence (nats)",
            False,
        ),

        (
            "missing_difference_pp",
            "13_missing_class_diff",
            "Missing rate difference: defect minus normal",
            True,
        ),
    ]

    for col, name, title, ab in charts:

        bar(
            r,
            col,
            "feature",
            name,
            title,
            ab,
        )

    # -----------------------------------------------------
    # High-risk category with Wilson confidence interval
    # -----------------------------------------------------

    t = risk.head(25).iloc[::-1]

    if not t.empty:

        v = t.defect_rate_pct.to_numpy()

        err = np.maximum(
            np.array([
                v - t.ci_low,
                t.ci_high - v,
            ]),
            0,
        )

        plt.figure(
            figsize=(
                11,
                max(5, 0.35 * len(t) + 2),
            )
        )

        plt.barh(
            t.feature + " / " + t.category,
            v,
            xerr=err,
            capsize=3,
            color="#2878a9",
        )

        plt.axvline(
            100 * mt["defects"] / mt["rows"],
            linestyle="--",
            color="red",
            label="Global baseline",
        )

        plt.title(
            "Supported observed category risk "
            "(descriptive Wilson CI)"
        )

        plt.xlabel("Defect rate (%)")

        plt.legend()

        picture("14_category_risk")

    return {

        "train_rows": mt["rows"],

        "train_defects": mt["defects"],

        "test_rows": ms["rows"],

        "features": len(r),

        "all_missing_train": int(
            (r.quality == "all_missing").sum()
        ),

        "one_value_train": int(
            (
                r.quality == "one_observed_value"
            ).sum()
        ),

        "multiple_values_train": int(
            (
                r.quality == "multiple_values"
            ).sum()
        ),

        "unseen_feature_category_pairs": int(
            c.unseen_test.sum()
        ),

        "supported_category_groups": len(risk),
    }


# =========================================================
# 11. MAIN
# =========================================================

def main():

    t = time.perf_counter()

    print("=" * 70)

    print("BOSCH CATEGORICAL ANALYSIS")

    print("=" * 70)

    F = features(TRAIN)

    if set(features(TEST)) != set(F):

        raise ValueError(
            "Train/Test feature schema mismatch"
        )

    log(
        f"Categorical features: {len(F)}"
    )

    # Step 1: Train categorical scanning.

    tr, mt = scan(
        TRAIN,
        F,
        "train",
    )

    # Step 2: Test categorical scanning.

    te, ms = scan(
        TEST,
        F,
        "test",
    )

    # Step 3: Exact statistics.

    r, c = analyse(
        F,
        tr,
        te,
        mt,
        ms,
    )

    # Step 4: Save results.

    summary = report(
        r,
        c,
        mt,
        ms,
    )

    summary.update(

        seconds=round(
            time.perf_counter() - t,
            2,
        ),

        rare_count=A.rare_count,

        rare_share=A.rare_share,

        min_support=A.min_support,

        min_defects=A.min_defects,

        notes=[
            "Exact Train/Test counts.",
            "No Test labels used.",
            "Missing is kept separate from category values.",
            "AP is descriptive and not model validation.",
            "MI is empirical discrete MI in nats.",
            "Sparse p-values may not be reported.",
            "Wilson CI assumes independent observations.",
            "No automatic removal of features.",
        ],
    )

    atomic_json(
        summary,
        OUT / "00_categorical_summary.json",
    )

    print(
        json.dumps(
            summary,
            indent=2,
        ),
        flush=True,
    )

    print("=" * 70)

    log(
        f"Execution time: "
        f"{time.perf_counter() - t:.2f} seconds"
    )

    log(f"DONE: {OUT}")

    print("CATEGORICAL ANALYSIS COMPLETED")

    print("=" * 70)


def literal_review(review, name, index, value, frozen, levels):
    """A sparse contingency includes every observed token, even a singleton."""
    from categorical_analysis_extra import conditional_levels
    from categorical_encoding import encoding_retention
    literals, code = np.unique(value, return_inverse=True)
    t = review.table(index, code.astype(np.int32)+1, len(literals)+1)
    fit = t[[0, 1, 2, 3, 5], :, 1:, 0].sum(axis=(0, 1))
    val = t[4, :, 1:, 0].sum(axis=0)
    levels.extend(conditional_levels(name, literals, t))
    diagnostics = encoding_retention(literals, fit, val, frozen)
    diagnostics.update(rare_levels=int(((fit > 0) & (fit < 100)).sum()),
                       rare_val_rows=int(val[(fit > 0) & (fit < 100)].sum()))
    # Additional explicit pooled rare state, with rarity frozen before fold 1.
    counts = t[0, :, 1:, 0].sum(axis=0)
    rare = (counts > 0) & (counts < 100)
    if rare.any():
        pooled = np.stack([t[:, :, 0], t[:, :, 1:][:, :, ~rare].sum(axis=2),
                           t[:, :, 1:][:, :, rare].sum(axis=2)], axis=2)
        review.evaluate("rare/"+name, "rare_category", name.rsplit("_", 1)[0], pooled, flag=2)
    return t, diagnostics, literals


if __name__ == "__main__":
    main()
