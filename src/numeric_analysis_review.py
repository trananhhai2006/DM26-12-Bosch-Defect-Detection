# -*- coding: utf-8 -*-
"""
BOSCH PRODUCTION LINE
NUMERIC ANALYSIS REVIEW

Run:
    python src/numeric_analysis_review.py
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


# =========================================================
# 1. CONFIGURATION
# =========================================================

P = argparse.ArgumentParser()

P.add_argument(
    "--root",
    type=Path,
    default=Path(__file__).resolve().parents[1],
)

P.add_argument("--chunksize", type=int, default=20000)
P.add_argument("--max-pairs", type=int, default=50)
P.add_argument("--max-risk-features", type=int, default=8)
P.add_argument("--plots-only", action="store_true")

A = P.parse_args()

if min(
    A.chunksize,
    A.max_pairs,
    A.max_risk_features,
) < 1:
    P.error("Sizes must be positive")

ROOT = A.root.resolve()

SRC = (
    ROOT
    / "results/data_understanding/numeric_analysis/extra"
)

OUT = SRC / "review"

OUT.mkdir(parents=True, exist_ok=True)

RAW = ROOT / "data/raw/train_numeric.csv"

FOCUS = [
    "L1_S24_F1695",
    "L1_S24_F1604",
    "L1_S24_F1723",
    "L1_S24_F867",
    "L1_S24_F839",
    "L3_S32_F3850",
]


# =========================================================
# 2. UTILITIES
# =========================================================

def log(s):
    print(
        time.strftime("[%H:%M:%S]"),
        s,
        flush=True,
    )


def read(name):

    path = SRC / (name + ".csv")

    if not path.exists():

        raise FileNotFoundError(
            f"Missing {path}. "
            "Run numeric_analysis_extra.py first"
        )

    return pd.read_csv(path)


def save(d, name, index=False):

    d.to_csv(
        OUT / (name + ".csv"),
        index=index,
        encoding="utf-8-sig",
    )


def fig(name):

    plt.tight_layout()

    plt.savefig(
        OUT / (name + ".png"),
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def heat(
    d,
    name,
    title,
    lo,
    hi,
    annotate=False,
):

    if d.empty:
        return

    plt.figure(
        figsize=(
            max(8, 0.48 * len(d.columns) + 3),
            max(5, 0.32 * len(d) + 2),
        )
    )

    cmap = plt.get_cmap("RdBu_r").copy()

    cmap.set_bad("#777777")

    plt.imshow(
        d.to_numpy(dtype=float),
        cmap=cmap,
        vmin=lo,
        vmax=hi,
        aspect="auto",
    )

    plt.xticks(
        range(len(d.columns)),
        d.columns,
        rotation=90,
        fontsize=8,
    )

    plt.yticks(
        range(len(d)),
        d.index,
        fontsize=8,
    )

    if annotate:

        for i in range(len(d)):

            for j in range(len(d.columns)):

                v = d.iloc[i, j]

                if np.isfinite(v):

                    plt.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )

    plt.title(
        title
        + "\nGrey = unavailable / insufficient data"
    )

    plt.colorbar()

    fig(name)


def bar(d, label, val, name, title):

    d = (
        d.dropna(subset=[val])
        .head(25)
        .iloc[::-1]
    )

    if d.empty:
        return

    plt.figure(
        figsize=(11, max(4, 0.32 * len(d) + 1.5))
    )

    plt.barh(
        d[label].astype(str),
        d[val],
        color="#2878a9",
    )

    plt.xlabel(val)
    plt.title(title)
    plt.grid(axis="x", alpha=0.2)

    fig(name)


# =========================================================
# 3. REVIEW CORRELATION AND TEMPORAL ANALYSIS
# =========================================================

def graphical_review():

    log("1/3 Review existing correlation and temporal CSVs")

    rel = read("08_feature_relevance")

    pairs = read("06_redundancy_candidates")

    pearson = pd.read_csv(
        SRC / "01_pearson.csv",
        index_col=0,
    )

    support = pd.read_csv(
        SRC / "02_pair_support.csv",
        index_col=0,
    )

    support = support.reindex(
        index=pearson.index,
        columns=pearson.columns,
    )

    # -----------------------------------------------------
    # Important feature correlation
    # -----------------------------------------------------

    important = list(dict.fromkeys(
        FOCUS
        + rel.nlargest(12, "mi_all").feature.tolist()
        + rel.nlargest(12, "ap_best").feature.tolist()
    ))

    important = [
        f for f in important
        if f in pearson.index
    ][:30]

    heat(
        pearson.loc[important, important],
        "01_focus_pearson",
        "Important-feature Pearson (sample)",
        -1,
        1,
    )

    # -----------------------------------------------------
    # Correlation summary
    # -----------------------------------------------------

    i, j = np.triu_indices(
        len(pearson),
        1,
    )

    v = pearson.to_numpy(dtype=float)[i, j]

    n = support.to_numpy(dtype=float)[i, j]

    ok = np.isfinite(v)

    summary = pd.DataFrame([{
        "features": len(pearson),
        "all_pairs": len(v),
        "valid_pearson_pairs": int(ok.sum()),
        "undefined_pairs": int((~ok).sum()),
        "support_below_100": int((n < 100).sum()),
        "abs_pearson_ge_095": int(
            (ok & (np.abs(v) >= 0.95)).sum()
        ),
        "sample_redundancy_candidates": len(pairs),
    }])

    save(summary, "01_correlation_summary")

    # -----------------------------------------------------
    # Correlation between station groups
    # -----------------------------------------------------

    f = np.array(pearson.index)

    station = np.array([
        s.split("_F")[0]
        for s in f
    ])

    p = pd.DataFrame({
        "station_a": station[i],
        "station_b": station[j],
        "abs_corr": np.abs(v),
    })

    q = p.rename(columns={
        "station_a": "station_b",
        "station_b": "station_a",
    })

    g = (
        pd.concat([p, q], ignore_index=True)
        .groupby(["station_a", "station_b"])
        .abs_corr
        .agg(["mean", "count"])
    )

    mat = g["mean"].unstack().reindex(
        index=sorted(set(station)),
        columns=sorted(set(station)),
    )

    cnt = g["count"].unstack().reindex(
        index=mat.index,
        columns=mat.columns,
    ).fillna(0)

    for s in cnt.index:
        cnt.loc[s, s] /= 2

    save(
        mat,
        "02_station_abs_pearson",
        True,
    )

    save(
        cnt,
        "03_station_valid_pairs",
        True,
    )

    heat(
        mat,
        "02_station_abs_pearson",
        "Mean absolute Pearson by station (valid pairs only)",
        0,
        1,
    )

    # -----------------------------------------------------
    # Detailed station heatmaps
    # -----------------------------------------------------

    for s in [
        "L1_S24",
        "L1_S25",
        "L3_S29",
        "L3_S30",
        "L3_S32",
        "L3_S33",
        "L3_S34",
    ]:

        names = (
            rel.loc[
                rel.feature.str.startswith(s + "_")
            ]
            .nlargest(20, "mi_all")
            .feature.tolist()
        )

        names = [
            f for f in names
            if f in pearson.index
        ]

        if len(names) > 1:

            heat(
                pearson.loc[names, names],
                "03_corr_" + s,
                s + " Pearson (top MI attributes)",
                -1,
                1,
            )

    # -----------------------------------------------------
    # Temporal stability ranking
    # -----------------------------------------------------

    t = read("15_temporal_features")

    total = t.period.nunique()

    g = t.groupby(
        "feature",
        as_index=False,
    ).agg(
        valid_bins=("fixed_direction_auc", "count"),
        mean_auc=("fixed_direction_auc", "mean"),
        min_auc=("fixed_direction_auc", "min"),
        std_auc=("fixed_direction_auc", "std"),
        min_coverage=("coverage_pct", "min"),
        max_coverage=("coverage_pct", "max"),
    )

    g["coverage_range_pp"] = (
        g.max_coverage - g.min_coverage
    )

    g["eligible"] = (
        (
            g.valid_bins
            >= max(1, int(np.ceil(0.6 * total)))
        )
        & (g.mean_auc >= 0.55)
    )

    g["stability_score"] = (
        0.6 * g.mean_auc
        + 0.4 * g.min_auc
        - 0.2 * g.std_auc.fillna(0)
    )

    g = g.sort_values(
        ["eligible", "stability_score"],
        ascending=False,
    )

    save(
        g,
        "04_temporal_rank_review",
    )

    good = g[g.eligible]

    if good.empty:

        log(
            "No feature met temporal criteria; "
            "showing best available, not stable claims"
        )

    use = (
        good
        if not good.empty
        else g[g.valid_bins > 0]
    )

    bar(
        use,
        "feature",
        "stability_score",
        "04_temporal_rank",
        "Exploratory temporal ranking",
    )

    # -----------------------------------------------------
    # Improved temporal AUC heatmap
    # -----------------------------------------------------

    names = list(dict.fromkeys(
        FOCUS + use.feature.head(16).tolist()
    ))

    pivot = t.pivot(
        index="feature",
        columns="period",
        values="fixed_direction_auc",
    )

    names = [
        f for f in names
        if f in pivot.index
    ]

    heat(
        pivot.loc[names],
        "05_temporal_auc_focus",
        "Fixed-direction ROC-AUC over time",
        0,
        1,
        True,
    )

    # -----------------------------------------------------
    # Improved temporal coverage heatmap
    # -----------------------------------------------------

    cv = t.pivot(
        index="feature",
        columns="period",
        values="coverage_pct",
    )

    names = list(dict.fromkeys(
        FOCUS
        + g.nlargest(
            15,
            "coverage_range_pp",
        ).feature.tolist()
    ))

    heat(
        cv.loc[
            [f for f in names if f in cv.index]
        ],
        "06_temporal_coverage_focus",
        "Estimated observed coverage (%)",
        0,
        100,
        True,
    )

    return summary.iloc[0].to_dict()


# =========================================================
# 4. WILSON CONFIDENCE INTERVAL
# =========================================================

def wilson(k, n):

    if not n:
        return np.nan, np.nan

    p = k / n

    z = 1.95996398454

    d = 1 + z * z / n

    m = (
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
        max(0, m - h) * 100,
        min(1, m + h) * 100,
    )


# =========================================================
# 5. FULL DATA VERIFICATION
# =========================================================

def verify():

    log(
        "2/3 Full-data verification "
        "of shortlisted features"
    )

    pairs = read("06_redundancy_candidates")

    pairs["sample_duplicate_candidate"] = (
        pairs.sample_duplicate_candidate
        .astype(str)
        .str.lower()
        .eq("true")
    )

    pairs = pairs.sort_values(
        [
            "sample_duplicate_candidate",
            "strength",
            "support",
        ],
        ascending=False,
    )

    pairs = (
        pairs.drop_duplicates(["a", "b"])
        .head(A.max_pairs)
        .reset_index(drop=True)
    )

    top = read("10_high_risk_bins")

    bins = read("09_numeric_bins")

    names = list(dict.fromkeys(
        FOCUS + top.feature.tolist()
    ))

    names = [
        f for f in names
        if f in set(bins.feature)
    ][:A.max_risk_features]

    bins = bins[
        bins.feature.isin(names)
    ].copy().reset_index(drop=True)

    cols = sorted(
        set(pairs.a)
        | set(pairs.b)
        | set(bins.feature)
    )

    if not cols:
        raise ValueError("No shortlisted features")

    if not all(
        re.fullmatch(r"L\d+_S\d+_F\d+", f)
        for f in cols
    ):
        raise ValueError("Invalid feature name")

    log(f"Pairs to verify: {len(pairs)}")
    log(f"Risk features: {len(names)}")
    log(f"Numeric columns to read: {len(cols)}")

    # n, mean_x, mean_y, M2_x, M2_y, covariance
    moments = np.zeros(
        (len(pairs), 6),
        dtype=float,
    )

    # Joint observed, A observed, B observed,
    # missing mask mismatch, numeric value mismatch.
    counts = np.zeros(
        (len(pairs), 5),
        dtype=np.int64,
    )

    bn = np.zeros(
        (len(bins), 2),
        dtype=np.int64,
    )

    ob = {
        f: np.zeros(2, dtype=np.int64)
        for f in names
    }

    pp = list(zip(pairs.a, pairs.b))

    bb = list(
        bins[
            ["feature", "bin", "lower", "upper"]
        ].itertuples(
            index=False,
            name=None,
        )
    )

    total = 0
    defects = 0

    dtype = {
        f: "float64"
        for f in cols
    }

    dtype["Response"] = "int8"

    reader = pd.read_csv(
        RAW,
        usecols=cols + ["Response"],
        dtype=dtype,
        chunksize=A.chunksize,
        low_memory=False,
        float_precision="round_trip",
    )

    for step, c in enumerate(reader):

        y = c.Response.to_numpy()

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Invalid Response")

        total += len(c)

        defects += int(y.sum())

        x = {
            f: c[f].to_numpy()
            for f in cols
        }

        masks = {
            f: np.isfinite(v)
            for f, v in x.items()
        }

        # -------------------------------------------------
        # Verify feature pairs
        # -------------------------------------------------

        for j, (a, b) in enumerate(pp):

            u = x[a]
            v = x[b]

            ma = masks[a]
            mb = masks[b]

            m = ma & mb

            uu = u[m]
            vv = v[m]

            counts[j] += [
                m.sum(),
                ma.sum(),
                mb.sum(),
                (ma ^ mb).sum(),
                (uu != vv).sum(),
            ]

            k = len(uu)

            if not k:
                continue

            mx = uu.mean()
            my = vv.mean()

            du = uu - mx
            dv = vv - my

            n, ox, oy, sx, sy, sxy = moments[j]

            nn = n + k

            dx = mx - ox
            dy = my - oy

            factor = n * k / nn

            moments[j] = [
                nn,
                ox + dx * k / nn,
                oy + dy * k / nn,
                sx + np.dot(du, du) + dx * dx * factor,
                sy + np.dot(dv, dv) + dy * dy * factor,
                sxy + np.dot(du, dv) + dx * dy * factor,
            ]

        # -------------------------------------------------
        # Observed feature baseline
        # -------------------------------------------------

        for f in names:

            m = masks[f]

            ob[f] += [
                m.sum(),
                y[m].sum(),
            ]

        # -------------------------------------------------
        # Count exact products and defects per risk bin
        # -------------------------------------------------

        for j, (f, k, lo, hi) in enumerate(bb):

            if k < 0:

                m = ~masks[f]

            else:

                m = (
                    masks[f]
                    & (x[f] >= lo)
                    & (x[f] < hi)
                )

            bn[j] += [
                m.sum(),
                y[m].sum(),
            ]

        if step % 5 == 0:

            log(f"Verified {total:,} rows")

    if not total or not 0 < defects < total:
        raise ValueError("Invalid class totals")

    # -----------------------------------------------------
    # Check counts against previous EDA
    # -----------------------------------------------------

    prior = SRC / "00_run_summary.json"

    if prior.exists():

        old = json.loads(
            prior.read_text(encoding="utf-8")
        )

        if (
            old.get("rows", total) != total
            or old.get("defects", defects) != defects
        ):

            raise ValueError(
                "Raw totals differ from prior EDA"
            )

    # -----------------------------------------------------
    # Full-data correlation verification
    # -----------------------------------------------------

    pairs[[
        "full_joint",
        "full_observed_a",
        "full_observed_b",
        "mask_mismatch",
        "value_mismatch",
    ]] = counts

    denom = np.sqrt(
        moments[:, 3] * moments[:, 4]
    )

    pairs["full_pearson"] = np.clip(
        np.divide(
            moments[:, 5],
            denom,
            out=np.full(len(pairs), np.nan),
            where=denom > 0,
        ),
        -1,
        1,
    )

    pairs["exact_duplicate_train"] = (
        (pairs.full_joint > 0)
        & (pairs.mask_mismatch == 0)
        & (pairs.value_mismatch == 0)
    )

    pairs["full_jaccard"] = (
        pairs.full_joint
        / (
            pairs.full_observed_a
            + pairs.full_observed_b
            - pairs.full_joint
        ).replace(0, np.nan)
    )

    save(
        pairs,
        "05_full_pair_verification",
    )

    save(
        pairs[pairs.exact_duplicate_train],
        "06_confirmed_train_duplicates",
    )

    # -----------------------------------------------------
    # Full-data bin defect rates
    # -----------------------------------------------------

    bins[["full_n", "full_defects"]] = bn

    bins["full_rate_pct"] = (
        100 * bins.full_defects
        / bins.full_n.replace(0, np.nan)
    )

    bins["full_lift_global"] = (
        bins.full_rate_pct
        / (100 * defects / total)
    )

    bins["full_observed_baseline_pct"] = (
        bins.feature.map({
            f: 100 * d / n if n else np.nan
            for f, (n, d) in ob.items()
        })
    )

    bins["full_lift_observed"] = np.where(
        bins.bin >= 0,
        bins.full_rate_pct
        / bins.full_observed_baseline_pct.replace(
            0,
            np.nan,
        ),
        np.nan,
    )

    ci = [
        wilson(k, n)
        for n, k in bn
    ]

    bins[["ci_low", "ci_high"]] = pd.DataFrame(
        ci,
        index=bins.index,
        columns=["ci_low", "ci_high"],
    )

    bins["enough_full_support"] = (
        (bins.full_defects >= 10)
        & (bins.full_n - bins.full_defects >= 30)
    )

    bins["label"] = (
        bins.feature
        + " / "
        + bins.bin.map(
            lambda k: (
                "Missing" if k < 0 else f"Q{k + 1}"
            )
        )
    )

    bins = bins.sort_values(
        "full_rate_pct",
        ascending=False,
    )

    save(
        bins,
        "07_full_bin_verification",
    )

    # -----------------------------------------------------
    # Risk bins with Wilson confidence intervals
    # -----------------------------------------------------

    top = bins[
        bins.enough_full_support
        & (bins.bin >= 0)
    ].head(20).iloc[::-1]

    if not top.empty:

        v = top.full_rate_pct.to_numpy()

        err = np.maximum(
            np.array([
                v - top.ci_low,
                top.ci_high - v,
            ]),
            0,
        )

        plt.figure(
            figsize=(
                11,
                max(5, 0.34 * len(top) + 2),
            )
        )

        plt.barh(
            top.label,
            v,
            xerr=err,
            color="#2878a9",
            capsize=3,
        )

        plt.axvline(
            100 * defects / total,
            color="#c23b32",
            linestyle="--",
            label="Global rate",
        )

        plt.xlabel("Full-train defect rate (%)")

        plt.legend()

        plt.title(
            "Verified numeric risk bins "
            "(Wilson 95% CI)"
        )

        fig("07_verified_risk_bins")

    return {
        "full_rows": total,
        "full_defects": defects,
        "pairs_verified": len(pairs),
        "exact_duplicate_pairs_train": int(
            pairs.exact_duplicate_train.sum()
        ),
        "risk_features_verified": len(names),
        "bins_verified": len(bins),
    }


# =========================================================
# 6. MAIN
# =========================================================

def main():

    t = time.perf_counter()

    print("=" * 70)
    print("BOSCH NUMERIC ANALYSIS REVIEW")
    print("=" * 70)

    summary = graphical_review()

    if A.plots_only:

        full = {
            "verification": "SKIPPED_PLOTS_ONLY"
        }

    else:

        full = verify()

    result = {
        "correlation_sample": summary,
        "verification": full,
        "seconds": round(
            time.perf_counter() - t,
            2,
        ),
        "notes": [
            "No features removed.",
            "Confirmed duplicates apply to labeled train only.",
            "Sample-selected bins are descriptive.",
            "Temporal ranking is exploratory.",
            "Wilson intervals assume independent observations.",
            "No correction for selection.",
        ],
    }

    (
        OUT / "00_numeric_review_summary.json"
    ).write_text(
        json.dumps(
            result,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print("=" * 70)

    log(
        f"Execution time: "
        f"{time.perf_counter() - t:.2f} seconds"
    )

    log(f"3/3 DONE: {OUT}")

    print("NUMERIC ANALYSIS REVIEW COMPLETED")

    print("=" * 70)


if __name__ == "__main__":
    main()