
from pathlib import Path
import argparse
import re
import time
import gc

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw" / "train_numeric.csv"

OUTPUT = (
    ROOT
    / "results"
    / "data_understanding"
    / "numeric_analysis"
)

FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

FOCUS_STATIONS = ["L3_S32", "L3_S33", "L3_S34"]

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "axes.titlesize": 13,
    "axes.labelsize": 11
})


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", type=Path, default=RAW
    )

    parser.add_argument(
        "--chunksize", type=int, default=5000
    )

    parser.add_argument(
        "--sample-size", type=int, default=50000
    )

    parser.add_argument(
        "--top-k", type=int, default=20
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    return parser.parse_args()


def save_csv(df, filename):

    path = OUTPUT / filename

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[CSV] {path.name}")


def save_fig(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close("all")

    print(f"[FIG] {filename}")


def get_line(feature):

    match = re.match(r"(L\d+)_", feature)

    return match.group(1) if match else "Unknown"


def get_station(feature):

    match = re.match(r"(L\d+_S\d+)_", feature)

    return match.group(1) if match else "Unknown"


# ============================================================
# 2. STREAMING STATISTICS
# ============================================================

class StreamingStats:

    def __init__(self, n_features):

        self.count = np.zeros(n_features, dtype=np.int64)

        self.mean = np.zeros(n_features, dtype=np.float64)

        self.m2 = np.zeros(n_features, dtype=np.float64)

        self.minimum = np.full(n_features, np.inf)

        self.maximum = np.full(n_features, -np.inf)

    def update(self, x):

        if len(x) == 0:
            return

        valid = np.isfinite(x)

        n = valid.sum(axis=0)

        safe = np.where(valid, x, 0.0)

        batch_mean = np.divide(
            safe.sum(axis=0, dtype=np.float64),
            n,
            out=np.zeros_like(self.mean),
            where=n > 0
        )

        centered = np.where(
            valid,
            x - batch_mean,
            0.0
        )

        batch_m2 = np.sum(
            centered ** 2,
            axis=0,
            dtype=np.float64
        )

        total = self.count + n

        delta = batch_mean - self.mean

        weight = np.divide(
            n,
            total,
            out=np.zeros_like(self.mean),
            where=total > 0
        )

        correction = np.divide(
            self.count.astype(np.float64) * n,
            total,
            out=np.zeros_like(self.mean),
            where=total > 0
        )

        self.mean += delta * weight

        self.m2 += (
            batch_m2
            + delta ** 2 * correction
        )

        self.count = total

        self.minimum = np.minimum(
            self.minimum,
            np.where(valid, x, np.inf).min(axis=0)
        )

        self.maximum = np.maximum(
            self.maximum,
            np.where(valid, x, -np.inf).max(axis=0)
        )

    def variance(self):

        return np.divide(
            self.m2,
            self.count - 1,
            out=np.full_like(self.mean, np.nan),
            where=self.count > 1
        )

    def std(self):

        return np.sqrt(
            np.maximum(self.variance(), 0)
        )

    def final_mean(self):

        return np.where(
            self.count > 0,
            self.mean,
            np.nan
        )

    def final_min(self):

        return np.where(
            self.count > 0,
            self.minimum,
            np.nan
        )

    def final_max(self):

        return np.where(
            self.count > 0,
            self.maximum,
            np.nan
        )


# ============================================================
# 3. PRIORITY SAMPLING
# ============================================================

class PrioritySampler:

    def __init__(self, capacity, n_features, rng):

        self.capacity = capacity
        self.rng = rng

        self.data = np.empty(
            (0, n_features),
            dtype=np.float32
        )

        self.keys = np.empty(0)

    def update(self, x):

        if len(x) == 0:
            return

        keys = self.rng.random(len(x))

        data = np.concatenate(
            [self.data, x],
            axis=0
        )

        keys = np.concatenate(
            [self.keys, keys]
        )

        if len(keys) > self.capacity:

            idx = np.argpartition(
                keys,
                self.capacity - 1
            )[:self.capacity]

            data = data[idx]
            keys = keys[idx]

        self.data = data
        self.keys = keys


# ============================================================
# 4. READ DATA
# ============================================================

def scan_dataset(args):

    if not args.input.exists():

        raise FileNotFoundError(args.input)

    header = pd.read_csv(
        args.input,
        nrows=0
    ).columns.tolist()

    if "Response" not in header:

        raise ValueError(
            "Dataset must contain Response."
        )

    features = [
        c for c in header
        if c not in ["Id", "Response"]
    ]

    n_features = len(features)

    print("=" * 65)
    print("NUMERIC VALUE DISTRIBUTION ANALYSIS")
    print("=" * 65)

    print(f"Input: {args.input}")
    print(f"Features: {n_features:,}")
    print(f"Chunk size: {args.chunksize:,}")

    all_stats = StreamingStats(n_features)

    normal_stats = StreamingStats(n_features)

    defect_stats = StreamingStats(n_features)

    rng = np.random.default_rng(args.seed)

    population_sample = PrioritySampler(
        args.sample_size,
        n_features,
        rng
    )

    normal_sample = PrioritySampler(
        args.sample_size,
        n_features,
        rng
    )

    defect_sample = PrioritySampler(
        args.sample_size,
        n_features,
        rng
    )

    dtype = {
        c: "float32" for c in features
    }

    dtype["Response"] = "int8"

    total = 0
    total_normal = 0
    total_defect = 0

    inf_count = np.zeros(
        n_features,
        dtype=np.int64
    )

    start = time.time()

    reader = pd.read_csv(
        args.input,
        usecols=features + ["Response"],
        dtype=dtype,
        chunksize=args.chunksize
    )

    for i, chunk in enumerate(reader, start=1):

        y = chunk["Response"].to_numpy()

        if not np.isin(y, [0, 1]).all():

            raise ValueError(
                "Response must be binary."
            )

        x = chunk[features].to_numpy(
            dtype=np.float32,
            copy=True
        )

        inf_count += np.isinf(x).sum(axis=0)

        x[~np.isfinite(x)] = np.nan

        normal = x[y == 0]

        defect = x[y == 1]

        all_stats.update(x)

        normal_stats.update(normal)

        defect_stats.update(defect)

        population_sample.update(x)

        normal_sample.update(normal)

        defect_sample.update(defect)

        total += len(x)

        total_normal += len(normal)

        total_defect += len(defect)

        if i % 10 == 0 or i == 1:

            elapsed = time.time() - start

            print(
                f"[Chunk {i:03d}] "
                f"Rows={total:,} | "
                f"Defects={total_defect:,} | "
                f"Elapsed={elapsed:.1f}s",
                flush=True
            )

        del chunk, x, normal, defect

    if total == 0 or min(total_normal, total_defect) == 0:

        raise ValueError(
            "Empty dataset or missing class."
        )

    gc.collect()

    print(f"Total products: {total:,}")
    print(f"Normal: {total_normal:,}")
    print(f"Defective: {total_defect:,}")

    return {
        "features": features,
        "all": all_stats,
        "normal": normal_stats,
        "defect": defect_stats,
        "sample": population_sample.data,
        "normal_sample": normal_sample.data,
        "defect_sample": defect_sample.data,
        "total": total,
        "total_normal": total_normal,
        "total_defect": total_defect,
        "inf_count": inf_count
    }


# ============================================================
# 5. DESCRIPTIVE STATISTICS
# ============================================================

def descriptive_statistics(data):

    features = data["features"]

    stats = data["all"]

    total = data["total"]

    sample = data["sample"]

    df = pd.DataFrame({
        "feature": features,
        "line": [get_line(c) for c in features],
        "station": [get_station(c) for c in features],
        "observed": stats.count,
        "missing": total - stats.count,
        "missing_pct": (
            (total - stats.count) / total * 100
        ),
        "mean": stats.final_mean(),
        "std": stats.std(),
        "min": stats.final_min(),
        "max": stats.final_max(),
        "infinite_count": data["inf_count"]
    })

    records = []

    for j, feature in enumerate(features):

        x = sample[:, j]

        x = x[np.isfinite(x)].astype(np.float64)

        record = {
            "feature": feature,
            "sample_observed": len(x),
            "p01": np.nan,
            "q1": np.nan,
            "median": np.nan,
            "q3": np.nan,
            "p99": np.nan,
            "iqr": np.nan,
            "skewness": np.nan,
            "kurtosis": np.nan,
            "lower_bound": np.nan,
            "upper_bound": np.nan,
            "outlier_count_sample": np.nan,
            "outlier_pct_sample": np.nan
        }

        if len(x) >= 20:

            p01, q1, median, q3, p99 = np.quantile(
                x,
                [0.01, 0.25, 0.5, 0.75, 0.99]
            )

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            series = pd.Series(x)

            record.update({
                "p01": p01,
                "q1": q1,
                "median": median,
                "q3": q3,
                "p99": p99,
                "iqr": iqr,
                "skewness": series.skew(),
                "kurtosis": series.kurt(),
                "lower_bound": lower,
                "upper_bound": upper
            })

            # IQR = 0 can make the outlier rule misleading.
            if iqr > 0:

                outliers = (
                    (x < lower) | (x > upper)
                ).sum()

                record.update({
                    "outlier_count_sample": outliers,
                    "outlier_pct_sample": (
                        outliers / len(x) * 100
                    )
                })

        records.append(record)

    df = df.merge(
        pd.DataFrame(records),
        on="feature",
        validate="one_to_one"
    )

    df["is_constant"] = (
        (df["observed"] > 0)
        & (df["min"] == df["max"])
    )

    df["is_all_missing"] = (
        df["observed"] == 0
    )

    df["is_high_missing"] = (
        df["missing_pct"] >= 95
    )

    df["is_high_skew"] = (
        df["skewness"].abs() >= 2
    )

    df["is_zero_iqr"] = (
        df["iqr"] == 0
    )

    save_csv(
        df,
        "01_numeric_descriptive_statistics.csv"
    )

    return df


# ============================================================
# 6. CLASS COMPARISON
# ============================================================

def compare_classes(data, descriptive):

    normal = data["normal"]

    defect = data["defect"]

    n0 = normal.count

    n1 = defect.count

    pooled_df = n0 + n1 - 2

    pooled_var = np.divide(
        normal.m2 + defect.m2,
        pooled_df,
        out=np.full(len(n0), np.nan),
        where=pooled_df > 0
    )

    pooled_std = np.sqrt(
        np.maximum(pooled_var, 0)
    )

    difference = (
        defect.final_mean()
        - normal.final_mean()
    )

    effect = np.divide(
        difference,
        pooled_std,
        out=np.full(len(n0), np.nan),
        where=(
            (pooled_std > 0)
            & (n0 >= 30)
            & (n1 >= 30)
        )
    )

    missing_normal = (
        1 - n0 / data["total_normal"]
    ) * 100

    missing_defect = (
        1 - n1 / data["total_defect"]
    ) * 100

    observed_total = n0 + n1

    observed_defect_rate = np.divide(
        n1 * 100.0,
        observed_total,
        out=np.full(len(n0), np.nan),
        where=observed_total > 0
    )

    baseline = (
        data["total_defect"]
        / data["total"]
        * 100
    )

    df = pd.DataFrame({
        "feature": data["features"],
        "normal_observed": n0,
        "defect_observed": n1,
        "normal_mean": normal.final_mean(),
        "defect_mean": defect.final_mean(),
        "normal_std": normal.std(),
        "defect_std": defect.std(),
        "mean_difference": difference,
        "cohens_d": effect,
        "abs_cohens_d": np.abs(effect),
        "normal_missing_pct": missing_normal,
        "defect_missing_pct": missing_defect,
        "missing_difference_pp": (
            missing_defect - missing_normal
        ),
        "observed_defect_rate_pct": observed_defect_rate,
        "observed_defect_lift": (
            observed_defect_rate / baseline
        )
    })

    df = df.merge(
        descriptive[
            ["feature", "line", "station", "missing_pct"]
        ],
        on="feature",
        validate="one_to_one"
    )

    df["abs_missing_difference_pp"] = (
        df["missing_difference_pp"].abs()
    )

    df = df.sort_values(
        "abs_cohens_d",
        ascending=False
    )

    save_csv(
        df,
        "02_numeric_class_comparison.csv"
    )

    save_csv(
        df.sort_values(
            "abs_missing_difference_pp",
            ascending=False
        ),
        "03_numeric_missing_class_difference.csv"
    )

    return df


# ============================================================
# 7. LINE AND STATION SUMMARY
# ============================================================

def grouped_summary(descriptive, comparison, group):

    merged = descriptive.merge(
        comparison[
            ["feature", "abs_cohens_d"]
        ],
        on="feature"
    )

    result = merged.groupby(group).agg(
        features=("feature", "size"),
        observed_cells=("observed", "sum"),
        missing_cells=("missing", "sum"),
        mean_missing_pct=("missing_pct", "mean"),
        median_missing_pct=("missing_pct", "median"),
        constant_features=("is_constant", "sum"),
        all_missing_features=("is_all_missing", "sum"),
        high_missing_features=("is_high_missing", "sum"),
        high_skew_features=("is_high_skew", "sum"),
        mean_abs_cohens_d=("abs_cohens_d", "mean"),
        max_abs_cohens_d=("abs_cohens_d", "max"),
        mean_outlier_pct_sample=(
            "outlier_pct_sample", "mean"
        )
    ).reset_index()

    return result


# ============================================================
# 8. PLOTTING UTILITIES
# ============================================================

def horizontal_bar(
    df,
    label,
    value,
    title,
    xlabel,
    filename,
    top_k=20
):

    selected = (
        df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[value])
        .nlargest(top_k, value)
        .sort_values(value)
    )

    plt.figure(
        figsize=(12, max(5, len(selected) * 0.32))
    )

    if selected.empty:

        plt.text(
            0.5, 0.5,
            "No eligible features",
            ha="center",
            va="center"
        )

        plt.axis("off")

    else:

        plt.barh(
            selected[label],
            selected[value],
            color="steelblue"
        )

        plt.xlabel(xlabel)

    plt.title(title)

    save_fig(filename)


def histogram(
    values,
    title,
    xlabel,
    filename,
    bins=50
):

    values = pd.Series(values).replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    plt.figure(figsize=(12, 6))

    if len(values):

        plt.hist(
            values,
            bins=bins,
            color="steelblue",
            edgecolor="white"
        )

    else:

        plt.text(
            0.5, 0.5,
            "No eligible observations",
            ha="center"
        )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of features")

    save_fig(filename)


# ============================================================
# 9. GLOBAL NUMERIC PLOTS
# ============================================================

def plot_global(desc, comp, args):

    histogram(
        desc["missing_pct"],
        "Numeric feature missingness distribution",
        "Missing values (%)",
        "01_missing_distribution.png"
    )

    histogram(
        desc["observed"],
        "Observed values per numeric feature",
        "Observed products",
        "02_observed_distribution.png"
    )

    histogram(
        desc["mean"],
        "Distribution of numeric feature means",
        "Feature mean",
        "03_mean_distribution.png"
    )

    histogram(
        desc["std"],
        "Distribution of feature standard deviations",
        "Standard deviation",
        "04_std_distribution.png"
    )

    histogram(
        desc["median"],
        "Distribution of feature medians",
        "Median (sample estimate)",
        "05_median_distribution.png"
    )

    histogram(
        desc["skewness"],
        "Numeric feature skewness",
        "Skewness (sample estimate)",
        "06_skewness_distribution.png"
    )

    histogram(
        desc["kurtosis"],
        "Numeric feature excess kurtosis",
        "Kurtosis (sample estimate)",
        "07_kurtosis_distribution.png"
    )

    histogram(
        desc["iqr"],
        "Numeric feature interquartile range",
        "IQR (sample estimate)",
        "08_iqr_distribution.png"
    )

    histogram(
        desc["outlier_pct_sample"],
        "IQR-based outlier distribution",
        "Estimated outlier percentage",
        "09_outlier_distribution.png"
    )

    horizontal_bar(
        desc,
        "feature",
        "missing_pct",
        "Features with highest missingness",
        "Missing (%)",
        "10_top_missing_features.png",
        args.top_k
    )

    skew = desc.assign(
        abs_skewness=desc["skewness"].abs()
    )

    horizontal_bar(
        skew,
        "feature",
        "abs_skewness",
        "Features with largest absolute skewness",
        "Absolute skewness",
        "11_top_skewed_features.png",
        args.top_k
    )

    horizontal_bar(
        desc,
        "feature",
        "outlier_pct_sample",
        "Features with highest estimated outlier rate",
        "Outliers (%)",
        "12_top_outlier_features.png",
        args.top_k
    )

    horizontal_bar(
        comp,
        "feature",
        "abs_cohens_d",
        "Largest numeric differences between classes",
        "Absolute Cohen's d",
        "13_top_cohens_d.png",
        args.top_k
    )

    horizontal_bar(
        comp,
        "feature",
        "abs_missing_difference_pp",
        "Largest missingness differences between classes",
        "Absolute difference (percentage points)",
        "14_top_missing_class_difference.png",
        args.top_k
    )

    histogram(
        comp["abs_cohens_d"],
        "Distribution of numeric effect sizes",
        "Absolute Cohen's d",
        "15_effect_size_distribution.png"
    )

    categories = {
        "Constant": int(desc["is_constant"].sum()),
        "All missing": int(desc["is_all_missing"].sum()),
        "Missing >=95%": int(desc["is_high_missing"].sum()),
        "High skew": int(desc["is_high_skew"].sum()),
        "Zero IQR": int(desc["is_zero_iqr"].sum())
    }

    plt.figure(figsize=(11, 6))

    plt.bar(
        categories.keys(),
        categories.values(),
        color="steelblue"
    )

    plt.title(
        "Numeric feature quality flags (overlapping groups)"
    )

    plt.ylabel("Number of features")

    plt.xticks(rotation=15)

    save_fig("16_feature_quality_flags.png")


# ============================================================
# 10. LINE AND STATION PLOTS
# ============================================================

def plot_grouped(line, station):

    horizontal_bar(
        line,
        "line",
        "features",
        "Numeric feature count by line",
        "Features",
        "17_numeric_features_by_line.png",
        10
    )

    horizontal_bar(
        line,
        "line",
        "mean_missing_pct",
        "Numeric missingness by line",
        "Mean missing (%)",
        "18_numeric_missing_by_line.png",
        10
    )

    horizontal_bar(
        station,
        "station",
        "features",
        "Numeric feature count by station",
        "Features",
        "19_numeric_features_by_station.png",
        60
    )

    horizontal_bar(
        station,
        "station",
        "mean_missing_pct",
        "Numeric missingness by station",
        "Mean missing (%)",
        "20_numeric_missing_by_station.png",
        60
    )

    horizontal_bar(
        station,
        "station",
        "mean_abs_cohens_d",
        "Average numeric effect size by station",
        "Mean absolute Cohen's d",
        "21_numeric_effect_by_station.png",
        30
    )

    horizontal_bar(
        station,
        "station",
        "mean_outlier_pct_sample",
        "Estimated numeric outlier rate by station",
        "Mean estimated outlier (%)",
        "22_numeric_outliers_by_station.png",
        30
    )


# ============================================================
# 11. CLASS DISTRIBUTION PLOTS
# ============================================================

def plot_feature_distributions(
    data,
    selected,
    prefix,
    limit=12
):

    selected = selected.head(limit)

    feature_index = {
        c: j
        for j, c in enumerate(data["features"])
    }

    for feature in selected["feature"]:

        j = feature_index[feature]

        normal = data["normal_sample"][:, j]

        defect = data["defect_sample"][:, j]

        normal = normal[np.isfinite(normal)]

        defect = defect[np.isfinite(defect)]

        if min(len(normal), len(defect)) < 10:

            continue

        combined = np.concatenate(
            [normal, defect]
        )

        edges = np.histogram_bin_edges(
            combined,
            bins=40
        )

        plt.figure(figsize=(11, 6))

        plt.hist(
            normal,
            bins=edges,
            density=True,
            alpha=0.5,
            label=f"Normal (sample n={len(normal):,})",
            color="steelblue"
        )

        plt.hist(
            defect,
            bins=edges,
            density=True,
            alpha=0.5,
            label=f"Defect (sample n={len(defect):,})",
            color="indianred"
        )

        plt.title(
            f"{feature}: class distribution"
        )

        plt.xlabel("Numeric value")
        plt.ylabel("Density")
        plt.legend()

        save_fig(
            f"{prefix}_{feature}_histogram.png"
        )

        plot_df = pd.DataFrame({
            "value": combined,
            "class": (
                ["Normal"] * len(normal)
                + ["Defect"] * len(defect)
            )
        })

        plt.figure(figsize=(9, 6))

        sns.boxplot(
            data=plot_df,
            x="class",
            y="value",
            showfliers=False
        )

        plt.title(
            f"{feature}: class comparison"
        )

        plt.ylabel("Numeric value")

        save_fig(
            f"{prefix}_{feature}_boxplot.png"
        )


# ============================================================
# 12. S32 / S33 / S34 DEEP ANALYSIS
# ============================================================

def focus_station_analysis(data, desc, comp):

    focus = desc[
        desc["station"].isin(FOCUS_STATIONS)
    ].copy()

    focus_comp = comp[
        comp["station"].isin(FOCUS_STATIONS)
    ].copy()

    save_csv(
        focus,
        "06_focus_station_statistics.csv"
    )

    save_csv(
        focus_comp,
        "07_focus_station_class_comparison.csv"
    )

    for station in FOCUS_STATIONS:

        current = focus_comp[
            focus_comp["station"] == station
        ].copy()

        current = current.dropna(
            subset=["abs_cohens_d"]
        )

        current = current.sort_values(
            "abs_cohens_d",
            ascending=False
        )

        save_csv(
            current,
            f"08_{station}_feature_ranking.csv"
        )

        horizontal_bar(
            current,
            "feature",
            "abs_cohens_d",
            f"{station}: numeric class differences",
            "Absolute Cohen's d",
            f"23_{station}_effect_size.png",
            20
        )

        horizontal_bar(
            current,
            "feature",
            "abs_missing_difference_pp",
            f"{station}: class missingness differences",
            "Absolute difference (percentage points)",
            f"24_{station}_missing_difference.png",
            20
        )

        plot_feature_distributions(
            data,
            current,
            prefix=f"focus_{station}",
            limit=5
        )


# ============================================================
# 13. FEATURE RANKING
# ============================================================

def feature_ranking(comp):

    ranking = comp.copy()

    ranking["sufficient_support"] = (
        (ranking["normal_observed"] >= 30)
        & (ranking["defect_observed"] >= 30)
    )

    ranking["effect_rank"] = (
        ranking["abs_cohens_d"].rank(
            ascending=False,
            method="min"
        )
    )

    ranking["missing_rank"] = (
        ranking["abs_missing_difference_pp"].rank(
            ascending=False,
            method="min"
        )
    )

    ranking = ranking.sort_values(
        ["sufficient_support", "abs_cohens_d"],
        ascending=[False, False]
    )

    save_csv(
        ranking,
        "09_numeric_feature_ranking.csv"
    )

    return ranking


# ============================================================
# 14. REPORT
# ============================================================

def create_report(data, desc, ranking, elapsed):

    eligible = ranking[
        ranking["sufficient_support"]
        & ranking["abs_cohens_d"].notna()
    ]

    top = eligible.head(10)

    baseline = (
        data["total_defect"]
        / data["total"]
        * 100
    )

    lines = [
        "# NUMERIC VALUE DISTRIBUTION ANALYSIS",
        "",
        "## Dataset",
        "",
        f"- Products: {data['total']:,}",
        f"- Numeric features: {len(desc):,}",
        f"- Normal: {data['total_normal']:,}",
        f"- Defect: {data['total_defect']:,}",
        f"- Baseline defect rate: {baseline:.6f}%",
        "",
        "## Feature quality",
        "",
        f"- Constant: {desc['is_constant'].sum():,}",
        f"- All missing: {desc['is_all_missing'].sum():,}",
        f"- Missing >=95%: {desc['is_high_missing'].sum():,}",
        f"- High skew: {desc['is_high_skew'].sum():,}",
        f"- Zero IQR: {desc['is_zero_iqr'].sum():,}",
        "",
        "## Top numeric features",
        "",
        "| Feature | Station | Cohen's d | Normal n | Defect n |",
        "|---|---|---:|---:|---:|"
    ]

    for _, row in top.iterrows():

        lines.append(
            f"| {row['feature']} "
            f"| {row['station']} "
            f"| {row['cohens_d']:.6f} "
            f"| {row['normal_observed']:,} "
            f"| {row['defect_observed']:,} |"
        )

    lines.extend([
        "",
        "## Methodological limitations",
        "",
        "- Mean, variance, min, max and missingness use all rows.",
        "- Quantiles, skewness, kurtosis and IQR outliers are sampled.",
        "- Missing values are not replaced with zero.",
        "- Infinite values are counted and treated as missing.",
        "- IQR outliers are not necessarily defective products.",
        "- Cohen's d measures descriptive class differences.",
        "- Feature ranking is not independent test performance.",
        "- Recompute supervised rankings on training splits only.",
        "- Prediction-time feature availability is not certified.",
        "",
        f"Runtime: {elapsed:.2f} seconds."
    ])

    path = OUTPUT / "numeric_analysis_report.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"[REPORT] {path.name}")


# ============================================================
# 15. MAIN
# ============================================================

def main():

    args = parse_args()

    if args.chunksize <= 0 or args.sample_size <= 0:

        raise ValueError(
            "Chunk size and sample size must be positive."
        )

    start = time.time()

    print("\n[1/9] Scanning numeric dataset")

    data = scan_dataset(args)

    print("\n[2/9] Descriptive statistics")

    desc = descriptive_statistics(data)

    print("\n[3/9] Comparing normal and defective products")

    comp = compare_classes(data, desc)

    print("\n[4/9] Line and station summaries")

    line = grouped_summary(
        desc, comp, "line"
    )

    station = grouped_summary(
        desc, comp, "station"
    )

    save_csv(
        line,
        "04_numeric_line_summary.csv"
    )

    save_csv(
        station,
        "05_numeric_station_summary.csv"
    )

    print("\n[5/9] Global numeric plots")

    plot_global(desc, comp, args)

    print("\n[6/9] Line and station plots")

    plot_grouped(line, station)

    print("\n[7/9] Feature ranking")

    ranking = feature_ranking(comp)

    eligible = ranking[
        ranking["sufficient_support"]
        & ranking["abs_cohens_d"].notna()
    ]

    plot_feature_distributions(
        data,
        eligible,
        prefix="top",
        limit=12
    )

    print("\n[8/9] S32/S33/S34 deep analysis")

    focus_station_analysis(
        data, desc, comp
    )

    print("\n[9/9] Creating report")

    elapsed = time.time() - start

    create_report(
        data,
        desc,
        ranking,
        elapsed
    )

    print("\n" + "=" * 65)

    print("NUMERIC ANALYSIS COMPLETED")

    print(f"Runtime: {elapsed:.2f}s")

    print(f"Output: {OUTPUT}")

    print(f"Figures: {FIGURES}")

    print("=" * 65)


if __name__ == "__main__":

    main()
