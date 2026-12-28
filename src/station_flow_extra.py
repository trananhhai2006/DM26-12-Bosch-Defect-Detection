
from pathlib import Path
from collections import defaultdict
import argparse
import re
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "results" / "data_understanding"

STATION_DIR = BASE / "station_analysis"

CACHE = STATION_DIR / "cache"

OUTPUT = STATION_DIR / "flow_extra"

FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

TIMESTAMP_FILE = CACHE / "station_timestamps.parquet"

PRODUCT_FILE = STATION_DIR / "station_per_product.parquet"

LABEL_FILE = ROOT / "data" / "raw" / "train_numeric.csv"

FOCUS = ["L3_S32", "L3_S33", "L3_S34"]

S32 = "L3_S32"
S33 = "L3_S33"
S34 = "L3_S34"

PATTERNS = {
    "P0432": {
        "L1_S24", "L2_S26",
        "L3_S29", "L3_S30", "L3_S32",
        "L3_S35", "L3_S37"
    },
    "P2845": {
        "L1_S24", "L2_S26",
        "L3_S29", "L3_S30", "L3_S32",
        "L3_S36", "L3_S37"
    }
}

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 180,
    "font.size": 10
})


# ============================================================
# 2. UTILITIES
# ============================================================

def log(message):
    print(message, flush=True)


def save_table(df, name):
    path = OUTPUT / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"[CSV] {path.name}")


def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / f"{name}.png",
        bbox_inches="tight"
    )
    plt.close()
    log(f"[FIGURE] {name}.png")


def station_key(name):
    match = re.search(r"_S(\d+)", name)
    return int(match.group(1)) if match else 999


def station_columns(columns, suffixes):
    result = {}

    for col in columns:
        match = re.match(
            r"^(L\d+_S\d+)_(.+)$",
            str(col),
            flags=re.I
        )

        if not match:
            continue

        station, suffix = match.groups()

        if suffix.lower() in suffixes:
            result[station.upper()] = col

    return result


def risk_stats(n, defects, baseline):

    n = int(n)
    defects = int(defects)

    if n == 0:
        return {
            "products": 0,
            "defects": 0,
            "rate_pct": np.nan,
            "lift": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan
        }

    rate = defects / n

    low, high = proportion_confint(
        defects,
        n,
        alpha=0.05,
        method="wilson"
    )

    return {
        "products": n,
        "defects": defects,
        "rate_pct": rate * 100,
        "lift": rate / baseline,
        "ci_low": low * 100,
        "ci_high": high * 100
    }


def group_risk(df, group_cols, baseline):

    if isinstance(group_cols, str):
        group_cols = [group_cols]

    grouped = (
        df.groupby(group_cols, dropna=False, observed=True)
        ["Response"]
        .agg(products="size", defects="sum")
        .reset_index()
    )

    rows = []

    for row in grouped.to_dict("records"):
        stats = risk_stats(
            row["products"],
            row["defects"],
            baseline
        )

        row.update(stats)
        rows.append(row)

    return pd.DataFrame(rows)


def risk_plot(df, label, title, name,
              baseline, min_support=100, top=20):

    plot = df[
        (df["products"] >= min_support)
        & df["rate_pct"].notna()
    ].copy()

    if plot.empty:
        log(f"[SKIP] {name}: insufficient support")
        return

    plot = (
        plot.nlargest(top, "rate_pct")
        .sort_values("rate_pct")
    )

    rates = plot["rate_pct"].to_numpy()

    errors = np.vstack([
        np.maximum(0, rates - plot["ci_low"]),
        np.maximum(0, plot["ci_high"] - rates)
    ])

    labels = [
        f"{x} (n={n:,})"
        for x, n in zip(plot[label], plot["products"])
    ]

    colors = [
        "#d9534f" if rate > baseline * 100
        else "#4682b4"
        for rate in rates
    ]

    plt.figure(figsize=(12, max(5, len(plot) * 0.42)))

    plt.barh(
        labels,
        rates,
        xerr=errors,
        capsize=3,
        color=colors
    )

    plt.axvline(
        baseline * 100,
        color="black",
        linestyle="--",
        label=f"Baseline: {baseline * 100:.4f}%"
    )

    plt.xlabel("Defect rate (%)")
    plt.title(title)
    plt.legend()

    save_figure(name)


# ============================================================
# 3. LOAD LABELS
# ============================================================

def load_labels():

    if PRODUCT_FILE.exists():

        schema = pq.read_schema(PRODUCT_FILE).names

        if {"Id", "Response"}.issubset(schema):

            labels = pd.read_parquet(
                PRODUCT_FILE,
                columns=["Id", "Response"]
            )

        else:
            labels = pd.read_csv(
                LABEL_FILE,
                usecols=["Id", "Response"]
            )

    else:

        labels = pd.read_csv(
            LABEL_FILE,
            usecols=["Id", "Response"]
        )

    if labels["Id"].duplicated().any():
        raise ValueError("Duplicate product Id in labels")

    if not labels["Response"].isin([0, 1]).all():
        raise ValueError("Invalid Response values")

    labels["Response"] = labels["Response"].astype("uint8")

    return labels


# ============================================================
# 4. READ TIMESTAMP CACHE
# ============================================================

def inspect_timestamp_cache(path):

    columns = pq.read_schema(path).names

    first = station_columns(columns, {
        "first", "min", "start",
        "first_timestamp", "timestamp_first",
        "first_time", "time_min", "tmin",
        "date_min", "min_date", "min_timestamp"
    })

    last = station_columns(columns, {
        "last", "max", "end",
        "last_timestamp", "timestamp_last",
        "last_time", "time_max", "tmax",
        "date_max", "max_date", "max_timestamp"
    })

    spans = station_columns(columns, {
        "span", "duration", "timestamp_span"
    })

    stations = sorted(first, key=station_key)

    if len(stations) != 52:

        log(f"Available columns: {columns}")

        raise ValueError(
            f"Detected {len(stations)} first timestamp "
            "columns; expected 52. "
            "Check naming in inspect_timestamp_cache()."
        )

    missing_last = [
        s for s in stations
        if s not in last and s not in spans
    ]

    if missing_last:
        raise ValueError(
            f"Missing last timestamp/span: {missing_last}"
        )

    if "Id" not in columns:
        raise ValueError("Timestamp cache has no Id column")

    return stations, first, last, spans


# ============================================================
# 5. BUILD PRODUCT-LEVEL FLOW FEATURES
# ============================================================

def build_flow_features(path, labels, batch_size):

    stations, first, last, spans = inspect_timestamp_cache(path)

    idx = {s: i for i, s in enumerate(stations)}

    s32_idx = idx[S32]
    s33_idx = idx[S33]
    s34_idx = idx[S34]

    read_columns = list(dict.fromkeys(
        ["Id"]
        + list(first.values())
        + list(last.values())
        + list(spans.values())
    ))

    label_map = labels.set_index("Id")["Response"]

    parts = []

    gap_stats = defaultdict(
        lambda: {
            "count": 0,
            "sum": 0.0,
            "sum_sq": 0.0,
            "min": np.inf,
            "max": -np.inf,
            "negative": 0,
            "zero": 0,
            "positive": 0,
            "defects": 0
        }
    )

    # Fixed histogram bins: aggregate all valid observations.
    gap_edges = np.concatenate([
        [-np.inf, -100, -50, -10, -1, -0.1, 0],
        np.geomspace(0.000001, 1000, 100),
        [np.inf]
    ])

    gap_hist = np.zeros(len(gap_edges) - 1, dtype=np.int64)

    parquet = pq.ParquetFile(path)

    total_rows = parquet.metadata.num_rows

    progress = tqdm(
        total=total_rows,
        desc="Analyzing timestamp cache",
        unit="products"
    )

    try:

        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=read_columns
        ):

            chunk = batch.to_pandas()

            ids = chunk["Id"].to_numpy()

            response = label_map.reindex(ids)

            if response.isna().any():
                raise ValueError("Timestamp Id not found in labels")

            y = response.to_numpy(dtype=np.uint8)

            first_values = np.column_stack([
                pd.to_numeric(
                    chunk[first[s]],
                    errors="coerce"
                ).to_numpy(dtype=np.float64)
                for s in stations
            ])

            last_values = np.column_stack([
                pd.to_numeric(
                    chunk[last[s]],
                    errors="coerce"
                ).to_numpy(dtype=np.float64)

                if s in last else

                first_values[:, idx[s]]
                + pd.to_numeric(
                    chunk[spans[s]],
                    errors="coerce"
                ).to_numpy(dtype=np.float64)

                for s in stations
            ])

            observed = np.isfinite(first_values)

            invalid_last = (
                observed
                & np.isfinite(last_values)
                & (last_values < first_values - 1e-9)
            )

            if invalid_last.any():
                raise ValueError(
                    "Detected last timestamp < first timestamp"
                )

            station_count = observed.sum(axis=1)

            # Product start time
            starts = np.where(
                observed,
                first_values,
                np.inf
            ).min(axis=1)

            starts[~np.isfinite(starts)] = np.nan

            result = pd.DataFrame({
                "Id": ids,
                "Response": y,
                "station_count": station_count,
                "timestamp_start": starts,
                "has_S32": observed[:, s32_idx],
                "has_S33": observed[:, s33_idx],
                "has_S34": observed[:, s34_idx]
            })

            # Exact station patterns, not subset matches
            for pattern, required in PATTERNS.items():

                required_idx = [idx[s] for s in required]

                result[pattern] = (
                    observed[:, required_idx].all(axis=1)
                    & (station_count == len(required))
                )

            previous_groups = []
            next_groups = []
            s32_positions = []
            last_groups = []

            # ------------------------------------------------
            # S32 timestamp groups
            # ------------------------------------------------

            for row in range(len(chunk)):

                if station_count[row] == 0:

                    previous_groups.append("NO_DATE")
                    next_groups.append("NO_DATE")
                    s32_positions.append("NO_DATE")
                    last_groups.append("NO_DATE")

                    continue

                times = first_values[row]
                valid = observed[row]

                last_time = np.max(times[valid])

                last_group = "+".join(
                    stations[j]
                    for j in np.flatnonzero(
                        valid & (times == last_time)
                    )
                )

                last_groups.append(last_group)

                if not valid[s32_idx]:

                    previous_groups.append("NO_S32")
                    next_groups.append("NO_S32")
                    s32_positions.append("NO_S32")

                    continue

                focus_time = times[s32_idx]

                before = valid & (times < focus_time)
                after = valid & (times > focus_time)

                if before.any():

                    t = np.max(times[before])

                    prev_group = "+".join(
                        stations[j]
                        for j in np.flatnonzero(
                            valid & (times == t)
                        )
                    )

                else:
                    prev_group = "START"

                if after.any():

                    t = np.min(times[after])

                    next_group = "+".join(
                        stations[j]
                        for j in np.flatnonzero(
                            valid & (times == t)
                        )
                    )

                else:
                    next_group = "END"

                if not before.any() and not after.any():
                    position = "ONLY_GROUP"

                elif not before.any():
                    position = "FIRST"

                elif not after.any():
                    position = "LAST"

                else:
                    position = "MIDDLE"

                previous_groups.append(prev_group)
                next_groups.append(next_group)
                s32_positions.append(position)

            result["previous_S32"] = previous_groups
            result["next_S32"] = next_groups
            result["S32_position"] = s32_positions
            result["last_group"] = last_groups

            # ------------------------------------------------
            # Pairwise adjacent singleton transitions.
            # Equal timestamp groups are NOT forced into order.
            # ------------------------------------------------

            sortable = np.where(
                observed,
                first_values,
                np.inf
            )

            order = np.argsort(
                sortable,
                axis=1,
                kind="stable"
            )

            ordered_first = np.take_along_axis(
                sortable,
                order,
                axis=1
            )

            ordered_last = np.take_along_axis(
                last_values,
                order,
                axis=1
            )

            singleton = np.isfinite(ordered_first)

            tied = (
                np.isfinite(ordered_first[:, 1:])
                & (
                    ordered_first[:, 1:]
                    == ordered_first[:, :-1]
                )
            )

            singleton[:, :-1] &= ~tied
            singleton[:, 1:] &= ~tied

            valid_transition = (
                singleton[:, :-1]
                & singleton[:, 1:]
                & np.isfinite(ordered_last[:, :-1])
            )

            rows, positions = np.where(valid_transition)

            source = order[rows, positions]
            target = order[rows, positions + 1]

            gaps = (
                ordered_first[rows, positions + 1]
                - ordered_last[rows, positions]
            )

            # Avoid counting tiny floating-point errors.
            gaps[np.abs(gaps) < 1e-9] = 0.0

            finite = np.isfinite(gaps)

            source = source[finite]
            target = target[finite]
            gaps = gaps[finite]
            transition_y = y[rows[finite]]

            gap_hist += np.histogram(
                gaps,
                bins=gap_edges
            )[0]

            pair_codes = source * len(stations) + target

            for code in np.unique(pair_codes):

                mask = pair_codes == code

                values = gaps[mask]

                i = int(code // len(stations))
                j = int(code % len(stations))

                key = (stations[i], stations[j])

                stats = gap_stats[key]

                stats["count"] += len(values)
                stats["sum"] += values.sum()
                stats["sum_sq"] += np.square(values).sum()

                stats["min"] = min(
                    stats["min"],
                    values.min()
                )

                stats["max"] = max(
                    stats["max"],
                    values.max()
                )

                stats["negative"] += int((values < 0).sum())
                stats["zero"] += int((values == 0).sum())
                stats["positive"] += int((values > 0).sum())

                stats["defects"] += int(
                    transition_y[mask].sum()
                )

            # Compress repeated group strings before retaining batches
            for col in [
                "previous_S32", "next_S32",
                "S32_position", "last_group"
            ]:
                result[col] = result[col].astype("category")

            parts.append(result)

            progress.update(len(chunk))

    finally:
        parquet.close()
        progress.close()

    # Convert category columns consistently across batches.
    for part in parts:

        for col in [
            "previous_S32", "next_S32",
            "S32_position", "last_group"
        ]:
            part[col] = part[col].astype("string")

    products = pd.concat(parts, ignore_index=True)

    del parts

    if products["Id"].duplicated().any():
        raise ValueError("Duplicate Id in timestamp cache")

    if len(products) != len(labels):
        raise ValueError("Timestamp cache and labels differ in size")

    if not products["Id"].isin(labels["Id"]).all():
        raise ValueError("Product Id mismatch")

    gap_rows = []

    for (source, target), stats in gap_stats.items():

        n = stats["count"]

        mean = stats["sum"] / n

        variance = max(
            0,
            stats["sum_sq"] / n - mean ** 2
        )

        gap_rows.append({
            "source": source,
            "target": target,
            "transition": f"{source} > {target}",
            "count": n,
            "defects": stats["defects"],
            "mean_gap": mean,
            "std_gap": np.sqrt(variance),
            "min_gap": stats["min"],
            "max_gap": stats["max"],
            "negative_count": stats["negative"],
            "zero_count": stats["zero"],
            "positive_count": stats["positive"],
            "overlap_pct": stats["negative"] / n * 100,
            "zero_pct": stats["zero"] / n * 100,
            "defect_rate_pct": stats["defects"] / n * 100
        })

    gap_df = pd.DataFrame(gap_rows)

    hist_df = pd.DataFrame({
        "left": gap_edges[:-1],
        "right": gap_edges[1:],
        "count": gap_hist
    })

    return products, gap_df, hist_df


# ============================================================
# 6. S32 / S33 / S34 COMBINATIONS
# ============================================================

def analyze_combinations(df, baseline):

    df["S32_S33_S34"] = (
        df["has_S32"].astype(int).astype(str)
        + df["has_S33"].astype(int).astype(str)
        + df["has_S34"].astype(int).astype(str)
    )

    result = group_risk(
        df,
        "S32_S33_S34",
        baseline
    )

    result = result.sort_values("rate_pct", ascending=False)

    save_table(result, "01_s32_s33_s34_combinations")

    risk_plot(
        result,
        "S32_S33_S34",
        "Defect risk by S32 / S33 / S34 combination",
        "01_combination_risk",
        baseline,
        min_support=1
    )

    # Product count for each combination
    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=result,
        x="S32_S33_S34",
        y="products",
        color="#4682b4"
    )

    plt.yscale("log")
    plt.xlabel("Presence flags: S32, S33, S34")
    plt.ylabel("Products (log scale)")
    plt.title("Product support by station combination")

    save_figure("02_combination_support")

    return result


# ============================================================
# 7. STATISTICAL TESTS
# ============================================================

def compare_groups(name, a, b):

    n1 = len(a)
    n0 = len(b)

    if n1 == 0 or n0 == 0:
        return None

    d1 = int(a["Response"].sum())
    d0 = int(b["Response"].sum())

    table = np.array([
        [d1, n1 - d1],
        [d0, n0 - d0]
    ])

    odds_ratio, fisher_p = fisher_exact(table)

    try:
        chi2, chi_p, _, expected = chi2_contingency(
            table,
            correction=False
        )

        cramers_v = np.sqrt(
            chi2 / table.sum()
        )

        min_expected = expected.min()

    except ValueError:

        chi2 = np.nan
        chi_p = np.nan
        cramers_v = np.nan
        min_expected = np.nan

    r1 = d1 / n1
    r0 = d0 / n0

    relative_risk = (
        r1 / r0 if r0 > 0
        else np.inf if r1 > 0
        else np.nan
    )

    # Haldane-Anscombe correction for zero cells.
    corrected = table.astype(float)

    if (corrected == 0).any():
        corrected += 0.5

    aa, bb, cc, dd = corrected.ravel()

    corrected_or = aa * dd / (bb * cc)

    se = np.sqrt(
        1 / aa + 1 / bb + 1 / cc + 1 / dd
    )

    or_low = np.exp(
        np.log(corrected_or) - 1.96 * se
    )

    or_high = np.exp(
        np.log(corrected_or) + 1.96 * se
    )

    return {
        "comparison": name,
        "group1_products": n1,
        "group1_defects": d1,
        "group1_rate_pct": r1 * 100,
        "group0_products": n0,
        "group0_defects": d0,
        "group0_rate_pct": r0 * 100,
        "risk_difference_pp": (r1 - r0) * 100,
        "relative_risk": relative_risk,
        "odds_ratio": odds_ratio,
        "odds_ratio_ci_low": or_low,
        "odds_ratio_ci_high": or_high,
        "fisher_p": fisher_p,
        "chi_square": chi2,
        "chi_square_p": chi_p,
        "min_expected_count": min_expected,
        "cramers_v": cramers_v
    }


def analyze_statistics(df):

    has32 = df["has_S32"]
    has33 = df["has_S33"]
    has34 = df["has_S34"]

    s32 = df[has32]

    tests = [

        (
            "S32 vs no S32",
            df[has32],
            df[~has32]
        ),

        (
            "Within S32: neither S33/S34 vs both",
            df[has32 & ~has33 & ~has34],
            df[has32 & has33 & has34]
        ),

        (
            "Within S32: S33 absent vs present",
            s32[~s32["has_S33"]],
            s32[s32["has_S33"]]
        ),

        (
            "Within S32: S34 absent vs present",
            s32[~s32["has_S34"]],
            s32[s32["has_S34"]]
        ),

        (
            "Within S32: 12 stations vs other counts",
            s32[s32["station_count"] == 12],
            s32[s32["station_count"] != 12]
        ),

        (
            "Within S32: END vs continuing",
            s32[s32["next_S32"] == "END"],
            s32[s32["next_S32"] != "END"]
        ),

        (
            "P0432 vs other S32 products",
            df[df["P0432"]],
            df[has32 & ~df["P0432"]]
        ),

        (
            "P2845 vs other S32 products",
            df[df["P2845"]],
            df[has32 & ~df["P2845"]]
        )
    ]

    rows = []

    for name, a, b in tests:

        result = compare_groups(name, a, b)

        if result is not None:
            rows.append(result)

    result = pd.DataFrame(rows)

    if not result.empty:

        result["fisher_p_holm"] = multipletests(
            result["fisher_p"],
            method="holm"
        )[1]

        result["significant_005"] = (
            result["fisher_p_holm"] < 0.05
        )

    save_table(result, "02_statistical_tests")

    return result


# ============================================================
# 8. INTERACTION WITH STATION COUNT
# ============================================================

def analyze_station_count(df, baseline):

    result = group_risk(
        df,
        ["station_count", "has_S32"],
        baseline
    )

    save_table(result, "03_station_count_interaction")

    plot = result[result["products"] >= 100]

    plt.figure(figsize=(13, 6))

    sns.barplot(
        data=plot,
        x="station_count",
        y="rate_pct",
        hue="has_S32"
    )

    plt.axhline(
        baseline * 100,
        color="black",
        linestyle="--"
    )

    plt.xlabel("Number of observed stations")
    plt.ylabel("Defect rate (%)")
    plt.title("Interaction between station count and S32")

    save_figure("03_station_count_interaction")

    df["S32_count12"] = (
        df["has_S32"]
        & (df["station_count"] == 12)
    )

    focus = df[
        df["has_S32"]
        & (df["station_count"] == 12)
    ]

    result12 = group_risk(
        focus,
        "S32_S33_S34",
        baseline
    )

    save_table(result12, "04_s32_group12_combinations")

    risk_plot(
        result12,
        "S32_S33_S34",
        "S32 combinations among 12-station products",
        "04_s32_group12_risk",
        baseline,
        min_support=10
    )


# ============================================================
# 9. EXACT HIGH-RISK PATTERNS
# ============================================================

def analyze_patterns(df, baseline):

    rows = []

    for pattern, required in PATTERNS.items():

        group = df[df[pattern]]

        stats = risk_stats(
            len(group),
            group["Response"].sum(),
            baseline
        )

        rows.append({
            "pattern": pattern,
            "stations": ";".join(
                sorted(required, key=station_key)
            ),
            "station_count": len(required),
            "defect_capture_pct": (
                group["Response"].sum()
                / df["Response"].sum() * 100
            ),
            **stats
        })

    result = pd.DataFrame(rows)

    save_table(result, "05_exact_pattern_risk")

    risk_plot(
        result,
        "pattern",
        "Exact high-risk station patterns",
        "05_exact_pattern_risk",
        baseline,
        min_support=1
    )

    combined = df[df["P0432"] | df["P2845"]]

    combined_stats = risk_stats(
        len(combined),
        combined["Response"].sum(),
        baseline
    )

    combined_stats["defect_capture_pct"] = (
        combined["Response"].sum()
        / df["Response"].sum() * 100
    )

    save_table(
        pd.DataFrame([combined_stats]),
        "06_combined_pattern_risk"
    )

    return result


# ============================================================
# 10. S32 NEIGHBOR ANALYSIS
# ============================================================

def analyze_neighbors(df, baseline):

    focus = df[df["has_S32"]].copy()

    focus_baseline = focus["Response"].mean()

    previous = group_risk(
        focus,
        "previous_S32",
        baseline
    )

    following = group_risk(
        focus,
        "next_S32",
        baseline
    )

    for result in [previous, following]:

        result["lift_within_S32"] = (
            result["rate_pct"]
            / (focus_baseline * 100)
        )

    save_table(previous, "07_previous_S32_risk")
    save_table(following, "08_next_S32_risk")

    risk_plot(
        previous,
        "previous_S32",
        "Risk by previous timestamp group of S32",
        "06_previous_S32_wilson",
        focus_baseline
    )

    risk_plot(
        following,
        "next_S32",
        "Risk by next timestamp group of S32",
        "07_next_S32_wilson",
        focus_baseline
    )

    joint = group_risk(
        focus,
        ["previous_S32", "next_S32"],
        baseline
    )

    joint["branch"] = (
        joint["previous_S32"]
        + " > S32 > "
        + joint["next_S32"]
    )

    joint["lift_within_S32"] = (
        joint["rate_pct"]
        / (focus_baseline * 100)
    )

    save_table(joint, "09_joint_S32_branch_risk")

    risk_plot(
        joint,
        "branch",
        "High-risk branches through S32",
        "08_joint_S32_branch_risk",
        focus_baseline
    )

    # Heatmap: previous group vs next group
    supported = joint[joint["products"] >= 100]

    if not supported.empty:

        matrix = supported.pivot(
            index="previous_S32",
            columns="next_S32",
            values="rate_pct"
        )

        plt.figure(figsize=(17, 7))

        sns.heatmap(
            matrix,
            cmap="Reds",
            annot=True,
            fmt=".1f",
            mask=matrix.isna(),
            cbar_kws={"label": "Defect rate (%)"}
        )

        plt.title("S32 branch risk heatmap (n >= 100)")

        save_figure("09_S32_branch_heatmap")

    return focus, joint


# ============================================================
# 11. LAST GROUP RISK
# ============================================================

def analyze_last_groups(df, baseline):

    result = group_risk(
        df,
        "last_group",
        baseline
    )

    save_table(result, "10_last_group_wilson")

    risk_plot(
        result,
        "last_group",
        "Last timestamp group risk with Wilson CI",
        "10_last_group_wilson",
        baseline
    )

    focus = df[df["has_S32"]].copy()

    result = group_risk(
        focus,
        ["S32_position", "has_S33", "has_S34"],
        baseline
    )

    result["group"] = (
        result["S32_position"].astype(str)
        + " | S33="
        + result["has_S33"].astype(int).astype(str)
        + " | S34="
        + result["has_S34"].astype(int).astype(str)
    )

    save_table(result, "11_s32_position_interaction")

    risk_plot(
        result,
        "group",
        "S32 position and S33/S34 interaction",
        "11_s32_position_interaction",
        baseline,
        min_support=30
    )


# ============================================================
# 12. TEMPORAL STABILITY
# ============================================================

def analyze_temporal(df, baseline):

    data = df[
        df["timestamp_start"].notna()
    ].copy()

    if data.empty:
        log("[SKIP] No valid start timestamps")
        return

    bins, edges = pd.qcut(
        data["timestamp_start"],
        q=10,
        labels=False,
        duplicates="drop",
        retbins=True
    )

    data["time_bin"] = bins

    save_table(
        pd.DataFrame({
            "time_bin": range(len(edges) - 1),
            "start": edges[:-1],
            "end": edges[1:]
        }),
        "12_temporal_bin_edges"
    )

    conditions = {
        "Baseline": np.ones(len(data), dtype=bool),

        "S32": data["has_S32"],

        "S32_no_S33_S34": (
            data["has_S32"]
            & ~data["has_S33"]
            & ~data["has_S34"]
        ),

        "S32_with_S33_S34": (
            data["has_S32"]
            & data["has_S33"]
            & data["has_S34"]
        ),

        "S32_count12": data["S32_count12"],

        "P0432": data["P0432"],

        "P2845": data["P2845"]
    }

    rows = []

    for name, mask in conditions.items():

        for time_bin in sorted(data["time_bin"].dropna().unique()):

            group = data[
                mask
                & (data["time_bin"] == time_bin)
            ]

            rows.append({
                "group": name,
                "time_bin": int(time_bin),
                **risk_stats(
                    len(group),
                    group["Response"].sum(),
                    baseline
                )
            })

    result = pd.DataFrame(rows)

    save_table(result, "13_temporal_stability")

    plt.figure(figsize=(14, 7))

    for name, group in result.groupby("group"):

        group = group.sort_values("time_bin")

        rates = group["rate_pct"].where(
            group["products"] >= 30
        )

        plt.plot(
            group["time_bin"],
            rates,
            marker="o",
            label=name
        )

    plt.xlabel("Chronological quantile bin")
    plt.ylabel("Defect rate (%)")
    plt.title("Temporal stability of high-risk groups")
    plt.legend()

    save_figure("12_temporal_stability")

    support = result.pivot(
        index="group",
        columns="time_bin",
        values="products"
    )

    plt.figure(figsize=(13, 6))

    sns.heatmap(
        np.log1p(support),
        annot=support,
        fmt=".0f",
        cmap="Blues",
        cbar_kws={"label": "log(1 + products)"}
    )

    plt.title("Temporal support of risk groups")

    save_figure("13_temporal_support")


# ============================================================
# 13. GAP AND OVERLAP ANALYSIS
# ============================================================

def analyze_gaps(gaps, hist):

    if gaps.empty:
        log("[SKIP] No valid singleton transitions")
        return

    save_table(gaps, "14_transition_gap_statistics")
    save_table(hist, "15_full_gap_histogram")

    supported = gaps[gaps["count"] >= 100].copy()

    overlap = supported[
        supported["negative_count"] > 0
    ].nlargest(20, "overlap_pct")

    plt.figure(figsize=(12, 7))

    if overlap.empty:

        plt.text(
            0.5, 0.5,
            "No negative gaps among supported\n"
            "unambiguous singleton transitions",
            ha="center",
            va="center",
            fontsize=14,
            transform=plt.gca().transAxes
        )

        plt.axis("off")

    else:

        overlap = overlap.sort_values("overlap_pct")

        plt.barh(
            overlap["transition"],
            overlap["overlap_pct"],
            color="#d9534f"
        )

        plt.xlabel("Negative gap (%)")

    plt.title("Timestamp overlap audit")

    save_figure("14_overlap_audit")

    top = supported.nlargest(
        20, "mean_gap"
    ).sort_values("mean_gap")

    if not top.empty:

        plt.figure(figsize=(12, 8))

        plt.barh(
            top["transition"],
            top["mean_gap"],
            color="#4682b4"
        )

        plt.xlabel("Mean gap (original timestamp units)")
        plt.title("Transitions with largest mean timestamp gaps")

        save_figure("15_largest_mean_gaps")

    # Histogram aggregated across all valid transitions
    plot = hist.copy()

    labels = [
        f"{a:.3g} to {b:.3g}"
        for a, b in zip(plot["left"], plot["right"])
    ]

    plt.figure(figsize=(17, 6))

    plt.bar(
        np.arange(len(plot)),
        plot["count"],
        color="#4682b4"
    )

    ticks = np.arange(0, len(plot), 8)

    plt.xticks(
        ticks,
        [labels[i] for i in ticks],
        rotation=45,
        ha="right"
    )

    plt.yscale("symlog", linthresh=1)
    plt.ylabel("Transition count (symlog)")
    plt.xlabel("Timestamp gap bins")
    plt.title("Full-dataset timestamp gap distribution")

    save_figure("16_full_gap_distribution")

    total = int(gaps["count"].sum())

    summary = pd.DataFrame([{
        "total_valid_transitions": total,
        "negative_gaps": int(gaps["negative_count"].sum()),
        "zero_gaps": int(gaps["zero_count"].sum()),
        "positive_gaps": int(gaps["positive_count"].sum()),
        "overlap_pct": (
            gaps["negative_count"].sum() / total * 100
        ),
        "mean_gap": np.average(
            gaps["mean_gap"],
            weights=gaps["count"]
        ),
        "min_gap": gaps["min_gap"].min(),
        "max_gap": gaps["max_gap"].max()
    }])

    save_table(summary, "16_gap_summary")


# ============================================================
# 14. SANKEY DIAGRAM
# ============================================================

def create_sankey(focus):

    try:
        import plotly.graph_objects as go

    except ImportError:

        log("[SKIP] Install plotly to generate Sankey")
        return

    if focus.empty:
        return

    data = focus.copy()

    previous_top = set(
        data["previous_S32"]
        .value_counts()
        .head(10)
        .index
    )

    next_top = set(
        data["next_S32"]
        .value_counts()
        .head(15)
        .index
    )

    data["previous_plot"] = data["previous_S32"].where(
        data["previous_S32"].isin(previous_top),
        "OTHER_PREVIOUS"
    )

    data["next_plot"] = data["next_S32"].where(
        data["next_S32"].isin(next_top),
        "OTHER_NEXT"
    )

    previous = (
        data.groupby("previous_plot")["Response"]
        .agg(products="size", defects="sum")
        .reset_index()
    )

    following = (
        data.groupby("next_plot")["Response"]
        .agg(products="size", defects="sum")
        .reset_index()
    )

    nodes = (
        ["PRE: " + x for x in previous["previous_plot"]]
        + ["S32"]
        + ["NEXT: " + x for x in following["next_plot"]]
    )

    node_map = {
        node: i for i, node in enumerate(nodes)
    }

    source = []
    target = []
    values = []
    colors = []
    hover = []

    for row in previous.itertuples():

        rate = row.defects / row.products * 100

        source.append(node_map["PRE: " + row.previous_plot])
        target.append(node_map["S32"])
        values.append(row.products)
        colors.append("rgba(70,130,180,0.35)")
        hover.append(f"Defect rate: {rate:.3f}%")

    for row in following.itertuples():

        rate = row.defects / row.products * 100

        source.append(node_map["S32"])
        target.append(node_map["NEXT: " + row.next_plot])
        values.append(row.products)

        colors.append(
            "rgba(220,60,60,0.55)"
            if rate >= 8 else
            "rgba(50,160,110,0.40)"
            if rate < 1 else
            "rgba(240,150,50,0.45)"
        )

        hover.append(f"Defect rate: {rate:.3f}%")

    fig = go.Figure(go.Sankey(
        arrangement="snap",

        node=dict(
            pad=15,
            thickness=18,
            label=nodes,
            color="#4682b4"
        ),

        link=dict(
            source=source,
            target=target,
            value=values,
            color=colors,
            customdata=hover,
            hovertemplate=(
                "%{source.label} → %{target.label}"
                "<br>Products: %{value:,}"
                "<br>%{customdata}<extra></extra>"
            )
        )
    ))

    fig.update_layout(
        title="Observed timestamp groups around S32",
        font_size=11,
        width=1500,
        height=900
    )

    html = FIGURES / "17_s32_sankey.html"

    fig.write_html(html)

    log(f"[HTML] {html.name}")

    try:

        fig.write_image(
            FIGURES / "17_s32_sankey.png",
            scale=2
        )

        log("[FIGURE] 17_s32_sankey.png")

    except Exception as exc:

        log(
            "[WARNING] Sankey PNG unavailable. "
            f"HTML is available. Reason: {exc}"
        )


# ============================================================
# 15. DATA LEAKAGE AUDIT
# ============================================================

def leakage_audit():

    rows = [

        (
            "has_S32",
            "CONDITIONAL",
            "Available after S32 has been observed"
        ),

        (
            "has_S33 / has_S34",
            "HIGH_RISK",
            "Absence may only be known at end of production"
        ),

        (
            "S32_without_S33_S34",
            "HIGH_RISK",
            "May encode downstream quality routing"
        ),

        (
            "previous_S32",
            "CONDITIONAL",
            "Available when S32 begins, subject to data latency"
        ),

        (
            "next_S32",
            "HIGH_RISK",
            "Requires information after S32"
        ),

        (
            "next_S32_END",
            "HIGH_RISK",
            "Requires knowing that no later group exists"
        ),

        (
            "last_group",
            "HIGH_RISK",
            "Requires full observed production history"
        ),

        (
            "station_count",
            "HIGH_RISK",
            "Full count is unknown during production"
        ),

        (
            "P0432 / P2845",
            "HIGH_RISK",
            "Exact pattern requires full station coverage"
        ),

        (
            "pattern_risk",
            "TARGET_ENCODING_RISK",
            "Must use chronological out-of-fold encoding"
        ),

        (
            "transition_gap",
            "CONDITIONAL",
            "Both timestamps must be available at cutoff"
        )
    ]

    result = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "risk_status",
            "reason"
        ]
    )

    result["certified_safe"] = False

    save_table(result, "17_leakage_audit")

    log(
        "[WARNING] Leakage cannot be certified without "
        "a defined prediction cutoff and label availability time."
    )


# ============================================================
# 16. REPORT
# ============================================================

def write_report(df, combinations_df, tests, patterns):

    lines = [
        "# Station Production Flow Extra",
        "",
        f"- Products: {len(df):,}",
        f"- Defects: {df['Response'].sum():,}",
        f"- Baseline: {df['Response'].mean() * 100:.4f}%",
        "",
        "## Station combinations",
        ""
    ]

    for row in combinations_df.itertuples():

        lines.append(
            f"- {row.S32_S33_S34}: "
            f"n={row.products:,}, "
            f"defects={row.defects:,}, "
            f"rate={row.rate_pct:.4f}%, "
            f"lift={row.lift:.2f}"
        )

    lines += [
        "",
        "## Exact patterns",
        ""
    ]

    for row in patterns.itertuples():

        lines.append(
            f"- {row.pattern}: "
            f"n={row.products:,}, "
            f"defects={row.defects:,}, "
            f"rate={row.rate_pct:.4f}%"
        )

    lines += [
        "",
        "## Statistical tests",
        ""
    ]

    for row in tests.itertuples():

        lines.append(
            f"- {row.comparison}: "
            f"RR={row.relative_risk:.4g}, "
            f"OR={row.odds_ratio:.4g}, "
            f"Holm p={row.fisher_p_holm:.4g}"
        )

    lines += [
        "",
        "## Limitations",
        "",
        "- Associations do not establish causation.",
        "- Response is a product-level label.",
        "- Equal timestamps do not prove physical concurrency.",
        "- Gap analysis covers unambiguous singleton transitions.",
        "- Timestamp units are not assumed to be seconds.",
        "- Temporal dependence may affect statistical inference.",
        "- Exploratory tests require independent validation.",
        "- Data leakage has not been certified.",
        "- Full-route features may be unavailable at prediction time."
    ]

    path = OUTPUT / "station_flow_extra_report.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    log(f"[REPORT] {path.name}")


# ============================================================
# 17. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--timestamps",
        type=Path,
        default=TIMESTAMP_FILE
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--rebuild",
        action="store_true"
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")

    log("=" * 70)
    log("BOSCH STATION PRODUCTION FLOW EXTRA")
    log("=" * 70)

    if not args.timestamps.exists():
        raise FileNotFoundError(args.timestamps)

    labels = load_labels()

    baseline = labels["Response"].mean()

    log(f"Products: {len(labels):,}")
    log(f"Defects: {labels['Response'].sum():,}")
    log(f"Baseline: {baseline * 100:.4f}%")

    feature_cache = OUTPUT / "flow_extra_per_product.parquet"

    gap_cache = OUTPUT / "gap_statistics_cache.parquet"

    hist_cache = OUTPUT / "gap_histogram_cache.parquet"

    manifest = OUTPUT / "cache_source.txt"

    source_stat = args.timestamps.stat()

    signature = (
        f"{args.timestamps.resolve()}\n"
        f"{source_stat.st_size}\n"
        f"{source_stat.st_mtime_ns}\n"
        "schema_version=1"
    )

    cache_valid = (
        feature_cache.exists()
        and gap_cache.exists()
        and hist_cache.exists()
        and manifest.exists()
        and manifest.read_text(encoding="utf-8") == signature
        and not args.rebuild
    )

    if cache_valid:

        log("[1/12] Loading existing flow-extra cache")

        df = pd.read_parquet(feature_cache)
        gaps = pd.read_parquet(gap_cache)
        hist = pd.read_parquet(hist_cache)

        expected = labels.set_index("Id")["Response"].reindex(df["Id"])

        if (
            len(df) != len(labels)
            or df["Id"].duplicated().any()
            or expected.isna().any()
            or not np.array_equal(
                expected.to_numpy(),
                df["Response"].to_numpy()
            )
        ):
            raise ValueError(
                "Cached labels mismatch. Run with --rebuild"
            )

    else:

        log("[1/12] Building flow-extra cache")

        df, gaps, hist = build_flow_features(
            args.timestamps,
            labels,
            args.batch_size
        )

        df.to_parquet(feature_cache, index=False)
        gaps.to_parquet(gap_cache, index=False)
        hist.to_parquet(hist_cache, index=False)

        manifest.write_text(
            signature,
            encoding="utf-8"
        )

    log("[2/12] S32/S33/S34 combinations")

    combinations_df = analyze_combinations(df, baseline)

    log("[3/12] Statistical hypothesis tests")

    tests = analyze_statistics(df)

    log("[4/12] Station count interaction")

    analyze_station_count(df, baseline)

    log("[5/12] Exact high-risk patterns")

    patterns = analyze_patterns(df, baseline)

    log("[6/12] S32 neighbor analysis")

    focus, joint = analyze_neighbors(df, baseline)

    log("[7/12] Last timestamp group analysis")

    analyze_last_groups(df, baseline)

    log("[8/12] Temporal stability")

    analyze_temporal(df, baseline)

    log("[9/12] Gap and overlap audit")

    analyze_gaps(gaps, hist)

    log("[10/12] Sankey diagram")

    create_sankey(focus)

    log("[11/12] Data leakage audit")

    leakage_audit()

    log("[12/12] Writing final report")

    write_report(
        df,
        combinations_df,
        tests,
        patterns
    )

    log("=" * 70)
    log("STATION FLOW EXTRA COMPLETED")
    log("=" * 70)

    log(f"Output: {OUTPUT}")

    log(
        f"CSV files: "
        f"{len(list(OUTPUT.glob('*.csv')))}"
    )

    log(
        f"PNG figures: "
        f"{len(list(FIGURES.glob('*.png')))}"
    )


if __name__ == "__main__":
    main()
