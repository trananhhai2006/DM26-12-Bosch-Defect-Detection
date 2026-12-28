
# ============================================================
# DM26-12-BOSCH-V3
# STATION PRODUCTION FLOW ANALYSIS
# Phan tich luong san xuat giua 52 tram
# ============================================================

import argparse
import re
import time
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "results" / "data_understanding"

STATION_DIR = BASE / "station_analysis"

OUTPUT = BASE / "station_production_flow"

FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

PRODUCT_FILE = STATION_DIR / "station_per_product.parquet"

DATE_FILE = (
    STATION_DIR
    / "cache"
    / "station_date_features.parquet"
)

TARGET = "Response"
ID = "Id"

FOCUS = "L3_S32"

STATION_RE = re.compile(r"L\d+_S\d+")

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "font.size": 10
})


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--products",
        type=Path,
        default=PRODUCT_FILE
    )

    parser.add_argument(
        "--date",
        type=Path,
        default=DATE_FILE
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=10000
    )

    parser.add_argument(
        "--min-support",
        type=int,
        default=100
    )

    parser.add_argument(
        "--tie-tolerance",
        type=float,
        default=1e-9
    )

    parser.add_argument(
        "--cutoff-station",
        type=str,
        default=None
    )

    return parser.parse_args()


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def station_sort_key(station):
    numbers = re.findall(r"\d+", station)
    return tuple(map(int, numbers))


def save_csv(df, name):
    path = OUTPUT / name

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"[CSV] {path.name}")


def save_figure(name):
    plt.tight_layout()

    plt.savefig(
        FIGURES / name,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[FIGURE] {name}")


def wilson_interval(n, k, z=1.96):
    if n == 0:
        return np.nan, np.nan

    p = k / n

    denominator = 1 + z ** 2 / n

    center = (
        p + z ** 2 / (2 * n)
    ) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / n
            + z ** 2 / (4 * n ** 2)
        )
    ) / denominator

    return (
        max(0, center - margin) * 100,
        min(1, center + margin) * 100
    )


def risk_table(counter, defect_counter, key_name, baseline):
    records = []

    for key, n in counter.items():
        k = defect_counter.get(key, 0)

        rate = k / n if n else np.nan

        low, high = wilson_interval(n, k)

        records.append({
            key_name: key,
            "products": n,
            "defects": k,
            "non_defects": n - k,
            "defect_rate_pct": rate * 100,
            "lift": rate / baseline if baseline else np.nan,
            "ci_low_pct": low,
            "ci_high_pct": high
        })

    columns = [
        key_name,
        "products",
        "defects",
        "non_defects",
        "defect_rate_pct",
        "lift",
        "ci_low_pct",
        "ci_high_pct"
    ]

    return pd.DataFrame(records, columns=columns)


def horizontal_plot(
    df,
    label,
    value,
    title,
    xlabel,
    filename,
    top=20
):
    if df.empty:
        print(f"[SKIP] {filename}: no data")
        return

    data = (
        df.sort_values(value, ascending=False)
        .head(top)
        .sort_values(value)
    )

    plt.figure(figsize=(13, max(5, len(data) * 0.36)))

    plt.barh(
        data[label].astype(str),
        data[value],
        color="steelblue"
    )

    plt.title(title)
    plt.xlabel(xlabel)

    save_figure(filename)


def heatmap(matrix, title, filename, cmap="Blues"):
    plt.figure(figsize=(18, 15))

    sns.heatmap(
        matrix,
        cmap=cmap,
        xticklabels=True,
        yticklabels=True
    )

    plt.title(title)
    plt.xlabel("Next station")
    plt.ylabel("Previous station")

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    save_figure(filename)


# ============================================================
# 3. DETECT TIMESTAMP COLUMNS
# ============================================================

def detect_timestamp_columns(columns):
    first_cols = {}
    last_cols = {}

    first_names = {
        "first", "min", "start",
        "first_time", "start_time",
        "time_min", "date_min",
        "timestamp_min", "timestamp_start",
        "first_timestamp", "date_first",
        "tmin", "min_time", "min_date"
    }

    last_names = {
        "last", "max", "end",
        "last_time", "end_time",
        "time_max", "date_max",
        "timestamp_max", "timestamp_end",
        "last_timestamp", "date_last",
        "tmax", "max_time", "max_date"
    }

    for column in columns:
        match = STATION_RE.search(column)

        if not match:
            continue

        station = match.group()

        suffix = (
            column[match.end():]
            .strip("_")
            .lower()
        )

        prefix = (
            column[:match.start()]
            .strip("_")
            .lower()
        )

        if suffix in first_names or prefix in first_names:
            first_cols[station] = column

        elif suffix in last_names or prefix in last_names:
            last_cols[station] = column

    return first_cols, last_cols


# ============================================================
# 4. MAIN PROGRAM
# ============================================================

def main():
    args = parse_args()

    start_time = time.perf_counter()

    print("=" * 70)
    print("BOSCH STATION PRODUCTION FLOW")
    print("=" * 70)

    if args.chunksize <= 0:
        raise ValueError("chunksize must be positive")

    if args.tie_tolerance < 0:
        raise ValueError("tie tolerance must be non-negative")

    if not args.products.exists():
        raise FileNotFoundError(args.products)

    if not args.date.exists():
        raise FileNotFoundError(args.date)

    # --------------------------------------------------------
    # Read product labels
    # --------------------------------------------------------

    products = pd.read_parquet(
        args.products,
        columns=[ID, TARGET]
    )

    if products[ID].duplicated().any():
        raise ValueError("Duplicate Id in product cache")

    if not products[TARGET].isin([0, 1]).all():
        raise ValueError("Response must contain only 0 and 1")

    labels = products.set_index(ID)[TARGET]

    total_products = len(products)
    total_defects = int(products[TARGET].sum())

    baseline = total_defects / total_products

    print(f"Products: {total_products:,}")
    print(f"Defects: {total_defects:,}")
    print(f"Baseline: {baseline * 100:.4f}%")

    # --------------------------------------------------------
    # Read timestamp schema
    # --------------------------------------------------------

    parquet = pq.ParquetFile(args.date)

    schema = parquet.schema_arrow.names

    first_cols, last_cols = detect_timestamp_columns(schema)

    stations = sorted(
        first_cols.keys(),
        key=station_sort_key
    )

    if len(stations) != 52:
        print("\nAvailable parquet columns:")

        print(schema)

        raise ValueError(
            f"Detected {len(stations)} first timestamp columns. "
            "Expected 52. Check timestamp column naming."
        )

    if ID not in schema:
        raise ValueError("Id not found in timestamp cache")

    station_index = {
        station: i
        for i, station in enumerate(stations)
    }

    n_stations = len(stations)

    print(f"Detected stations: {n_stations}")
    print(f"Stations with last timestamp: {len(last_cols)}")

    if FOCUS not in station_index:
        raise ValueError(f"{FOCUS} not found")

    if args.cutoff_station:
        if args.cutoff_station not in station_index:
            raise ValueError("Invalid cutoff station")

    # --------------------------------------------------------
    # Accumulators
    # --------------------------------------------------------

    transitions = np.zeros(
        (n_stations, n_stations),
        dtype=np.int64
    )

    transition_defects = np.zeros_like(transitions)

    precedence = np.zeros_like(transitions)

    tied_pairs = np.zeros_like(transitions)

    gap_count = np.zeros_like(transitions)

    gap_sum = np.zeros(
        (n_stations, n_stations),
        dtype=np.float64
    )

    overlap_count = np.zeros_like(transitions)

    routes = Counter()
    route_defects = Counter()

    first_stations = Counter()
    first_defects = Counter()

    last_stations = Counter()
    last_defects = Counter()

    s32_previous = Counter()
    s32_previous_defects = Counter()

    s32_next = Counter()
    s32_next_defects = Counter()

    s32_position = Counter()
    s32_position_defects = Counter()

    tie_groups = Counter()
    tie_groups_defects = Counter()

    station_counts = Counter()
    station_counts_defects = Counter()

    cutoff_counts = Counter()

    gap_samples = []

    seen_ids = set()

    no_timestamp = 0
    no_timestamp_defects = 0

    processed = 0

    observed_defects = 0

    # --------------------------------------------------------
    # Required parquet columns
    # --------------------------------------------------------

    read_columns = [ID]

    read_columns += [
        first_cols[s]
        for s in stations
    ]

    read_columns += [
        last_cols[s]
        for s in stations
        if s in last_cols
    ]

    read_columns = list(dict.fromkeys(read_columns))

    total_rows = parquet.metadata.num_rows

    # ========================================================
    # 5. CHUNK PROCESSING
    # ========================================================

    print("\nAnalyzing station timestamps...")

    progress = tqdm(
        total=total_rows,
        desc="Station flow",
        unit="products",
        dynamic_ncols=True
    )

    for batch in parquet.iter_batches(
        batch_size=args.chunksize,
        columns=read_columns
    ):
        chunk = batch.to_pandas()

        ids = chunk[ID]

        if ids.duplicated().any():
            raise ValueError("Duplicate Id inside chunk")

        current_ids = set(ids.tolist())

        if seen_ids.intersection(current_ids):
            raise ValueError("Duplicate Id across chunks")

        seen_ids.update(current_ids)

        y_series = ids.map(labels)

        if y_series.isna().any():
            raise ValueError(
                "Timestamp cache contains unmatched Id"
            )

        y = y_series.to_numpy(dtype=np.int8)

        first = chunk[
            [first_cols[s] for s in stations]
        ].to_numpy(dtype=np.float64)

        last = np.full_like(first, np.nan)

        for j, station in enumerate(stations):
            if station in last_cols:
                last[:, j] = pd.to_numeric(
                    chunk[last_cols[station]],
                    errors="coerce"
                ).to_numpy(dtype=np.float64)

        invalid = (
            np.isfinite(first)
            & np.isfinite(last)
            & (last < first - args.tie_tolerance)
        )

        if invalid.any():
            raise ValueError(
                "Found station last timestamp before first"
            )

        # ----------------------------------------------------
        # Process each product
        # ----------------------------------------------------

        for i in range(len(chunk)):
            response = int(y[i])

            observed_defects += response

            observed = np.flatnonzero(
                np.isfinite(first[i])
            )

            count = len(observed)

            station_counts[count] += 1
            station_counts_defects[count] += response

            if count == 0:
                no_timestamp += 1
                no_timestamp_defects += response
                continue

            # Sort stations by first observed timestamp.
            order = observed[
                np.argsort(
                    first[i, observed],
                    kind="stable"
                )
            ]

            # Group simultaneous timestamps.
            # Never invent an order inside a tied group.
            groups = []

            for station_id in order:
                station_id = int(station_id)

                if not groups:
                    groups.append([station_id])
                    continue

                anchor = groups[-1][0]

                delta = (
                    first[i, station_id]
                    - first[i, anchor]
                )

                if delta <= args.tie_tolerance:
                    groups[-1].append(station_id)
                else:
                    groups.append([station_id])

            groups = [
                sorted(group)
                for group in groups
            ]

            group_names = [
                "+".join(stations[j] for j in group)
                for group in groups
            ]

            route = " > ".join(group_names)

            routes[route] += 1
            route_defects[route] += response

            first_group = group_names[0]
            last_group = group_names[-1]

            first_stations[first_group] += 1
            first_defects[first_group] += response

            last_stations[last_group] += 1
            last_defects[last_group] += response

            # ------------------------------------------------
            # Timestamp ties
            # ------------------------------------------------

            number_ties = sum(
                len(group) > 1
                for group in groups
            )

            tie_groups[number_ties] += 1
            tie_groups_defects[number_ties] += response

            for group in groups:
                if len(group) > 1:
                    ix = np.ix_(group, group)

                    tied_pairs[ix] += 1

                    for j in group:
                        tied_pairs[j, j] -= 1

            # ------------------------------------------------
            # Pairwise precedence:
            # A observed before B, not necessarily adjacent.
            # ------------------------------------------------

            for g in range(len(groups) - 1):
                earlier = groups[g]

                later = [
                    j
                    for group in groups[g + 1:]
                    for j in group
                ]

                precedence[
                    np.ix_(earlier, later)
                ] += 1

            # ------------------------------------------------
            # Adjacent timestamp-group transitions
            #
            # For the station-to-station matrix, use only
            # unambiguous singleton -> singleton transitions.
            # ------------------------------------------------

            for g in range(len(groups) - 1):
                left = groups[g]
                right = groups[g + 1]

                if len(left) != 1 or len(right) != 1:
                    continue

                a = left[0]
                b = right[0]

                transitions[a, b] += 1
                transition_defects[a, b] += response

                first_gap = (
                    first[i, b] - first[i, a]
                )

                # B first timestamp minus A last timestamp.
                # Negative value indicates overlapping spans.
                if np.isfinite(last[i, a]):
                    gap = first[i, b] - last[i, a]

                    gap_count[a, b] += 1
                    gap_sum[a, b] += gap

                    if gap < -args.tie_tolerance:
                        overlap_count[a, b] += 1

                    # Bounded diagnostic sample.
                    if len(gap_samples) < 200000:
                        gap_samples.append(
                            (gap, response, first_gap)
                        )

            # ------------------------------------------------
            # S32 position and neighbors
            # ------------------------------------------------

            focus_id = station_index[FOCUS]

            if focus_id in observed:
                for g, group in enumerate(groups):
                    if focus_id not in group:
                        continue

                    if len(groups) == 1:
                        position = "Only timestamp group"

                    elif g == 0:
                        position = "First group"

                    elif g == len(groups) - 1:
                        position = "Last group"

                    else:
                        position = "Middle group"

                    s32_position[position] += 1
                    s32_position_defects[position] += response

                    previous = (
                        group_names[g - 1]
                        if g > 0
                        else "START"
                    )

                    following = (
                        group_names[g + 1]
                        if g < len(groups) - 1
                        else "END"
                    )

                    s32_previous[previous] += 1
                    s32_previous_defects[previous] += response

                    s32_next[following] += 1
                    s32_next_defects[following] += response

                    break

            # ------------------------------------------------
            # Optional prediction cutoff audit
            #
            # Cutoff = first observed timestamp at the
            # user-selected station.
            # ------------------------------------------------

            if args.cutoff_station:
                cutoff_id = station_index[
                    args.cutoff_station
                ]

                cutoff = first[i, cutoff_id]

                if not np.isfinite(cutoff):
                    cutoff_counts["missing_cutoff"] += 1

                else:
                    cutoff_counts["valid_cutoff"] += 1

                    for j in observed:
                        station = stations[j]

                        t = first[i, j]

                        if t > cutoff + args.tie_tolerance:
                            status = "after_cutoff"

                        elif t < cutoff - args.tie_tolerance:
                            status = "before_cutoff"

                        else:
                            status = "at_cutoff"

                        cutoff_counts[
                            (station, status)
                        ] += 1

                        if (
                            np.isfinite(last[i, j])
                            and last[i, j] >
                            cutoff + args.tie_tolerance
                        ):
                            cutoff_counts[
                                (station, "last_after_cutoff")
                            ] += 1

        processed += len(chunk)

        progress.update(len(chunk))

    progress.close()

    # ========================================================
    # 6. VALIDATE INPUT ALIGNMENT
    # ========================================================

    if processed != total_products:
        raise ValueError(
            f"Product count mismatch: "
            f"{processed} vs {total_products}"
        )

    if observed_defects != total_defects:
        raise ValueError("Defect count mismatch")

    if sum(routes.values()) + no_timestamp != processed:
        raise ValueError("Route count mismatch")

    print("\nInput validation: PASS")

    # ========================================================
    # 7. TRANSITION MATRICES
    # ========================================================

    transition_df = pd.DataFrame(
        transitions,
        index=stations,
        columns=stations
    )

    transition_df.index.name = "from_station"

    transition_df.to_csv(
        OUTPUT / "01_transition_counts.csv"
    )

    row_total = transitions.sum(
        axis=1,
        keepdims=True
    )

    probability = np.divide(
        transitions,
        row_total,
        out=np.zeros_like(
            transitions,
            dtype=float
        ),
        where=row_total > 0
    )

    probability_df = pd.DataFrame(
        probability * 100,
        index=stations,
        columns=stations
    )

    probability_df.index.name = "from_station"

    probability_df.to_csv(
        OUTPUT / "02_transition_probability.csv"
    )

    transition_risk = np.divide(
        transition_defects,
        transitions,
        out=np.full(
            transitions.shape,
            np.nan,
            dtype=float
        ),
        where=transitions >= args.min_support
    ) * 100

    risk_df = pd.DataFrame(
        transition_risk,
        index=stations,
        columns=stations
    )

    risk_df.index.name = "from_station"

    risk_df.to_csv(
        OUTPUT / "03_transition_defect_rate.csv"
    )

    precedence_df = pd.DataFrame(
        precedence,
        index=stations,
        columns=stations
    )

    precedence_df.index.name = "earlier_station"

    precedence_df.to_csv(
        OUTPUT / "04_station_precedence.csv"
    )

    tied_df = pd.DataFrame(
        tied_pairs,
        index=stations,
        columns=stations
    )

    tied_df.index.name = "station"

    tied_df.to_csv(
        OUTPUT / "05_station_timestamp_ties.csv"
    )

    # ========================================================
    # 8. TRANSITION SUMMARY
    # ========================================================

    records = []

    for i, a in enumerate(stations):
        for j, b in enumerate(stations):
            n = int(transitions[i, j])

            if n == 0:
                continue

            k = int(transition_defects[i, j])

            low, high = wilson_interval(n, k)

            records.append({
                "from_station": a,
                "to_station": b,
                "transition": f"{a} > {b}",
                "products": n,
                "defects": k,
                "non_defects": n - k,
                "defect_rate_pct": k / n * 100,
                "lift": (k / n) / baseline,
                "probability_pct": probability[i, j] * 100,
                "ci_low_pct": low,
                "ci_high_pct": high,
                "gap_observations": gap_count[i, j],
                "mean_gap": (
                    gap_sum[i, j] / gap_count[i, j]
                    if gap_count[i, j]
                    else np.nan
                ),
                "overlap_count": overlap_count[i, j],
                "overlap_pct": (
                    overlap_count[i, j]
                    / gap_count[i, j] * 100
                    if gap_count[i, j]
                    else np.nan
                )
            })

    edge_df = pd.DataFrame(records)

    if edge_df.empty:
        raise ValueError(
            "No unambiguous station transitions found"
        )

    save_csv(
        edge_df,
        "06_transition_summary.csv"
    )

    # ========================================================
    # 9. ROUTE ANALYSIS
    # ========================================================

    route_df = risk_table(
        routes,
        route_defects,
        "route",
        baseline
    )

    route_df["coverage_pct"] = (
        route_df["products"]
        / total_products * 100
    )

    route_df["defect_coverage_pct"] = (
        route_df["defects"]
        / total_defects * 100
    )

    route_df["timestamp_groups"] = (
        route_df["route"].str.count(" > ") + 1
    )

    route_df = route_df.sort_values(
        "products",
        ascending=False
    )

    save_csv(
        route_df,
        "07_station_routes.csv"
    )

    route_risk = route_df[
        route_df["products"] >= args.min_support
    ].sort_values(
        "defect_rate_pct",
        ascending=False
    )

    save_csv(
        route_risk,
        "08_high_risk_routes.csv"
    )

    # ========================================================
    # 10. FIRST AND LAST STATIONS
    # ========================================================

    first_df = risk_table(
        first_stations,
        first_defects,
        "station_group",
        baseline
    )

    last_df = risk_table(
        last_stations,
        last_defects,
        "station_group",
        baseline
    )

    save_csv(
        first_df,
        "09_first_station_groups.csv"
    )

    save_csv(
        last_df,
        "10_last_station_groups.csv"
    )

    # ========================================================
    # 11. S32 ANALYSIS
    # ========================================================

    s32_prev_df = risk_table(
        s32_previous,
        s32_previous_defects,
        "previous_group",
        baseline
    )

    s32_next_df = risk_table(
        s32_next,
        s32_next_defects,
        "next_group",
        baseline
    )

    s32_position_df = risk_table(
        s32_position,
        s32_position_defects,
        "position",
        baseline
    )

    save_csv(
        s32_prev_df,
        "11_s32_previous_stations.csv"
    )

    save_csv(
        s32_next_df,
        "12_s32_next_stations.csv"
    )

    save_csv(
        s32_position_df,
        "13_s32_position.csv"
    )

    # ========================================================
    # 12. TIMESTAMP TIES AND STATION COUNT
    # ========================================================

    tie_df = risk_table(
        tie_groups,
        tie_groups_defects,
        "number_of_tied_groups",
        baseline
    )

    save_csv(
        tie_df,
        "14_timestamp_tie_analysis.csv"
    )

    count_df = risk_table(
        station_counts,
        station_counts_defects,
        "station_count",
        baseline
    )

    save_csv(
        count_df,
        "15_station_count_analysis.csv"
    )

    # ========================================================
    # 13. GAP ANALYSIS
    # ========================================================

    gap_df = pd.DataFrame(
        gap_samples,
        columns=[
            "last_to_first_gap",
            "Response",
            "first_to_first_gap"
        ]
    )

    save_csv(
        gap_df,
        "16_transition_gap_diagnostic_sample.csv"
    )

    gap_summary = edge_df[[
        "from_station",
        "to_station",
        "products",
        "gap_observations",
        "mean_gap",
        "overlap_count",
        "overlap_pct"
    ]].copy()

    save_csv(
        gap_summary,
        "17_transition_gap_summary.csv"
    )

    # ========================================================
    # 14. LEAKAGE AUDIT
    # ========================================================

    leakage_records = []

    if args.cutoff_station:
        for station in stations:
            before = cutoff_counts.get(
                (station, "before_cutoff"), 0
            )

            at = cutoff_counts.get(
                (station, "at_cutoff"), 0
            )

            after = cutoff_counts.get(
                (station, "after_cutoff"), 0
            )

            last_after = cutoff_counts.get(
                (station, "last_after_cutoff"), 0
            )

            n = before + at + after

            leakage_records.append({
                "station": station,
                "cutoff_station": args.cutoff_station,
                "observed_products": n,
                "before_cutoff": before,
                "at_cutoff": at,
                "after_cutoff": after,
                "last_after_cutoff": last_after,
                "after_cutoff_pct": (
                    after / n * 100 if n else np.nan
                ),
                "status": (
                    "FUTURE_INFORMATION_RISK"
                    if after > 0 or last_after > 0
                    else "REQUIRES_PROCESS_VALIDATION"
                )
            })

    else:
        for station in stations:
            leakage_records.append({
                "station": station,
                "status": "NOT_CERTIFIED",
                "reason": (
                    "Prediction cutoff and operational "
                    "feature availability are not defined"
                )
            })

    save_csv(
        pd.DataFrame(leakage_records),
        "18_leakage_audit.csv"
    )

    # ========================================================
    # 15. VISUALIZATION
    # ========================================================

    print("\nGenerating figures...")

    # Figure 01: pairwise precedence

    heatmap(
        np.log1p(precedence_df),
        "Station precedence - log(1 + count)",
        "01_station_precedence.png"
    )

    # Figure 02: transition counts

    heatmap(
        np.log1p(transition_df),
        "Unambiguous adjacent station transitions",
        "02_transition_counts.png"
    )

    # Figure 03: transition probability

    heatmap(
        probability_df,
        "Conditional transition probability (%)",
        "03_transition_probability.png"
    )

    # Figure 04: transition defect rate

    heatmap(
        risk_df,
        f"Transition defect rate (%) - n >= {args.min_support}",
        "04_transition_defect_rate.png",
        cmap="Reds"
    )

    # Figure 05: transition time gaps

    gap_matrix = np.divide(
        gap_sum,
        gap_count,
        out=np.full(
            gap_sum.shape,
            np.nan,
            dtype=float
        ),
        where=gap_count >= args.min_support
    )

    heatmap(
        pd.DataFrame(
            gap_matrix,
            index=stations,
            columns=stations
        ),
        "Mean last-to-first timestamp gap",
        "05_transition_time_gap.png",
        cmap="coolwarm"
    )

    # Figure 06: Sankey
    # Separate source and destination node sets.
    # This is a transition summary, not a complete route.

    sankey_edges = edge_df.sort_values(
        "products",
        ascending=False
    ).head(100)

    sankey = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=12,
                    thickness=16,
                    label=(
                        [f"From {s}" for s in stations]
                        + [f"To {s}" for s in stations]
                    )
                ),
                link=dict(
                    source=[
                        station_index[s]
                        for s in sankey_edges["from_station"]
                    ],
                    target=[
                        station_index[s] + n_stations
                        for s in sankey_edges["to_station"]
                    ],
                    value=sankey_edges["products"].tolist()
                )
            )
        ]
    )

    sankey.update_layout(
        title="Top 100 unambiguous station transitions",
        font_size=11,
        height=1000
    )

    sankey.write_html(
        str(FIGURES / "06_station_sankey.html")
    )

    # Figure 07: first station

    horizontal_plot(
        first_df,
        "station_group",
        "products",
        "Most frequent first station groups",
        "Products",
        "07_first_stations.png"
    )

    # Figure 08: last station

    horizontal_plot(
        last_df,
        "station_group",
        "products",
        "Most frequent last station groups",
        "Products",
        "08_last_stations.png"
    )

    # Figure 09: most common routes

    horizontal_plot(
        route_df,
        "route",
        "products",
        "Top 20 observed station routes",
        "Products",
        "09_top_routes.png"
    )

    # Figure 10: high risk routes

    horizontal_plot(
        route_risk,
        "route",
        "defect_rate_pct",
        "Top 20 high-risk station routes",
        "Defect rate (%)",
        "10_high_risk_routes.png"
    )

    # Figure 11: defective vs non-defective flows
    # Normalize by number of products in each class.

    defective_flow = (
        transition_defects / total_defects
    )

    normal_flow = (
        (transitions - transition_defects)
        / (total_products - total_defects)
    )

    flow_difference = (
        defective_flow - normal_flow
    ) * 100

    heatmap(
        pd.DataFrame(
            flow_difference,
            index=stations,
            columns=stations
        ),
        "Defective minus normal transition coverage (pp)",
        "11_defect_normal_flow_difference.png",
        cmap="coolwarm"
    )

    # Figure 12: timestamp ties

    heatmap(
        np.log1p(tied_df),
        "Stations with simultaneous first timestamps",
        "12_timestamp_ties.png"
    )

    # Figure 13: overlapping station spans

    overlap_df = edge_df[
        edge_df["gap_observations"] >= args.min_support
    ]

    horizontal_plot(
        overlap_df,
        "transition",
        "overlap_pct",
        "Top transitions with overlapping timestamp spans",
        "Overlap (%)",
        "13_overlapping_station_spans.png"
    )

    # Figure 14: S32 position

    horizontal_plot(
        s32_position_df,
        "position",
        "products",
        "Position of S32 in observed timestamp groups",
        "Products",
        "14_s32_position.png"
    )

    # Figure 15: S32 neighbors

    fig, axes = plt.subplots(
        1, 2,
        figsize=(17, 8)
    )

    prev = (
        s32_prev_df
        .nlargest(15, "products")
        .sort_values("products")
    )

    nxt = (
        s32_next_df
        .nlargest(15, "products")
        .sort_values("products")
    )

    axes[0].barh(
        prev["previous_group"],
        prev["products"],
        color="steelblue"
    )

    axes[0].set_title("Previous timestamp group of S32")

    axes[1].barh(
        nxt["next_group"],
        nxt["products"],
        color="darkorange"
    )

    axes[1].set_title("Next timestamp group of S32")

    save_figure(
        "15_s32_neighbors.png"
    )

    # ========================================================
    # 16. ADDITIONAL FIGURES
    # ========================================================

    # Figure 16: first station risk

    horizontal_plot(
        first_df[
            first_df["products"] >= args.min_support
        ],
        "station_group",
        "defect_rate_pct",
        "Defect rate by first station group",
        "Defect rate (%)",
        "16_first_station_risk.png"
    )

    # Figure 17: last station risk

    horizontal_plot(
        last_df[
            last_df["products"] >= args.min_support
        ],
        "station_group",
        "defect_rate_pct",
        "Defect rate by last station group",
        "Defect rate (%)",
        "17_last_station_risk.png"
    )

    # Figure 18: gap distribution
    # Diagnostic sample, not a random population sample.

    if not gap_df.empty:
        plt.figure(figsize=(12, 6))

        sns.histplot(
            gap_df["last_to_first_gap"],
            bins=100
        )

        plt.title(
            "Last-to-first gap - first 200k observations"
        )

        plt.xlabel("Original timestamp units")

        save_figure(
            "18_transition_gap_distribution.png"
        )

    # Figure 19: S32 previous group risk

    horizontal_plot(
        s32_prev_df[
            s32_prev_df["products"] >= args.min_support
        ],
        "previous_group",
        "defect_rate_pct",
        "Defect rate by group before S32",
        "Defect rate (%)",
        "19_s32_previous_risk.png"
    )

    # Figure 20: S32 next group risk

    horizontal_plot(
        s32_next_df[
            s32_next_df["products"] >= args.min_support
        ],
        "next_group",
        "defect_rate_pct",
        "Defect rate by group after S32",
        "Defect rate (%)",
        "20_s32_next_risk.png"
    )

    # ========================================================
    # 17. FINAL REPORT
    # ========================================================

    elapsed = time.perf_counter() - start_time

    summary = {
        "products": total_products,
        "defects": total_defects,
        "baseline_pct": baseline * 100,
        "stations": n_stations,
        "stations_with_last_timestamp": len(last_cols),
        "products_without_timestamp": no_timestamp,
        "defects_without_timestamp": no_timestamp_defects,
        "unique_routes": len(routes),
        "unambiguous_transitions": int(
            transitions.sum()
        ),
        "products_with_ties": int(
            sum(
                n for k, n in tie_groups.items()
                if k > 0
            )
        ),
        "s32_products": int(
            sum(s32_position.values())
        ),
        "prediction_cutoff_station": args.cutoff_station,
        "valid_cutoff_products": cutoff_counts.get(
            "valid_cutoff", 0
        ),
        "missing_cutoff_products": cutoff_counts.get(
            "missing_cutoff", 0
        ),
        "elapsed_seconds": elapsed
    }

    with open(
        OUTPUT / "summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    report = f"""
# STATION PRODUCTION FLOW REPORT

## Dataset

- Products: {total_products:,}
- Defects: {total_defects:,}
- Baseline: {baseline * 100:.4f}%
- Stations: {n_stations}
- Unique observed routes: {len(routes):,}
- Products without timestamps: {no_timestamp:,}

## Methodology

- Stations ordered by first observed timestamp.
- Simultaneous timestamps retained as unordered groups.
- Station-to-station transition matrices include only
  singleton-to-singleton adjacent timestamp groups.
- Transition probabilities are conditional on those
  unambiguous outgoing transitions.
- Last-to-first gaps use the last timestamp of the
  preceding station and first timestamp of the next.
- Negative gaps indicate overlapping observed spans.
- Timestamp units are preserved from the original data.
- Wilson confidence intervals are descriptive.
- Minimum risk support: {args.min_support} products.

## S32

- Products with S32: {sum(s32_position.values()):,}

## Limitations

- Observed timestamp order is not an official factory layout.
- Station first/last timestamps cannot establish repeated visits.
- Overlapping spans do not prove rework.
- The gap histogram is a bounded diagnostic sample.
- Route and station defect rates are product-level associations.
- Leakage is not certified by timestamp ordering alone.
- Prediction cutoff: {args.cutoff_station}

## Runtime

- Elapsed seconds: {elapsed:.2f}
- Elapsed minutes: {elapsed / 60:.2f}
"""

    (OUTPUT / "analysis_report.md").write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("STATION PRODUCTION FLOW COMPLETED")
    print("=" * 70)

    print(f"Products: {processed:,}")
    print(f"Unique routes: {len(routes):,}")
    print(f"Runtime: {elapsed / 60:.2f} minutes")
    print(f"Output: {OUTPUT}")
    print("Leakage certification: NOT CERTIFIED")


if __name__ == "__main__":
    main()
