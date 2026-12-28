
# src/line_analysis_final.py

from pathlib import Path
import re
import gc

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests


# ==========================================================
# 1. CONFIG
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "results" / "data_understanding" / "line_analysis"
OUT.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 5000
MIN_SAMPLES = 100

LINES = ["L0", "L1", "L2", "L3"]

sns.set_theme(style="whitegrid")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 130
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "L0": "#2563eb",
    "L1": "#16a34a",
    "L2": "#f59e0b",
    "L3": "#9333ea",
}


def find_file(name):
    for filename in [name, name + ".zip", name + ".gz"]:
        matches = sorted(ROOT.rglob(filename))
        if matches:
            return matches[0]

    raise FileNotFoundError(f"Không tìm thấy {name}")


NUMERIC = find_file("train_numeric.csv")
CATEGORICAL = find_file("train_categorical.csv")
DATE = find_file("train_date.csv")

print("Numeric:", NUMERIC)
print("Categorical:", CATEGORICAL)
print("Date:", DATE)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png",
                dpi=160, bbox_inches="tight")
    plt.close("all")
    print("[SAVED]", name)


def save_table(df, name):
    df.to_csv(
        OUT / f"{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ==========================================================
# 2. MISSING DATA THEO LINE
# ==========================================================

def missing_by_line(path, data_type):

    columns = pd.read_csv(path, nrows=0).columns

    groups = {
        line: [
            c for c in columns
            if c.startswith(line + "_")
        ]
        for line in LINES
    }

    missing = dict.fromkeys(LINES, 0)
    observed = dict.fromkeys(LINES, 0)
    n_rows = 0

    usecols = [
        c for cols in groups.values()
        for c in cols
    ]

    for i, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False
        )
    ):

        n_rows += len(chunk)

        for line, cols in groups.items():

            if not cols:
                continue

            block = chunk[cols]

            missing[line] += int(
                block.isna().sum().sum()
            )

            observed[line] += int(
                block.notna().any(axis=1).sum()
            )

        if i % 25 == 0:
            print(
                data_type,
                f"{n_rows:,} sản phẩm"
            )

        del chunk
        gc.collect()

    records = []

    for line in LINES:

        total_cells = n_rows * len(groups[line])

        records.append({
            "Line": line,
            "DataType": data_type,
            "Features": len(groups[line]),
            "Products": n_rows,
            "ObservedProducts": observed[line],
            "MissingCells": missing[line],
            "TotalCells": total_cells,
            "MissingRate": (
                100 * missing[line] / total_cells
                if total_cells else np.nan
            )
        })

    return pd.DataFrame(records)


numeric_missing = missing_by_line(NUMERIC, "Numeric")
categorical_missing = missing_by_line(
    CATEGORICAL, "Categorical"
)


def plot_missing(df, title, filename):

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=df,
        x="Line",
        y="MissingRate",
        hue="Line",
        palette=COLORS,
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%")

    plt.ylim(0, 110)
    plt.ylabel("Tỷ lệ thiếu (%)")
    plt.xlabel("Dây chuyền")
    plt.title(title)

    save_plot(filename)


# Hình 28
plot_missing(
    numeric_missing,
    "Tỷ lệ thiếu Numeric theo dây chuyền",
    "28_numeric_missing_by_line"
)

# Hình 29
plot_missing(
    categorical_missing,
    "Tỷ lệ thiếu Categorical theo dây chuyền",
    "29_categorical_missing_by_line"
)


# ==========================================================
# 3. TRÍCH XUẤT TIMESTAMP VÀ SỐ TRẠM
# ==========================================================

date_columns = pd.read_csv(DATE, nrows=0).columns

line_groups = {
    line: [
        c for c in date_columns
        if c.startswith(line + "_")
    ]
    for line in LINES
}

station_groups = {}

for col in date_columns:

    match = re.match(r"(L\d+_S\d+)_", col)

    if match:
        station = match.group(1)
        station_groups.setdefault(station, []).append(col)

print("Số trạm trong Date:", len(station_groups))

date_missing_count = dict.fromkeys(LINES, 0)
date_observed_count = dict.fromkeys(LINES, 0)

parts = []
n_rows = 0

for i, chunk in enumerate(
    pd.read_csv(
        DATE,
        chunksize=CHUNK_SIZE,
        dtype={
            c: "float64"
            for c in date_columns
            if c != "Id"
        }
    )
):

    n_rows += len(chunk)

    result = pd.DataFrame({
        "Id": chunk["Id"].to_numpy()
    })

    station_count = np.zeros(
        len(chunk), dtype=np.int16
    )

    for station, cols in station_groups.items():

        station_count += (
            chunk[cols]
            .notna()
            .any(axis=1)
            .to_numpy(dtype=np.int16)
        )

    result["station_count"] = station_count

    for line, cols in line_groups.items():

        block = chunk[cols]

        result[f"{line}_start"] = block.min(
            axis=1
        ).to_numpy()

        result[f"{line}_end"] = block.max(
            axis=1
        ).to_numpy()

        result[f"has_{line}"] = (
            block.notna()
            .any(axis=1)
            .to_numpy(dtype=np.int8)
        )

        date_missing_count[line] += int(
            block.isna().sum().sum()
        )

        date_observed_count[line] += int(
            result[f"has_{line}"].sum()
        )

    starts = [f"{line}_start" for line in LINES]
    ends = [f"{line}_end" for line in LINES]

    result["timestamp_start"] = result[starts].min(axis=1)

    result["timestamp_span"] = (
        result[ends].max(axis=1)
        - result["timestamp_start"]
    )

    result["line_count"] = result[
        [f"has_{line}" for line in LINES]
    ].sum(axis=1)

    parts.append(result)

    if i % 25 == 0:
        print(f"Date: {n_rows:,} sản phẩm")

    del chunk, result
    gc.collect()


features = pd.concat(parts, ignore_index=True)

del parts
gc.collect()

labels = pd.read_csv(
    NUMERIC,
    usecols=["Id", "Response"]
)

df = features.merge(
    labels,
    on="Id",
    how="inner",
    validate="one_to_one"
)

assert len(df) == len(features) == len(labels), \
    "Id giữa Numeric và Date không khớp"

assert df["Response"].isin([0, 1]).all(), \
    "Response không hợp lệ"

del features, labels
gc.collect()

BASE_RATE = df["Response"].mean() * 100

print("Tổng sản phẩm:", len(df))
print("Tổng lỗi:", df["Response"].sum())
print(f"Tỷ lệ lỗi chung: {BASE_RATE:.4f}%")


# ==========================================================
# 4. HÌNH 30 - SO SÁNH BA LOẠI MISSING
# ==========================================================

date_records = []

for line in LINES:

    total = n_rows * len(line_groups[line])

    date_records.append({
        "Line": line,
        "DataType": "Date",
        "Features": len(line_groups[line]),
        "Products": n_rows,
        "ObservedProducts": date_observed_count[line],
        "MissingCells": date_missing_count[line],
        "TotalCells": total,
        "MissingRate": (
            100 * date_missing_count[line] / total
            if total else np.nan
        )
    })

date_missing = pd.DataFrame(date_records)

all_missing = pd.concat([
    numeric_missing,
    categorical_missing,
    date_missing
], ignore_index=True)

save_table(all_missing, "line_missing_summary")

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=all_missing,
    x="Line",
    y="MissingRate",
    hue="DataType"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=9)

plt.ylim(0, 115)
plt.ylabel("Tỷ lệ thiếu (%)")
plt.title("So sánh Missing Numeric, Categorical và Date")

save_plot("30_missing_comparison")


# ==========================================================
# 5. KHOẢNG THỜI GIAN CHUYỂN TIẾP
# ==========================================================

# Chỉ xét các nhóm timestamp đầu tiên liền kề.
# Nếu timestamp đầu tiên bằng nhau, không ép thứ tự.
# Gap âm được giữ lại vì có thể có chồng lấn ghi nhận.

transition_parts = []

for source in LINES:

    for target in LINES:

        if source == target:
            continue

        source_start = df[f"{source}_start"]
        target_start = df[f"{target}_start"]

        mask = (
            source_start.notna()
            & target_start.notna()
            & (source_start < target_start)
        )

        for other in LINES:

            if other in [source, target]:
                continue

            other_start = df[f"{other}_start"]

            between = (
                (other_start > source_start)
                & (other_start < target_start)
            )

            tied = (
                (other_start == source_start)
                | (other_start == target_start)
            )

            mask &= ~(between | tied)

        subset = df.loc[
            mask, ["Id", "Response"]
        ].copy()

        subset["Transition"] = f"{source} → {target}"

        subset["Gap"] = (
            df.loc[mask, f"{target}_start"]
            - df.loc[mask, f"{source}_end"]
        ).to_numpy()

        if len(subset):
            transition_parts.append(subset)

if not transition_parts:
    raise ValueError("Không có chuyển tiếp hợp lệ")

gaps = pd.concat(
    transition_parts,
    ignore_index=True
)

del transition_parts

gaps = gaps.dropna(subset=["Gap"])

gap_summary = gaps.groupby("Transition").agg(
    Products=("Id", "size"),
    Defects=("Response", "sum"),
    Mean=("Gap", "mean"),
    Std=("Gap", "std"),
    Min=("Gap", "min"),
    Median=("Gap", "median"),
    Max=("Gap", "max"),
    P95=("Gap", lambda x: x.quantile(0.95)),
    P99=("Gap", lambda x: x.quantile(0.99)),
    NegativeGap=("Gap", lambda x: (x < 0).sum())
).reset_index()

gap_summary["DefectRate"] = (
    100 * gap_summary["Defects"]
    / gap_summary["Products"]
)

save_table(gap_summary, "transition_gap_summary")

valid_transitions = gap_summary.loc[
    gap_summary["Products"] >= MIN_SAMPLES,
    "Transition"
].tolist()

plot_gaps = gaps[
    gaps["Transition"].isin(valid_transitions)
].copy()


# ==========================================================
# HÌNH 31 - PHÂN PHỐI KHOẢNG THỜI GIAN
# ==========================================================

fig, axes = plt.subplots(
    len(valid_transitions),
    1,
    figsize=(12, 3.5 * len(valid_transitions)),
    squeeze=False
)

for ax, transition in zip(
    axes.ravel(), valid_transitions
):

    values = plot_gaps.loc[
        plot_gaps["Transition"] == transition,
        "Gap"
    ]

    low = values.quantile(0.01)
    high = values.quantile(0.99)

    display = values.between(low, high)

    ax.hist(
        values[display],
        bins=60,
        color="steelblue",
        edgecolor="white"
    )

    ax.axvline(
        values.median(),
        color="red",
        linestyle="--",
        label=f"Median: {values.median():.4f}"
    )

    ax.set_title(
        f"{transition} | n={len(values):,}"
    )

    ax.set_xlabel("Timestamp gap (P1–P99)")
    ax.set_ylabel("Số sản phẩm")
    ax.legend()

save_plot("31_transition_gap_distribution")


# ==========================================================
# HÌNH 32 - BOXPLOT THEO RESPONSE
# ==========================================================

plot_gaps["Label"] = plot_gaps["Response"].map({
    0: "Không lỗi",
    1: "Có lỗi"
})

plt.figure(figsize=(14, 7))

sns.boxplot(
    data=plot_gaps,
    x="Transition",
    y="Gap",
    hue="Label",
    showfliers=False
)

plt.ylabel("Timestamp gap (đơn vị gốc)")
plt.title("Khoảng thời gian chuyển tiếp theo nhãn lỗi")
plt.xticks(rotation=20)

save_plot("32_transition_gap_boxplot")


# ==========================================================
# HÌNH 33 - TỶ LỆ LỖI THEO GAP
# ==========================================================

gap_tables = []

for transition in valid_transitions:

    sub = plot_gaps.loc[
        plot_gaps["Transition"] == transition
    ].copy()

    if sub["Gap"].nunique() < 2:
        continue

    sub["GapGroup"] = pd.qcut(
        sub["Gap"],
        q=10,
        duplicates="drop"
    )

    stats = sub.groupby(
        "GapGroup",
        observed=True
    )["Response"].agg(
        Products="size",
        Defects="sum"
    ).reset_index()

    stats["DefectRate"] = (
        100 * stats["Defects"] / stats["Products"]
    )

    stats["Transition"] = transition
    stats["GapGroup"] = stats["GapGroup"].astype(str)

    gap_tables.append(stats)

if gap_tables:

    gap_rates = pd.concat(
        gap_tables, ignore_index=True
    )

    save_table(gap_rates, "transition_gap_defect_rate")

    fig, axes = plt.subplots(
        len(gap_tables),
        1,
        figsize=(14, 4 * len(gap_tables)),
        squeeze=False
    )

    for ax, stats in zip(axes.ravel(), gap_tables):

        ax.bar(
            stats["GapGroup"],
            stats["DefectRate"],
            color="tomato"
        )

        ax.axhline(
            BASE_RATE,
            color="red",
            linestyle="--",
            label=f"Baseline: {BASE_RATE:.4f}%"
        )

        ax.set_title(stats["Transition"].iloc[0])
        ax.set_ylabel("Tỷ lệ lỗi (%)")
        ax.tick_params(axis="x", rotation=30)
        ax.legend()

    save_plot("33_defect_rate_by_transition_gap")


# ==========================================================
# 6. THỐNG KÊ SỐ TRẠM
# ==========================================================

station_stats = df.groupby(
    "station_count"
)["Response"].agg(
    Products="size",
    Defects="sum"
).reset_index()

station_stats["Normal"] = (
    station_stats["Products"]
    - station_stats["Defects"]
)

station_stats["DefectRate"] = (
    100 * station_stats["Defects"]
    / station_stats["Products"]
)

station_stats["Lift"] = (
    station_stats["DefectRate"] / BASE_RATE
)

lower, upper = proportion_confint(
    count=station_stats["Defects"],
    nobs=station_stats["Products"],
    alpha=0.05,
    method="wilson"
)

station_stats["CI_Lower"] = np.clip(
    lower * 100, 0, 100
)

station_stats["CI_Upper"] = np.clip(
    upper * 100, 0, 100
)

station_stats["EnoughSamples"] = (
    station_stats["Products"] >= MIN_SAMPLES
)

save_table(station_stats, "station_count_statistics")


# Hình 34
plt.figure(figsize=(14, 6))

plt.bar(
    station_stats["station_count"],
    station_stats["Products"],
    color="steelblue"
)

plt.yscale("log")
plt.xlabel("Số trạm có ghi nhận Date")
plt.ylabel("Số sản phẩm (log scale)")
plt.title("Số lượng sản phẩm theo số trạm ghi nhận")

save_plot("34_products_by_station_count")


# Hình 35
plt.figure(figsize=(14, 6))

plt.bar(
    station_stats["station_count"],
    station_stats["Defects"],
    color="tomato"
)

plt.xlabel("Số trạm có ghi nhận Date")
plt.ylabel("Số sản phẩm lỗi")
plt.title("Số sản phẩm lỗi theo số trạm ghi nhận")

save_plot("35_defects_by_station_count")


# Hình 36
plt.figure(figsize=(15, 7))

for _, row in station_stats.iterrows():

    color = (
        "tomato"
        if row["EnoughSamples"]
        else "gray"
    )
    rate = float(row["DefectRate"])
    ci_lower = float(row["CI_Lower"])
    ci_upper = float(row["CI_Upper"])
    lower_error = max(0.0, rate - ci_lower)
    upper_error = max(0.0, ci_upper - rate)
    
    plt.errorbar(
    row["station_count"],
    rate,
    yerr=np.array([
        [lower_error],
        [upper_error]
    ]),
    fmt="o",
    color=color,
    capsize=4
    )

plt.axhline(
    BASE_RATE,
    color="red",
    linestyle="--",
    label=f"Baseline: {BASE_RATE:.4f}%"
)

plt.xlabel("Số trạm có ghi nhận Date")
plt.ylabel("Tỷ lệ lỗi (%)")
plt.title("Tỷ lệ lỗi và khoảng tin cậy Wilson 95%")
plt.legend()

save_plot("36_station_count_confidence_interval")


# Kiểm tra riêng nhóm 12 trạm
print("\nTHỐNG KÊ NHÓM 12 TRẠM")

print(
    station_stats.loc[
        station_stats["station_count"] == 12
    ].to_string(index=False)
)


# ==========================================================
# 7. KIỂM ĐỊNH CHI-SQUARE VÀ CRAMER'S V
# ==========================================================

def chi_square_test(name, feature, target):

    temp = pd.DataFrame({
        "Feature": feature,
        "Response": target
    }).dropna()

    # Gộp nhóm hiếm để giảm vấn đề tần suất kỳ vọng thấp.
    temp["Feature"] = temp["Feature"].astype(str)

    counts = temp["Feature"].value_counts()

    min_group = max(
        MIN_SAMPLES,
        int(np.ceil(5 / max(target.mean(), 1e-9)))
    )

    rare = counts[counts < min_group].index

    temp.loc[
        temp["Feature"].isin(rare),
        "Feature"
    ] = "OTHER_RARE"

    table = pd.crosstab(
        temp["Feature"],
        temp["Response"]
    )

    if min(table.shape) < 2:
        return None

    chi2, p, dof, expected = chi2_contingency(
        table,
        correction=False
    )

    n = table.to_numpy().sum()
    r, k = table.shape

    cramer_v = np.sqrt(
        chi2 / (n * min(r - 1, k - 1))
    )

    return {
        "Feature": name,
        "Samples": n,
        "ChiSquare": chi2,
        "PValue": p,
        "DOF": dof,
        "CramersV": cramer_v,
        "ExpectedMin": expected.min(),
        "ExpectedBelow5Pct": (
            (expected < 5).mean() * 100
        ),
        "AssumptionOK": (
            expected.min() >= 1
            and (expected < 5).mean() <= 0.20
        )
    }


tests = []

test_features = {
    "station_count": df["station_count"],
    "line_count": df["line_count"],
    "timestamp_span": pd.qcut(
        df["timestamp_span"],
        q=10,
        duplicates="drop"
    )
}

for line in LINES:

    test_features[f"has_{line}"] = df[f"has_{line}"]

    span = (
        df[f"{line}_end"]
        - df[f"{line}_start"]
    )

    if span.nunique() > 1:

        test_features[f"{line}_span"] = pd.qcut(
            span,
            q=10,
            duplicates="drop"
        )

# Mẫu hình các dây chuyền có ghi nhận
test_features["line_pattern"] = (
    df["has_L0"].astype(str)
    + df["has_L1"].astype(str)
    + df["has_L2"].astype(str)
    + df["has_L3"].astype(str)
)

for name, feature in test_features.items():

    result = chi_square_test(
        name,
        feature,
        df["Response"]
    )

    if result is not None:
        tests.append(result)

# Kiểm định gap riêng cho từng chuyển tiếp.
for transition in valid_transitions:

    sub = plot_gaps[
        plot_gaps["Transition"] == transition
    ]

    if sub["Gap"].nunique() < 2:
        continue

    group = pd.qcut(
        sub["Gap"],
        q=10,
        duplicates="drop"
    )

    result = chi_square_test(
        f"Gap {transition}",
        group,
        sub["Response"]
    )

    if result is not None:
        tests.append(result)

test_df = pd.DataFrame(tests)

# Hiệu chỉnh nhiều kiểm định bằng Holm.
test_df["PAdjusted"] = multipletests(
    test_df["PValue"],
    method="holm"
)[1]

test_df["Significant"] = (
    (test_df["PAdjusted"] < 0.05)
    & test_df["AssumptionOK"]
)

test_df = test_df.sort_values(
    "CramersV",
    ascending=False
)

save_table(test_df, "chi_square_cramers_v")


# ==========================================================
# HÌNH 37 - KIỂM ĐỊNH CHI-SQUARE
# ==========================================================

test_df["LogP"] = -np.log10(
    test_df["PAdjusted"].clip(lower=1e-300)
)

plt.figure(figsize=(12, 9))

plt.barh(
    test_df["Feature"],
    test_df["LogP"],
    color=[
        "steelblue" if ok else "gray"
        for ok in test_df["AssumptionOK"]
    ]
)

plt.axvline(
    -np.log10(0.05),
    color="red",
    linestyle="--",
    label="Ngưỡng p = 0.05"
)

plt.gca().invert_yaxis()
plt.xlabel("-log10(p-value đã hiệu chỉnh Holm)")
plt.title("Kiểm định Chi-square với Response")
plt.legend()

save_plot("37_chi_square_significance")


# ==========================================================
# HÌNH 38 - CRAMER'S V
# ==========================================================

plt.figure(figsize=(12, 9))

plt.barh(
    test_df["Feature"],
    test_df["CramersV"],
    color="steelblue"
)

plt.gca().invert_yaxis()
plt.xlabel("Cramér's V")
plt.title("Mức độ liên hệ giữa đặc trưng và Response")

save_plot("38_cramers_v_association")


# ==========================================================
# 8. HOÀN THÀNH
# ==========================================================

print("\n" + "=" * 65)
print("LINE ANALYSIS - FINAL")
print("=" * 65)

print("\nMISSING SUMMARY")
print(all_missing.to_string(index=False))

print("\nTRANSITION GAP SUMMARY")
print(gap_summary.to_string(index=False))

print("\nSTATION COUNT SUMMARY")
print(station_stats.to_string(index=False))

print("\nSTATISTICAL TESTS")
print(test_df.to_string(index=False))

print("\nOutput:", OUT)
print("HOÀN THÀNH PHÂN TÍCH BỔ SUNG")
