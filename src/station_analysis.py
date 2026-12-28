
# ==========================================================
# STATION ANALYSIS - BOSCH PRODUCTION LINE
# File: src/station_analysis.py
# ==========================================================

from pathlib import Path
from itertools import combinations
import re
import gc
import time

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

START_TIME = time.time()

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"

OUT = (
    ROOT / "results"
    / "data_understanding"
    / "station_analysis"
)

FIGURES = OUT / "figures"
CACHE = OUT / "cache"

for folder in [OUT, FIGURES, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)

NUMERIC = RAW / "train_numeric.csv"
CATEGORICAL = RAW / "train_categorical.csv"
DATE = RAW / "train_date.csv"

CHUNK_SIZE = 5000
MIN_SAMPLES = 100
TOP_N = 25

sns.set_theme(style="whitegrid")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

LINE_COLORS = {
    "L0": "#2563eb",
    "L1": "#16a34a",
    "L2": "#d97706",
    "L3": "#9333ea"
}

print("=" * 70)
print("BOSCH - STATION ANALYSIS")
print("=" * 70)


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def save_table(df, name):

    path = OUT / f"{name}.csv"

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print("[SAVED]", path.name)


def save_plot(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close("all")

    print("[SAVED]", name)


def station_key(station):

    line, station_id = station.split("_")

    return (
        int(line[1:]),
        int(station_id[1:])
    )


def get_station_groups(path):

    columns = pd.read_csv(
        path, nrows=0
    ).columns

    groups = {}

    for col in columns:

        match = re.match(
            r"^(L\d+_S\d+)_",
            col
        )

        if match:

            station = match.group(1)

            groups.setdefault(
                station, []
            ).append(col)

    return groups


def add_risk_metrics(df):

    df = df.copy()

    df["DefectRate"] = (
        df["Defects"]
        / df["Products"]
        * 100
    )

    df["Lift"] = (
        df["DefectRate"]
        / BASE_RATE
    )

    lower, upper = proportion_confint(
        count=df["Defects"],
        nobs=df["Products"],
        alpha=0.05,
        method="wilson"
    )

    df["CI_Lower"] = np.clip(
        lower * 100, 0, 100
    )

    df["CI_Upper"] = np.clip(
        upper * 100, 0, 100
    )

    df["EnoughSamples"] = (
        df["Products"] >= MIN_SAMPLES
    )

    return df


def horizontal_plot(
    df,
    x,
    y,
    title,
    filename,
    xlabel,
    color="steelblue",
    top=None
):

    data = df.sort_values(
        x, ascending=False
    )

    if top is not None:
        data = data.head(top)

    fig, ax = plt.subplots(
        figsize=(
            13,
            max(6, len(data) * 0.32)
        )
    )

    ax.barh(
        data[y],
        data[x],
        color=color
    )

    ax.invert_yaxis()

    ax.set_xlabel(xlabel)
    ax.set_title(title)

    save_plot(filename)


# ==========================================================
# 3. DATA STRUCTURE
# ==========================================================

numeric_groups = get_station_groups(NUMERIC)

categorical_groups = get_station_groups(
    CATEGORICAL
)

date_groups = get_station_groups(DATE)

STATIONS = sorted(
    set(numeric_groups)
    | set(categorical_groups)
    | set(date_groups),
    key=station_key
)

DATE_STATIONS = sorted(
    date_groups,
    key=station_key
)

print("Tổng số trạm:", len(STATIONS))
print("Số trạm có thuộc tính Date:", len(DATE_STATIONS))

structure = []

for station in STATIONS:

    structure.append({

        "Station": station,

        "Line": station.split("_")[0],

        "NumericFeatures": len(
            numeric_groups.get(station, [])
        ),

        "CategoricalFeatures": len(
            categorical_groups.get(station, [])
        ),

        "DateFeatures": len(
            date_groups.get(station, [])
        )

    })

structure = pd.DataFrame(structure)

structure["TotalFeatures"] = (
    structure["NumericFeatures"]
    + structure["CategoricalFeatures"]
    + structure["DateFeatures"]
)

save_table(
    structure,
    "01_station_structure"
)


# ==========================================================
# 4. LABELS
# ==========================================================

labels = pd.read_csv(
    NUMERIC,
    usecols=["Id", "Response"],
    dtype={
        "Id": "int32",
        "Response": "int8"
    }
)

assert labels["Id"].is_unique

assert labels["Response"].isin(
    [0, 1]
).all()

TOTAL = len(labels)

TOTAL_DEFECTS = int(
    labels["Response"].sum()
)

BASE_RATE = (
    TOTAL_DEFECTS / TOTAL * 100
)

print(f"Sản phẩm: {TOTAL:,}")
print(f"Sản phẩm lỗi: {TOTAL_DEFECTS:,}")
print(f"Baseline: {BASE_RATE:.4f}%")


# ==========================================================
# 5. CHECKPOINT - DATE FEATURES
# ==========================================================

DATE_CACHE = CACHE / "station_date_features.parquet"

DATE_MISSING_CACHE = (
    CACHE / "station_date_missing.csv"
)

if (
    DATE_CACHE.exists()
    and DATE_MISSING_CACHE.exists()
):

    print("[CACHE] Đọc Date đã xử lý")

    features = pd.read_parquet(
        DATE_CACHE
    )

    date_missing = pd.read_csv(
        DATE_MISSING_CACHE
    )

else:

    print("[RUN] Trích xuất dữ liệu Date")

    parts = []

    missing_counts = dict.fromkeys(
        DATE_STATIONS, 0
    )

    observed_counts = dict.fromkeys(
        DATE_STATIONS, 0
    )

    n_rows = 0

    for i, chunk in enumerate(

        pd.read_csv(
            DATE,
            chunksize=CHUNK_SIZE,
            dtype=np.float64
        )

    ):

        n_rows += len(chunk)

        result = {
            "Id": chunk["Id"].to_numpy(
                dtype=np.int32
            )
        }

        station_count = np.zeros(
            len(chunk),
            dtype=np.int16
        )

        for station in DATE_STATIONS:

            cols = date_groups[station]

            block = chunk[cols]

            observed = (
                block.notna()
                .any(axis=1)
                .to_numpy(dtype=np.uint8)
            )

            start = block.min(
                axis=1
            ).to_numpy()

            end = block.max(
                axis=1
            ).to_numpy()

            duration = end - start

            result[f"{station}_has"] = observed

            result[f"{station}_span"] = (
                duration.astype(np.float32)
            )

            station_count += observed

            missing_counts[station] += int(
                block.isna().sum().sum()
            )

            observed_counts[station] += int(
                observed.sum()
            )

        result["station_count"] = (
            station_count
        )

        parts.append(
            pd.DataFrame(result)
        )

        if i % 20 == 0:

            print(
                f"Date: {n_rows:,}/{TOTAL:,}"
            )

        del chunk, result

    features = pd.concat(
        parts,
        ignore_index=True
    )

    del parts
    gc.collect()

    records = []

    for station in DATE_STATIONS:

        total_cells = (
            n_rows
            * len(date_groups[station])
        )

        records.append({

            "Station": station,

            "DataType": "Date",

            "Features": len(
                date_groups[station]
            ),

            "MissingCells": (
                missing_counts[station]
            ),

            "TotalCells": total_cells,

            "ObservedProducts": (
                observed_counts[station]
            ),

            "MissingRate": (
                missing_counts[station]
                / total_cells
                * 100
            )

        })

    date_missing = pd.DataFrame(
        records
    )

    features.to_parquet(
        DATE_CACHE,
        index=False
    )

    date_missing.to_csv(
        DATE_MISSING_CACHE,
        index=False
    )

    print("[CACHE] Date checkpoint saved")


df = features.merge(
    labels,
    on="Id",
    how="inner",
    validate="one_to_one"
)

assert len(df) == len(features) == TOTAL

del features, labels
gc.collect()


# ==========================================================
# 6. MISSING NUMERIC / CATEGORICAL
# ==========================================================

def missing_by_station(
    path,
    groups,
    data_type
):

    cache_path = (
        CACHE
        / f"missing_{data_type.lower()}.csv"
    )

    if cache_path.exists():

        print(
            f"[CACHE] {data_type} missing"
        )

        return pd.read_csv(cache_path)

    missing = dict.fromkeys(groups, 0)
    observed = dict.fromkeys(groups, 0)

    columns = [
        col
        for cols in groups.values()
        for col in cols
    ]

    n_rows = 0

    for i, chunk in enumerate(

        pd.read_csv(
            path,
            usecols=columns,
            chunksize=CHUNK_SIZE,
            low_memory=False
        )

    ):

        n_rows += len(chunk)

        for station, cols in groups.items():

            block = chunk[cols]

            missing[station] += int(
                block.isna().sum().sum()
            )

            observed[station] += int(
                block.notna()
                .any(axis=1)
                .sum()
            )

        if i % 20 == 0:

            print(
                f"{data_type}: "
                f"{n_rows:,}/{TOTAL:,}"
            )

        del chunk

    assert n_rows == TOTAL

    records = []

    for station, cols in groups.items():

        total_cells = n_rows * len(cols)

        records.append({

            "Station": station,

            "DataType": data_type,

            "Features": len(cols),

            "MissingCells": missing[station],

            "TotalCells": total_cells,

            "ObservedProducts": observed[station],

            "MissingRate": (
                missing[station]
                / total_cells
                * 100
            )

        })

    result = pd.DataFrame(records)

    result.to_csv(
        cache_path,
        index=False
    )

    return result


numeric_missing = missing_by_station(
    NUMERIC,
    numeric_groups,
    "Numeric"
)

categorical_missing = missing_by_station(
    CATEGORICAL,
    categorical_groups,
    "Categorical"
)

missing_summary = pd.concat([

    numeric_missing,
    categorical_missing,
    date_missing

], ignore_index=True)

save_table(
    missing_summary,
    "02_station_missing_summary"
)


# ==========================================================
# 7. STATION COVERAGE AND DEFECT RATE
# ==========================================================

records = []

for station in DATE_STATIONS:

    mask = (
        df[f"{station}_has"] == 1
    )

    products = int(mask.sum())

    if products == 0:
        continue

    defects = int(
        df.loc[mask, "Response"].sum()
    )

    records.append({

        "Station": station,

        "Line": station.split("_")[0],

        "Products": products,

        "Defects": defects,

        "Normal": products - defects,

        "Coverage": (
            products / TOTAL * 100
        ),

        "DefectCoverage": (
            defects
            / TOTAL_DEFECTS
            * 100
        )

    })

station_stats = add_risk_metrics(
    pd.DataFrame(records)
)

station_stats = station_stats.merge(

    structure,

    on=["Station", "Line"],

    how="left"

)

save_table(
    station_stats,
    "03_station_summary"
)

valid_stations = station_stats[
    station_stats["EnoughSamples"]
].copy()


# ==========================================================
# FIGURE 01 - STATION STRUCTURE
# ==========================================================

structure.set_index("Station")[[

    "NumericFeatures",
    "CategoricalFeatures",
    "DateFeatures"

]].plot(

    kind="bar",
    stacked=True,
    figsize=(20, 8)

)

plt.ylabel("Số thuộc tính")

plt.title(
    "Cấu trúc thuộc tính theo trạm sản xuất"
)

save_plot("01_station_structure")


# ==========================================================
# FIGURE 02 - COVERAGE
# ==========================================================

horizontal_plot(

    station_stats,

    "Coverage",
    "Station",

    "Độ phủ sản phẩm theo trạm",

    "02_station_coverage",

    "Độ phủ (%)"

)


# ==========================================================
# FIGURE 03-05 - MISSING
# ==========================================================

for index, data_type in enumerate(

    ["Numeric", "Categorical", "Date"],

    start=3

):

    subset = missing_summary[
        missing_summary["DataType"]
        == data_type
    ]

    horizontal_plot(

        subset,

        "MissingRate",
        "Station",

        f"Tỷ lệ thiếu {data_type} theo trạm",

        f"{index:02d}_station_missing_"
        f"{data_type.lower()}",

        "Tỷ lệ thiếu (%)"

    )


# ==========================================================
# FIGURE 06 - DEFECT COUNT
# ==========================================================

horizontal_plot(

    station_stats,

    "Defects",
    "Station",

    "Số sản phẩm lỗi có ghi nhận tại từng trạm",

    "06_station_defect_count",

    "Số sản phẩm lỗi",

    color="tomato"

)


# ==========================================================
# FIGURE 07 - DEFECT RATE
# ==========================================================

plot_data = valid_stations.sort_values(
    "DefectRate",
    ascending=False
)

fig, ax = plt.subplots(
    figsize=(13, 16)
)

ax.barh(

    plot_data["Station"],

    plot_data["DefectRate"],

    color=[
        LINE_COLORS[line]
        for line in plot_data["Line"]
    ]

)

ax.axvline(

    BASE_RATE,

    color="red",

    linestyle="--",

    label=f"Baseline: {BASE_RATE:.4f}%"

)

ax.invert_yaxis()

ax.set_xlabel("Tỷ lệ lỗi (%)")

ax.set_title(
    "Tỷ lệ lỗi theo trạm - n >= 100"
)

ax.legend()

save_plot("07_station_defect_rate")


# ==========================================================
# FIGURE 08 - LIFT
# ==========================================================

horizontal_plot(

    valid_stations,

    "Lift",
    "Station",

    "Lift tỷ lệ lỗi theo trạm",

    "08_station_defect_lift",

    "Lift so với tỷ lệ lỗi chung",

    color="tomato"

)


# ==========================================================
# FIGURE 09 - WILSON CONFIDENCE INTERVAL
# ==========================================================

plot_data = valid_stations.sort_values(
    "DefectRate",
    ascending=False
)

rates = plot_data[
    "DefectRate"
].to_numpy()

lower = plot_data[
    "CI_Lower"
].to_numpy()

upper = plot_data[
    "CI_Upper"
].to_numpy()

# Khắc phục lỗi yerr âm do sai số số thực

assert (
    lower <= rates + 1e-10
).all()

assert (
    upper >= rates - 1e-10
).all()

xerr = np.vstack([

    np.maximum(rates - lower, 0),

    np.maximum(upper - rates, 0)

])

fig, ax = plt.subplots(
    figsize=(14, 16)
)

ax.errorbar(

    rates,

    plot_data["Station"],

    xerr=xerr,

    fmt="o",

    color="tomato",

    capsize=3

)

ax.axvline(

    BASE_RATE,

    color="red",

    linestyle="--",

    label=f"Baseline: {BASE_RATE:.4f}%"

)

ax.invert_yaxis()

ax.set_xlabel("Tỷ lệ lỗi (%)")

ax.set_title(
    "Tỷ lệ lỗi theo trạm - Wilson 95%"
)

ax.legend()

save_plot("09_station_wilson_ci")


# ==========================================================
# 8. STATION DURATION STATISTICS
# ==========================================================

duration_records = []

for station in DATE_STATIONS:

    col = f"{station}_span"

    for response in [0, 1]:

        values = df.loc[

            df["Response"] == response,

            col

        ].dropna()

        if values.empty:
            continue

        duration_records.append({

            "Station": station,

            "Response": response,

            "Samples": len(values),

            "Mean": values.mean(),

            "Std": values.std(),

            "Min": values.min(),

            "P25": values.quantile(0.25),

            "Median": values.median(),

            "P75": values.quantile(0.75),

            "P95": values.quantile(0.95),

            "P99": values.quantile(0.99),

            "Max": values.max(),

            "ZeroSpanPct": (
                (values == 0).mean()
                * 100
            )

        })

duration_stats = pd.DataFrame(
    duration_records
)

save_table(

    duration_stats,

    "04_station_duration_statistics"

)


# ==========================================================
# FIGURE 10 - MEDIAN DURATION
# ==========================================================

duration_pivot = duration_stats.pivot(

    index="Station",

    columns="Response",

    values="Median"

)

duration_pivot = duration_pivot.rename(

    columns={
        0: "Không lỗi",
        1: "Có lỗi"
    }

)

duration_pivot.plot(

    kind="bar",

    figsize=(20, 7)

)

plt.ylabel("Timestamp span - đơn vị gốc")

plt.title(
    "Trung vị khoảng thời gian ghi nhận tại trạm"
)

save_plot("10_station_duration_median")


# ==========================================================
# FIGURE 11 - DURATION BOXPLOT
# ==========================================================

# Chọn tối đa 12 trạm có đủ mẫu ở cả hai lớp
# và có biến thiên thời gian.

eligible = []

for station in DATE_STATIONS:

    col = f"{station}_span"

    normal = df.loc[
        df["Response"] == 0, col
    ].dropna()

    defect = df.loc[
        df["Response"] == 1, col
    ].dropna()

    if (

        len(normal) >= 100

        and len(defect) >= 20

        and df[col].nunique() > 1

    ):

        eligible.append(station)

selected = (

    valid_stations[
        valid_stations["Station"]
        .isin(eligible)
    ]

    .sort_values(
        "DefectRate",
        ascending=False
    )

    .head(12)["Station"]

    .tolist()

)

box_parts = []

for station in selected:

    for response in [0, 1]:

        values = df.loc[

            df["Response"] == response,

            f"{station}_span"

        ].dropna()

        # Lấy mẫu chỉ để vẽ biểu đồ.
        # Bảng thống kê vẫn dùng toàn bộ dữ liệu.

        if len(values) > 10000:

            values = values.sample(

                10000,

                random_state=42

            )

        box_parts.append(

            pd.DataFrame({

                "Station": station,

                "Duration": values.to_numpy(),

                "Label": (
                    "Có lỗi"
                    if response == 1
                    else "Không lỗi"
                )

            })

        )

if box_parts:

    box_df = pd.concat(
        box_parts,
        ignore_index=True
    )

    plt.figure(figsize=(16, 7))

    sns.boxplot(

        data=box_df,

        x="Station",

        y="Duration",

        hue="Label",

        showfliers=False

    )

    plt.xticks(rotation=45)

    plt.title(
        "So sánh thời gian ghi nhận theo nhãn lỗi"
    )

    save_plot("11_station_duration_boxplot")


# ==========================================================
# 9. STATION CO-OCCURRENCE
# ==========================================================

has_columns = [

    f"{station}_has"

    for station in DATE_STATIONS

]

# Dùng float64 để tránh tràn số khi nhân ma trận.

A = df[has_columns].to_numpy(
    dtype=np.float64
)

co_occurrence = A.T @ A

defect_mask = (
    df["Response"].to_numpy() == 1
)

A_defect = A[defect_mask]

defect_co_occurrence = (
    A_defect.T @ A_defect
)

co_df = pd.DataFrame(

    co_occurrence.astype(np.int64),

    index=DATE_STATIONS,

    columns=DATE_STATIONS

)

co_df.to_csv(

    OUT / "05_station_co_occurrence.csv"

)

plt.figure(figsize=(19, 16))

sns.heatmap(

    np.log1p(co_df),

    cmap="Blues",

    cbar_kws={
        "label": "log(1 + số sản phẩm)"
    }

)

plt.title(
    "Ma trận các trạm cùng xuất hiện"
)

save_plot("12_station_co_occurrence")


# ==========================================================
# 10. STATION PAIR RISK
# ==========================================================

pair_records = []

for i, j in combinations(

    range(len(DATE_STATIONS)), 2

):

    products = int(
        co_occurrence[i, j]
    )

    if products == 0:
        continue

    defects = int(
        defect_co_occurrence[i, j]
    )

    pair_records.append({

        "StationA": DATE_STATIONS[i],

        "StationB": DATE_STATIONS[j],

        "Pair": (
            f"{DATE_STATIONS[i]}"
            f" + {DATE_STATIONS[j]}"
        ),

        "Products": products,

        "Defects": defects

    })

pair_stats = add_risk_metrics(
    pd.DataFrame(pair_records)
)

save_table(

    pair_stats,

    "06_station_pair_risk"

)

valid_pairs = pair_stats[
    pair_stats["EnoughSamples"]
]

horizontal_plot(

    valid_pairs,

    "DefectRate",
    "Pair",

    "Top cặp trạm có tỷ lệ lỗi cao",

    "13_station_pair_risk",

    "Tỷ lệ lỗi (%)",

    color="tomato",

    top=TOP_N

)

del A, A_defect
gc.collect()


# ==========================================================
# 11. STATION PATTERNS
# ==========================================================

# Mã hóa tổ hợp trạm bằng bitmask.
# 52 trạm nằm trong giới hạn uint64.

assert len(DATE_STATIONS) <= 64

pattern_codes = np.zeros(

    len(df),

    dtype=np.uint64

)

for i, station in enumerate(
    DATE_STATIONS
):

    flag = df[
        f"{station}_has"
    ].to_numpy(dtype=np.uint64)

    pattern_codes |= (
        flag << np.uint64(i)
    )

df["station_pattern_code"] = (
    pattern_codes
)


def decode_pattern(code):

    code = int(code)

    return " + ".join(

        station

        for i, station in enumerate(
            DATE_STATIONS
        )

        if code & (1 << i)

    ) or "NO_DATE"


pattern_stats = df.groupby(

    "station_pattern_code"

)["Response"].agg(

    Products="size",

    Defects="sum"

).reset_index()

pattern_stats["Pattern"] = (

    pattern_stats["station_pattern_code"]

    .map(decode_pattern)

)

pattern_stats["StationCount"] = (

    pattern_stats["station_pattern_code"]

    .map(lambda x: int(x).bit_count())

)

pattern_stats = add_risk_metrics(
    pattern_stats
)

pattern_stats["PatternID"] = [

    f"P{i:04d}"

    for i in range(
        1, len(pattern_stats) + 1
    )

]

save_table(

    pattern_stats,

    "07_station_patterns"

)

horizontal_plot(

    pattern_stats,

    "Products",
    "PatternID",

    "Top tổ hợp trạm phổ biến nhất",

    "14_station_pattern_frequency",

    "Số sản phẩm",

    top=TOP_N

)

horizontal_plot(

    pattern_stats[
        pattern_stats["EnoughSamples"]
    ],

    "DefectRate",
    "PatternID",

    "Top tổ hợp trạm có tỷ lệ lỗi cao",

    "15_station_pattern_defect_rate",

    "Tỷ lệ lỗi (%)",

    color="tomato",

    top=TOP_N

)


# ==========================================================
# 12. CHI-SQUARE / CRAMER'S V
# ==========================================================

test_records = []

for station in DATE_STATIONS:

    table = pd.crosstab(

        df[f"{station}_has"],

        df["Response"]

    )

    if table.shape != (2, 2):
        continue

    chi2, p, dof, expected = (
        chi2_contingency(
            table,
            correction=False
        )
    )

    n = table.to_numpy().sum()

    cramer_v = np.sqrt(
        chi2 / n
    )

    assumption_ok = (

        expected.min() >= 1

        and (expected < 5).mean()
        <= 0.20

    )

    test_records.append({

        "Station": station,

        "Samples": int(n),

        "ChiSquare": chi2,

        "PValue": p,

        "CramersV": cramer_v,

        "ExpectedMin": expected.min(),

        "AssumptionOK": assumption_ok

    })

tests = pd.DataFrame(test_records)

tests["PAdjusted"] = multipletests(

    tests["PValue"],

    method="holm"

)[1]

tests["Significant"] = (

    (tests["PAdjusted"] < 0.05)

    & tests["AssumptionOK"]

)

tests["LogP"] = -np.log10(

    tests["PAdjusted"].clip(
        lower=1e-300
    )

)

save_table(

    tests,

    "08_station_statistical_tests"

)


# ==========================================================
# FIGURE 16 - CHI-SQUARE
# ==========================================================

plot_data = tests.sort_values(

    "LogP",

    ascending=False

)

fig, ax = plt.subplots(
    figsize=(13, 16)
)

ax.barh(

    plot_data["Station"],

    plot_data["LogP"],

    color=[

        "steelblue" if ok else "gray"

        for ok in plot_data["AssumptionOK"]

    ]

)

ax.axvline(

    -np.log10(0.05),

    color="red",

    linestyle="--"

)

ax.invert_yaxis()

ax.set_xlabel(
    "-log10(p-value hiệu chỉnh Holm)"
)

ax.set_title(
    "Kiểm định Chi-square theo trạm"
)

save_plot("16_station_chi_square")


# ==========================================================
# FIGURE 17 - CRAMER'S V
# ==========================================================

horizontal_plot(

    tests[tests["AssumptionOK"]],

    "CramersV",
    "Station",

    "Mức độ liên hệ giữa trạm và Response",

    "17_station_cramers_v",

    "Cramér's V"

)


# ==========================================================
# 13. STATION RANKING
# ==========================================================

ranking = station_stats.merge(

    tests[[

        "Station",

        "CramersV",

        "PAdjusted",

        "Significant"

    ]],

    on="Station",

    how="left"

)

ranking["RankDefectRate"] = (

    ranking["DefectRate"]

    .rank(
        ascending=False,
        method="min"
    )

)

ranking["RankDefectCount"] = (

    ranking["Defects"]

    .rank(
        ascending=False,
        method="min"
    )

)

ranking["RankCramersV"] = (

    ranking["CramersV"]

    .rank(
        ascending=False,
        method="min"
    )

)

ranking = ranking.sort_values(

    "CramersV",

    ascending=False

)

save_table(

    ranking,

    "09_station_ranking"

)

plot_data = ranking[
    ranking["EnoughSamples"]
]

plt.figure(figsize=(13, 8))

sns.scatterplot(

    data=plot_data,

    x="Coverage",

    y="DefectRate",

    size="Defects",

    hue="Line",

    palette=LINE_COLORS,

    sizes=(30, 500)

)

plt.axhline(

    BASE_RATE,

    color="red",

    linestyle="--"

)

for _, row in plot_data.nlargest(
    10, "DefectRate"
).iterrows():

    plt.annotate(

        row["Station"],

        (
            row["Coverage"],
            row["DefectRate"]
        ),

        fontsize=8

    )

plt.xlabel("Độ phủ (%)")

plt.ylabel("Tỷ lệ lỗi (%)")

plt.title(
    "Đánh giá trạm theo độ phủ và tỷ lệ lỗi"
)

save_plot("18_station_ranking")


# ==========================================================
# 14. SPECIAL ANALYSIS - 12 STATIONS
# ==========================================================

group12 = df[
    df["station_count"] == 12
]

group_other = df[
    df["station_count"] != 12
]

group_comparison = pd.DataFrame([

    {

        "Group": "Exactly 12 stations",

        "Products": len(group12),

        "Defects": int(
            group12["Response"].sum()
        )

    },

    {

        "Group": "Other station counts",

        "Products": len(group_other),

        "Defects": int(
            group_other["Response"].sum()
        )

    }

])

group_comparison = add_risk_metrics(
    group_comparison
)

save_table(

    group_comparison,

    "10_group12_comparison"

)

group12_records = []

for station in DATE_STATIONS:

    col = f"{station}_has"

    mask = group12[col] == 1

    products = int(mask.sum())

    if products == 0:
        continue

    defects = int(

        group12.loc[
            mask, "Response"
        ].sum()

    )

    group12_records.append({

        "Station": station,

        "Products": products,

        "Defects": defects,

        "CoverageInGroup12": (
            products / len(group12)
            * 100
        ),

        "CoverageOutsideGroup12": (
            group_other[col].mean()
            * 100
        )

    })

group12_stats = add_risk_metrics(
    pd.DataFrame(group12_records)
)

group12_stats["CoverageDifference"] = (

    group12_stats["CoverageInGroup12"]

    - group12_stats[
        "CoverageOutsideGroup12"
    ]

)

save_table(

    group12_stats,

    "11_group12_station_analysis"

)


# ==========================================================
# FIGURE 19 - GROUP12 STATION COVERAGE
# ==========================================================

group12_plot = group12_stats.sort_values(

    "CoverageInGroup12",

    ascending=False

)

group12_plot.set_index("Station")[[

    "CoverageInGroup12",

    "CoverageOutsideGroup12"

]].plot(

    kind="bar",

    figsize=(19, 7)

)

plt.ylabel("Độ phủ (%)")

plt.title(
    "So sánh các trạm trong nhóm 12 trạm và nhóm còn lại"
)

save_plot("19_group12_station_coverage")


# ==========================================================
# FIGURE 20 - GROUP12 DEFECT RATE
# ==========================================================

horizontal_plot(

    group12_stats[
        group12_stats["EnoughSamples"]
    ],

    "DefectRate",
    "Station",

    "Tỷ lệ lỗi từng trạm trong nhóm 12 trạm",

    "20_group12_station_defect_rate",

    "Tỷ lệ lỗi (%)",

    color="tomato"

)


# ==========================================================
# FIGURE 21 - GROUP12 PATTERNS
# ==========================================================

patterns12 = pattern_stats[

    pattern_stats["StationCount"] == 12

].copy()

save_table(

    patterns12,

    "12_group12_station_patterns"

)

horizontal_plot(

    patterns12[
        patterns12["EnoughSamples"]
    ],

    "DefectRate",
    "PatternID",

    "Tổ hợp 12 trạm có tỷ lệ lỗi cao",

    "21_group12_pattern_defect_rate",

    "Tỷ lệ lỗi (%)",

    color="tomato",

    top=TOP_N

)


# ==========================================================
# 15. SAVE PRODUCT LEVEL FEATURES
# ==========================================================

df.to_parquet(

    OUT / "station_per_product.parquet",

    index=False

)

print(
    "[SAVED] station_per_product.parquet"
)


# ==========================================================
# 16. FINAL REPORT
# ==========================================================

elapsed = time.time() - START_TIME

print("\n" + "=" * 70)

print("STATION ANALYSIS - FINAL REPORT")

print("=" * 70)

print(f"Tổng sản phẩm: {TOTAL:,}")

print(f"Tổng lỗi: {TOTAL_DEFECTS:,}")

print(f"Tỷ lệ lỗi chung: {BASE_RATE:.4f}%")

print(f"Tổng trạm: {len(STATIONS)}")

print(f"Tổng tổ hợp trạm: {len(pattern_stats):,}")

print(f"Tổng cặp trạm: {len(pair_stats):,}")

print("\nTOP 10 TRẠM THEO TỶ LỆ LỖI")

print(

    valid_stations.nlargest(

        10, "DefectRate"

    )[[

        "Station",

        "Products",

        "Defects",

        "DefectRate",

        "Lift",

        "CI_Lower",

        "CI_Upper"

    ]].to_string(index=False)

)

print("\nTOP 10 TRẠM THEO CRAMER'S V")

print(

    tests.nlargest(

        10, "CramersV"

    )[[

        "Station",

        "CramersV",

        "PAdjusted",

        "Significant"

    ]].to_string(index=False)

)

print("\nPHÂN TÍCH NHÓM 12 TRẠM")

print(
    group_comparison.to_string(index=False)
)

print("\nTOP TỔ HỢP 12 TRẠM")

print(

    patterns12[

        patterns12["EnoughSamples"]

    ].nlargest(

        10, "DefectRate"

    )[[

        "PatternID",

        "Pattern",

        "Products",

        "Defects",

        "DefectRate",

        "Lift"

    ]].to_string(index=False)

)

print("\n" + "=" * 70)

print(f"Thời gian: {elapsed:.2f} giây")

print(f"Thời gian: {elapsed / 60:.2f} phút")

print(f"Output: {OUT}")

print(
    "Số biểu đồ hiện có:",
    len(list(FIGURES.glob("*.png")))
)

print("HOÀN THÀNH STATION ANALYSIS")

print("=" * 70)
