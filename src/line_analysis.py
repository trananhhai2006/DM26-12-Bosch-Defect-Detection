
from pathlib import Path
from collections import Counter
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. CẤU HÌNH
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"

if not RAW.exists():
    RAW = ROOT / "raw"

OUTPUT = (
    ROOT / "results" / "data_understanding"
    / "line_analysis"
)

FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 5000
LINES = ["L0", "L1", "L2", "L3"]

plt.rcParams["font.family"] = "DejaVu Sans"

print("=" * 60)
print("LINE ANALYSIS - PHÂN TÍCH DÂY CHUYỀN")
print("=" * 60)


# ==========================================
# 2. THỐNG KÊ CẤU TRÚC DÂY CHUYỀN
# ==========================================

files = {
    "Numeric": RAW / "train_numeric.csv",
    "Categorical": RAW / "train_categorical.csv",
    "Date": RAW / "train_date.csv"
}

structure_rows = []

for feature_type, path in files.items():

    if not path.exists():
        raise FileNotFoundError(path)

    columns = pd.read_csv(path, nrows=0).columns

    for col in columns:

        match = re.match(r"^(L\d+)_(S\d+)_", col)

        if match:
            structure_rows.append({
                "line": match.group(1),
                "station": match.group(2),
                "feature": col,
                "type": feature_type
            })

structure_df = pd.DataFrame(structure_rows)

line_structure = (
    structure_df.groupby("line")
    .agg(
        station_count=("station", "nunique"),
        total_features=("feature", "count")
    )
)

feature_counts = pd.crosstab(
    structure_df["line"],
    structure_df["type"]
)

line_structure = (
    line_structure.join(feature_counts)
    .reindex(LINES)
    .fillna(0)
    .astype(int)
)

line_structure["feature_share_pct"] = (
    line_structure["total_features"]
    / line_structure["total_features"].sum()
    * 100
)

line_structure.to_csv(
    OUTPUT / "01_line_structure.csv"
)

print("\n===== CẤU TRÚC DÂY CHUYỀN =====")
print(line_structure.to_string())


# ==========================================
# 3. ĐỌC NHÃN SẢN PHẨM
# ==========================================

labels = pd.read_csv(
    RAW / "train_numeric.csv",
    usecols=["Id", "Response"]
)

assert labels["Id"].is_unique
assert labels["Response"].isin([0, 1]).all()

labels = labels.set_index("Id")["Response"]

TOTAL = len(labels)
FAIL = int(labels.sum())
PASS = TOTAL - FAIL

assert 0 < FAIL < TOTAL

BASELINE = FAIL / TOTAL

print(f"\nTổng sản phẩm: {TOTAL:,}")
print(f"Sản phẩm lỗi: {FAIL:,}")
print(f"Sản phẩm không lỗi: {PASS:,}")
print(f"Tỷ lệ lỗi chung: {BASELINE * 100:.4f}%")


# ==========================================
# 4. XÁC ĐỊNH CỘT DATE THEO LINE
# ==========================================

date_path = RAW / "train_date.csv"

features = [
    c for c in pd.read_csv(date_path, nrows=0).columns
    if c != "Id"
]

line_indices = {
    line: [
        i for i, col in enumerate(features)
        if col.startswith(f"{line}_")
    ]
    for line in LINES
}

assert all(line_indices.values())

assert sum(
    len(v) for v in line_indices.values()
) == len(features)

for line, indices in line_indices.items():
    print(f"{line}: {len(indices)} thuộc tính Date")


# ==========================================
# 5. KHỞI TẠO BỘ ĐẾM
# ==========================================

seen = np.zeros(TOTAL, dtype=bool)

line_present = np.zeros(4, dtype=np.int64)
line_defects = np.zeros(4, dtype=np.int64)

line_missing = np.zeros(4, dtype=np.int64)
line_observed = np.zeros(4, dtype=np.int64)

transition_count = Counter()
transition_fail = Counter()

route_count = Counter()
route_fail = Counter()

first_count = Counter()
last_count = Counter()

combo_count = Counter()
combo_fail = Counter()

processed = 0

temp_path = OUTPUT / "line_per_product.csv.tmp"


# ==========================================
# 6. ĐỌC DỮ LIỆU THEO CHUNK
# ==========================================

reader = pd.read_csv(
    date_path,
    usecols=["Id"] + features,
    chunksize=CHUNK_SIZE,
    dtype={
        "Id": "int64",
        **dict.fromkeys(features, "float64")
    }
)

for chunk in reader:

    pos = labels.index.get_indexer(chunk["Id"])

    if (
        (pos < 0).any()
        or seen[pos].any()
        or len(np.unique(pos)) != len(pos)
    ):
        raise ValueError("Id không hợp lệ hoặc bị trùng")

    seen[pos] = True

    y = labels.iloc[pos].to_numpy()

    values = chunk[features].to_numpy()

    if np.isinf(values).any():
        raise ValueError("Timestamp vô hạn")

    # Thống kê dữ liệu thiếu theo từng Line

    for j, line in enumerate(LINES):

        block = values[:, line_indices[line]]

        line_missing[j] += np.isnan(block).sum()
        line_observed[j] += np.isfinite(block).sum()

    # Timestamp đầu và cuối của từng Line

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered"
        )

        first = np.column_stack([
            np.nanmin(
                values[:, line_indices[line]],
                axis=1
            )
            for line in LINES
        ])

        last = np.column_stack([
            np.nanmax(
                values[:, line_indices[line]],
                axis=1
            )
            for line in LINES
        ])

    present = np.isfinite(first)

    duration = last - first

    line_present += present.sum(axis=0)

    line_defects += present[y == 1].sum(axis=0)

    line_count = present.sum(axis=1)

    start = np.where(
        present, first, np.inf
    ).min(axis=1)

    end = np.where(
        present, last, -np.inf
    ).max(axis=1)

    start[line_count == 0] = np.nan
    end[line_count == 0] = np.nan

    total_span = end - start

    order = np.argsort(
        np.where(present, first, np.inf),
        axis=1,
        kind="stable"
    )

    route_strings = []
    combo_strings = []
    tied_stages = []

    # ======================================
    # 7. TÁI DỰNG LUỒNG DÂY CHUYỀN
    # ======================================

    for i in range(len(chunk)):

        groups = []
        times = []

        for j in order[i, :line_count[i]]:

            t = first[i, j]

            # Gom các Line có timestamp đầu giống nhau

            if times and t == times[-1]:
                groups[-1].append(LINES[j])

            else:
                times.append(t)
                groups.append([LINES[j]])

        stages = ["+".join(g) for g in groups]

        route = (
            ">".join(stages)
            if stages else "NO_DATE"
        )

        combo = "+".join([
            line
            for j, line in enumerate(LINES)
            if present[i, j]
        ]) or "NO_DATE"

        route_strings.append(route)
        combo_strings.append(combo)

        tied_stages.append(
            sum(len(g) > 1 for g in groups)
        )

        route_count[route] += 1
        route_fail[route] += int(y[i])

        combo_count[combo] += 1
        combo_fail[combo] += int(y[i])

        if stages:

            first_count[stages[0]] += 1
            last_count[stages[-1]] += 1

        for k in range(len(stages) - 1):

            edge = (stages[k], stages[k + 1])

            transition_count[edge] += 1
            transition_fail[edge] += int(y[i])

    # ======================================
    # 8. LƯU KẾT QUẢ TỪNG SẢN PHẨM
    # ======================================

    result = pd.DataFrame({
        "Id": chunk["Id"].to_numpy(),
        "Response": y,
        "line_count": line_count,
        "line_route": route_strings,
        "line_combination": combo_strings,
        "tied_stages": tied_stages,
        "timestamp_start": start,
        "timestamp_end": end,
        "timestamp_span": total_span
    })

    for j, line in enumerate(LINES):

        result[f"{line}_observed"] = (
            present[:, j].astype(int)
        )

        result[f"{line}_first"] = first[:, j]

        result[f"{line}_last"] = last[:, j]

        result[f"{line}_span"] = duration[:, j]

    result.to_csv(
        temp_path,
        index=False,
        mode="w" if processed == 0 else "a",
        header=processed == 0
    )

    processed += len(chunk)

    if processed % (CHUNK_SIZE * 20) == 0:

        print(
            f"Đã xử lý: {processed:,}/{TOTAL:,}"
            f" ({processed / TOTAL * 100:.2f}%)"
        )

assert seen.all(), "File Date thiếu Id"
assert processed == TOTAL

product_path = OUTPUT / "line_per_product.csv"

temp_path.replace(product_path)


# ==========================================
# 9. HÀM TÍNH CHỈ SỐ
# ==========================================

def with_metrics(df):

    df = df.copy()

    denominator = df["products"].replace(0, np.nan)

    df["non_defects"] = (
        df["products"] - df["defects"]
    )

    df["coverage_pct"] = (
        df["products"] / TOTAL * 100
    )

    df["defect_rate_pct"] = (
        df["defects"] / denominator * 100
    )

    df["defect_coverage_pct"] = (
        df["defects"] / FAIL * 100
    )

    df["lift"] = (
        df["defect_rate_pct"] / (BASELINE * 100)
    )

    return df


# ==========================================
# 10. TỔNG HỢP THỐNG KÊ THEO LINE
# ==========================================

line_df = with_metrics(pd.DataFrame({

    "line": LINES,

    "products": line_present,

    "defects": line_defects,

    "products_without_date": TOTAL - line_present,

    "missing_date_values": line_missing,

    "observed_date_values": line_observed,

    "missing_date_pct": (
        line_missing
        / (line_missing + line_observed)
        * 100
    )
}))

line_df = line_df.merge(
    line_structure.reset_index(),
    on="line",
    how="left"
)

line_df.to_csv(
    OUTPUT / "02_line_summary.csv",
    index=False
)

print("\n===== THỐNG KÊ DÂY CHUYỀN =====")
print(line_df.round(4).to_string(index=False))


# ==========================================
# 11. THỐNG KÊ MÔ TẢ THỜI GIAN
# ==========================================

time_columns = [
    "timestamp_span",
    "L0_span",
    "L1_span",
    "L2_span",
    "L3_span",
    "line_count"
]

product_df = pd.read_csv(
    product_path,
    usecols=["Response"] + time_columns
)


def describe_series(series):

    s = series.dropna()

    if s.empty:
        return {"count": 0}

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = (
        (s < lower) | (s > upper)
    ).sum()

    return {
        "count": len(s),
        "missing": int(series.isna().sum()),
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "p01": s.quantile(0.01),
        "p05": s.quantile(0.05),
        "q1": q1,
        "median": s.median(),
        "q3": q3,
        "p95": s.quantile(0.95),
        "p99": s.quantile(0.99),
        "max": s.max(),
        "iqr": iqr,
        "skewness": s.skew(),
        "kurtosis": s.kurt(),
        "zero_count": int((s == 0).sum()),
        "outlier_count": int(outliers),
        "outlier_pct": outliers / len(s) * 100
    }


statistics = []

groups = {
    "All": product_df,
    "Non_Defect": product_df[
        product_df["Response"] == 0
    ],
    "Defect": product_df[
        product_df["Response"] == 1
    ]
}

for group_name, data in groups.items():

    for col in time_columns:

        statistics.append({
            "group": group_name,
            "feature": col,
            **describe_series(data[col])
        })

time_df = pd.DataFrame(statistics)

time_df.to_csv(
    OUTPUT / "03_time_descriptive_statistics.csv",
    index=False
)

print("\n===== THỐNG KÊ MÔ TẢ THỜI GIAN =====")

print(
    time_df[time_df["group"] == "All"]
    .round(4)
    .to_string(index=False)
)


# ==========================================
# 12. PHÂN PHỐI SỐ LINE MỖI SẢN PHẨM
# ==========================================

count_df = (
    product_df.groupby("line_count")
    .agg(
        products=("Response", "size"),
        defects=("Response", "sum")
    )
    .reindex(range(5), fill_value=0)
    .reset_index()
)

count_df = with_metrics(count_df)

count_df.to_csv(
    OUTPUT / "04_line_count_distribution.csv",
    index=False
)


# ==========================================
# 13. THỐNG KÊ TỔ HỢP VÀ TUYẾN LINE
# ==========================================

def summarize_counter(counts, fails, key):

    df = pd.DataFrame([
        {
            key: name,
            "products": n,
            "defects": fails[name]
        }
        for name, n in counts.items()
    ])

    df = with_metrics(df)

    df = df.sort_values(
        "products", ascending=False
    ).reset_index(drop=True)

    df["cumulative_coverage_pct"] = (
        df["products"].cumsum() / TOTAL * 100
    )

    return df


combo_df = summarize_counter(
    combo_count,
    combo_fail,
    "combination"
)

route_df = summarize_counter(
    route_count,
    route_fail,
    "route"
)

combo_df.to_csv(
    OUTPUT / "05_line_combinations.csv",
    index=False
)

route_df.to_csv(
    OUTPUT / "06_line_routes.csv",
    index=False
)


# ==========================================
# 14. THỐNG KÊ CHUYỂN TIẾP
# ==========================================

transition_df = pd.DataFrame([
    {
        "from_group": edge[0],
        "to_group": edge[1],
        "products": n,
        "defects": transition_fail[edge]
    }
    for edge, n in transition_count.items()
], columns=[
    "from_group",
    "to_group",
    "products",
    "defects"
])

transition_df = with_metrics(transition_df)

transition_df = transition_df.sort_values(
    "products", ascending=False
)

transition_df.to_csv(
    OUTPUT / "07_line_transitions.csv",
    index=False
)

boundary_df = pd.DataFrame([
    {
        "line_group": group,
        "first_products": first_count[group],
        "last_products": last_count[group]
    }
    for group in sorted(
        set(first_count) | set(last_count)
    )
])

boundary_df.to_csv(
    OUTPUT / "08_first_last_line.csv",
    index=False
)


# ==========================================
# 15. HÀM VẼ BIỂU ĐỒ
# ==========================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def plot_bar(
    table, x, y, title, ylabel, filename,
    color="steelblue", baseline=None
):

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        table[x].astype(str),
        table[y],
        color=color
    )

    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel)

    ax.bar_label(bars, fmt="%.2f", padding=3)

    ax.grid(axis="y", alpha=0.2)

    if baseline is not None:

        ax.axhline(
            baseline,
            color="red",
            linestyle="--",
            label="Tỷ lệ lỗi chung"
        )

        ax.legend()

    ax.margins(y=0.15)

    save_figure(filename)


# ==========================================
# 16. BIỂU ĐỒ CẤU TRÚC DÂY CHUYỀN
# ==========================================

plot_bar(
    line_df,
    "line",
    "station_count",
    "Số trạm theo dây chuyền",
    "Số trạm",
    "01_station_count.png"
)

line_structure[
    ["Numeric", "Categorical", "Date"]
].plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6),
    color=["steelblue", "orange", "seagreen"],
    rot=0
)

plt.title("Cấu trúc thuộc tính theo dây chuyền")
plt.ylabel("Số thuộc tính")

save_figure("02_feature_structure.png")


# ==========================================
# 17. BIỂU ĐỒ ĐỘ BAO PHỦ
# ==========================================

plot_bar(
    line_df,
    "line",
    "products",
    "Số sản phẩm có ghi nhận theo dây chuyền",
    "Số sản phẩm",
    "03_line_products.png"
)

plot_bar(
    line_df,
    "line",
    "coverage_pct",
    "Độ bao phủ của từng dây chuyền",
    "Độ bao phủ (%)",
    "04_line_coverage.png"
)

plot_bar(
    line_df,
    "line",
    "missing_date_pct",
    "Tỷ lệ thiếu dữ liệu Date theo dây chuyền",
    "Tỷ lệ thiếu (%)",
    "05_line_missing.png",
    "orange"
)


# ==========================================
# 18. BIỂU ĐỒ PHÂN TÍCH LỖI
# ==========================================

plot_bar(
    line_df,
    "line",
    "defects",
    "Số sản phẩm lỗi theo dây chuyền",
    "Số sản phẩm lỗi",
    "06_line_defects.png",
    "tomato"
)

plot_bar(
    line_df,
    "line",
    "defect_rate_pct",
    "Tỷ lệ lỗi theo dây chuyền",
    "Tỷ lệ lỗi (%)",
    "07_line_defect_rate.png",
    "tomato",
    BASELINE * 100
)

plot_bar(
    line_df,
    "line",
    "lift",
    "Mức độ rủi ro tương đối theo dây chuyền",
    "Lift",
    "08_line_lift.png",
    "purple",
    1
)


# ==========================================
# 19. PHÂN PHỐI SỐ DÂY CHUYỀN
# ==========================================

plot_bar(
    count_df,
    "line_count",
    "products",
    "Số dây chuyền có ghi nhận trên mỗi sản phẩm",
    "Số sản phẩm",
    "09_line_count_distribution.png"
)

plot_bar(
    count_df,
    "line_count",
    "defect_rate_pct",
    "Tỷ lệ lỗi theo số dây chuyền",
    "Tỷ lệ lỗi (%)",
    "10_line_count_defect_rate.png",
    "tomato",
    BASELINE * 100
)


# ==========================================
# 20. BIỂU ĐỒ PHÂN PHỐI THỜI GIAN
# ==========================================

for line in LINES:

    s = product_df[f"{line}_span"].dropna()

    if s.empty:
        continue

    p99 = s.quantile(0.99)

    plt.figure(figsize=(10, 6))

    plt.hist(
        s[s <= p99],
        bins=50,
        color="steelblue",
        edgecolor="white"
    )

    plt.title(
        f"Phân phối khoảng thời gian quan sát {line}"
    )

    plt.xlabel("Timestamp span (đơn vị gốc)")
    plt.ylabel("Số sản phẩm")

    plt.text(
        0.98, 0.95,
        "Hiển thị đến P99",
        transform=plt.gca().transAxes,
        ha="right",
        va="top"
    )

    save_figure(f"11_duration_{line}.png")


# ==========================================
# 21. BOXPLOT SO SÁNH LỖI VÀ KHÔNG LỖI
# ==========================================

for line in LINES:

    col = f"{line}_span"

    normal = product_df.loc[
        product_df["Response"] == 0, col
    ].dropna()

    defect = product_df.loc[
        product_df["Response"] == 1, col
    ].dropna()

    if normal.empty or defect.empty:
        continue

    plt.figure(figsize=(8, 6))

    plt.boxplot(
        [normal, defect],
        showfliers=False
    )

    plt.xticks(
        [1, 2],
        ["Không lỗi", "Có lỗi"]
    )

    plt.title(f"So sánh khoảng thời gian tại {line}")
    plt.ylabel("Timestamp span (đơn vị gốc)")

    save_figure(f"12_boxplot_{line}.png")


# ==========================================
# 22. TOP TUYẾN DÂY CHUYỀN PHỔ BIẾN
# ==========================================

top_routes = route_df[
    route_df["route"] != "NO_DATE"
].head(15)

if not top_routes.empty:

    plt.figure(figsize=(12, 7))

    plt.barh(
        top_routes["route"],
        top_routes["products"],
        color="steelblue"
    )

    plt.gca().invert_yaxis()

    plt.title("Top 15 tuyến dây chuyền phổ biến")
    plt.xlabel("Số sản phẩm")

    save_figure("13_top_line_routes.png")


# ==========================================
# 23. TOP TUYẾN CÓ TỶ LỆ LỖI CAO
# ==========================================

risk_routes = route_df[
    (route_df["products"] >= 100)
    & (route_df["route"] != "NO_DATE")
].nlargest(15, "defect_rate_pct")

if not risk_routes.empty:

    plt.figure(figsize=(12, 7))

    plt.barh(
        risk_routes["route"],
        risk_routes["defect_rate_pct"],
        color="tomato"
    )

    plt.axvline(
        BASELINE * 100,
        color="gray",
        linestyle="--"
    )

    plt.gca().invert_yaxis()

    plt.title("Top tuyến có tỷ lệ lỗi cao")
    plt.xlabel("Tỷ lệ lỗi (%)")

    save_figure("14_high_risk_routes.png")


# ==========================================
# 24. MA TRẬN CHUYỂN TIẾP DÂY CHUYỀN
# ==========================================

if not transition_df.empty:

    matrix = transition_df.pivot_table(
        index="from_group",
        columns="to_group",
        values="products",
        aggfunc="sum",
        fill_value=0
    )

    matrix.to_csv(
        OUTPUT / "09_transition_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 9))

    im = ax.imshow(
        np.log1p(matrix.to_numpy()),
        cmap="Blues",
        aspect="auto"
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))

    ax.set_xticklabels(
        matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(matrix.index)

    ax.set_xlabel("Nhóm dây chuyền tiếp theo")
    ax.set_ylabel("Nhóm dây chuyền trước đó")

    ax.set_title("Ma trận chuyển tiếp dây chuyền")

    fig.colorbar(im, label="log(1 + số sản phẩm)")

    save_figure("15_transition_heatmap.png")


# ==========================================
# 25. NHẬN XÉT TỰ ĐỘNG
# ==========================================

max_station = line_df.loc[
    line_df["station_count"].idxmax()
]

max_feature = line_df.loc[
    line_df["total_features"].idxmax()
]

max_coverage = line_df.loc[
    line_df["coverage_pct"].idxmax()
]

max_risk = line_df.loc[
    line_df["defect_rate_pct"].idxmax()
]

max_defect = line_df.loc[
    line_df["defects"].idxmax()
]

no_date = int(
    (product_df["line_count"] == 0).sum()
)

observed_routes = route_df[
    route_df["route"] != "NO_DATE"
]

comments = [

    "# NHẬN XÉT PHÂN TÍCH DÂY CHUYỀN",

    f"Tổng số sản phẩm: {TOTAL:,}.",

    f"Tổng số sản phẩm lỗi: {FAIL:,}.",

    f"Tỷ lệ lỗi chung: {BASELINE * 100:.4f}%.",

    f"{max_station['line']} có nhiều trạm nhất: "
    f"{max_station['station_count']} trạm.",

    f"{max_feature['line']} có nhiều thuộc tính nhất: "
    f"{max_feature['total_features']} thuộc tính.",

    f"{max_coverage['line']} có độ bao phủ lớn nhất: "
    f"{max_coverage['coverage_pct']:.4f}%.",

    f"{max_risk['line']} có tỷ lệ lỗi cao nhất: "
    f"{max_risk['defect_rate_pct']:.4f}%, "
    f"Lift = {max_risk['lift']:.4f}.",

    f"{max_defect['line']} ghi nhận nhiều sản phẩm lỗi nhất: "
    f"{max_defect['defects']:,} sản phẩm.",

    f"Số tuyến quan sát khác nhau: "
    f"{len(observed_routes):,}.",

    f"Số sản phẩm không có timestamp: {no_date:,} "
    f"({no_date / TOTAL * 100:.4f}%).",

    "Các dây chuyền không phải nhóm độc lập. "
    "Một sản phẩm có thể xuất hiện tại nhiều Line.",

    "Không có timestamp không đồng nghĩa chắc chắn "
    "sản phẩm không đi qua dây chuyền.",

    "Khoảng thời gian last - first chỉ phản ánh "
    "khoảng thời gian quan sát, không khẳng định "
    "thời gian gia công thực tế.",

    "Các Line có cùng timestamp đầu tiên được gom nhóm "
    "để tránh áp đặt thứ tự không có căn cứ.",

    "Tỷ lệ lỗi cao không chứng minh dây chuyền "
    "là nguyên nhân gây lỗi.",

    "Thống kê ngoại lai bằng IQR chỉ phục vụ khảo sát, "
    "không tự động xóa dữ liệu.",

    "Các thống kê sử dụng Response chỉ phục vụ EDA. "
    "Nếu dùng làm đặc trưng mô hình, phải tính từ "
    "tập train để tránh data leakage."
]

if not observed_routes.empty:

    top = observed_routes.iloc[0]

    comments.append(
        f"Tuyến phổ biến nhất: {top['route']}, "
        f"{top['products']:,} sản phẩm, "
        f"độ bao phủ {top['coverage_pct']:.4f}%."
    )

report = "\n\n".join(comments)

(OUTPUT / "10_line_analysis_report.md").write_text(
    report,
    encoding="utf-8"
)

print("\n" + report)

print("\n" + "=" * 60)
print("HOÀN THÀNH LINE ANALYSIS")
print(f"Đã xử lý: {processed:,}/{TOTAL:,}")
print(f"Kết quả: {OUTPUT}")
print("=" * 60)
