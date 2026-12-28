
from pathlib import Path
from collections import defaultdict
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
    / "20261226_211436"
)

FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 5000
MIN_SUPPORT = 100


# ==========================================
# 2. ĐỌC NHÃN SẢN PHẨM
# ==========================================

# Tận dụng kết quả Missing Analysis đã thực hiện
label_path = OUTPUT / "missing_per_product.csv"

if not label_path.exists():
    label_path = RAW / "train_numeric.csv"

labels = pd.read_csv(
    label_path,
    usecols=["Id", "Response"]
)

assert labels["Id"].is_unique
assert labels["Response"].isin([0, 1]).all()

labels = labels.set_index("Id")["Response"]

TOTAL = len(labels)
FAIL = int(labels.sum())

assert 0 < FAIL < TOTAL

BASELINE = FAIL / TOTAL

print(f"Tổng sản phẩm: {TOTAL:,}")
print(f"Sản phẩm lỗi: {FAIL:,}")
print(f"Tỷ lệ lỗi chung: {BASELINE * 100:.4f}%")


# ==========================================
# 3. XÁC ĐỊNH CÁC TRẠM
# ==========================================

path = RAW / "train_date.csv"

features = [
    c for c in pd.read_csv(path, nrows=0).columns
    if c != "Id"
]

station_cols = {}

for i, name in enumerate(features):

    match = re.fullmatch(
        r"(L\d+_S\d+)_D\d+",
        name
    )

    if not match:
        raise ValueError(f"Không nhận diện được cột: {name}")

    station_cols.setdefault(
        match.group(1), []
    ).append(i)

stations = sorted(
    station_cols,
    key=lambda s: tuple(map(int, re.findall(r"\d+", s)))
)

focus = ["L3_S32", "L3_S33", "L3_S34"]

focus_indices = [
    stations.index(s) for s in focus
]

print(f"Số trạm: {len(stations)}")
print(f"Số đặc trưng Date: {len(features)}")


# ==========================================
# 4. KHỞI TẠO BỘ ĐẾM
# ==========================================

routes = defaultdict(
    lambda: [0, 0, 0.0, 0]
)

transitions = defaultdict(
    lambda: [0, 0, 0.0, 0]
)

neighbors = defaultdict(
    lambda: [0, 0, 0.0, 0]
)

station_present = np.zeros(
    len(stations), dtype=np.int64
)

station_defects = np.zeros(
    len(stations), dtype=np.int64
)

station_equal_time = np.zeros(
    len(stations), dtype=np.int64
)

combo_count = np.zeros(8, dtype=np.int64)
combo_fail = np.zeros(8, dtype=np.int64)

seen = np.zeros(TOTAL, dtype=bool)


# ==========================================
# 5. HÀM TÍNH THỐNG KÊ
# ==========================================

def add(bucket, key, y, duration=np.nan):

    row = bucket[key]

    row[0] += 1
    row[1] += int(y)

    if np.isfinite(duration):
        row[2] += float(duration)
        row[3] += 1


def with_metrics(df):

    denominator = df["products"].replace(0, np.nan)

    df["defect_rate_pct"] = (
        df["defects"] / denominator * 100
    )

    df["coverage_pct"] = (
        df["products"] / TOTAL * 100
    )

    df["defect_coverage_pct"] = (
        df["defects"] / FAIL * 100
    )

    df["lift"] = (
        df["defect_rate_pct"] / (BASELINE * 100)
    )

    return df


def summarize(bucket, keys, duration_name):

    rows = [
        [
            *key,
            n,
            defects,
            duration_sum / duration_n
            if duration_n else np.nan
        ]
        for key, (n, defects, duration_sum, duration_n)
        in bucket.items()
    ]

    df = pd.DataFrame(
        rows,
        columns=keys + [
            "products",
            "defects",
            duration_name
        ]
    )

    return with_metrics(df).sort_values(
        "products", ascending=False
    )


# ==========================================
# 6. ĐỌC DỮ LIỆU THEO CHUNK
# ==========================================

temp_path = OUTPUT / "flow_per_product.csv.tmp"

reader = pd.read_csv(
    path,
    usecols=["Id"] + features,
    dtype={
        **dict.fromkeys(features, "float64"),
        "Id": "int64"
    },
    chunksize=CHUNK_SIZE
)

processed = 0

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
        raise ValueError("Phát hiện timestamp vô hạn")

    # Timestamp đầu tiên và cuối cùng tại mỗi trạm
    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            message="All-NaN slice encountered"
        )

        first = np.column_stack([
            np.nanmin(
                values[:, station_cols[s]],
                axis=1
            )
            for s in stations
        ])

        last = np.column_stack([
            np.nanmax(
                values[:, station_cols[s]],
                axis=1
            )
            for s in stations
        ])

    present = np.isfinite(first)

    n_stations = present.sum(axis=1)

    station_present += present.sum(axis=0)

    station_defects += present[y == 1].sum(axis=0)

    station_equal_time += (
        present & (first == last)
    ).sum(axis=0)

    # Thời gian đầu và cuối của mỗi sản phẩm
    start = np.where(
        present, first, np.inf
    ).min(axis=1)

    end = np.where(
        present, last, -np.inf
    ).max(axis=1)

    start[n_stations == 0] = np.nan
    end[n_stations == 0] = np.nan

    span = end - start

    # Sắp xếp trạm theo timestamp đầu tiên
    order = np.argsort(
        np.where(present, first, np.inf),
        axis=1,
        kind="stable"
    )

    # ======================================
    # 7. PHÂN TÍCH S32 - S33 - S34
    # ======================================

    flags = present[:, focus_indices].astype(np.int64)

    combo = flags @ np.array(
        [4, 2, 1],
        dtype=np.int64
    )

    combo_count += np.bincount(
        combo,
        minlength=8
    )

    combo_fail += np.bincount(
        combo[y == 1],
        minlength=8
    )

    # ======================================
    # 8. TÁI DỰNG TUYẾN SẢN XUẤT
    # ======================================

    route_strings = []
    ties = []

    for i in range(len(chunk)):

        groups = []
        times = []

        for j in order[i, :n_stations[i]]:

            t = first[i, j]

            # Các trạm trùng timestamp được gom cùng nhóm
            if times and t == times[-1]:

                groups[-1].append(stations[j])

            else:

                times.append(t)
                groups.append([stations[j]])

        stages = [
            "+".join(g)
            for g in groups
        ]

        route = (
            ">".join(stages)
            if stages else "NO_DATE"
        )

        route_strings.append(route)

        ties.append(
            sum(len(g) > 1 for g in groups)
        )

        add(
            routes,
            (route,),
            y[i],
            span[i]
        )

        # Phân tích chuyển tiếp giữa các nhóm trạm
        for k in range(len(stages) - 1):

            add(
                transitions,
                (stages[k], stages[k + 1]),
                y[i],
                times[k + 1] - times[k]
            )

        # Các nhóm trạm trước và sau S32
        if flags[i, 0]:

            k = next(
                j for j, g in enumerate(groups)
                if "L3_S32" in g
            )

            before = (
                stages[k - 1]
                if k > 0 else "START"
            )

            after = (
                stages[k + 1]
                if k + 1 < len(stages) else "END"
            )

            add(
                neighbors,
                ("before", before),
                y[i]
            )

            add(
                neighbors,
                ("after", after),
                y[i]
            )

    # Lưu kết quả riêng của từng sản phẩm
    pd.DataFrame({

        "Id": chunk["Id"].to_numpy(),
        "Response": y,
        "route": route_strings,
        "station_count": n_stations,
        "tied_stages": ties,
        "timestamp_start": start,
        "timestamp_end": end,
        "timestamp_span": span,
        "observed_S32": flags[:, 0],
        "observed_S33": flags[:, 1],
        "observed_S34": flags[:, 2]

    }).to_csv(

        temp_path,
        index=False,
        mode="w" if processed == 0 else "a",
        header=processed == 0

    )

    processed += len(chunk)

    if processed % (CHUNK_SIZE * 20) == 0:

        print(
            f"Đã xử lý: {processed:,}/{TOTAL:,}"
        )


if not seen.all():
    raise ValueError("File Date thiếu Id")

temp_path.replace(
    OUTPUT / "flow_per_product.csv"
)


# ==========================================
# 9. TỔNG HỢP KẾT QUẢ
# ==========================================

route_df = summarize(
    routes,
    ["route"],
    "mean_timestamp_span"
)

transition_df = summarize(
    transitions,
    ["from_group", "to_group"],
    "mean_timestamp_gap"
)

neighbor_df = summarize(
    neighbors,
    ["direction", "neighbor_group"],
    "unused_duration"
)

neighbor_df = neighbor_df.drop(
    columns="unused_duration"
)

station_df = with_metrics(pd.DataFrame({

    "station": stations,

    "products": station_present,

    "defects": station_defects,

    "same_timestamp_pct": (
        station_equal_time
        / np.where(
            station_present > 0,
            station_present,
            np.nan
        )
        * 100
    )

}))

focus_df = with_metrics(pd.DataFrame({

    "pattern": [
        f"S32={(i >> 2) & 1} | S33={(i >> 1) & 1} | S34={i & 1}"
        for i in range(8)
    ],

    "products": combo_count,

    "defects": combo_fail

}))


# ==========================================
# 10. XUẤT CSV
# ==========================================

for name, table in [

    ("flow_routes", route_df),

    ("flow_transitions", transition_df),

    ("flow_s32_neighbors", neighbor_df),

    ("flow_station_summary", station_df),

    ("flow_focus_patterns", focus_df)

]:

    table.to_csv(
        OUTPUT / f"{name}.csv",
        index=False
    )


# ==========================================
# 11. TRỰC QUAN HÓA
# ==========================================

def plot_top(
    table,
    label,
    filename,
    title,
    min_support=MIN_SUPPORT
):

    top = table[
        table["products"] >= min_support
    ].nlargest(
        15, "defect_rate_pct"
    ).copy()

    top.to_csv(
        OUTPUT / f"{filename}.csv",
        index=False
    )

    if top.empty:
        return

    names = [
        f"{i + 1}. {str(value)[:55]}"
        for i, value in enumerate(top[label])
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 8),
        sharey=True
    )

    axes[0].barh(
        names,
        top["defect_rate_pct"],
        color="tomato"
    )

    axes[0].axvline(
        BASELINE * 100,
        color="gray",
        linestyle="--"
    )

    axes[0].set_xlabel(
        "Defect rate - Tỷ lệ lỗi (%)"
    )

    axes[0].invert_yaxis()

    axes[1].barh(
        names,
        top["defect_coverage_pct"],
        color="steelblue"
    )

    axes[1].set_xlabel(
        "Defect coverage - Độ bao phủ hàng lỗi (%)"
    )

    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{filename}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


plot_top(
    route_df,
    "route",
    "flow_top_routes",
    "Production Routes - Tuyến quan sát"
)

transition_df["transition"] = (
    transition_df["from_group"]
    + " > "
    + transition_df["to_group"]
)

plot_top(
    transition_df,
    "transition",
    "flow_top_transitions",
    "Transitions - Chuyển tiếp"
)

plot_top(
    focus_df,
    "pattern",
    "flow_focus_comparison",
    "S32/S33/S34 - Mẫu trạm quan sát",
    1
)


# ==========================================
# 12. IN KẾT QUẢ
# ==========================================

print("\n===== S32 / S33 / S34 =====")

print(
    focus_df.sort_values(
        "defect_rate_pct",
        ascending=False
    ).to_string(index=False)
)


print(f"\nĐã xử lý: {processed:,} sản phẩm")

print(
    "Số tuyến có timestamp:",
    int((route_df["route"] != "NO_DATE").sum())
)

print(f"Kết quả: {OUTPUT}")

print("\nHOÀN THÀNH PRODUCTION FLOW")
