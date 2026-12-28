
from pathlib import Path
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

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 5000

FILES = {
    "numeric": "train_numeric.csv",
    "date": "train_date.csv",
    "categorical": "train_categorical.csv"
}


# ==========================================
# 2. ĐỌC NHÃN
# ==========================================

labels = pd.read_csv(
    RAW / "train_numeric.csv",
    usecols=["Id", "Response"]
)

assert labels["Id"].is_unique, "Id bị trùng"
assert labels["Response"].isin([0, 1]).all()

labels = labels.set_index("Id")["Response"]

y_all = labels.to_numpy()

TOTAL = len(labels)
TOTAL_OK = int((y_all == 0).sum())
TOTAL_FAIL = int((y_all == 1).sum())

assert TOTAL_OK > 0 and TOTAL_FAIL > 0

BASELINE = TOTAL_FAIL / TOTAL

print("===== THỐNG KÊ NHÃN =====")
print(f"Tổng sản phẩm: {TOTAL:,}")
print(f"Sản phẩm đạt: {TOTAL_OK:,}")
print(f"Sản phẩm lỗi: {TOTAL_FAIL:,}")
print(f"Tỷ lệ lỗi: {BASELINE * 100:.4f}%")

# Lưu số đặc trưng quan sát của từng sản phẩm
row_observed = {}

feature_counts = {}
summary = []


# ==========================================
# 3. HÀM HỖ TRỢ
# ==========================================

def divide(a, b):

    return np.divide(
        a, b,
        out=np.full(
            np.broadcast(a, b).shape,
            np.nan,
            dtype=float
        ),
        where=np.asarray(b) != 0
    )


def save_fig(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


def build_report(names, obs_ok, obs_fail):

    miss_ok = TOTAL_OK - obs_ok
    miss_fail = TOTAL_FAIL - obs_fail

    df = pd.DataFrame({
        "name": names,
        "observed_ok": obs_ok,
        "observed_fail": obs_fail,
        "missing_ok": miss_ok,
        "missing_fail": miss_fail
    })

    df["observed_count"] = obs_ok + obs_fail
    df["missing_count"] = miss_ok + miss_fail

    df["missing_rate_y0"] = (
        miss_ok / TOTAL_OK * 100
    )

    df["missing_rate_y1"] = (
        miss_fail / TOTAL_FAIL * 100
    )

    df["missing_difference_pp"] = (
        df["missing_rate_y1"]
        - df["missing_rate_y0"]
    )

    df["abs_missing_difference_pp"] = (
        df["missing_difference_pp"].abs()
    )

    df["defect_rate_observed"] = divide(
        obs_fail,
        obs_ok + obs_fail
    ) * 100

    df["defect_rate_missing"] = divide(
        miss_fail,
        miss_ok + miss_fail
    ) * 100

    df["lift_observed"] = (
        df["defect_rate_observed"]
        / (BASELINE * 100)
    )

    df["lift_missing"] = (
        df["defect_rate_missing"]
        / (BASELINE * 100)
    )

    df["defect_coverage_observed_pct"] = (
        obs_fail / TOTAL_FAIL * 100
    )

    return df


# ==========================================
# 4. VẼ CHÊNH LỆCH DỮ LIỆU THIẾU
# ==========================================

def plot_difference(df, kind, level):

    valid = df[
        (df["observed_count"] >= 100)
        & (df["missing_count"] >= 100)
    ]

    top = valid.nlargest(
        15,
        "abs_missing_difference_pp"
    ).sort_values("missing_difference_pp")

    if top.empty:
        return

    colors = [
        "tomato" if v > 0 else "steelblue"
        for v in top["missing_difference_pp"]
    ]

    plt.figure(figsize=(12, 8))

    plt.barh(
        top["name"],
        top["missing_difference_pp"],
        color=colors
    )

    plt.axvline(0, color="black")

    plt.xlabel(
        "Chênh lệch tỷ lệ thiếu: lỗi - đạt (điểm %)"
    )

    plt.title(
        f"Top 15 chênh lệch dữ liệu thiếu - {kind} - {level}"
    )

    save_fig(
        f"missing_{kind}_{level}_difference.png"
    )


# ==========================================
# 5. PHÂN TÍCH ĐỘ PHỦ THEO HÀNG
# ==========================================

def analyze_row_coverage(kind, counts, n_features):
    counts = np.asarray(counts, dtype=np.int64)
    hist_ok = np.bincount(
        counts[y_all == 0],
        minlength=n_features + 1
    )

    hist_fail = np.bincount(
        counts[y_all == 1],
        minlength=n_features + 1
    )

    df = pd.DataFrame({
        "observed_features":
            np.arange(n_features + 1),

        "products_y0": hist_ok,
        "products_y1": hist_fail,

        "products":
            hist_ok + hist_fail,

        "percentage_y0":
            hist_ok / TOTAL_OK * 100,

        "percentage_y1":
            hist_fail / TOTAL_FAIL * 100,

        "defect_rate_pct":
            divide(hist_fail, hist_ok + hist_fail) * 100
    })

    df.to_csv(
        OUTPUT / f"missing_{kind}_row_coverage.csv",
        index=False
    )

    plt.figure(figsize=(13, 6))

    plt.plot(
        df["observed_features"],
        df["percentage_y0"],
        label="Sản phẩm đạt",
        color="steelblue"
    )

    plt.plot(
        df["observed_features"],
        df["percentage_y1"],
        label="Sản phẩm lỗi",
        color="tomato"
    )

    plt.xlabel("Số đặc trưng không bị NaN")
    plt.ylabel("Tỷ lệ sản phẩm trong từng lớp (%)")
    plt.title(f"Phân phối độ phủ theo sản phẩm - {kind}")

    plt.legend()

    save_fig(
        f"missing_{kind}_row_coverage.png"
    )

    # Thống kê số đặc trưng có giá trị theo lớp
    for cls in [0, 1]:

        values = counts[y_all == cls]

        summary.append({
            "data_type": kind,
            "Response": cls,
            "products": len(values),
            "mean_observed": values.mean(),
            "median_observed": np.median(values),
            "q1_observed": np.percentile(values, 25),
            "q3_observed": np.percentile(values, 75),
            "mean_missing": n_features - values.mean(),
            "missing_rate_pct":
                (1 - values.mean() / n_features) * 100
        })


# ==========================================
# 6. ĐỌC VÀ PHÂN TÍCH TỪNG FILE
# ==========================================

for kind, filename in FILES.items():

    print(f"\n===== PHÂN TÍCH {kind.upper()} =====")

    path = RAW / filename

    columns = pd.read_csv(path, nrows=0).columns

    features = [
        c for c in columns
        if c not in ["Id", "Response"]
    ]

    n_features = len(features)

    feature_counts[kind] = n_features

    # Số lần có dữ liệu của từng đặc trưng
    obs_ok = np.zeros(n_features, dtype=np.int64)
    obs_fail = np.zeros(n_features, dtype=np.int64)

    # Số đặc trưng quan sát của từng sản phẩm
    counts = np.zeros(TOTAL, dtype=np.uint16)

    # Kiểm tra Id để tránh ghép sai dữ liệu
    seen = np.zeros(TOTAL, dtype=bool)

    # Nhóm các đặc trưng theo trạm
    stations = {}

    for i, feature in enumerate(features):

        station = "_".join(
            feature.split("_")[:2]
        )

        stations.setdefault(station, []).append(i)

    station_names = list(stations)

    station_ok = np.zeros(
        len(stations), dtype=np.int64
    )

    station_fail = np.zeros(
        len(stations), dtype=np.int64
    )

    dtype = {
        c: str if kind == "categorical" else "float32"
        for c in features
    }

    dtype["Id"] = "int64"

    reader = pd.read_csv(
        path,
        usecols=["Id"] + features,
        chunksize=CHUNK_SIZE,
        dtype=dtype
    )

    processed = 0

    for chunk in reader:

        positions = labels.index.get_indexer(
            chunk["Id"]
        )

        if (positions < 0).any():
            raise ValueError("Id không tồn tại trong labels")

        if (
            seen[positions].any()
            or len(np.unique(positions)) != len(positions)
        ):
            raise ValueError("Id bị trùng")

        seen[positions] = True

        y = y_all[positions]

        # True: Có dữ liệu
        # False: NaN
        observed = (
            chunk[features].notna().to_numpy()
        )

        # Thống kê theo từng đặc trưng
        obs_ok += observed[y == 0].sum(axis=0)
        obs_fail += observed[y == 1].sum(axis=0)

        # Thống kê theo từng sản phẩm
        counts[positions] = observed.sum(axis=1)

        # Thống kê theo từng trạm
        for j, indices in enumerate(stations.values()):

            present = observed[:, indices].any(axis=1)

            station_ok[j] += (
                present & (y == 0)
            ).sum()

            station_fail[j] += (
                present & (y == 1)
            ).sum()

        processed += len(chunk)

        if processed % (CHUNK_SIZE * 20) == 0:

            print(
                f"Đã xử lý {processed:,}/{TOTAL:,} sản phẩm"
            )

    if not seen.all():
        raise ValueError(f"{filename} thiếu Id")

    # Lưu độ phủ từng sản phẩm
    row_observed[kind] = counts

    # Báo cáo theo đặc trưng
    feature_report = build_report(
        features, obs_ok, obs_fail
    )

    feature_report.to_csv(
        OUTPUT / f"missing_{kind}_features.csv",
        index=False
    )

    # Báo cáo theo trạm
    station_report = build_report(
        station_names,
        station_ok,
        station_fail
    )

    station_report.to_csv(
        OUTPUT / f"missing_{kind}_stations.csv",
        index=False
    )

    # Vẽ biểu đồ
    plot_difference(
        feature_report, kind, "feature"
    )

    plot_difference(
        station_report, kind, "station"
    )

    analyze_row_coverage(
        kind, counts, n_features
    )

    print(f"[OK] Đã xử lý {processed:,} sản phẩm")


# ==========================================
# 7. TỔNG HỢP ĐỘ PHỦ TOÀN DATASET
# ==========================================

all_features = sum(feature_counts.values())

row_df = pd.DataFrame({
    "Id": labels.index,
    "Response": y_all
})

for kind in FILES:

    row_df[f"observed_{kind}"] = row_observed[kind]

    row_df[f"missing_{kind}"] = (
        feature_counts[kind] - row_observed[kind]
    )

row_df["observed_total"] = row_df[
    [f"observed_{kind}" for kind in FILES]
].sum(axis=1)

row_df["missing_total"] = (
    all_features - row_df["observed_total"]
)

row_df["missing_rate_pct"] = (
    row_df["missing_total"] / all_features * 100
)

row_df.to_csv(
    OUTPUT / "missing_per_product.csv",
    index=False
)

analyze_row_coverage(
    "total",
    row_df["observed_total"].to_numpy(),
    all_features
)


# ==========================================
# 8. SO SÁNH ĐỘ THIẾU GIỮA HAI LỚP
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "missing_summary_by_class.csv",
    index=False
)

pivot = summary_df.pivot(
    index="data_type",
    columns="Response",
    values="missing_rate_pct"
)

pivot = pivot.reindex(
    ["numeric", "date", "categorical", "total"]
)

pivot.plot(
    kind="bar",
    figsize=(12, 6),
    color=["steelblue", "tomato"]
)

plt.title("So sánh tỷ lệ thiếu giữa hai lớp")
plt.xlabel("Nhóm dữ liệu")
plt.ylabel("Tỷ lệ thiếu (%)")

plt.legend([
    "Sản phẩm đạt",
    "Sản phẩm lỗi"
])

plt.xticks(rotation=0)

save_fig("missing_comparison_by_class.png")


# ==========================================
# 9. HIỂN THỊ KẾT QUẢ
# ==========================================

print("\n===== KẾT QUẢ TỔNG HỢP =====")

print(summary_df.to_string(index=False))

print("\nHOÀN THÀNH MISSING ANALYSIS")

print(f"Thư mục CSV: {OUTPUT}")
print(f"Thư mục biểu đồ: {FIGURES}")
