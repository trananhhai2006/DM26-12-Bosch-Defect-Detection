
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "data_understanding" / "20261226_211436"
OUTPUT = RESULT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

RAW = ROOT / "data" / "raw"

if not RAW.exists():
    RAW = ROOT / "raw"

TYPES = ["numeric", "date", "categorical"]


# ==========================================
# HÀM HỖ TRỢ
# ==========================================

def read_result(filename):
    files = list(RESULT.rglob(filename))

    if not files:
        raise FileNotFoundError(filename)

    if len(files) > 1:
        raise ValueError(f"Có nhiều file tên {filename}")

    return pd.read_csv(files[0])


def col(df, *names, required=True):
    mapping = {str(c).lower(): c for c in df.columns}

    for name in names:
        if name.lower() in mapping:
            return mapping[name.lower()]

    if required:
        raise KeyError(
            f"Không tìm thấy {names}. Cột hiện có: {list(df.columns)}"
        )

    return None


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        OUTPUT / filename,
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()


def top_plot(df, name, value, title, filename, xlabel):
    top = df.dropna(subset=[value]).nlargest(15, value)

    if top.empty:
        return

    top.to_csv(
        OUTPUT / filename.replace(".png", ".csv"),
        index=False
    )

    plt.figure(figsize=(13, 8))

    plt.barh(
        top[name].astype(str),
        top[value],
        color="steelblue"
    )

    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel(xlabel)

    save_plot(filename)


def run(title, fn, *args):
    print(f"\n===== {title} =====")

    try:
        fn(*args)
        print("[OK]")
    except (KeyError, FileNotFoundError, ValueError) as e:
        print(f"[CẦN KIỂM TRA] {e}")


# ==========================================
# 1. ĐỌC NHÃN
# ==========================================

labels = pd.read_csv(
    RAW / "train_numeric.csv",
    usecols=["Id", "Response"]
)

assert labels["Id"].is_unique
assert labels["Response"].isin([0, 1]).all()

TOTAL = len(labels)

baseline = labels["Response"].mean() * 100

print(f"Tổng sản phẩm: {TOTAL:,}")
print(f"Tỷ lệ lỗi chung: {baseline:.4f}%")


# ==========================================
# 2. PHÂN TÍCH MẪU TRẠM SẢN XUẤT
# ==========================================

def analyze_patterns(kind):

    df = read_result(
        f"train_{kind}_station_patterns.csv"
    )

    pattern = col(df, "observed_station_pattern")
    products = col(df, "products")

    defects = col(
        df,
        "defects",
        "defect_products",
        "defective_products",
        "failed_products",
        "defect_count",
        required=False
    )

    df[products] = pd.to_numeric(
        df[products], errors="coerce"
    )

    df = df[df[products] >= 100].copy()

    if defects is not None:

        df["defect_rate_pct"] = (
            pd.to_numeric(df[defects], errors="coerce")
            / df[products] * 100
        )

        rate = "defect_rate_pct"
        rate_label = "Tỷ lệ lỗi (%)"

    else:
        rate = col(df, "defect_rate_pct", "defect_rate")
        df[rate] = pd.to_numeric(df[rate], errors="coerce")
        rate_label = "Tỷ lệ lỗi (đơn vị trong CSV)"

    df["coverage_pct"] = df[products] / TOTAL * 100

    top = df.dropna(subset=[rate]).nlargest(15, rate)

    if top.empty:
        return

    top = top.copy()

    top["pattern_short"] = (
        top[pattern].astype(str).str.slice(0, 55)
        + "..."
    )

    top.to_csv(
        OUTPUT / f"{kind}_top_station_patterns.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, 8),
        sharey=True
    )

    axes[0].barh(
        top["pattern_short"],
        top[rate],
        color="tomato"
    )

    axes[0].set_title("Tỷ lệ lỗi")
    axes[0].set_xlabel(rate_label)
    axes[0].invert_yaxis()

    axes[1].barh(
        top["pattern_short"],
        top["coverage_pct"],
        color="steelblue"
    )

    axes[1].set_title("Độ phủ sản phẩm")
    axes[1].set_xlabel("Độ phủ (%)")

    fig.suptitle(
        f"Top 15 mẫu trạm có tỷ lệ lỗi cao - {kind}"
    )

    save_plot(f"{kind}_station_patterns.png")

    print(top[[pattern, products, rate, "coverage_pct"]])


# ==========================================
# 3. PHÂN PHỐI SỐ ĐẶC TRƯNG QUAN SÁT
# ==========================================

def analyze_row_coverage(kind):

    df = read_result(
        f"train_{kind}_row_coverage.csv"
    )

    observed = col(df, "observed_features")

    y0 = col(
        df, "products_y0", "count_y0",
        "observed_histogram_y0", required=False
    )

    y1 = col(
        df, "products_y1", "count_y1",
        "observed_histogram_y1", required=False
    )

    plt.figure(figsize=(12, 6))

    df = df.sort_values(observed)

    if y0 is not None and y1 is not None:

        for name, label, color in [
            (y0, "Sản phẩm đạt", "steelblue"),
            (y1, "Sản phẩm lỗi", "tomato")
        ]:

            counts = pd.to_numeric(
                df[name], errors="coerce"
            ).fillna(0)

            if counts.sum() > 0:
                plt.plot(
                    df[observed],
                    counts / counts.sum() * 100,
                    label=label,
                    color=color
                )

        plt.legend()

    else:

        count = col(
            df, "products", "count",
            "frequency", required=False
        )

        if count is not None:

            counts = pd.to_numeric(
                df[count], errors="coerce"
            ).fillna(0)

            plt.plot(
                df[observed],
                counts / counts.sum() * 100
            )

        elif "Id" in df.columns:

            counts = df[observed].value_counts(
                normalize=True
            ).sort_index() * 100

            plt.plot(counts.index, counts.values)

        else:
            plt.close()
            raise ValueError("Chưa xác định được dạng bảng coverage")

        print("CSV chưa có histogram riêng cho từng lớp.")

    plt.xlabel("Số đặc trưng có dữ liệu")
    plt.ylabel("Tỷ lệ sản phẩm (%)")
    plt.title(f"Phân phối độ phủ theo sản phẩm - {kind}")

    save_plot(f"{kind}_row_coverage.png")


# ==========================================
# 4. PHÂN TÍCH THỜI GIAN SẢN XUẤT
# ==========================================

def analyze_duration():

    df = read_result(
        "train_date_time_statistics.csv"
    )

    feature = col(
        df, "feature", "metric", "variable",
        "name", required=False
    )

    if feature is not None:
        df = df[
            df[feature].astype(str) == "timestamp_span"
        ].copy()

    group = col(
        df, "Response", "class", "class_id", "group", "label"
    )

    median = col(df, "median")
    q1 = col(df, "q1", "25%", "p25")
    q3 = col(df, "q3", "75%", "p75")

    df = df.copy()

    df["label_text"] = df[group].astype(str).str.lower()

    df = df[df["label_text"].isin([
        "0", "1", "0.0", "1.0",
        "y0", "y1", "class_0", "class_1"
    ])]

    if len(df) != 2:
        raise ValueError(
            "Chưa xác định được hai lớp của timestamp_span"
        )

    df = df.sort_values("label_text")

    x = np.arange(len(df))

    lower = df[median] - df[q1]
    upper = df[q3] - df[median]

    plt.figure(figsize=(8, 6))

    plt.errorbar(
        x,
        df[median],
        yerr=[lower, upper],
        fmt="o",
        capsize=12,
        markersize=9
    )

    plt.xticks(x, ["Sản phẩm đạt", "Sản phẩm lỗi"])
    plt.ylabel("Khoảng thời gian timestamp")
    plt.title("So sánh median và khoảng Q1–Q3")

    save_plot("duration_class_comparison.png")

    print(df[[group, q1, median, q3]])


# ==========================================
# 5. PHÂN TÍCH ĐẶC TRƯNG NUMERIC
# ==========================================

def analyze_numeric():

    df = read_result(
        "train_numeric_features.csv"
    )

    feature = col(df, "feature", "name", "column")

    df["missing_difference"] = (
        df["missing_rate_y1"]
        - df["missing_rate_y0"]
    ).abs()

    # Tránh lỗi chia cho 0
    std = df["std_population"].replace(0, np.nan)

    df["standardized_mean_difference"] = (
        (df["mean_y1"] - df["mean_y0"]).abs()
        / std
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    df.to_csv(
        OUTPUT / "numeric_feature_ranking.csv",
        index=False
    )

    top_plot(
        df,
        feature,
        "missing_difference",
        "Top 15 đặc trưng có chênh lệch thiếu lớn nhất",
        "numeric_missing_difference.png",
        "Chênh lệch tỷ lệ thiếu (đơn vị CSV)"
    )

    top_plot(
        df,
        feature,
        "standardized_mean_difference",
        "Top 15 đặc trưng có chênh lệch trung bình chuẩn hóa",
        "numeric_mean_difference.png",
        "Chênh lệch trung bình / độ lệch chuẩn"
    )


# ==========================================
# 6. KIỂM TRA TRAIN-TEST DRIFT
# ==========================================

def analyze_drift(kind):

    train = read_result(
        f"train_{kind}_features.csv"
    )

    test = read_result(
        f"test_{kind}_features.csv"
    )

    train_feature = col(train, "feature", "name", "column")
    test_feature = col(test, "feature", "name", "column")

    train = train.rename(columns={train_feature: "feature"})
    test = test.rename(columns={test_feature: "feature"})

    df = train.merge(
        test,
        on="feature",
        suffixes=("_train", "_test"),
        validate="one_to_one"
    )

    df["missing_drift"] = (
        df["missing_rate_train"]
        - df["missing_rate_test"]
    ).abs()

    if (
        "mean_train" in df.columns
        and "mean_test" in df.columns
    ):

        df["mean_drift"] = (
            df["mean_train"] - df["mean_test"]
        ).abs()

        if "std_population_train" in df.columns:

            df["standardized_mean_drift"] = (
                df["mean_drift"]
                / df["std_population_train"].replace(0, np.nan)
            )

    df = df.replace([np.inf, -np.inf], np.nan)

    df.to_csv(
        OUTPUT / f"{kind}_train_test_drift.csv",
        index=False
    )

    top_plot(
        df,
        "feature",
        "missing_drift",
        f"Top 15 đặc trưng có missing drift - {kind}",
        f"{kind}_missing_drift.png",
        "Chênh lệch tỷ lệ thiếu (đơn vị CSV)"
    )

    if "standardized_mean_drift" in df.columns:

        top_plot(
            df,
            "feature",
            "standardized_mean_drift",
            f"Top 15 đặc trưng có mean drift - {kind}",
            f"{kind}_mean_drift.png",
            "Chênh lệch trung bình chuẩn hóa"
        )


# ==========================================
# 7. PHÂN TÍCH TỶ LỆ LỖI THEO ID
# ==========================================

def analyze_id():

    df = labels.copy()

    df["id_group"] = pd.qcut(
        df["Id"],
        q=20,
        labels=False,
        duplicates="drop"
    )

    stats = df.groupby("id_group").agg(
        products=("Response", "size"),
        defects=("Response", "sum"),
        id_min=("Id", "min"),
        id_max=("Id", "max")
    ).reset_index()

    stats["defect_rate_pct"] = (
        stats["defects"] / stats["products"] * 100
    )

    stats.to_csv(
        OUTPUT / "defect_rate_by_id.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        stats["id_group"],
        stats["defect_rate_pct"],
        marker="o"
    )

    plt.axhline(
        baseline,
        color="tomato",
        linestyle="--",
        label="Tỷ lệ lỗi chung"
    )

    plt.xlabel("Nhóm Id")
    plt.ylabel("Tỷ lệ lỗi (%)")
    plt.title("Tỷ lệ lỗi theo 20 nhóm Id")
    plt.legend()

    save_plot("defect_rate_by_id.png")


# ==========================================
# 8. CHẠY TOÀN BỘ
# ==========================================

for kind in TYPES:

    run(
        f"MẪU TRẠM - {kind}",
        analyze_patterns,
        kind
    )

    run(
        f"ĐỘ PHỦ THEO HÀNG - {kind}",
        analyze_row_coverage,
        kind
    )

    run(
        f"TRAIN-TEST DRIFT - {kind}",
        analyze_drift,
        kind
    )

run("THỜI GIAN SẢN XUẤT", analyze_duration)
run("ĐẶC TRƯNG NUMERIC", analyze_numeric)
run("TỶ LỆ LỖI THEO ID", analyze_id)

print("\n===== HOÀN THÀNH LƯỢT PHÂN TÍCH =====")
print(f"Kết quả: {OUTPUT}")
