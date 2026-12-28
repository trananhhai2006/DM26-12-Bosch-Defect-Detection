"""
DM26-12 V3
Giai đoạn 1: Khám phá và hiểu toàn bộ dữ liệu Bosch.
"""

import re
import csv
import json
import time
import warnings
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CẤU HÌNH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"

RESULT_DIR = (
    ROOT / "results" / "data_understanding"
    / datetime.now().strftime("%Y%m%d_%H%M%S")
)

FIGURE_DIR = RESULT_DIR / "figures"

CHUNK_SIZE = 2048

CATEGORY_LIMIT = 1024

FILES = [
    "train_numeric.csv",
    "train_date.csv",
    "train_categorical.csv",
    "test_numeric.csv",
    "test_date.csv",
    "test_categorical.csv",
    "sample_submission.csv"
]

MODALITIES = [
    "numeric",
    "date",
    "categorical"
]

FEATURE_PATTERN = re.compile(
    r"^(L\d+)_(S\d+)_([FD]\d+)$"
)


# ============================================================
# 2. HÀM HỖ TRỢ
# ============================================================

def safe_divide(a, b):

    if b == 0:
        return np.nan

    return a / b


def save_table(data, filename):

    df = pd.DataFrame(data)

    df.to_csv(
        RESULT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

    return df


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=150
    )

    plt.close()


def read_header(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        columns = next(csv.reader(file))

    if len(columns) != len(set(columns)):

        raise ValueError(
            f"Phát hiện tên cột trùng: {path.name}"
        )

    return columns


# ============================================================
# 3. KIỂM KÊ DATASET
# ============================================================

def inspect_files():

    print("\n===== KIỂM KÊ DATASET BOSCH =====")

    inventory = []

    for filename in FILES:

        path = DATA_DIR / filename

        if not path.exists():

            raise FileNotFoundError(
                f"Thiếu dữ liệu: {filename}"
            )

        columns = read_header(path)

        features = [
            col for col in columns
            if col not in ["Id", "Response"]
        ]

        size_gib = path.stat().st_size / 1024**3

        inventory.append({
            "file": filename,
            "size_gib": size_gib,
            "total_columns": len(columns),
            "features": len(features),
            "has_id": "Id" in columns,
            "has_response": "Response" in columns
        })

        print(f"\nFile: {filename}")
        print(f"Dung lượng: {size_gib:.2f} GiB")
        print(f"Số cột: {len(columns)}")
        print(f"Số đặc trưng: {len(features)}")
        print(f"5 đặc trưng đầu: {features[:5]}")

    return save_table(
        inventory,
        "dataset_inventory.csv"
    )


# ============================================================
# 4. ĐỌC ID VÀ NHÃN
# ============================================================

def load_reference(split):

    path = DATA_DIR / f"{split}_numeric.csv"

    columns = ["Id"]

    if split == "train":
        columns.append("Response")

    df = pd.read_csv(
        path,
        usecols=columns,
        dtype={col: "int64" for col in columns}
    )

    ids = pd.Index(df["Id"])

    if ids.has_duplicates:

        raise ValueError(
            f"Id trùng lặp trong {path.name}"
        )

    labels = None

    if split == "train":

        if not df["Response"].isin([0, 1]).all():

            raise ValueError(
                "Response chứa giá trị không hợp lệ"
            )

        labels = df["Response"].to_numpy(
            dtype=np.int8
        )

    print(f"\n{split.upper()}: {len(ids):,} sản phẩm")

    return ids, labels


# ============================================================
# 5. PHÂN TÍCH MẤT CÂN BẰNG LỚP
# ============================================================

def analyze_response(labels):

    label_0 = int((labels == 0).sum())
    label_1 = int((labels == 1).sum())

    total = len(labels)

    print("\n===== PHÂN BỐ NHÃN =====")

    print(f"Tổng sản phẩm: {total:,}")
    print(f"Sản phẩm đạt: {label_0:,}")
    print(f"Sản phẩm lỗi: {label_1:,}")

    print(
        f"Tỷ lệ sản phẩm đạt: "
        f"{safe_divide(label_0, total):.3%}"
    )

    print(
        f"Tỷ lệ sản phẩm lỗi: "
        f"{safe_divide(label_1, total):.3%}"
    )

    print(
        f"Mức mất cân bằng: "
        f"{safe_divide(label_0, label_1):.2f}:1"
    )

    result = pd.DataFrame({
        "Response": [0, 1],
        "Count": [label_0, label_1],
        "Rate": [
            safe_divide(label_0, total),
            safe_divide(label_1, total)
        ]
    })

    result.to_csv(
        RESULT_DIR / "class_distribution.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["Sản phẩm đạt", "Sản phẩm lỗi"],
        [label_0, label_1],
        color=["steelblue", "tomato"]
    )

    if label_0 > 0 and label_1 > 0:

        plt.yscale("log")

    plt.title("Phân bố nhãn sản phẩm Bosch")
    plt.ylabel("Số lượng sản phẩm (log scale)")

    save_figure("01_class_distribution.png")

    return result


# ============================================================
# 6. KHÁM PHÁ TOÀN BỘ TỪNG FILE
# ============================================================

def analyze_file(
    split,
    modality,
    reference_ids,
    reference_labels
):

    start_time = time.perf_counter()

    filename = f"{split}_{modality}.csv"

    path = DATA_DIR / filename

    columns = read_header(path)

    features = [
        col for col in columns
        if col not in ["Id", "Response"]
    ]

    n_features = len(features)

    print(f"\n===== ĐANG PHÂN TÍCH {filename} =====")

    # --------------------------------------------------------
    # 6.1. Xác định dây chuyền, trạm, mã đặc trưng
    # --------------------------------------------------------

    feature_info = []

    station_groups = {}

    line_groups = {}

    for i, feature in enumerate(features):

        match = FEATURE_PATTERN.fullmatch(feature)

        if match:

            line, station, feature_code = match.groups()

            station_name = f"{line}_{station}"

            station_groups.setdefault(
                station_name, []
            ).append(i)

            line_groups.setdefault(
                line, []
            ).append(i)

        else:

            line = None
            station = None
            feature_code = None

        feature_info.append({
            "feature": feature,
            "modality": modality,
            "line": line,
            "station": station,
            "feature_code": feature_code
        })

    # --------------------------------------------------------
    # 6.2. Khởi tạo bộ đếm thống kê
    # --------------------------------------------------------

    total_rows = 0

    observed_count = np.zeros(
        n_features,
        dtype=np.int64
    )

    missing_by_class = np.zeros(
        (2, n_features),
        dtype=np.int64
    )

    class_count = np.zeros(2, dtype=np.int64)

    finite_count = np.zeros(
        n_features,
        dtype=np.int64
    )

    zero_count = np.zeros(
        n_features,
        dtype=np.int64
    )

    infinity_count = np.zeros(
        n_features,
        dtype=np.int64
    )

    sum_values = np.zeros(n_features)

    sum_squares = np.zeros(n_features)

    min_values = np.full(n_features, np.inf)

    max_values = np.full(n_features, -np.inf)

    class_sum = np.zeros((2, n_features))

    class_finite_count = np.zeros(
        (2, n_features),
        dtype=np.int64
    )

    station_count = Counter()

    station_class_count = [
        Counter(),
        Counter()
    ]

    line_count = Counter()

    line_class_count = [
        Counter(),
        Counter()
    ]

    category_counts = [
        Counter() for _ in features
    ]

    category_capped = np.zeros(
        n_features,
        dtype=bool
    )

    observed_histogram = np.zeros(
        n_features + 1,
        dtype=np.int64
    )

    ids_seen = []

    unknown_ids = 0

    station_patterns = Counter()

    pattern_class_count = [
        Counter(),
        Counter()
    ]

    station_names = sorted(station_groups)

    date_start = []

    date_end = []

    date_labels = []

    numeric_samples = []

    rng = np.random.default_rng(42)

    # --------------------------------------------------------
    # 6.3. Khai báo kiểu dữ liệu
    # --------------------------------------------------------

    if modality == "categorical":

        dtypes = {
            col: "str"
            for col in features
        }

        read_options = {
            "keep_default_na": False,
            "na_values": [""]
        }

    else:

        dtypes = {
            col: "float64"
            for col in features
        }

        read_options = {}

    dtypes["Id"] = "int64"

    if "Response" in columns:

        dtypes["Response"] = "int64"

    # --------------------------------------------------------
    # 6.4. Đọc dữ liệu theo từng khối
    # --------------------------------------------------------

    reader = pd.read_csv(
        path,
        dtype=dtypes,
        chunksize=CHUNK_SIZE,
        **read_options
    )

    for chunk in reader:

        total_rows += len(chunk)

        ids = chunk["Id"].to_numpy()

        ids_seen.append(ids.copy())

        positions = reference_ids.get_indexer(ids)

        known = positions >= 0

        unknown_ids += int((~known).sum())

        labels = None

        if reference_labels is not None:

            labels = np.full(
                len(chunk),
                -1,
                dtype=np.int8
            )

            labels[known] = reference_labels[
                positions[known]
            ]

        # Sử dụng Id để đối chiếu nhãn.
        # Không ghép dữ liệu theo vị trí dòng.

        data = chunk[features]

        observed = data.notna().to_numpy()

        # ----------------------------------------------------
        # 6.5. Phân tích dữ liệu thiếu
        # ----------------------------------------------------

        observed_count += observed.sum(axis=0)

        observed_per_row = observed.sum(axis=1)

        observed_histogram += np.bincount(
            observed_per_row,
            minlength=n_features + 1
        )

        if labels is not None:

            for label in [0, 1]:

                mask = labels == label

                class_count[label] += mask.sum()

                missing_by_class[label] += (
                    ~observed[mask]
                ).sum(axis=0)

        # ----------------------------------------------------
        # 6.6. Phân tích dây chuyền
        # ----------------------------------------------------

        for line, indices in line_groups.items():

            present = observed[:, indices].any(axis=1)

            line_count[line] += int(present.sum())

            if labels is not None:

                for label in [0, 1]:

                    line_class_count[label][line] += int(
                        (present & (labels == label)).sum()
                    )

        # ----------------------------------------------------
        # 6.7. Phân tích trạm
        # ----------------------------------------------------

        for station, indices in station_groups.items():

            present = observed[:, indices].any(axis=1)

            station_count[station] += int(
                present.sum()
            )

            if labels is not None:

                for label in [0, 1]:

                    station_class_count[label][station] += int(
                        (present & (labels == label)).sum()
                    )

        # ----------------------------------------------------
        # 6.8. Khám phá mẫu trạm quan sát
        # ----------------------------------------------------

        if station_names:

            station_matrix = np.column_stack([
                observed[
                    :, station_groups[station]
                ].any(axis=1)

                for station in station_names
            ])

            packed = np.packbits(
                station_matrix,
                axis=1
            )

            keys, inverse = np.unique(
                packed,
                axis=0,
                return_inverse=True
            )

            inverse = inverse.ravel()

            counts = np.bincount(
                inverse,
                minlength=len(keys)
            )

            label_counts = []

            if labels is not None:

                label_counts = [
                    np.bincount(
                        inverse[labels == label],
                        minlength=len(keys)
                    )

                    for label in [0, 1]
                ]

            for i, key in enumerate(keys):

                pattern = key.tobytes()

                station_patterns[pattern] += int(
                    counts[i]
                )

                if labels is not None:

                    for label in [0, 1]:

                        pattern_class_count[label][pattern] += int(
                            label_counts[label][i]
                        )

        # ----------------------------------------------------
        # 6.9. Phân tích Numeric và Date
        # ----------------------------------------------------

        if modality in ["numeric", "date"]:

            values = data.to_numpy(
                dtype=np.float64,
                copy=False
            )

            valid = np.isfinite(values)

            finite_count += valid.sum(axis=0)

            zero_count += (values == 0).sum(axis=0)

            infinity_count += np.isinf(
                values
            ).sum(axis=0)

            safe_values = np.where(
                valid,
                values,
                0
            )

            sum_values += safe_values.sum(axis=0)

            sum_squares += (
                safe_values ** 2
            ).sum(axis=0)

            min_values = np.minimum(
                min_values,
                np.where(
                    valid,
                    values,
                    np.inf
                ).min(axis=0)
            )

            max_values = np.maximum(
                max_values,
                np.where(
                    valid,
                    values,
                    -np.inf
                ).max(axis=0)
            )

            # So sánh giá trị trung bình theo nhãn

            if labels is not None:

                for label in [0, 1]:

                    mask = labels == label

                    class_sum[label] += (
                        safe_values[mask].sum(axis=0)
                    )

                    class_finite_count[label] += (
                        valid[mask].sum(axis=0)
                    )

            # Lấy mẫu khoảng 1% chỉ để tính phân vị.
            # Các thống kê đếm và trung bình vẫn sử dụng
            # toàn bộ dữ liệu.

            selected = rng.random(len(values)) < 0.01

            if selected.any():

                sample = values[selected].copy()

                sample[~np.isfinite(sample)] = np.nan

                numeric_samples.append(sample)

            # ------------------------------------------------
            # 6.10. Phân tích thời gian
            # ------------------------------------------------

            if modality == "date":

                first = np.where(
                    valid,
                    values,
                    np.inf
                ).min(axis=1)

                last = np.where(
                    valid,
                    values,
                    -np.inf
                ).max(axis=1)

                first[~np.isfinite(first)] = np.nan

                last[~np.isfinite(last)] = np.nan

                date_start.append(first)

                date_end.append(last)

                if labels is not None:

                    date_labels.append(labels.copy())

        # ----------------------------------------------------
        # 6.11. Phân tích Categorical
        # ----------------------------------------------------

        else:

            for i, feature in enumerate(features):

                if category_capped[i]:

                    continue

                if not observed[:, i].any():

                    continue

                counts = data[feature].value_counts(
                    dropna=True
                )

                category_counts[i].update(
                    counts.to_dict()
                )

                if len(category_counts[i]) > CATEGORY_LIMIT:

                    category_capped[i] = True

                    category_counts[i].clear()

        if total_rows % (CHUNK_SIZE * 25) == 0:

            print(
                f"{filename}: đã đọc "
                f"{total_rows:,} dòng",
                flush=True
            )

    # --------------------------------------------------------
    # 7. TỔNG HỢP TÍNH TOÀN VẸN ID
    # --------------------------------------------------------

    actual_ids = pd.Index(
        np.concatenate(ids_seen)
    )

    duplicate_ids = (
        len(actual_ids) - actual_ids.nunique()
    )

    missing_ids = len(
        reference_ids.difference(actual_ids)
    )

    # --------------------------------------------------------
    # 8. TÍNH PHÂN VỊ VÀ THỐNG KÊ ĐẶC TRƯNG
    # --------------------------------------------------------

    quantiles = None

    sample_rows = 0

    if numeric_samples:

        sample = np.concatenate(
            numeric_samples,
            axis=0
        )

        sample_rows = len(sample)

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                RuntimeWarning
            )

            quantiles = np.nanpercentile(
                sample,
                [25, 50, 75],
                axis=0
            )

        del sample
        del numeric_samples

    for i, record in enumerate(feature_info):

        missing = int(
            total_rows - observed_count[i]
        )

        record["observed"] = int(
            observed_count[i]
        )

        record["missing"] = missing

        record["missing_rate"] = safe_divide(
            missing,
            total_rows
        )

        record["all_missing"] = (
            observed_count[i] == 0
        )

        if reference_labels is not None:

            for label in [0, 1]:

                record[f"missing_rate_y{label}"] = (
                    safe_divide(
                        missing_by_class[label, i],
                        class_count[label]
                    )
                )

        if modality in ["numeric", "date"]:

            count = finite_count[i]

            mean = safe_divide(
                sum_values[i],
                count
            )

            variance = (
                max(
                    0,
                    sum_squares[i] / count - mean ** 2
                )

                if count > 0
                else np.nan
            )

            record.update({
                "type": "float64",
                "finite_count": int(count),
                "zero_count": int(zero_count[i]),
                "infinity_count": int(infinity_count[i]),
                "mean": mean,
                "std_population": np.sqrt(variance),
                "min": min_values[i] if count else np.nan,
                "max": max_values[i] if count else np.nan,
                "constant_observed": bool(
                    count > 0
                    and min_values[i] == max_values[i]
                    and infinity_count[i] == 0
                ),
                "quantile_sample_rows": sample_rows
            })

            if quantiles is not None:

                record["Q1_sample"] = quantiles[0, i]

                record["Median_sample"] = quantiles[1, i]

                record["Q3_sample"] = quantiles[2, i]

                record["IQR_sample"] = (
                    quantiles[2, i] - quantiles[0, i]
                )

            if reference_labels is not None:

                for label in [0, 1]:

                    record[f"mean_y{label}"] = (
                        safe_divide(
                            class_sum[label, i],
                            class_finite_count[label, i]
                        )
                    )

        else:

            cardinality = len(category_counts[i])

            dominant = (
                category_counts[i].most_common(1)
            )

            record.update({
                "type": "categorical",
                "cardinality": (
                    np.nan
                    if category_capped[i]
                    else cardinality
                ),
                "cardinality_lower_bound": (
                    CATEGORY_LIMIT + 1
                    if category_capped[i]
                    else cardinality
                ),
                "cardinality_capped": bool(
                    category_capped[i]
                ),
                "dominant_category": (
                    dominant[0][0]
                    if dominant
                    else None
                ),
                "dominant_count": (
                    dominant[0][1]
                    if dominant
                    else np.nan
                )
            })

    features_df = save_table(
        feature_info,
        f"{split}_{modality}_features.csv"
    )

    # --------------------------------------------------------
    # 9. TỔNG HỢP DÂY CHUYỀN VÀ TRẠM
    # --------------------------------------------------------

    station_records = []

    for station, indices in station_groups.items():

        count = station_count[station]

        record = {
            "station": station,
            "features": len(indices),
            "observed_products": count,
            "coverage": safe_divide(
                count,
                total_rows
            ),
            "missing_rate": safe_divide(
                total_rows * len(indices)
                - observed_count[indices].sum(),
                total_rows * len(indices)
            )
        }

        if reference_labels is not None:

            normal = station_class_count[0][station]

            defects = station_class_count[1][station]

            record.update({
                "normal": normal,
                "defects": defects,
                "defect_rate": safe_divide(
                    defects,
                    normal + defects
                )
            })

        station_records.append(record)

    stations_df = save_table(
        station_records,
        f"{split}_{modality}_stations.csv"
    )

    line_records = []

    for line, indices in line_groups.items():

        count = line_count[line]

        record = {
            "line": line,
            "features": len(indices),
            "observed_products": count,
            "coverage": safe_divide(
                count,
                total_rows
            )
        }

        if reference_labels is not None:

            normal = line_class_count[0][line]

            defects = line_class_count[1][line]

            record.update({
                "normal": normal,
                "defects": defects,
                "defect_rate": safe_divide(
                    defects,
                    normal + defects
                )
            })

        line_records.append(record)

    save_table(
        line_records,
        f"{split}_{modality}_lines.csv"
    )

    # --------------------------------------------------------
    # 10. TỔNG HỢP MẪU TRẠM QUAN SÁT
    # --------------------------------------------------------

    pattern_records = []

    for pattern, count in station_patterns.most_common():

        bits = np.unpackbits(
            np.frombuffer(
                pattern,
                dtype=np.uint8
            )
        )[:len(station_names)]

        stations = [
            name

            for name, bit in zip(
                station_names,
                bits
            )

            if bit == 1
        ]

        record = {
            "observed_station_pattern": (
                " | ".join(stations)
            ),
            "station_count": len(stations),
            "products": count,
            "coverage": safe_divide(
                count,
                total_rows
            )
        }

        if reference_labels is not None:

            normal = pattern_class_count[0][pattern]

            defects = pattern_class_count[1][pattern]

            record.update({
                "normal": normal,
                "defects": defects,
                "defect_rate": safe_divide(
                    defects,
                    normal + defects
                )
            })

        pattern_records.append(record)

    save_table(
        pattern_records,
        f"{split}_{modality}_station_patterns.csv"
    )

    save_table(
        [
            {
                "observed_features": i,
                "products": int(value)
            }

            for i, value in enumerate(
                observed_histogram
            )
        ],
        f"{split}_{modality}_row_coverage.csv"
    )

    # --------------------------------------------------------
    # 11. TỔNG HỢP DỮ LIỆU THỜI GIAN
    # --------------------------------------------------------

    if modality == "date" and date_start:

        first = np.concatenate(date_start)

        last = np.concatenate(date_end)

        duration = last - first

        labels = (
            np.concatenate(date_labels)
            if date_labels
            else None
        )

        time_records = []

        groups = (
            ["all", 0, 1]
            if labels is not None
            else ["all"]
        )

        for group in groups:

            mask = (
                np.ones(len(first), dtype=bool)
                if group == "all"
                else labels == group
            )

            measures = [
                ("first_timestamp", first),
                ("last_timestamp", last),
                ("timestamp_span", duration)
            ]

            for name, values in measures:

                values = values[mask]

                valid = values[
                    np.isfinite(values)
                ]

                if len(valid):

                    q = np.quantile(
                        valid,
                        [0, 0.25, 0.5, 0.75, 1]
                    )

                else:

                    q = [np.nan] * 5

                time_records.append({
                    "class": group,
                    "measure": name,
                    "valid_products": len(valid),
                    "min": q[0],
                    "Q1": q[1],
                    "median": q[2],
                    "Q3": q[3],
                    "max": q[4]
                })

        save_table(
            time_records,
            f"{split}_date_time_statistics.csv"
        )

        # Tỷ lệ lỗi theo khoảng timestamp

        if labels is not None:

            valid = np.isfinite(first)

            temporal_df = pd.DataFrame({
                "timestamp": first[valid],
                "Response": labels[valid]
            })

            temporal_df = temporal_df[
                temporal_df["Response"].isin([0, 1])
            ]

            if (
                not temporal_df.empty
                and temporal_df["timestamp"].nunique() > 1
            ):

                temporal_df["time_group"] = pd.qcut(
                    temporal_df["timestamp"],
                    q=20,
                    duplicates="drop"
                )

                temporal_result = temporal_df.groupby(
                    "time_group",
                    observed=True
                )["Response"].agg(
                    products="size",
                    defects="sum",
                    defect_rate="mean"
                ).reset_index()

                temporal_result.to_csv(
                    RESULT_DIR
                    / "train_date_defect_over_time.csv",
                    index=False,
                    encoding="utf-8-sig"
                )

                plt.figure(figsize=(12, 5))

                plt.plot(
                    range(len(temporal_result)),
                    temporal_result["defect_rate"] * 100,
                    marker="o"
                )

                plt.xlabel("Nhóm timestamp")
                plt.ylabel("Tỷ lệ lỗi (%)")
                plt.title("Tỷ lệ lỗi theo thời gian")

                save_figure(
                    "defect_rate_over_time.png"
                )

    # --------------------------------------------------------
    # 12. TRỰC QUAN HÓA
    # --------------------------------------------------------

    if split == "train":

        plt.figure(figsize=(10, 5))

        plt.hist(
            features_df["missing_rate"] * 100,
            bins=20,
            color="steelblue",
            edgecolor="white"
        )

        plt.xlabel("Tỷ lệ thiếu (%)")
        plt.ylabel("Số đặc trưng")
        plt.title(
            f"Phân bố dữ liệu thiếu - {modality}"
        )

        save_figure(
            f"{modality}_missing_distribution.png"
        )

        if not stations_df.empty:

            top_stations = stations_df.nlargest(
                15,
                "coverage"
            ).sort_values("coverage")

            plt.figure(figsize=(10, 7))

            plt.barh(
                top_stations["station"],
                top_stations["coverage"] * 100,
                color="steelblue"
            )

            plt.xlabel("Độ phủ sản phẩm (%)")
            plt.title(
                f"Top 15 trạm có độ phủ cao - {modality}"
            )

            save_figure(
                f"{modality}_station_coverage.png"
            )

            # Chỉ so sánh trạm có ít nhất 100
            # sản phẩm được quan sát.

            top_defects = stations_df[
                stations_df["observed_products"] >= 100
            ].dropna(
                subset=["defect_rate"]
            ).nlargest(
                15,
                "defect_rate"
            ).sort_values("defect_rate")

            if not top_defects.empty:

                plt.figure(figsize=(10, 7))

                plt.barh(
                    top_defects["station"],
                    top_defects["defect_rate"] * 100,
                    color="tomato"
                )

                plt.xlabel("Tỷ lệ lỗi quan sát (%)")

                plt.title(
                    f"Top 15 trạm có tỷ lệ lỗi cao - "
                    f"{modality}"
                )

                save_figure(
                    f"{modality}_station_defect_rate.png"
                )

    # --------------------------------------------------------
    # 13. KẾT LUẬN FILE
    # --------------------------------------------------------

    elapsed = time.perf_counter() - start_time

    summary = {
        "file": filename,
        "split": split,
        "modality": modality,
        "rows": total_rows,
        "columns": len(columns),
        "features": n_features,
        "duplicate_ids": duplicate_ids,
        "unknown_ids": unknown_ids,
        "missing_ids": missing_ids,
        "same_id_order": actual_ids.equals(reference_ids),
        "lines": len(line_groups),
        "line_station_pairs": len(station_groups),
        "station_patterns": len(pattern_records),
        "missing_rate": safe_divide(
            total_rows * n_features
            - observed_count.sum(),
            total_rows * n_features
        ),
        "all_missing_columns": int(
            (observed_count == 0).sum()
        ),
        "all_missing_rows": int(
            observed_histogram[0]
        ),
        "infinity_values": int(
            infinity_count.sum()
        ),
        "execution_seconds": elapsed
    }

    print(f"\nHoàn thành: {filename}")

    for key, value in summary.items():

        print(f"{key}: {value}")

    return summary, features_df


# ============================================================
# 14. HÀM CHÍNH
# ============================================================

def main():

    start_time = time.perf_counter()

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)

    print("DM26-12 V3 - BOSCH DATA UNDERSTANDING")

    print("=" * 60)

    # Kiểm kê dữ liệu

    inspect_files()

    # Đọc khóa và nhãn

    train_ids, train_labels = load_reference(
        "train"
    )

    test_ids, _ = load_reference(
        "test"
    )

    overlap = len(
        train_ids.intersection(test_ids)
    )

    print(
        f"\nSố Id giao nhau giữa Train/Test: {overlap}"
    )

    # Phân tích nhãn

    analyze_response(train_labels)

    # Khảo sát toàn bộ sáu file dữ liệu

    summaries = []

    dictionaries = {
        "train": [],
        "test": []
    }

    schemas = {}

    for split in ["train", "test"]:

        reference_ids = (
            train_ids
            if split == "train"
            else test_ids
        )

        labels = (
            train_labels
            if split == "train"
            else None
        )

        for modality in MODALITIES:

            summary, features = analyze_file(
                split,
                modality,
                reference_ids,
                labels
            )

            summaries.append(summary)

            dictionaries[split].append(features)

            schemas[(split, modality)] = set(
                features["feature"]
            )

    # Lưu từ điển dữ liệu tổng hợp

    for split in ["train", "test"]:

        dictionary = pd.concat(
            dictionaries[split],
            ignore_index=True
        )

        dictionary.to_csv(
            RESULT_DIR / f"{split}_data_dictionary.csv",
            index=False,
            encoding="utf-8-sig"
        )

    # Kiểm tra cấu trúc Train/Test

    schema_check = {}

    for modality in MODALITIES:

        schema_check[modality] = (
            schemas[("train", modality)]
            == schemas[("test", modality)]
        )

    # Kiểm tra trùng tên đặc trưng
    # giữa các nhóm dữ liệu

    feature_name_overlap = {}

    for split in ["train", "test"]:

        for i, first in enumerate(MODALITIES):

            for second in MODALITIES[i + 1:]:

                feature_name_overlap[
                    f"{split}_{first}_{second}"
                ] = len(
                    schemas[(split, first)]
                    & schemas[(split, second)]
                )

    # Kiểm tra sample_submission

    sample_path = DATA_DIR / "sample_submission.csv"

    sample = pd.read_csv(
        sample_path,
        dtype={"Id": "int64"}
    )

    sample_ids = pd.Index(sample["Id"])

    submission_check = {
        "rows": len(sample),
        "duplicate_ids": int(
            sample_ids.duplicated().sum()
        ),
        "missing_test_ids": len(
            test_ids.difference(sample_ids)
        ),
        "extra_ids": len(
            sample_ids.difference(test_ids)
        )
    }

    # Tổng hợp kết quả khảo sát

    summary_df = save_table(
        summaries,
        "dataset_summary.csv"
    )

    print("\n===== TỔNG HỢP DATASET =====")

    print(
        summary_df[
            [
                "file",
                "rows",
                "features",
                "lines",
                "line_station_pairs",
                "missing_rate"
            ]
        ].to_string(index=False)
    )

    total_features = sum(
        len(schemas[("train", modality)])

        for modality in MODALITIES
    )

    print(
        f"\nTổng đặc trưng Train: {total_features:,}"
    )

    # Biểu đồ tổng hợp dữ liệu thiếu

    train_summary = summary_df[
        summary_df["split"] == "train"
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        train_summary["modality"],
        train_summary["missing_rate"] * 100,
        color=[
            "steelblue",
            "seagreen",
            "mediumpurple"
        ]
    )

    plt.xlabel("Nhóm dữ liệu")
    plt.ylabel("Tỷ lệ thiếu (%)")
    plt.title("So sánh dữ liệu thiếu giữa các nhóm")
    plt.ylim(0, 100)

    save_figure("missing_by_modality.png")

    elapsed = time.perf_counter() - start_time

    # Kiểm tra sơ bộ tính toàn vẹn toàn bộ dữ liệu

    integrity_ok = (
        overlap == 0
        and all(schema_check.values())
        and not any(feature_name_overlap.values())
        and not any(
            submission_check[key]
            for key in [
                "duplicate_ids",
                "missing_test_ids",
                "extra_ids"
            ]
        )
        and all(
            item["duplicate_ids"] == 0
            and item["unknown_ids"] == 0
            and item["missing_ids"] == 0

            for item in summaries
        )
    )

    audit = {
        "project": "DM26-12-Bosch-V3",
        "status": (
            "COMPLETED"
            if integrity_ok
            else "INTEGRITY_ISSUES_FOUND"
        ),
        "train_products": len(train_ids),
        "test_products": len(test_ids),
        "total_features": total_features,
        "train_test_overlap": overlap,
        "schema_check": schema_check,
        "feature_name_overlap": feature_name_overlap,
        "sample_submission_check": submission_check,
        "execution_seconds": elapsed,
        "notes": [
            "Không thay đổi dữ liệu gốc.",
            "Không thực hiện tiền xử lý chính thức.",
            "Không huấn luyện mô hình.",
            "Phân vị Numeric/Date sử dụng mẫu khoảng 1%.",
            "Cardinality được giới hạn ở 1024 giá trị.",
            "Mẫu trạm là tập các trạm có phép đo quan sát, "
            "không phải tuyến vật lý đã được xác minh.",
            "Response của sample_submission không phải nhãn thật."
        ]
    }

    with open(
        RESULT_DIR / "audit_status.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            audit,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)

    print("HOÀN THÀNH KHÁM PHÁ DỮ LIỆU")

    print(f"Trạng thái: {audit['status']}")

    print(f"Thời gian: {elapsed / 60:.2f} phút")

    print(f"Kết quả: {RESULT_DIR}")

    print("=" * 60)


# The extended EDA uses the locked Fit/Validation partition only. Its sparse
# column store is shared by the existing EDA, selection and history modules.
PREP = ROOT / "results/data_preparation"
EDA = ROOT / "results/data_understanding"
COLUMNS = EDA / "cross_modality_analysis/cache"
SCALE = {"numeric": 1_000_000, "date": 100, "categorical": 1}
WIDTH = {"numeric": 968, "categorical": 2140, "date": 1156}


def active_rows():
    """Verify lineage, alignment and cached dates before using any observations."""
    import pyarrow.parquet as pq
    import categorical_encoding as ce
    split = PREP / "data_splitting"
    info = ce.js(split / "00_summary.json")
    manifest = ce.manifest(split, info, "06_output_manifest.csv")
    with np.load(EDA / "date_analysis/cache/train_date_aggregates.npz") as z:
        ce.need(json.loads(z["signature"].item())["date"] == ce.fp(DATA_DIR / "train_date.csv"),
                "Stale Date cache")
        train, first, last = z["ids"], z["first"], z["last"]
    ce.need(np.all(np.diff(train) > 0), "Train keys must be ordered and unique")
    active = []
    for part in ("fit", "validation"):
        ids = pd.read_csv(ce.verified(split, manifest, f"ids/{part}.csv")).Id.to_numpy()
        data = pq.read_table(PREP / f"model_ready_dataset/datasets/{part}.parquet",
                             columns=["Id", "Response", "L3_S32_F3850"]).to_pandas()
        pos = np.searchsorted(train, ids)
        ce.need(np.array_equal(data.Id, ids) and np.array_equal(train[pos], ids)
                and np.all(np.diff(ids) > 0) and data.Response.isin([0, 1]).all()
                and len(ids) == info["split_rows"][part]
                and data.Response.sum() == info["split_defects"][part], "Frozen data mismatch")
        data["start"] = np.rint(first[pos] * 100).astype("int32")
        data["end"] = np.rint(last[pos] * 100).astype("int32")
        data["outside"] = data.pop("L3_S32_F3850").isna()
        data["part"] = np.int8(len(active))
        active.append(data)
    rows = pd.concat(active, ignore_index=True)
    ce.need(rows.Id.is_unique and (rows.start <= rows.end).all()
            and active[0].end.max() < active[1].start.min(), "Split overlap")
    return rows, train


def _sparse_block(buf, start_row, keys, lookup, y, kind, scale, offsets, cursor,
                  pairs, signature, pattern, count):
    # Bosch CSV is unquoted. Parse fixed decimals exactly, preserving T0, T-...
    # and observed zeros. Reject unfamiliar formats rather than coerce to NA.
    i, row, width = 0, start_row, len(cursor)
    while i < len(buf):
        if row >= len(keys):
            raise ValueError("Extra raw row")
        dest = lookup[row]
        end = i
        while end < len(buf) and buf[end] != 10:
            end += 1
        if dest < 0:
            i = end + 1
            row += 1
            continue
        j = -1
        while i <= end:
            stop = i
            while stop < end and buf[stop] != 44:
                stop += 1
            if i < stop:
                if kind == 1 and j >= 0:
                    if buf[i] != 84:
                        raise ValueError("Expected T literal")
                    i += 1
                sign = 1
                if i < stop and buf[i] == 45:
                    sign, i = -1, i + 1
                value, divisor, dot, digits = 0, 1, False, 0
                while i < stop:
                    b = buf[i]
                    if b == 46 and not dot and kind != 1:
                        dot = True
                    elif 48 <= b <= 57:
                        value = value * 10 + (int(b) - 48)
                        digits += 1
                        if dot:
                            divisor *= 10
                    else:
                        raise ValueError("Invalid CSV token")
                    i += 1
                if not digits or digits > 12:
                    raise ValueError("Unsupported literal")
                value *= sign
                if j == -1:
                    if value != keys[row] or dot:
                        raise ValueError("Raw Id mismatch")
                elif j == width and kind == 0:
                    if value != y[dest] or dot:
                        raise ValueError("Raw label mismatch")
                else:
                    if j >= width or scale % divisor or cursor[j] >= offsets[j+1]:
                        raise ValueError("Unexpected precision, width or coverage")
                    value *= scale // divisor
                    if value < -2147483648 or value > 2147483647:
                        raise ValueError("Literal overflow")
                    pairs[cursor[j], 0] = dest
                    pairs[cursor[j], 1] = value
                    cursor[j] += 1
                    count[dest] += 1
                    # Include column position. Hash equality is audited separately.
                    token = np.uint64(j + 1) << np.uint64(32) | np.uint64(value & 4294967295)
                    signature[dest] = (signature[dest] ^ token) * np.uint64(1099511628211)
                    pattern[dest] = (pattern[dest] ^ np.uint64(j + 1)) * np.uint64(1099511628211)
            elif j < 0 or j >= width:
                raise ValueError("Missing Id or Response")
            j += 1
            i = stop + 1
        if j != width + int(kind == 0):
            raise ValueError("Wrong raw width")
        row += 1
    return row


def sparse_columns(kind, rows, train, build=False):
    """CSC pairs on disk. Offset bounds come from the existing missingness audit."""
    import categorical_encoding as ce
    path = DATA_DIR / f"train_{kind}.csv"
    columns = [x for x in read_header(path) if x not in ("Id", "Response")]
    source = ce.js(PREP / "data_splitting/00_summary.json")["configuration"]["source_fingerprints"]
    ce.need(len(columns) == WIDTH[kind] and source["train_" + kind] == ce.fp(path), "Raw changed")
    counts = pd.read_csv(PREP / "missing_value_handling/01_feature_missing_by_split.csv")
    sizes = counts[counts.split.isin(["fit", "validation"]) & (counts.modality == kind)]
    offsets = np.r_[0, sizes.groupby("feature")["observed"].sum().loc[columns].cumsum().to_numpy()]
    meta = COLUMNS / f"active_{kind}.npz"
    data = meta.with_suffix(".npy")
    if not meta.exists() and build:
        from numba import njit
        import hashlib
        scan = njit(_sparse_block)
        lookup = np.full(len(train), -1, np.int32)
        lookup[np.searchsorted(train, rows.Id)] = np.arange(len(rows), dtype=np.int32)
        y = rows.Response.to_numpy(np.int8)
        cursor = offsets[:-1].copy()
        hashes = np.full(len(rows), 14695981039346656037, np.uint64)
        masks = hashes.copy()
        nnz = np.zeros(len(rows), np.int16)
        temp = data.with_suffix(".partial.npy")
        pairs = np.lib.format.open_memmap(temp, mode="w+", dtype="int32", shape=(int(offsets[-1]), 2))
        digest = hashlib.sha256()
        with path.open("rb") as src:
            digest.update(src.readline())
            n = 0
            while True:
                block = src.read(16 << 20)
                if not block:
                    break
                block += src.readline()
                digest.update(block)
                prev = n
                n = scan(np.frombuffer(block, np.uint8), n, train, lookup, y,
                         ("numeric", "categorical", "date").index(kind),
                         SCALE[kind], offsets, cursor, pairs, hashes, masks, nnz)
                if n // 200000 != prev // 200000:
                    ce.log(f"{kind} {n:,}/{len(train):,}")
        ce.need(n == len(train) and np.array_equal(cursor, offsets[1:]), "Incomplete sparse scan")
        pairs.flush()
        del pairs
        temp.replace(data)
        tmp = meta.with_suffix(".partial.npz")
        np.savez_compressed(tmp, ids=rows.Id.to_numpy(), offsets=offsets, names=columns,
                            signature=hashes, pattern=masks, observed=nnz, sha256=digest.hexdigest(),
                            source=json.dumps(ce.fp(path)), data_sha=ce.sha(data))
        tmp.replace(meta)
    with np.load(meta) as z:
        ce.need(np.array_equal(z["ids"], rows.Id) and np.array_equal(z["offsets"], offsets)
                and z["names"].tolist() == columns and json.loads(z["source"].item()) == ce.fp(path),
                "Stale sparse cache")
        if build:
            ce.need(ce.sha(data) == z["data_sha"].item(), "Sparse cache damaged")
    pairs = np.load(data, mmap_mode="r")
    ce.need(pairs.shape == (offsets[-1], 2), "Invalid sparse length")
    return {name: pairs[a:b] for name, a, b in zip(columns, offsets, offsets[1:])}


def cache_active_columns():
    rows, train = active_rows()
    for kind in WIDTH:
        blocks = sparse_columns(kind, rows, train, build=True)
        print(kind, len(blocks), sum(map(len, blocks.values())), flush=True)
        del blocks


def review_context(save=False):
    import feature_selection as fs
    from data_leakage_analysis import saved_misses
    rows, train = active_rows()
    missed = saved_misses(rows, EDA / "data_leakage_analysis" if save else None)
    return rows, train, fs.TemporalReview(rows, missed)


def raw_review(kinds=tuple(WIDTH)):
    """Inspect every field including empty, constant and excluded columns."""
    import categorical_analysis as ca
    import categorical_encoding as ce
    import cross_modality_analysis as cm
    import feature_selection as fs
    rows, train, review = review_context(save=True)
    policies = pd.read_csv(PREP / "duplicate_constant_handling/01_feature_policy.csv").set_index("feature")
    selected = set(pd.read_csv(PREP / "feature_selection/06_selected_features.csv").feature)
    book = pd.read_csv(PREP / "categorical_encoding/02_fit_vocabulary.csv")
    books = dict(tuple(book[book.kind == "VALUE"].groupby("feature")))
    for kind in kinds:
        source = sparse_columns(kind, rows, train)
        profiles, levels = [], []
        for j, (name, pair) in enumerate(source.items()):
            policy = policies.loc[name]
            idx, value = np.asarray(pair[:, 0]), np.asarray(pair[:, 1])
            if name == "L3_S32_F3850":
                check = np.zeros(len(rows), bool)
                check[idx] = True
                ce.need(np.array_equal(check, ~review.outside), "F3850 cohort mismatch")
            fit = review.fit[idx]
            ce.need(fit.sum() == policy.fit_observed, "Fit coverage mismatch "+name)
            st = policy.station
            profile = dict(feature=name, station=st, line=st.split("_")[0], modality=kind,
                           raw_action=policy.raw_value_action, baseline=name in selected,
                           fit_unique=policy.fit_unique_observed, mask_group=policy.mask_group,
                           value_group=policy.value_group, fit_n=int(fit.sum()), val_n=int((~fit).sum()))
            if kind == "categorical":
                t, diag, literals = ca.literal_review(review, name, idx, value, books.get(name), levels)
                profile.update(diag)
                boundaries = ["T"+str(int(i)) for i in literals]
            else:
                x = value.astype(np.float64)/SCALE[kind]
                if kind == "date":
                    # Absolute timestamps are diagnostic. Rank relative event times only.
                    x -= rows.start.to_numpy()[idx]/100
                    x = np.round(x, 2)
                    ce.need((x >= 0).all(), "Date precedes start")
                early = review.window[idx] == 0
                codes, cuts = fs.early_bins(x, early)
                t = review.table(idx, codes, len(cuts)+2)
                boundaries = cuts.tolist()
                if early.any():
                    a, b = np.quantile(x[early], [.25, .75])
                    extreme = (x < a-1.5*(b-a)) | (x > b+1.5*(b-a))
                    out = review.table(idx, 1+extreme.astype(np.int32), 3)
                    review.evaluate("outlier/"+name, kind+"_tail", st, out, flag=2,
                                    cuts=json.dumps([a-1.5*(b-a), b+1.5*(b-a)]))
                    profile.update(iqr=b-a, fit_outliers=int(extreme[fit].sum()),
                                   val_outliers=int(extreme[~fit].sum()))
                for key, mask in (("fit", fit), ("val", ~fit)):
                    v = x[mask]
                    if len(v):
                        q = np.quantile(v, [0, .05, .5, .95, 1])
                        profile.update({key+"_"+k: a for k, a in zip(
                            ["min","p05","median","p95","max","mean","std"], [*q,v.mean(),v.std()])})
                        label = review.outcome[idx[mask], 0].astype(bool)
                        if label.any() and not label.all() and v.std() > 0:
                            profile[key+"_point_biserial"] = ((v[label].mean()-v[~label].mean())
                                * np.sqrt(label.mean()*(1-label.mean()))/v.std())
                for w in range(4):
                    v = x[review.window[idx] == w]
                    if len(v):
                        profile[f"w{w}_mean"], profile[f"w{w}_std"] = v.mean(), v.std()
            review.evaluate(name, kind, st, t, cuts=json.dumps(boundaries),
                            redundancy_key="value/"+str(policy.value_group))
            mask_t = np.stack([t[:, :, 0], t[:, :, 1:].sum(axis=2)], axis=2)
            review.evaluate("presence/"+name, "presence", st, mask_t,
                            redundancy_key="mask/"+str(policy.mask_group))
            f = t[[0, 1, 2, 3, 5], :, :, 0].sum(axis=(0, 1))
            v = t[4, :, :, 0].sum(axis=0)
            profile.update(fit_missing=f[0]/f.sum(), val_missing=v[0]/v.sum(),
                           drift_js=cm.js(f, v), observed_js=cm.js(f[1:], v[1:]),
                           evidence="empty_fit" if not fit.any() else
                           "no_warmup" if not t[0, :, 1:, 0].sum() else
                           "limited_events" if t[1:4, :, 1:, 1].sum() < 5 else
                           "presence_only" if policy.fit_unique_observed == 1 else "evaluated")
            profiles.append(profile)
            if (j+1) % 200 == 0:
                ce.log(f"Reviewed {kind} {j+1}/{len(source)}")
        folder = EDA / f"{kind}_analysis"
        pd.DataFrame(profiles).to_parquet(folder / "active_profile.parquet", index=False)
        review.save(folder / "temporal_signals.parquet")
        if levels:
            pd.DataFrame(levels).to_parquet(EDA / "categorical_analysis_extra/conditional_levels.parquet",
                                             index=False)
        del source
        ce.log("Reviewed "+kind)


if __name__ == "__main__":

    main()
