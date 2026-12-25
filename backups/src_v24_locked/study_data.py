
"""
DM26-12 - Bosch Production Line Performance.

Module: Study Data V2
Tiền xử lý dữ liệu và kiểm toán ma trận đặc trưng.

Nguyên tắc:
- Chỉ học tham số trên sản phẩm đạt của Train.
- Không học tham số từ Validation hoặc Test.
- Không thay đổi Id và Response.
- Không tự ý loại sản phẩm thiếu toàn bộ phép đo.
- Xử lý theo khối để tiết kiệm RAM.
- Giữ tương thích với các module hiện tại.
"""

import argparse
import json

from collections import Counter
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.feature_engineering import RouteFeatures, ExtendedFeatures

# ============================================================
# 1. CẤU HÌNH
# ============================================================

BATCH_SIZE = 2048
MEDIAN_GROUP_SIZE = 32
MISSING_THRESHOLD = 0.95

DEFAULT_DATA = Path("data/processed/week1_v2")
DEFAULT_OUTPUT = Path("results/study_v2/prepare")


# ============================================================
# 2. ĐỌC PARQUET THEO KHỐI
# ============================================================

def frames(data, split, columns=None):
    """
    Batch Reading - Đọc dữ liệu theo khối.

    Không tải toàn bộ dataset vào RAM.
    """

    data = Path(data)

    path = data / f"{split}.parquet"

    if not path.is_file():
        raise FileNotFoundError(path)

    with pq.ParquetFile(path) as source:

        for batch in source.iter_batches(
            columns=columns,
            batch_size=BATCH_SIZE,
            use_threads=False
        ):

            yield batch.to_pandas(
                use_threads=False
            )


# ============================================================
# 3. ĐỌC ID VÀ NHÃN
# ============================================================

def metadata(data, split):

    return pd.concat(
        frames(
            data,
            split,
            ["Id", "Response"]
        ),
        ignore_index=True
    )


# ============================================================
# 4. KIỂM TOÁN DỮ LIỆU ĐẦU VÀO
# ============================================================

def audit_input(data):

    data = Path(data)

    required = [
        "train.parquet",
        "validation.parquet",
        "test.parquet",
        "assignments.parquet",
        "summary.json",
    ]

    for name in required:

        if not (data / name).is_file():

            raise FileNotFoundError(
                f"Thiếu file V2: {name}"
            )

    with open(
        data / "summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    if summary.get("pipeline_version") != "2.0":

        raise ValueError(
            "Dữ liệu đầu vào không phải Pipeline V2."
        )

    manifest = pd.read_parquet(
        data / "assignments.parquet",
        columns=[
            "Id",
            "Response",
            "fingerprint",
            "assignment"
        ]
    )

    if manifest["Id"].duplicated().any():

        raise ValueError(
            "Manifest có Id trùng."
        )

    if manifest["Id"].isna().any():

        raise ValueError(
            "Manifest có Id thiếu."
        )

    if not manifest["Response"].isin([0, 1]).all():

        raise ValueError(
            "Manifest có nhãn không hợp lệ."
        )

    if not manifest["assignment"].isin(
        [0, 1, 2, 3]
    ).all():

        raise ValueError(
            "Manifest có mã phân chia không hợp lệ."
        )

    if len(manifest) != summary["rows"]:

        raise ValueError(
            "Số dòng manifest không khớp summary."
        )

    if np.bincount(
        manifest["Response"].to_numpy(dtype=np.int8),
        minlength=2
    ).tolist() != summary["labels"]:

        raise ValueError(
            "Số lượng nhãn không khớp summary."
        )

    excluded = manifest["assignment"] == 3

    if manifest.loc[
        excluded,
        "Response"
    ].ne(0).any():

        raise ValueError(
            "Có sản phẩm lỗi bị Undersampling."
        )

    # Mã 3 vẫn thuộc Train gốc.
    groups = {
        "train_full": np.unique(
            manifest.loc[
                manifest["assignment"].isin([0, 3]),
                "fingerprint"
            ]
        ),

        "validation": np.unique(
            manifest.loc[
                manifest["assignment"] == 1,
                "fingerprint"
            ]
        ),

        "test": np.unique(
            manifest.loc[
                manifest["assignment"] == 2,
                "fingerprint"
            ]
        ),
    }

    overlaps = {
        "train_validation": int(
            len(
                np.intersect1d(
                    groups["train_full"],
                    groups["validation"]
                )
            )
        ),

        "train_test": int(
            len(
                np.intersect1d(
                    groups["train_full"],
                    groups["test"]
                )
            )
        ),

        "validation_test": int(
            len(
                np.intersect1d(
                    groups["validation"],
                    groups["test"]
                )
            )
        ),
    }

    if any(overlaps.values()):

        raise ValueError(
            f"Fingerprint giao tập: {overlaps}"
        )

    print(
        "PASS: Không giao nhóm fingerprint.",
        flush=True
    )

    records = []
    reference_schema = None

    split_codes = {
        "train": 0,
        "validation": 1,
        "test": 2,
    }

    for split, code in split_codes.items():

        path = data / f"{split}.parquet"

        with pq.ParquetFile(path) as source:

            schema = source.schema_arrow

            rows = source.metadata.num_rows

        if reference_schema is None:

            reference_schema = schema

        elif not schema.equals(
            reference_schema,
            check_metadata=False
        ):

            raise ValueError(
                f"Schema của {split} không khớp Train."
            )

        actual = metadata(data, split)

        expected = manifest.loc[
            manifest["assignment"] == code
        ]

        if not np.array_equal(
            actual["Id"].to_numpy(),
            expected["Id"].to_numpy()
        ):

            raise ValueError(
                f"Id không khớp manifest: {split}"
            )

        if not np.array_equal(
            actual["Response"].to_numpy(),
            expected["Response"].to_numpy()
        ):

            raise ValueError(
                f"Nhãn không khớp manifest: {split}"
            )

        if rows != len(expected):

            raise ValueError(
                f"Số dòng không khớp: {split}"
            )

        counts = np.bincount(
            actual["Response"].to_numpy(
                dtype=np.int8
            ),
            minlength=2
        )

        if counts.tolist() != summary["splits"][split]:

            raise ValueError(
                f"Số lượng nhãn không khớp: {split}"
            )

        records.append({
            "split": split,
            "rows": rows,
            "normal": int(counts[0]),
            "defects": int(counts[1]),
            "duplicate_ids": int(
                actual["Id"].duplicated().sum()
            ),
            "id_alignment": True,
            "label_alignment": True,
            "schema_match": True,
            "status": "PASS",
        })

        print(
            f"PASS: {split} - {rows:,} dòng",
            flush=True
        )

    return pd.DataFrame(records), overlaps


# ============================================================
# 5. BỘ TIỀN XỬ LÝ MEDIAN ROUTE
# ============================================================

class MedianRoute:

    def __init__(
        self,
        missing_threshold=MISSING_THRESHOLD
    ):

        if not 0 <= missing_threshold < 1:

            raise ValueError(
                "missing_threshold phải thuộc [0, 1)."
            )

        self.missing_threshold = missing_threshold


    def fit(self, data):
        """
        Fit - Học tham số tiền xử lý.

        Chỉ sử dụng sản phẩm đạt:
        Response == 0 trong Train.
        """

        data = Path(data)

        started = perf_counter()

        with pq.ParquetFile(
            data / "train.parquet"
        ) as source:

            sensors = [
                column

                for column in source.schema_arrow.names

                if column not in (
                    "Id",
                    "Response"
                )
            ]

        if not sensors:

            raise ValueError(
                "Không có đặc trưng cảm biến."
            )

        self.route = RouteFeatures(sensors)

        self.patterns = Counter()

        self.rows = 0

        self.empty_normal_rows = 0

        self.fit_split = "train"

        self.fit_response = 0

        self.pipeline_version = "2.0"

        counts = np.zeros(
            len(sensors),
            dtype=np.int64
        )

        print(
            "\nĐang học đặc trưng trên Train đạt...",
            flush=True
        )

        # ----------------------------------------------------
        # 5.1. THỐNG KÊ DỮ LIỆU THIẾU
        # ----------------------------------------------------

        for block in frames(data, "train"):

            normal = block.loc[
                block["Response"] == 0
            ]

            if normal.empty:
                continue

            values = normal[sensors].to_numpy(
                dtype=np.float32
            )

            if np.isinf(values).any():

                raise ValueError(
                    "Train có giá trị vô cực."
                )

            _, keys = self.route.extract(normal)

            self.patterns.update(keys)

            self.rows += len(normal)

            counts += normal[
                sensors
            ].count().to_numpy(
                dtype=np.int64
            )

            self.empty_normal_rows += int(
                np.isnan(values).all(axis=1).sum()
            )

        if not self.rows:

            raise ValueError(
                "Thiếu sản phẩm đạt trong Train."
            )

        if sum(self.patterns.values()) != self.rows:

            raise ValueError(
                "Số lượng route không khớp Train đạt."
            )

        self.observed_counts = counts

        self.missing_counts = (
            self.rows - counts
        )

        self.missing_rates = (
            self.missing_counts / self.rows
        )

        # ----------------------------------------------------
        # 5.2. LỰA CHỌN ĐẶC TRƯNG
        # ----------------------------------------------------

        retained = (
            (self.missing_rates <= self.missing_threshold)
            & (counts > 0)
        )

        self.columns = [
            sensor

            for sensor, keep in zip(
                sensors,
                retained
            )

            if keep
        ]

        self.removed_columns = [
            sensor

            for sensor, keep in zip(
                sensors,
                retained
            )

            if not keep
        ]

        if not self.columns:

            raise ValueError(
                "Không còn đặc trưng sau khi lọc."
            )

        self.selection_report = pd.DataFrame({
            "feature": sensors,
            "observed_count": counts,
            "missing_count": self.missing_counts,
            "missing_rate": self.missing_rates,
            "retained": retained,
        })

        print(f"Train đạt: {self.rows:,}")

        print(f"Cảm biến gốc: {len(sensors)}")

        print(
            f"Đặc trưng giữ lại: {len(self.columns)}"
        )

        print(
            f"Đặc trưng bị loại: "
            f"{len(self.removed_columns)}"
        )

        print(
            f"Route patterns: {len(self.patterns):,}"
        )

        # ----------------------------------------------------
        # 5.3. HỌC TRUNG VỊ CHÍNH XÁC
        # ----------------------------------------------------

        medians = []

        total_groups = (
            len(self.columns) +
            MEDIAN_GROUP_SIZE - 1
        ) // MEDIAN_GROUP_SIZE

        print(
            "\nĐang tính Median...",
            flush=True
        )

        for number, start in enumerate(
            range(
                0,
                len(self.columns),
                MEDIAN_GROUP_SIZE
            ),
            start=1
        ):

            group = self.columns[
                start:start + MEDIAN_GROUP_SIZE
            ]

            values = pd.concat(
                [
                    frame.loc[
                        frame["Response"] == 0,
                        group
                    ]

                    for frame in frames(
                        data,
                        "train",
                        ["Response", *group]
                    )
                ],

                ignore_index=True
            )

            if len(values) != self.rows:

                raise ValueError(
                    "Sai số dòng khi tính Median."
                )

            group_medians = values.median()

            medians.extend(
                group_medians.tolist()
            )

            del values

            print(
                f"Median: {number}/{total_groups}",
                flush=True
            )

        self.medians = np.array(
            medians,
            dtype=np.float32
        )

        if not np.isfinite(
            self.medians
        ).all():

            raise ValueError(
                "Median chứa NaN hoặc Infinity."
            )

        self.fit_seconds = (
            perf_counter() - started
        )

        print(
            f"PASS: Fit hoàn thành "
            f"trong {self.fit_seconds:.2f}s"
        )

        return self


    # ========================================================
    # 6. BIẾN ĐỔI DỮ LIỆU
    # ========================================================

    def transform(self, block):
        """
        Transform - Áp dụng tham số đã học.

        Không tính lại Median hoặc route frequency
        từ Validation và Test.
        """

        if not hasattr(self, "medians"):

            raise RuntimeError(
                "Cần gọi fit trước transform."
            )

        missing_columns = set(
            self.route.sensors
        ) - set(block.columns)

        if missing_columns:

            raise ValueError(
                f"Thiếu cảm biến: "
                f"{sorted(missing_columns)[:5]}"
            )

        # Tạo route từ dữ liệu gốc trước imputation.
        route, keys = self.route.extract(block)

        for line in sorted({
            line
            for line, _ in self.route.stations
        }):

            columns = [

                f"L{line}_S{station}_observed"

                for current_line, station
                in self.route.stations

                if current_line == line
            ]

            route[
                f"L{line}_observed"
            ] = route[columns].max(axis=1)

        # Tần suất route chỉ học từ Train đạt.
        route["route_frequency"] = np.array(
            [
                self.patterns[key] / self.rows

                for key in keys
            ],

            dtype=np.float32
        )

        features = block[
            self.columns
        ].to_numpy(
            dtype=np.float32
        )

        if np.isinf(features).any():

            raise ValueError(
                "Dữ liệu chứa Infinity."
            )

        # Median Imputation
        imputed = np.where(
            np.isnan(features),
            self.medians,
            features
        )

        matrix = np.column_stack([
            imputed,
            route.to_numpy(dtype=np.float32)
        ])

        matrix = matrix.astype(
            np.float32,
            copy=False
        )

        names = [
            *self.columns,
            *route.columns
        ]

        if len(names) != len(set(names)):

            raise ValueError(
                "Tên đặc trưng bị trùng."
            )

        if matrix.shape != (
            len(block),
            len(names)
        ):

            raise ValueError(
                "Kích thước ma trận không hợp lệ."
            )

        if not np.isfinite(matrix).all():

            raise ValueError(
                "Ma trận chứa NaN hoặc Infinity."
            )

        return matrix, names


# ============================================================
# 7. XUẤT MA TRẬN NPY
# ============================================================

def materialize(
    data,
    split,
    processor,
    output
):
    """
    Materialization - Lưu ma trận xuống ổ cứng.

    Dùng memory mapping để tránh giữ toàn bộ
    ma trận trong RAM.
    """

    data = Path(data)
    output = Path(output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    with pq.ParquetFile(
        data / f"{split}.parquet"
    ) as source:

        rows = source.metadata.num_rows

    if rows == 0:

        raise ValueError(
            f"Tập {split} rỗng."
        )

    offset = 0

    dest = None

    expected_names = None

    id_blocks = []

    label_blocks = []

    insufficient_blocks = []

    filled_values = 0

    changed_observed = 0

    incorrect_fills = 0

    unseen_routes = 0

    started = perf_counter()

    for number, block in enumerate(
        frames(data, split),
        start=1
    ):

        matrix, names = processor.transform(
            block
        )

        if dest is None:

            expected_names = names

            dest = np.lib.format.open_memmap(
                output / f"{split}.npy",

                mode="w+",

                dtype=np.float32,

                shape=(
                    rows,
                    len(names)
                )
            )

        elif names != expected_names:

            raise ValueError(
                "Thứ tự đặc trưng thay đổi."
            )

        # ----------------------------------------------------
        # KIỂM TOÁN MEDIAN IMPUTATION
        # ----------------------------------------------------

        raw = block[
            processor.columns
        ].to_numpy(
            dtype=np.float32
        )

        raw_missing = np.isnan(raw)

        observed = ~raw_missing

        imputed = matrix[
            :,
            :len(processor.columns)
        ]

        filled_values += int(
            raw_missing.sum()
        )

        changed_observed += int(
            np.count_nonzero(
                observed &
                (imputed != raw)
            )
        )

        incorrect_fills += int(
            np.count_nonzero(
                raw_missing &
                (imputed != processor.medians)
            )
        )

        # ----------------------------------------------------
        # PHÁT HIỆN SẢN PHẨM KHÔNG CÓ PHÉP ĐO
        # ----------------------------------------------------

        insufficient = block[
            processor.route.sensors
        ].isna().all(
            axis=1
        ).to_numpy()

        insufficient_blocks.append(
            insufficient
        )

        # Route chưa xuất hiện trong Train đạt.
        _, keys = processor.route.extract(
            block
        )

        unseen_routes += sum(
            key not in processor.patterns

            for key in keys
        )

        # ----------------------------------------------------
        # BẢO TOÀN ID VÀ NHÃN
        # ----------------------------------------------------

        id_blocks.append(
            block["Id"].to_numpy(
                dtype=np.int64
            )
        )

        label_blocks.append(
            block["Response"].to_numpy(
                dtype=np.int8
            )
        )

        end = offset + len(block)

        if end > rows:

            raise ValueError(
                "Ma trận vượt số dòng dự kiến."
            )

        dest[offset:end] = matrix

        offset = end

        if number == 1 or number % 20 == 0:

            print(
                f"{split}: "
                f"{offset:,}/{rows:,} dòng",
                flush=True
            )

    if dest is None:

        raise ValueError(
            "Không tạo được ma trận."
        )

    dest.flush()

    del dest

    if offset != rows:

        raise ValueError(
            "Sai số dòng khi biến đổi."
        )

    if changed_observed:

        raise ValueError(
            "Imputation đã thay đổi giá trị quan sát."
        )

    if incorrect_fills:

        raise ValueError(
            "Có giá trị được điền sai Median."
        )

    ids = np.concatenate(id_blocks)

    labels = np.concatenate(label_blocks)

    insufficient = np.concatenate(
        insufficient_blocks
    )

    if len(np.unique(ids)) != rows:

        raise ValueError(
            f"Id bị trùng trong {split}."
        )

    # Lưu metadata đúng thứ tự ma trận.
    pd.DataFrame({
        "Id": ids,
        "Response": labels,
        "insufficient_data": insufficient,

    }).to_parquet(
        output / f"{split}_metadata.parquet",
        index=False
    )

    np.save(
        output / f"{split}_ids.npy",
        ids
    )

    np.save(
        output / f"{split}_labels.npy",
        labels
    )

    # Báo cáo riêng, không tự động loại sản phẩm.
    pd.DataFrame({
        "Id": ids[insufficient],
        "Response": labels[insufficient],

    }).to_csv(
        output / f"{split}_insufficient_data.csv",
        index=False
    )

    report = {
        "split": split,
        "rows": rows,
        "features": len(expected_names),
        "dtype": "float32",
        "filled_values": filled_values,
        "changed_observed_values": changed_observed,
        "incorrect_median_fills": incorrect_fills,

        "insufficient_data": int(
            insufficient.sum()
        ),

        "insufficient_data_defects": int(
            labels[insufficient].sum()
        ),

        "unseen_route_products": int(
            unseen_routes
        ),

        "elapsed_seconds": (
            perf_counter() - started
        ),

        "status": "PASS",
    }

    (
        output / f"{split}_transform_audit.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )

    print(
        f"PASS: {split} "
        f"({rows:,}, {len(expected_names)})"
    )

    return expected_names


# ============================================================
# 8. KIỂM TOÁN MA TRẬN ĐÃ LƯU
# ============================================================

def audit_matrix(
    data,
    split,
    processor,
    output,
    expected_names
):

    data = Path(data)
    output = Path(output)

    matrix = np.load(
        output / f"{split}.npy",
        mmap_mode="r"
    )

    ids = np.load(
        output / f"{split}_ids.npy",
        mmap_mode="r"
    )

    labels = np.load(
        output / f"{split}_labels.npy",
        mmap_mode="r"
    )

    if matrix.dtype != np.float32:

        raise ValueError(
            "Ma trận không phải float32."
        )

    if matrix.shape != (
        len(ids),
        len(expected_names)
    ):

        raise ValueError(
            "Kích thước ma trận không hợp lệ."
        )

    if len(labels) != len(ids):

        raise ValueError(
            "Số lượng Id và nhãn không khớp."
        )

    saved_metadata = pd.read_parquet(
        output / f"{split}_metadata.parquet"
    )

    if not np.array_equal(
        saved_metadata["Id"].to_numpy(),
        ids
    ):

        raise ValueError(
            "Id trong metadata không khớp."
        )

    if not np.array_equal(
        saved_metadata["Response"].to_numpy(),
        labels
    ):

        raise ValueError(
            "Nhãn trong metadata không khớp."
        )

    offset = 0

    mismatched_values = 0

    nonfinite_values = 0

    id_mismatches = 0

    label_mismatches = 0

    insufficient_mismatches = 0

    for block in frames(data, split):

        expected, names = processor.transform(
            block
        )

        if names != expected_names:

            raise ValueError(
                "Thứ tự đặc trưng không khớp."
            )

        end = offset + len(block)

        actual = matrix[offset:end]

        mismatched_values += int(
            np.count_nonzero(
                ~np.isclose(
                    actual,
                    expected,
                    rtol=1e-6,
                    atol=1e-7,
                    equal_nan=False
                )
            )
        )

        nonfinite_values += int(
            np.count_nonzero(
                ~np.isfinite(actual)
            )
        )

        id_mismatches += int(
            np.count_nonzero(
                ids[offset:end] !=
                block["Id"].to_numpy()
            )
        )

        label_mismatches += int(
            np.count_nonzero(
                labels[offset:end] !=
                block["Response"].to_numpy()
            )
        )

        insufficient = block[
            processor.route.sensors
        ].isna().all(axis=1).to_numpy()

        insufficient_mismatches += int(
            np.count_nonzero(
                insufficient !=
                saved_metadata[
                    "insufficient_data"
                ].to_numpy()[offset:end]
            )
        )

        offset = end

    if offset != matrix.shape[0]:

        raise ValueError(
            "Số dòng kiểm toán không khớp."
        )

    if any([
        mismatched_values,
        nonfinite_values,
        id_mismatches,
        label_mismatches,
        insufficient_mismatches
    ]):

        raise ValueError(
            f"Kiểm toán ma trận {split} thất bại."
        )

    result = {
        "split": split,
        "rows": offset,
        "features": matrix.shape[1],
        "dtype": str(matrix.dtype),
        "mismatched_values": mismatched_values,
        "nonfinite_values": nonfinite_values,
        "id_mismatches": id_mismatches,
        "label_mismatches": label_mismatches,

        "insufficient_flag_mismatches":
            insufficient_mismatches,

        "status": "PASS",
    }

    del matrix
    del ids
    del labels

    print(
        f"PASS: Kiểm toán ma trận {split}",
        flush=True
    )

    return result



# ============================================================
# 9.1. MULTI-FEATURE PIPELINE V2.1
# ============================================================

FEATURE_CONFIGS = {
    "F1": "Median + Route",
    "F2": "Median + Route + Extended",
    "F3": "Raw NaN",
    "F4": "Raw NaN + Route",
    "F5": "Raw NaN + Route + Extended",
    "F6": "Route + Extended",
}

DEFAULT_BASELINE = Path(
    "results/study_v2/prepare"
)

DEFAULT_MULTI_OUTPUT = Path(
    "results/study_v2/feature_sets"
)


class MultiFeatureProcessor:

    def __init__(self, baseline, extended):

        self.baseline = baseline

        self.extended = extended

        self.sensors = list(
            baseline.route.sensors
        )

        if self.sensors != extended.sensors:

            raise ValueError(
                "Schema cảm biến không khớp."
            )

        if baseline.rows != extended.normal_rows:

            raise ValueError(
                "Số sản phẩm Fit không khớp."
            )

        if baseline.patterns != extended.patterns:

            raise ValueError(
                "Route patterns không khớp."
            )


    def transform_all(self, block):

        # --------------------------------------------
        # 1. BASELINE: MEDIAN + ROUTE
        # --------------------------------------------

        baseline_matrix, baseline_names = (
            self.baseline.transform(block)
        )

        retained = len(
            self.baseline.columns
        )

        route_matrix = baseline_matrix[
            :, retained:
        ]

        route_names = baseline_names[
            retained:
        ]

        # --------------------------------------------
        # 2. RAW SENSOR FEATURES
        # --------------------------------------------

        raw_matrix = block[
            self.sensors
        ].to_numpy(
            dtype=np.float32
        )

        if np.isinf(raw_matrix).any():

            raise ValueError(
                "Raw sensors chứa Infinity."
            )

        # --------------------------------------------
        # 3. EXTENDED FEATURES
        # --------------------------------------------

        extended_frame = (
            self.extended.transform(block)
        )

        extended_matrix = (
            extended_frame.to_numpy(
                dtype=np.float32
            )
        )

        extended_names = (
            extended_frame.columns.tolist()
        )

        # --------------------------------------------
        # 4. KIỂM TRA CỜ CHẤT LƯỢNG
        # --------------------------------------------

        expected_empty = np.isnan(
            raw_matrix
        ).all(axis=1)

        actual_empty = extended_frame[
            "insufficient_data"
        ].to_numpy(dtype=bool)

        if not np.array_equal(
            expected_empty,
            actual_empty
        ):

            raise ValueError(
                "Sai cờ insufficient_data."
            )

        route_index = route_names.index(
            "route_frequency"
        )

        expected_unseen = (
            route_matrix[:, route_index] == 0
        )

        actual_unseen = extended_frame[
            "unseen_route"
        ].to_numpy(dtype=bool)

        if not np.array_equal(
            expected_unseen,
            actual_unseen
        ):

            raise ValueError(
                "Sai cờ unseen_route."
            )

        outlier_count = extended_frame[
            "outlier_count"
        ].to_numpy()

        valid_count = extended_frame[
            "valid_reference_count"
        ].to_numpy()

        lower_count = extended_frame[
            "lower_outlier_count"
        ].to_numpy()

        upper_count = extended_frame[
            "upper_outlier_count"
        ].to_numpy()

        if np.any(outlier_count > valid_count):

            raise ValueError(
                "Số ngoại lệ vượt số tham chiếu."
            )

        if not np.array_equal(
            outlier_count,
            lower_count + upper_count
        ):

            raise ValueError(
                "Số ngoại lệ không nhất quán."
            )

        expected_fraction = np.divide(
            outlier_count,
            valid_count,
            out=np.zeros_like(outlier_count),
            where=valid_count > 0
        )

        if not np.allclose(
            expected_fraction,
            extended_frame[
                "outlier_fraction"
            ].to_numpy()
        ):

            raise ValueError(
                "Sai tỷ lệ ngoại lệ."
            )

        # --------------------------------------------
        # 5. TẠO SÁU CẤU HÌNH
        # --------------------------------------------

        configurations = {

            "F1": (
                baseline_matrix,
                baseline_names
            ),

            "F2": (
                np.column_stack([
                    baseline_matrix,
                    extended_matrix
                ]),
                [
                    *baseline_names,
                    *extended_names
                ]
            ),

            "F3": (
                raw_matrix,
                self.sensors
            ),

            "F4": (
                np.column_stack([
                    raw_matrix,
                    route_matrix
                ]),
                [
                    *self.sensors,
                    *route_names
                ]
            ),

            "F5": (
                np.column_stack([
                    raw_matrix,
                    route_matrix,
                    extended_matrix
                ]),
                [
                    *self.sensors,
                    *route_names,
                    *extended_names
                ]
            ),

            "F6": (
                np.column_stack([
                    route_matrix,
                    extended_matrix
                ]),
                [
                    *route_names,
                    *extended_names
                ]
            ),
        }

        # --------------------------------------------
        # 6. KIỂM TRA ĐẦU RA
        # --------------------------------------------

        for name, (matrix, columns) in (
            configurations.items()
        ):

            if matrix.dtype != np.float32:

                raise ValueError(
                    f"{name}: Sai dtype."
                )

            if matrix.shape != (
                len(block),
                len(columns)
            ):

                raise ValueError(
                    f"{name}: Sai kích thước."
                )

            if len(columns) != len(set(columns)):

                raise ValueError(
                    f"{name}: Trùng tên đặc trưng."
                )

            if np.isinf(matrix).any():

                raise ValueError(
                    f"{name}: Có Infinity."
                )

            if name in ("F1", "F2", "F6"):

                if not np.isfinite(matrix).all():

                    raise ValueError(
                        f"{name}: Có NaN hoặc Infinity."
                    )

            else:

                # NaN chỉ được tồn tại trong
                # phần cảm biến gốc.

                if not np.array_equal(
                    np.isnan(
                        matrix[:, :len(self.sensors)]
                    ),
                    np.isnan(raw_matrix)
                ):

                    raise ValueError(
                        f"{name}: Thay đổi mặt nạ NaN."
                    )

                if not np.isfinite(
                    matrix[:, len(self.sensors):]
                ).all():

                    raise ValueError(
                        f"{name}: Đặc trưng bổ sung "
                        "chứa NaN."
                    )

        return configurations


# ============================================================
# 9.2. XUẤT SÁU BỘ ĐẶC TRƯNG
# ============================================================

def materialize_feature_sets(
    data,
    split,
    processor,
    baseline_dir,
    output
):

    started = perf_counter()

    data = Path(data)

    output = Path(output)

    baseline_dir = Path(baseline_dir)

    with pq.ParquetFile(
        data / f"{split}.parquet"
    ) as source:

        rows = source.metadata.num_rows

    baseline_matrix = np.load(
        baseline_dir / f"{split}.npy",
        mmap_mode="r"
    )

    baseline_ids = np.load(
        baseline_dir / f"{split}_ids.npy",
        mmap_mode="r"
    )

    baseline_labels = np.load(
        baseline_dir / f"{split}_labels.npy",
        mmap_mode="r"
    )

    baseline_names = pd.read_csv(
        baseline_dir / "features.csv"
    )["feature"].tolist()

    if baseline_matrix.shape != (
        rows,
        len(baseline_names)
    ):

        raise ValueError(
            "Baseline không khớp dữ liệu đầu vào."
        )

    if len(baseline_ids) != rows:

        raise ValueError("Sai số lượng Id.")

    if len(baseline_labels) != rows:

        raise ValueError("Sai số lượng nhãn.")

    destinations = {}

    feature_names = {}

    nan_counts = Counter()

    offset = 0

    for number, block in enumerate(
        frames(data, split),
        start=1
    ):

        end = offset + len(block)

        if end > rows:

            raise ValueError(
                "Vượt số dòng dự kiến."
            )

        # --------------------------------------------
        # KIỂM TRA ID VÀ NHÃN
        # --------------------------------------------

        if not np.array_equal(
            baseline_ids[offset:end],
            block["Id"].to_numpy()
        ):

            raise ValueError(
                f"{split}: Id sai thứ tự."
            )

        if not np.array_equal(
            baseline_labels[offset:end],
            block["Response"].to_numpy()
        ):

            raise ValueError(
                f"{split}: Nhãn sai thứ tự."
            )

        configurations = (
            processor.transform_all(block)
        )

        # --------------------------------------------
        # KIỂM TRA F1 KHÔNG THAY ĐỔI
        # --------------------------------------------

        f1_matrix, f1_names = configurations["F1"]

        if f1_names != baseline_names:

            raise ValueError(
                "F1 thay đổi tên đặc trưng."
            )

        if not np.array_equal(
            f1_matrix,
            baseline_matrix[offset:end]
        ):

            raise ValueError(
                "F1 khác ma trận đã nghiệm thu."
            )

        # --------------------------------------------
        # GHI MA TRẬN THEO KHỐI
        # --------------------------------------------

        for name, (matrix, columns) in (
            configurations.items()
        ):

            directory = output / name

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

            if name not in destinations:

                feature_names[name] = list(
                    columns
                )

                destinations[name] = (
                    np.lib.format.open_memmap(

                        directory / f"{split}.npy",

                        mode="w+",

                        dtype=np.float32,

                        shape=(
                            rows,
                            len(columns)
                        )
                    )
                )

            elif columns != feature_names[name]:

                raise ValueError(
                    f"{name}: Thứ tự cột thay đổi."
                )

            destinations[name][offset:end] = (
                matrix
            )

            nan_counts[name] += int(
                np.isnan(matrix).sum()
            )

        offset = end

        if number == 1 or number % 20 == 0:

            print(
                f"{split}: "
                f"{offset:,}/{rows:,} sản phẩm",
                flush=True
            )

    if offset != rows:

        raise ValueError(
            "Số dòng xuất không khớp."
        )

    # --------------------------------------------
    # LƯU METADATA VÀ SCHEMA
    # --------------------------------------------

    reports = []

    for name in FEATURE_CONFIGS:

        directory = output / name

        destinations[name].flush()

        del destinations[name]

        columns = feature_names[name]

        feature_path = directory / "features.csv"

        if feature_path.exists():

            existing = pd.read_csv(
                feature_path
            )["feature"].tolist()

            if existing != columns:

                raise ValueError(
                    f"{name}: Train và Validation "
                    "khác schema."
                )

        else:

            pd.Series(
                columns,
                name="feature"
            ).to_csv(
                feature_path,
                index=False
            )

        np.save(
            directory / f"{split}_ids.npy",
            baseline_ids
        )

        np.save(
            directory / f"{split}_labels.npy",
            baseline_labels
        )

        reports.append({

            "configuration": name,

            "description": FEATURE_CONFIGS[name],

            "split": split,

            "rows": rows,

            "features": len(columns),

            "dtype": "float32",

            "nan_values": nan_counts[name],

            "nan_fraction": (
                nan_counts[name] /
                (rows * len(columns))
            ),

            "file_bytes": (
                directory / f"{split}.npy"
            ).stat().st_size,

            "status": "WRITTEN",
        })

        print(
            f"{name} - {split}: "
            f"({rows:,}, {len(columns)})"
        )

    del baseline_matrix

    del baseline_ids

    del baseline_labels

    print(
        f"Xuất {split} hoàn thành trong "
        f"{perf_counter() - started:.2f}s"
    )

    return reports


# ============================================================
# 9.3. KIỂM TOÁN TOÀN BỘ MA TRẬN
# ============================================================

def audit_feature_sets(
    data,
    split,
    processor,
    output
):

    output = Path(output)

    matrices = {}

    names = {}

    ids = {}

    labels = {}

    mismatches = Counter()

    infinity_counts = Counter()

    nan_counts = Counter()

    for config in FEATURE_CONFIGS:

        directory = output / config

        matrices[config] = np.load(
            directory / f"{split}.npy",
            mmap_mode="r"
        )

        names[config] = pd.read_csv(
            directory / "features.csv"
        )["feature"].tolist()

        ids[config] = np.load(
            directory / f"{split}_ids.npy",
            mmap_mode="r"
        )

        labels[config] = np.load(
            directory / f"{split}_labels.npy",
            mmap_mode="r"
        )

        if matrices[config].dtype != np.float32:

            raise ValueError(
                f"{config}: Sai dtype."
            )

        if matrices[config].shape != (
            len(ids[config]),
            len(names[config])
        ):

            raise ValueError(
                f"{config}: Sai shape."
            )

        if len(labels[config]) != len(ids[config]):

            raise ValueError(
                f"{config}: Sai số nhãn."
            )

    offset = 0

    for number, block in enumerate(
        frames(data, split),
        start=1
    ):

        end = offset + len(block)

        expected_sets = (
            processor.transform_all(block)
        )

        for config, (expected, columns) in (
            expected_sets.items()
        ):

            if columns != names[config]:

                raise ValueError(
                    f"{config}: Sai tên cột."
                )

            actual = matrices[config][offset:end]

            mismatches[config] += int(
                np.count_nonzero(
                    ~(
                        (actual == expected)
                        |
                        (
                            np.isnan(actual)
                            & np.isnan(expected)
                        )
                    )
                )
            )

            infinity_counts[config] += int(
                np.isinf(actual).sum()
            )

            nan_counts[config] += int(
                np.isnan(actual).sum()
            )

            if not np.array_equal(
                ids[config][offset:end],
                block["Id"].to_numpy()
            ):

                raise ValueError(
                    f"{config}: Id sai thứ tự."
                )

            if not np.array_equal(
                labels[config][offset:end],
                block["Response"].to_numpy()
            ):

                raise ValueError(
                    f"{config}: Nhãn sai thứ tự."
                )

        offset = end

        if number == 1 or number % 20 == 0:

            print(
                f"Audit {split}: "
                f"{offset:,} sản phẩm",
                flush=True
            )

    reports = []

    for config in FEATURE_CONFIGS:

        if offset != matrices[config].shape[0]:

            raise ValueError(
                f"{config}: Sai số dòng."
            )

        if mismatches[config] != 0:

            raise ValueError(
                f"{config}: Ma trận sai lệch."
            )

        if infinity_counts[config] != 0:

            raise ValueError(
                f"{config}: Có Infinity."
            )

        if config in ("F1", "F2", "F6"):

            if nan_counts[config] != 0:

                raise ValueError(
                    f"{config}: Có NaN."
                )

        reports.append({

            "configuration": config,

            "split": split,

            "rows": offset,

            "features": len(names[config]),

            "mismatched_values":
                mismatches[config],

            "infinity_values":
                infinity_counts[config],

            "nan_values":
                nan_counts[config],

            "id_alignment": True,

            "label_alignment": True,

            "status": "PASS",
        })

        print(
            f"PASS: {config} - {split}",
            flush=True
        )

    del matrices

    del ids

    del labels

    return reports


# ============================================================
# 9.4. QUY TRÌNH MULTI-FEATURE V2.1
# ============================================================

def prepare_feature_sets(
    data,
    baseline_dir,
    output
):

    import shutil

    started = perf_counter()

    data = Path(data)

    baseline_dir = Path(baseline_dir)

    output = Path(output)

    print("=" * 65)

    print("DM26-12 - MULTI-FEATURE V2.1")

    print("=" * 65)

    if output.exists():

        raise FileExistsError(
            f"Output đã tồn tại: {output}"
        )

    if not baseline_dir.is_dir():

        raise FileNotFoundError(
            baseline_dir
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    free_bytes = shutil.disk_usage(
        output.parent
    ).free

    if free_bytes < 7 * 1024**3:

        raise OSError(
            "Cần tối thiểu 7 GiB ổ cứng trống."
        )

    # --------------------------------------------
    # BƯỚC 1: KIỂM TOÁN ĐẦU VÀO
    # --------------------------------------------

    print("\n[1/7] Kiểm toán đầu vào")

    input_audit, overlaps = audit_input(data)

    baseline_summary = json.loads(
        (
            baseline_dir /
            "prepare_summary.json"
        ).read_text(encoding="utf-8")
    )

    if baseline_summary.get("status") != "PASS":

        raise ValueError(
            "Baseline chưa được nghiệm thu."
        )

    if Path(
        baseline_summary["data_directory"]
    ).resolve() != data.resolve():

        raise ValueError(
            "Baseline thuộc dataset khác."
        )

    # --------------------------------------------
    # BƯỚC 2: NẠP BASELINE PROCESSOR
    # --------------------------------------------

    print("\n[2/7] Nạp MedianRoute đã nghiệm thu")

    baseline = joblib.load(
        baseline_dir / "processor.joblib"
    )

    if baseline.fit_split != "train":

        raise ValueError(
            "Baseline không Fit trên Train."
        )

    if baseline.fit_response != 0:

        raise ValueError(
            "Baseline không Fit trên Train đạt."
        )

    print(
        f"Baseline normal rows: "
        f"{baseline.rows:,}"
    )

    # --------------------------------------------
    # BƯỚC 3: FIT EXTENDED FEATURES
    # --------------------------------------------

    print("\n[3/7] Fit Extended Features")

    extended = ExtendedFeatures(
        baseline.route.sensors,
        min_observations=100,
        outlier_threshold=1.5
    ).fit(data)

    processor = MultiFeatureProcessor(
        baseline,
        extended
    )

    with TemporaryDirectory(
        dir=output.parent
    ) as temporary:

        staging = Path(temporary) / "feature_sets"

        staging.mkdir()

        input_audit.to_csv(
            staging / "input_audit.csv",
            index=False
        )

        joblib.dump(
            processor,
            staging / "multi_processor.joblib"
        )

        extended.reference_report().to_csv(
            staging / "robust_reference.csv",
            index=False
        )

        # ----------------------------------------
        # BƯỚC 4: TẠO TRAIN
        # ----------------------------------------

        print("\n[4/7] Tạo 6 bộ đặc trưng Train")

        train_reports = materialize_feature_sets(
            data,
            "train",
            processor,
            baseline_dir,
            staging
        )

        # ----------------------------------------
        # BƯỚC 5: TẠO VALIDATION
        # ----------------------------------------

        print("\n[5/7] Tạo 6 bộ đặc trưng Validation")

        validation_reports = (
            materialize_feature_sets(
                data,
                "validation",
                processor,
                baseline_dir,
                staging
            )
        )

        # ----------------------------------------
        # BƯỚC 6: KIỂM TOÁN
        # ----------------------------------------

        print("\n[6/7] Kiểm toán toàn bộ ma trận")

        saved_processor = joblib.load(
            staging / "multi_processor.joblib"
        )

        audits = []

        for split in ("train", "validation"):

            audits.extend(
                audit_feature_sets(
                    data,
                    split,
                    saved_processor,
                    staging
                )
            )

        pd.DataFrame(audits).to_csv(
            staging / "feature_matrix_audit.csv",
            index=False
        )

        # ----------------------------------------
        # BƯỚC 7: BÁO CÁO
        # ----------------------------------------

        print("\n[7/7] Xuất báo cáo")

        reports = (
            train_reports +
            validation_reports
        )

        for report in reports:

            report["status"] = "PASS"

        report_frame = pd.DataFrame(reports)

        report_frame.to_csv(
            staging / "feature_sets_summary.csv",
            index=False
        )

        summary = {

            "pipeline_version": "2.1",

            "fit_split": "train",

            "fit_response": 0,

            "normal_rows": baseline.rows,

            "raw_sensors": len(
                baseline.route.sensors
            ),

            "retained_sensors": len(
                baseline.columns
            ),

            "valid_robust_references": int(
                extended.valid_reference.sum()
            ),

            "route_patterns": len(
                baseline.patterns
            ),

            "group_overlap": overlaps,

            "baseline_preserved": True,

            "min_observations": 100,

            "outlier_threshold": 1.5,

            "configurations": FEATURE_CONFIGS,

            "feature_sets": reports,

            "matrix_audits": audits,

            "test_materialized": False,

            "elapsed_seconds": (
                perf_counter() - started
            ),

            "status": "PASS",
        }

        (
            staging / "multi_feature_summary.json"
        ).write_text(

            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            ),

            encoding="utf-8"
        )

        if output.exists():

            raise FileExistsError(output)

        staging.rename(output)

    print("\n" + "=" * 65)

    print("HOÀN THÀNH MULTI-FEATURE V2.1")

    print("=" * 65)

    print(
        report_frame[
            [
                "configuration",
                "split",
                "rows",
                "features",
                "nan_values",
                "status"
            ]
        ].to_string(index=False)
    )

    print(
        f"\nThời gian: "
        f"{perf_counter() - started:.2f} giây"
    )

    print("PASS: Bảo toàn Baseline F1.")

    print("PASS: Bảo toàn Id và nhãn.")

    print("PASS: Kiểm toán 12 ma trận.")

    print("PASS: Không Fit trên Validation/Test.")

    print("PASS: Không có Infinity.")

    print("PASS: Chưa tạo ma trận Test.")

    return summary




# ============================================================
# 10. COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--missing-threshold",
        type=float,
        default=MISSING_THRESHOLD
    )

    parser.add_argument(
        "--mode",
        choices=[
            "baseline",
            "multi"
        ],
        default="baseline"
    )

    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=DEFAULT_BASELINE
    )

    args = parser.parse_args()

    if args.mode == "baseline":

        summary = prepare(
            data=args.data,
            output=args.output or DEFAULT_OUTPUT,
            missing_threshold=args.missing_threshold
        )

    else:

        summary = prepare_feature_sets(
            data=args.data,
            baseline_dir=args.baseline_dir,
            output=args.output or DEFAULT_MULTI_OUTPUT
        )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    from src.study_data import main
    main()
