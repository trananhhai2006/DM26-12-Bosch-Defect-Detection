
"""
DM26-12 - Bosch Production Line Performance.

Feature Engineering V2.

Hai chế độ:
1. Baseline Route Features:
   - Giữ nguyên đặc trưng V1.
   - Tương thích với MedianRoute hiện tại.

2. Extended Features:
   - Data Quality Features.
   - Line Missing Features.
   - Station Missing Features.
   - Robust Outlier Features.
   - Unseen Route Features.

Mọi đặc trưng được tính trước Median Imputation.
"""

from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.week1 import production_structure


# ============================================================
# 1. CẤU HÌNH
# ============================================================

BATCH_SIZE = 2048

GROUP_SIZE = 32

OUTLIER_THRESHOLD = 1.5

MIN_OBSERVATIONS = 100

EPSILON = 1e-8


# ============================================================
# 2. ROUTE FEATURES - GIỮ TƯƠNG THÍCH V1
# ============================================================

class RouteFeatures:

    def __init__(self, sensors):

        self.sensors = list(sensors)

        if len(self.sensors) != len(set(self.sensors)):

            raise ValueError(
                "Tên cảm biến bị trùng."
            )

        structure = production_structure(
            self.sensors
        )

        if (
            len(structure) != len(self.sensors)
            or structure.empty
        ):

            raise ValueError(
                "Cần tên cảm biến dạng Lx_Sy_Fz."
            )

        self.stations = structure.groupby(
            ["line", "station"],
            sort=True
        ).indices


    def extract(self, frame):
        """
        Tạo đặc trưng Route gốc.

        Không thay đổi công thức V1.
        """

        observed = frame[
            self.sensors
        ].notna().to_numpy()

        visits = {}

        lines = {}

        for (line, station), indices in (
            self.stations.items()
        ):

            seen = observed[
                :, indices
            ].any(axis=1)

            visits[
                f"L{line}_S{station}_observed"
            ] = seen

            lines[line] = (
                lines.get(line, False) | seen
            )

        flags = pd.DataFrame(
            visits,
            index=frame.index
        )

        count = observed.sum(axis=1)

        features = flags.assign(

            station_count=flags.sum(axis=1),

            line_count=np.stack(
                list(lines.values())
            ).sum(axis=0),

            measurement_count=count,

            missing_count=(
                len(self.sensors) - count
            ),

            missing_fraction=(
                1 - count / len(self.sensors)
            )
        )

        # Biểu diễn tập trạm có phép đo.
        # Không giả định thứ tự sản xuất.
        patterns = [

            row.tobytes()

            for row in np.packbits(
                flags.to_numpy(),
                axis=1
            )
        ]

        return (
            features.astype("float32"),
            patterns
        )


# ============================================================
# 3. ĐỌC DỮ LIỆU THEO KHỐI
# ============================================================

def read_feature_batches(
    data,
    split="train",
    columns=None
):

    path = (
        Path(data) /
        f"{split}.parquet"
    )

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
# 4. EXTENDED FEATURES
# ============================================================

class ExtendedFeatures:
    """
    Bộ đặc trưng mở rộng.

    Fit:
        Chỉ học từ Train đạt.

    Transform:
        Áp dụng tham số cố định lên dữ liệu mới.
    """

    def __init__(
        self,
        sensors,
        min_observations=MIN_OBSERVATIONS,
        outlier_threshold=OUTLIER_THRESHOLD
    ):

        self.sensors = list(sensors)

        if min_observations < 1:

            raise ValueError(
                "min_observations phải lớn hơn 0."
            )

        if outlier_threshold <= 0:

            raise ValueError(
                "outlier_threshold phải lớn hơn 0."
            )

        self.min_observations = (
            min_observations
        )

        self.outlier_threshold = (
            outlier_threshold
        )

        self.route = RouteFeatures(
            self.sensors
        )

        structure = production_structure(
            self.sensors
        )

        self.stations = structure.groupby(
            ["line", "station"],
            sort=True
        ).indices

        self.lines = structure.groupby(
            "line",
            sort=True
        ).indices

        self.fitted = False


    # ========================================================
    # 5. HỌC THAM SỐ ROBUST STATISTICS
    # ========================================================

    def fit(self, data):
        """
        Học Q1, Median, Q3 và IQR
        từ các sản phẩm đạt trong Train.

        Q1: Phân vị 25%.
        Q3: Phân vị 75%.
        IQR = Q3 - Q1.
        """

        started = perf_counter()

        data = Path(data)

        self.fitted = False

        self.patterns = Counter()

        self.normal_rows = 0

        print(
            "Đang học Extended Features "
            "trên Train đạt...",
            flush=True
        )

        # ----------------------------------------------------
        # 5.1. HỌC ROUTE PATTERNS
        # ----------------------------------------------------

        for block in read_feature_batches(
            data,
            "train",
            ["Response", *self.sensors]
        ):

            normal = block.loc[
                block["Response"] == 0
            ]

            if normal.empty:
                continue

            _, patterns = self.route.extract(
                normal
            )

            self.patterns.update(
                patterns
            )

            self.normal_rows += len(
                normal
            )

        if self.normal_rows == 0:

            raise ValueError(
                "Không có sản phẩm đạt trong Train."
            )

        if (
            sum(self.patterns.values())
            != self.normal_rows
        ):

            raise ValueError(
                "Số lượng Route không hợp lệ."
            )

        # ----------------------------------------------------
        # 5.2. HỌC PHÂN VỊ THEO NHÓM CỘT
        # ----------------------------------------------------

        n_features = len(self.sensors)

        self.q1 = np.full(
            n_features,
            np.nan,
            dtype=np.float64
        )

        self.median = np.full(
            n_features,
            np.nan,
            dtype=np.float64
        )

        self.q3 = np.full(
            n_features,
            np.nan,
            dtype=np.float64
        )

        self.observed_counts = np.zeros(
            n_features,
            dtype=np.int64
        )

        total_groups = (
            n_features + GROUP_SIZE - 1
        ) // GROUP_SIZE

        for number, start in enumerate(
            range(
                0,
                n_features,
                GROUP_SIZE
            ),
            start=1
        ):

            group = self.sensors[
                start:start + GROUP_SIZE
            ]

            values = pd.concat(
                [

                    block.loc[
                        block["Response"] == 0,
                        group
                    ]

                    for block in read_feature_batches(
                        data,
                        "train",
                        ["Response", *group]
                    )
                ],

                ignore_index=True
            )

            if len(values) != self.normal_rows:

                raise ValueError(
                    "Sai số dòng khi học phân vị."
                )

            if np.isinf(
                values.to_numpy()
            ).any():

                raise ValueError(
                    "Train chứa giá trị vô cực."
                )

            end = start + len(group)

            self.observed_counts[
                start:end
            ] = values.count().to_numpy()

            quantiles = values.quantile(
                [0.25, 0.50, 0.75]
            )

            self.q1[start:end] = (
                quantiles.loc[0.25].to_numpy()
            )

            self.median[start:end] = (
                quantiles.loc[0.50].to_numpy()
            )

            self.q3[start:end] = (
                quantiles.loc[0.75].to_numpy()
            )

            del values

            print(
                f"Robust Statistics: "
                f"{number}/{total_groups}",
                flush=True
            )

        # ----------------------------------------------------
        # 5.3. TÍNH IQR
        # ----------------------------------------------------

        self.iqr = self.q3 - self.q1

        # Không sử dụng cảm biến:
        # - Có quá ít quan sát.
        # - Không có phân vị hợp lệ.
        # - IQR bằng hoặc gần bằng 0.

        self.valid_reference = (

            (
                self.observed_counts
                >= self.min_observations
            )

            & np.isfinite(self.q1)

            & np.isfinite(self.median)

            & np.isfinite(self.q3)

            & (self.iqr > EPSILON)
        )

        if not self.valid_reference.any():

            raise ValueError(
                "Không có cảm biến tham chiếu hợp lệ."
            )

        # ----------------------------------------------------
        # 5.4. NGƯỠNG NGOẠI LỆ TUKEY
        # ----------------------------------------------------

        self.lower = (
            self.q1 -
            self.outlier_threshold * self.iqr
        )

        self.upper = (
            self.q3 +
            self.outlier_threshold * self.iqr
        )

        self.fit_seconds = (
            perf_counter() - started
        )

        self.fit_split = "train"

        self.fit_response = 0

        self.fitted = True

        print(
            f"Train đạt: {self.normal_rows:,}"
        )

        print(
            f"Cảm biến tham chiếu hợp lệ: "
            f"{self.valid_reference.sum():,}"
        )

        print(
            f"Route patterns: "
            f"{len(self.patterns):,}"
        )

        print(
            f"PASS: Fit Extended Features "
            f"trong {self.fit_seconds:.2f}s"
        )

        return self


    # ========================================================
    # 6. BIẾN ĐỔI ĐẶC TRƯNG
    # ========================================================

    def transform(self, frame):

        if not self.fitted:

            raise RuntimeError(
                "Cần gọi fit trước transform."
            )

        if not set(self.sensors).issubset(
            frame.columns
        ):

            raise ValueError(
                "Thiếu cột cảm biến."
            )

        if len(frame) == 0:

            raise ValueError(
                "Không có sản phẩm để biến đổi."
            )

        values = frame[
            self.sensors
        ].to_numpy(
            dtype=np.float64
        )

        if np.isinf(values).any():

            raise ValueError(
                "Phát hiện giá trị vô cực."
            )

        observed = ~np.isnan(values)

        result = {}

        # ----------------------------------------------------
        # 6.1. DATA QUALITY FEATURES
        # ----------------------------------------------------

        observed_count = observed.sum(
            axis=1
        )

        result["insufficient_data"] = (
            observed_count == 0
        )

        valid = (
            observed &
            self.valid_reference[None, :]
        )

        valid_count = valid.sum(
            axis=1
        )

        result["no_valid_reference"] = (
            valid_count == 0
        )

        # ----------------------------------------------------
        # 6.2. LINE MISSING FRACTION
        # ----------------------------------------------------

        for line, indices in (
            self.lines.items()
        ):

            result[
                f"L{line}_missing_fraction"
            ] = (

                1 -

                observed[
                    :, indices
                ].mean(axis=1)
            )

        # ----------------------------------------------------
        # 6.3. STATION MISSING FRACTION
        # ----------------------------------------------------

        for (line, station), indices in (
            self.stations.items()
        ):

            result[
                f"L{line}_S{station}_missing_fraction"
            ] = (

                1 -

                observed[
                    :, indices
                ].mean(axis=1)
            )

        # ----------------------------------------------------
        # 6.4. ROBUST OUTLIER FEATURES
        # ----------------------------------------------------

        # Ngoại lệ thấp:
        # x < Q1 - 1.5 * IQR

        lower_outliers = (
            valid &
            (values < self.lower)
        )

        # Ngoại lệ cao:
        # x > Q3 + 1.5 * IQR

        upper_outliers = (
            valid &
            (values > self.upper)
        )

        outliers = (
            lower_outliers |
            upper_outliers
        )

        lower_count = lower_outliers.sum(
            axis=1
        )

        upper_count = upper_outliers.sum(
            axis=1
        )

        outlier_count = outliers.sum(
            axis=1
        )

        result["valid_reference_count"] = (
            valid_count
        )

        result["outlier_count"] = (
            outlier_count
        )

        result["lower_outlier_count"] = (
            lower_count
        )

        result["upper_outlier_count"] = (
            upper_count
        )

        result["outlier_fraction"] = np.divide(

            outlier_count,

            valid_count,

            out=np.zeros(
                len(frame),
                dtype=np.float64
            ),

            where=valid_count > 0
        )

        # Độ lệch tuyệt đối chuẩn hóa bằng IQR.
        # |x - Median| / IQR

        deviation = np.zeros_like(
            values,
            dtype=np.float64
        )

        np.subtract(
            values,
            self.median,
            out=deviation,
            where=valid
        )

        np.abs(
            deviation,
            out=deviation
        )

        np.divide(
            deviation,
            self.iqr,
            out=deviation,
            where=valid
        )

        result["robust_deviation_mean"] = (
            np.divide(

                deviation.sum(axis=1),

                valid_count,

                out=np.zeros(
                    len(frame),
                    dtype=np.float64
                ),

                where=valid_count > 0
            )
        )

        result["robust_deviation_max"] = (
            deviation.max(axis=1)
        )

        result["robust_deviation_rms"] = (
            np.sqrt(

                np.divide(

                    np.square(
                        deviation
                    ).sum(axis=1),

                    valid_count,

                    out=np.zeros(
                        len(frame),
                        dtype=np.float64
                    ),

                    where=valid_count > 0
                )
            )
        )

        # Đếm số trạm và dây chuyền
        # có ít nhất một cảm biến ngoại lệ.

        abnormal_stations = np.zeros(
            len(frame),
            dtype=np.int32
        )

        abnormal_lines = np.zeros(
            len(frame),
            dtype=np.int32
        )

        for indices in (
            self.stations.values()
        ):

            abnormal_stations += (

                outliers[
                    :, indices
                ].any(axis=1)
            )

        for indices in (
            self.lines.values()
        ):

            abnormal_lines += (

                outliers[
                    :, indices
                ].any(axis=1)
            )

        result["abnormal_station_count"] = (
            abnormal_stations
        )

        result["abnormal_line_count"] = (
            abnormal_lines
        )

        # ----------------------------------------------------
        # 6.5. UNSEEN ROUTE
        # ----------------------------------------------------

        _, patterns = self.route.extract(
            frame
        )

        result["unseen_route"] = [

            pattern not in self.patterns

            for pattern in patterns
        ]

        # ----------------------------------------------------
        # 6.6. KIỂM TRA ĐẦU RA
        # ----------------------------------------------------

        features = pd.DataFrame(
            result,
            index=frame.index
        ).astype("float32")

        if features.columns.duplicated().any():

            raise ValueError(
                "Tên đặc trưng mở rộng bị trùng."
            )

        if len(features) != len(frame):

            raise ValueError(
                "Số dòng đặc trưng không khớp."
            )

        if not np.isfinite(
            features.to_numpy()
        ).all():

            raise ValueError(
                "Extended Features chứa NaN hoặc Infinity."
            )

        return features


    # ========================================================
    # 7. BÁO CÁO THAM SỐ ĐÃ HỌC
    # ========================================================

    def reference_report(self):

        if not self.fitted:

            raise RuntimeError(
                "Processor chưa được Fit."
            )

        return pd.DataFrame({

            "feature": self.sensors,

            "observed_count":
                self.observed_counts,

            "q1": self.q1,

            "median": self.median,

            "q3": self.q3,

            "iqr": self.iqr,

            "lower_bound": self.lower,

            "upper_bound": self.upper,

            "valid_reference":
                self.valid_reference,
        })
