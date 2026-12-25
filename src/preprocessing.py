"""Học phép điền thiếu, ngưỡng giữ cột và tần suất lộ trình riêng trên Train."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import os

import joblib
import numpy as np
import pyarrow.parquet as pq

from src.feature_engineering import RouteFeatures

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/week1"
CACHE = ROOT / "data/processed/week2"
MODELS = ROOT / "results/models"
METRICS = ROOT / "results/metrics"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
SEED = 42


def batches(split, batch_size=2048):
    with pq.ParquetFile(DATA / f"{split}.parquet") as source:
        for batch in source.iter_batches(batch_size=batch_size, use_threads=False):
            yield batch.to_pandas(use_threads=False)


class Preprocessor:
    def fit(self, chunks):
        self.patterns = Counter()
        self.rows = 0
        for frame in chunks:
            if not self.rows:
                self.route = RouteFeatures(frame.columns.drop(["Id", "Response"]))
                counts = np.zeros(len(self.route.sensors), dtype=np.int64)
                totals = np.zeros_like(counts, dtype=np.float64)
            values = frame[self.route.sensors].to_numpy(dtype="float32")
            counts += np.isfinite(values).sum(axis=0)
            totals += np.nansum(values, axis=0, dtype=np.float64)
            _, patterns = self.route.extract(frame)
            self.patterns.update(patterns)
            self.rows += len(frame)
        if not self.rows:
            raise ValueError("Train rỗng.")
        keep = counts * 20 >= self.rows
        self.columns = [name for name, ok in zip(self.route.sensors, keep) if ok]
        self.means = (totals[keep] / counts[keep]).astype("float32")
        return self

    def transform(self, frame):
        derived, patterns = self.route.extract(frame)
        derived["route_frequency"] = np.fromiter(
            (self.patterns[key] / self.rows for key in patterns), dtype="float32", count=len(frame)
        )
        raw = frame[self.columns].to_numpy(dtype="float32")
        raw = np.where(np.isnan(raw), self.means, raw)
        return np.column_stack([raw, derived.to_numpy(dtype="float32")])


def fit_train():
    start = perf_counter()
    MODELS.mkdir(parents=True, exist_ok=True)
    processor = Preprocessor().fit(batches("train"))
    joblib.dump(processor, MODELS / "preprocessing.joblib")
    info = dict(train_rows=processor.rows, retained=len(processor.columns),
                dropped=len(processor.route.sensors)-len(processor.columns),
                route_patterns=len(processor.patterns), fit_seconds=perf_counter()-start)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "preprocessing.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return info


def prepare(split):
    """Ghi ma trận float32 theo khối để mô hình đọc lát cắt từ đĩa."""
    processor = joblib.load(MODELS / "preprocessing.joblib")
    CACHE.mkdir(parents=True, exist_ok=True)
    with pq.ParquetFile(DATA / f"{split}.parquet") as parquet:
        rows = parquet.metadata.num_rows
    start = perf_counter()
    with TemporaryDirectory(dir=CACHE) as folder:
        path = Path(folder) / f"{split}.npy"
        offset = 0
        for block, frame in enumerate(batches(split)):
            matrix = processor.transform(frame)
            if block == 0:
                output = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(rows, matrix.shape[1]))
            end = offset + len(frame)
            output[offset:end] = matrix
            offset = end
            if block % 25 == 0:
                print(f"{split} {end:,}/{rows:,}", flush=True)
        if offset != rows or rows == 0:
            raise ValueError("Số dòng đầu ra không hợp lệ.")
        del output
        os.replace(path, CACHE / path.name)
    return dict(split=split, rows=rows, features=matrix.shape[1], seconds=perf_counter()-start)


def inputs(split):
    matrix = np.load(CACHE / f"{split}.npy", mmap_mode="r")
    labels = pq.read_table(DATA / f"{split}.parquet", columns=["Response"], use_threads=False).column(0).to_numpy()
    if len(matrix) != len(labels):
        raise ValueError("Sai số dòng ma trận.")
    return matrix, labels


# ============================================================
# PREPROCESSING V2.4
# Giao diện truy cập dữ liệu và processor đã nghiệm thu
# ============================================================

import hashlib

import pandas as pd


# Đường dẫn riêng của pipeline V2.
# Không thay đổi các đường dẫn V1 phía trên.

DATA_V2 = ROOT / "data/processed/week1_v2"

STUDY_V2 = ROOT / "results/study_v2"

FEATURES_V2 = STUDY_V2 / "feature_sets"

LOCK_V24 = STUDY_V2 / "model_lock"


FEATURE_CONFIGURATIONS = {

    "F1": {
        "features": 536,
        "description": "Median + Route",
        "allow_nan": False
    },

    "F2": {
        "features": 603,
        "description": "Median + Route + Extended",
        "allow_nan": False
    },

    "F3": {
        "features": 968,
        "description": "Raw Sensors",
        "allow_nan": True
    },

    "F4": {
        "features": 1028,
        "description": "Raw Sensors + Route",
        "allow_nan": True
    },

    "F5": {
        "features": 1095,
        "description": "Raw Sensors + Route + Extended",
        "allow_nan": True
    },

    "F6": {
        "features": 127,
        "description": "Route + Extended",
        "allow_nan": False
    }
}


def file_sha256(path):
    """
    Tính SHA-256 theo từng khối dữ liệu.

    Không tải toàn bộ file vào RAM.
    """

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def preprocessing_summary_v2():
    """
    Đọc kết quả nghiệm thu Feature Engineering V2.
    """

    path = FEATURES_V2 / "multi_feature_summary.json"

    if not path.is_file():
        raise FileNotFoundError(path)

    summary = json.loads(
        path.read_text(encoding="utf-8")
    )

    if summary.get("status") != "PASS":
        raise RuntimeError(
            "Feature Engineering chưa nghiệm thu PASS."
        )

    if summary.get("test_materialized") is not False:
        raise RuntimeError(
            "Trạng thái dữ liệu Test không hợp lệ."
        )

    return summary



def load_processor_v24():
    """
    Tải và xác minh bộ tiền xử lý đã khóa V2.4.

    Kiểm tra:
        - Phiên bản Model Lock.
        - Trạng thái LOCKED.
        - Số lượng mô hình đã khóa.
        - Kết quả kiểm toán.
        - Tính toàn vẹn SHA-256.
        - Kiểu dữ liệu của processor.
        - Cấu trúc và số lượng cảm biến.

    Không huấn luyện lại.
    Không ghi đè artifact.
    Không sử dụng dữ liệu Test.
    """

    from src.study_data import MultiFeatureProcessor

    # ========================================================
    # 1. KIỂM TRA MODEL LOCK
    # ========================================================

    lock_path = LOCK_V24 / "lock.json"

    if not lock_path.is_file():
        raise FileNotFoundError(lock_path)

    lock = json.loads(
        lock_path.read_text(encoding="utf-8")
    )

    if str(lock.get("version")) != "2.4":
        raise RuntimeError(
            "Không đúng phiên bản Model Lock V2.4."
        )

    # Model Lock sử dụng LOCKED, không phải PASS.

    if lock.get("status") != "LOCKED":
        raise RuntimeError(
            "Model Lock chưa được khóa hợp lệ."
        )

    if lock.get("locked_models") != 7:
        raise RuntimeError(
            "Số lượng mô hình đã khóa không đúng."
        )

    expected_models = {

        "IF",
        "LOF",
        "RF",
        "LightGBM",
        "XGBoost",
        "LightGBM_L10",
        "XGBoost_L50"

    }

    selected = lock.get("selected")

    if not isinstance(selected, dict):
        raise RuntimeError(
            "Model Lock thiếu danh sách mô hình."
        )

    if set(selected) != expected_models:
        raise RuntimeError(
            "Danh sách mô hình đã khóa không hợp lệ."
        )

    if lock.get("champion") not in selected:
        raise RuntimeError(
            "Champion không thuộc danh sách đã khóa."
        )

    if lock.get("test_used") is not False:
        raise RuntimeError(
            "Test đã được sử dụng tại giai đoạn khóa."
        )

    # ========================================================
    # 2. KIỂM TRA KẾT QUẢ AUDIT
    # ========================================================

    required_audits = (

        "processor_audit",
        "manifest_audit",
        "validation_audit"

    )

    for audit in required_audits:

        if lock.get(audit) != "PASS":
            raise RuntimeError(
                f"{audit} chưa nghiệm thu PASS."
            )

    # ========================================================
    # 3. KIỂM TRA SHA-256
    # ========================================================

    path = LOCK_V24 / "multi_processor.joblib"

    if not path.is_file():
        raise FileNotFoundError(path)

    expected_hash = lock.get(
        "processor_sha256"
    )

    if not isinstance(expected_hash, str):
        raise RuntimeError(
            "Model Lock thiếu Processor SHA-256."
        )

    if (
        len(expected_hash) != 64
        or any(
            c not in "0123456789abcdef"
            for c in expected_hash.lower()
        )
    ):
        raise RuntimeError(
            "Processor SHA-256 không hợp lệ."
        )

    actual_hash = file_sha256(path)

    if actual_hash != expected_hash.lower():

        raise RuntimeError(

            "Processor SHA-256 không khớp.\n"

            f"Expected: {expected_hash}\n"

            f"Actual:   {actual_hash}"

        )

    # ========================================================
    # 4. TẢI PROCESSOR ĐÃ KHÓA
    # ========================================================

    processor = joblib.load(path)

    if not isinstance(
        processor,
        MultiFeatureProcessor
    ):
        raise TypeError(
            "Sai kiểu MultiFeatureProcessor."
        )

    # ========================================================
    # 5. KIỂM TRA CẤU TRÚC PROCESSOR
    # ========================================================

    required_attributes = (

        "baseline",
        "extended",
        "sensors"

    )

    for name in required_attributes:

        if not hasattr(processor, name):
            raise RuntimeError(
                f"Processor thiếu thuộc tính {name}."
            )

    if len(processor.sensors) != 968:
        raise RuntimeError(
            "Số cảm biến không đúng với dataset Bosch."
        )

    if len(set(processor.sensors)) != 968:
        raise RuntimeError(
            "Danh sách cảm biến bị trùng."
        )

    return processor



def inputs_v2(split, configuration="F1"):
    """
    Đọc ma trận đặc trưng đã tạo của V2.

    Parameters
    ----------
    split:
        train hoặc validation.

    configuration:
        F1, F2, F3, F4, F5 hoặc F6.

    Returns
    -------
    matrix:
        Ma trận float32, đọc bằng Memory Mapping.

    labels:
        Nhãn 0 hoặc 1.

    ids:
        Mã sản phẩm.

    names:
        Danh sách tên đặc trưng.

    Không đọc hoặc tạo ma trận Test tại đây.
    """

    if split not in (
        "train",
        "validation"
    ):
        raise ValueError(
            "Chỉ hỗ trợ train và validation."
        )

    configuration = configuration.upper()

    if configuration not in FEATURE_CONFIGURATIONS:
        raise ValueError(
            "Configuration phải thuộc F1-F6."
        )

    preprocessing_summary_v2()

    folder = FEATURES_V2 / configuration

    matrix = np.load(
        folder / f"{split}.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    labels = np.load(
        folder / f"{split}_labels.npy",
        allow_pickle=False
    )

    ids = np.load(
        folder / f"{split}_ids.npy",
        allow_pickle=False
    )

    features = pd.read_csv(
        folder / "features.csv"
    )

    if "feature" not in features.columns:
        raise ValueError(
            "features.csv thiếu cột feature."
        )

    names = features["feature"].tolist()

    expected = FEATURE_CONFIGURATIONS[
        configuration
    ]["features"]

    if matrix.ndim != 2:
        raise ValueError(
            "Ma trận phải có hai chiều."
        )

    if labels.ndim != 1 or ids.ndim != 1:
        raise ValueError(
            "Nhãn và Id phải có một chiều."
        )

    if matrix.dtype != np.float32:
        raise ValueError(
            "Ma trận phải có dtype float32."
        )

    if matrix.shape[1] != expected:
        raise ValueError(
            "Sai số lượng đặc trưng."
        )

    if len(names) != expected:
        raise ValueError(
            "Sai số lượng tên đặc trưng."
        )

    if len(set(names)) != len(names):
        raise ValueError(
            "Tên đặc trưng bị trùng."
        )

    if not (
        len(matrix) == len(labels) == len(ids)
    ):
        raise ValueError(
            "Matrix, labels và Id không đồng nhất."
        )

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            "Nhãn không hợp lệ."
        )

    if len(np.unique(ids)) != len(ids):
        raise ValueError(
            "Id bị trùng."
        )

    return matrix, labels, ids, names


def audit_feature_inputs_v2(batch_size=2048):
    """
    Kiểm tra toàn bộ 12 ma trận F1-F6.

    - 6 bộ đặc trưng Train.
    - 6 bộ đặc trưng Validation.
    - Kiểm tra NaN và Infinity.
    - Đối chiếu Id và nhãn với dữ liệu nguồn.
    - Không đọc Test.
    - Không fit lại processor.
    """

    if not isinstance(batch_size, int):
        raise TypeError(
            "batch_size phải là số nguyên."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size phải lớn hơn 0."
        )

    rows = []

    for split in ("train", "validation"):

        metadata = pd.read_parquet(
            DATA_V2 / f"{split}.parquet",
            columns=["Id", "Response"]
        )

        for configuration in FEATURE_CONFIGURATIONS:

            matrix, labels, ids, names = inputs_v2(
                split,
                configuration
            )

            np.testing.assert_array_equal(
                ids,
                metadata["Id"].to_numpy()
            )

            np.testing.assert_array_equal(
                labels,
                metadata["Response"].to_numpy()
            )

            nan_count = 0
            inf_count = 0

            for offset in range(
                0,
                len(matrix),
                batch_size
            ):

                block = matrix[
                    offset:offset + batch_size
                ]

                nan_count += int(
                    np.isnan(block).sum()
                )

                inf_count += int(
                    np.isinf(block).sum()
                )

            if inf_count:
                raise ValueError(
                    f"{split}/{configuration} chứa Infinity."
                )

            allow_nan = FEATURE_CONFIGURATIONS[
                configuration
            ]["allow_nan"]

            if not allow_nan and nan_count:
                raise ValueError(
                    f"{split}/{configuration} chứa NaN."
                )

            rows.append({

                "split": split,

                "configuration": configuration,

                "rows": len(matrix),

                "features": matrix.shape[1],

                "dtype": str(matrix.dtype),

                "nan_count": nan_count,

                "inf_count": inf_count,

                "nan_percent": (
                    nan_count / matrix.size * 100
                ),

                "id_alignment": "PASS",

                "label_alignment": "PASS",

                "status": "PASS"

            })

            print(
                f"{split:10s} | "
                f"{configuration} | "
                f"{matrix.shape} | "
                f"NaN={nan_count:,} | PASS",
                flush=True
            )

            del matrix

    return pd.DataFrame(rows)
