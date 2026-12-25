
"""
DM26-12 - Bosch Production Line Performance.

Module 1: Data Loading, Data Integrity and Group Split.

V2:
- Đọc dữ liệu theo từng khối.
- Kiểm tra tính toàn vẹn dữ liệu.
- Tạo dấu vân tay từ các phép đo.
- Chia Train/Validation/Test theo nhóm hồ sơ.
- Undersampling riêng trên Train.
- Bảo toàn Id và nhãn gốc.
- Kiểm toán dữ liệu sau khi xuất Parquet.
"""

import argparse
import csv
import json
import re

from time import perf_counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 1. CẤU HÌNH
# ============================================================

FEATURE = re.compile(r"L(\d+)_S(\d+)_F(\d+)")

SPLITS = (
    "train_full",
    "validation",
    "test",
    "train",
)

RATIOS = np.array([60, 20, 20])

SEED = 42
CHUNK_SIZE = 5000
NORMAL_FRACTION = 0.1


# ============================================================
# 2. ĐỌC CẤU TRÚC DỮ LIỆU
# ============================================================

def read_schema(path: Path) -> dict[str, str]:
    """
    Đọc tên cột và xác định kiểu dữ liệu.

    Id       : int64
    Response : Int8
    Sensor   : float32
    """

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as source:

        columns = next(csv.reader(source), [])

    if len(set(columns)) != len(columns):
        raise ValueError("Phát hiện tên cột trùng lặp.")

    if not {"Id", "Response"} <= set(columns):
        raise ValueError("Thiếu cột Id hoặc Response.")

    return dict.fromkeys(columns, "float32") | {
        "Id": "int64",
        "Response": "Int8",
    }


# ============================================================
# 3. ĐỌC CSV THEO KHỐI
# ============================================================

def read_chunks(
    path: Path,
    chunk_size: int,
    dtypes: dict[str, str]
):
    """
    Chunk Reading - Đọc dữ liệu theo từng khối.

    Hạn chế sử dụng RAM khi xử lý dataset lớn.
    """

    with pd.read_csv(
        path,
        dtype=dtypes,
        usecols=list(dtypes),
        chunksize=chunk_size,
        encoding="utf-8-sig",
    ) as reader:

        yield from reader


# ============================================================
# 4. KIỂM TRA NHÃN
# ============================================================

def labels_from(chunk: pd.DataFrame) -> np.ndarray:

    labels = chunk["Response"]

    if not labels.isin([0, 1]).all():
        raise ValueError(
            "Response chỉ được chứa nhãn 0 và 1."
        )

    return labels.to_numpy(dtype=np.int8)


# ============================================================
# 5. PHƯƠNG PHÁP CHIA CŨ - GIỮ ĐỂ TƯƠNG THÍCH
# ============================================================

def stratified_assignment(
    labels: np.ndarray,
    seed: int
) -> np.ndarray:

    rng = np.random.default_rng(seed)

    assignment = np.empty(
        len(labels),
        dtype=np.uint8
    )

    for label in (0, 1):

        rows = np.flatnonzero(labels == label)

        rng.shuffle(rows)

        counts, remainders = np.divmod(
            len(rows) * RATIOS,
            100
        )

        missing = len(rows) - counts.sum()

        counts[
            np.argsort(
                -remainders,
                kind="stable"
            )[:missing]
        ] += 1

        train, validation, test = np.split(
            rows,
            np.cumsum(counts)[:2]
        )

        assignment[train] = 0
        assignment[validation] = 1
        assignment[test] = 2

        if label == 0:

            keep = (len(train) + 5) // 10

            assignment[train[keep:]] = 3

    return assignment


# ============================================================
# 6. PHÂN TÍCH CẤU TRÚC SẢN XUẤT
# ============================================================

def production_structure(
    columns: list[str]
) -> pd.DataFrame:

    records = []

    for column in columns:

        match = FEATURE.fullmatch(column)

        if match:

            records.append(
                (column, *map(int, match.groups()))
            )

    return pd.DataFrame(
        records,
        columns=[
            "column",
            "line",
            "station",
            "feature"
        ]
    )


# ============================================================
# 7. TẠO DẤU VÂN TAY HỒ SƠ ĐO
# ============================================================

def sensor_hash(
    chunk: pd.DataFrame,
    sensors: list[str]
) -> np.ndarray:
    """
    Fingerprint - Dấu vân tay dữ liệu.

    Chỉ sử dụng các cột cảm biến.
    Không sử dụng Id hoặc Response.

    Các hồ sơ có cùng dấu vân tay sẽ được
    giữ chung trong một nhóm khi chia tập.
    """

    values = chunk[sensors].to_numpy(
        dtype=np.float32,
        copy=True
    )

    if np.isinf(values).any():
        raise ValueError(
            "Phát hiện giá trị cảm biến vô cực."
        )

    # Chuẩn hóa +0.0 và -0.0
    values[values == 0] = 0.0

    # Chuẩn hóa biểu diễn NaN
    values[np.isnan(values)] = np.nan

    hashes = pd.util.hash_pandas_object(
        pd.DataFrame(values),
        index=False
    )

    return hashes.to_numpy(dtype=np.uint64)


# ============================================================
# 8. KIỂM TRA NHÓM GIAO TẬP
# ============================================================

def group_overlap(
    signatures: np.ndarray,
    assignment: np.ndarray
) -> dict:

    train_groups = np.unique(
        signatures[
            (assignment == 0) |
            (assignment == 3)
        ]
    )

    validation_groups = np.unique(
        signatures[assignment == 1]
    )

    test_groups = np.unique(
        signatures[assignment == 2]
    )

    return {
        "train_validation": int(
            len(
                np.intersect1d(
                    train_groups,
                    validation_groups
                )
            )
        ),

        "train_test": int(
            len(
                np.intersect1d(
                    train_groups,
                    test_groups
                )
            )
        ),

        "validation_test": int(
            len(
                np.intersect1d(
                    validation_groups,
                    test_groups
                )
            )
        ),
    }


# ============================================================
# 9. CHIA DỮ LIỆU THEO NHÓM - V2
# ============================================================

def grouped_assignment(
    labels: np.ndarray,
    signatures: np.ndarray,
    seed: int = SEED,
    normal_fraction: float = NORMAL_FRACTION
) -> np.ndarray:
    """
    Stratified Group Split.

    Train      : khoảng 60%
    Validation : khoảng 20%
    Test       : khoảng 20%

    Các sản phẩm có cùng fingerprint
    không được xuất hiện ở nhiều tập.
    """

    if not 0 < normal_fraction <= 1:

        raise ValueError(
            "normal_fraction phải thuộc (0, 1]."
        )

    if len(labels) != len(signatures):

        raise ValueError(
            "Số nhãn và fingerprint không khớp."
        )

    if set(np.unique(labels)) != {0, 1}:

        raise ValueError(
            "Dataset phải có đủ hai lớp."
        )

    if len(np.unique(signatures)) < 5:

        raise ValueError(
            "Không đủ nhóm để chia 5 fold."
        )

    print(
        "\nĐang chia dữ liệu theo nhóm...",
        flush=True
    )

    assignment = np.full(
        len(labels),
        255,
        dtype=np.uint8
    )

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    X = np.zeros(
        (len(labels), 1),
        dtype=np.uint8
    )

    for fold, (_, rows) in enumerate(
        splitter.split(
            X,
            labels,
            groups=signatures
        )
    ):

        if fold < 3:

            assignment[rows] = 0

        elif fold == 3:

            assignment[rows] = 1

        else:

            assignment[rows] = 2

        print(
            f"Fold {fold + 1}/5: "
            f"{len(rows):,} sản phẩm",
            flush=True
        )

    if (assignment == 255).any():

        raise ValueError(
            "Có sản phẩm chưa được phân bổ."
        )

    # Kiểm tra đủ hai lớp trong mỗi tập
    for code in (0, 1, 2):

        classes = set(
            np.unique(
                labels[assignment == code]
            )
        )

        if classes != {0, 1}:

            raise ValueError(
                f"Tập {code} không đủ hai lớp."
            )

    # Kiểm tra giao nhóm trước Undersampling
    overlaps = group_overlap(
        signatures,
        assignment
    )

    if any(overlaps.values()):

        raise ValueError(
            f"Phát hiện nhóm giao tập: {overlaps}"
        )

    print(
        "PASS: Không giao nhóm fingerprint.",
        flush=True
    )

    # Undersampling chỉ trên Train đạt
    normal_rows = np.flatnonzero(
        (assignment == 0) &
        (labels == 0)
    )

    rng = np.random.default_rng(seed)

    rng.shuffle(normal_rows)

    keep = max(
        1,
        int(
            np.floor(
                len(normal_rows) *
                normal_fraction + 0.5
            )
        )
    )

    # Mã 3: thuộc Train gốc nhưng không lấy mẫu
    assignment[normal_rows[keep:]] = 3

    print(
        f"Train đạt trước lấy mẫu: "
        f"{len(normal_rows):,}"
    )

    print(
        f"Train đạt sau lấy mẫu: "
        f"{keep:,}"
    )

    return assignment


# ============================================================
# 10. MẶT NẠ CÁC TẬP DỮ LIỆU
# ============================================================

def assignment_masks(
    codes: np.ndarray
) -> dict[str, np.ndarray]:

    return {
        "train_full": (
            (codes == 0) |
            (codes == 3)
        ),

        "validation": codes == 1,

        "test": codes == 2,

        "train": codes == 0,
    }


# ============================================================
# 11. KIỂM TOÁN PHÂN CHIA
# ============================================================


def verify_assignment(
    ids,
    labels,
    signatures,
    assignment
):
    """
    Kiểm toán tính toàn vẹn của quá trình chia dữ liệu.

    Kiểm tra:
    1. Kích thước và số chiều.
    2. Id hợp lệ và không trùng.
    3. Nhãn nhị phân.
    4. Fingerprint hợp lệ.
    5. Mã phân chia hợp lệ.
    6. Bảo toàn sản phẩm lỗi.
    7. Bảo toàn tổng số dòng.
    8. Không giao nhóm fingerprint.
    9. Đủ hai lớp trong mỗi tập.

    Không thay đổi dữ liệu đầu vào.
    Không thực hiện chia tập lại.
    """

    # ========================================================
    # 1. CHUẨN HÓA ĐẦU VÀO
    # ========================================================

    ids = np.asarray(ids)

    labels = np.asarray(labels)

    signatures = np.asarray(signatures)

    assignment = np.asarray(assignment)

    arrays = {
        "Id": ids,
        "Response": labels,
        "Fingerprint": signatures,
        "Assignment": assignment
    }

    for name, values in arrays.items():

        if values.ndim != 1:

            raise ValueError(
                f"{name} phải là mảng một chiều."
            )

        if values.size == 0:

            raise ValueError(
                f"{name} không được rỗng."
            )

        if pd.isna(values).any():

            raise ValueError(
                f"{name} chứa giá trị thiếu."
            )

    if not (
        len(ids)
        == len(labels)
        == len(signatures)
        == len(assignment)
    ):

        raise ValueError(
            "Các mảng kiểm toán không cùng kích thước."
        )

    # ========================================================
    # 2. KIỂM TRA ID
    # ========================================================

    if len(np.unique(ids)) != len(ids):

        raise ValueError(
            "Phát hiện Id trùng."
        )

    # ========================================================
    # 3. KIỂM TRA NHÃN
    # ========================================================

    if not np.isin(
        labels,
        [0, 1]
    ).all():

        raise ValueError(
            "Response chỉ được nhận giá trị 0 hoặc 1."
        )

    if set(np.unique(labels)) != {0, 1}:

        raise ValueError(
            "Dataset phải có đủ hai lớp."
        )

    # ========================================================
    # 4. KIỂM TRA FINGERPRINT
    # ========================================================

    if signatures.dtype != np.uint64:

        raise ValueError(
            "Fingerprint phải có dtype uint64."
        )

    # ========================================================
    # 5. KIỂM TRA MÃ PHÂN CHIA
    # ========================================================

    if not np.isin(
        assignment,
        [0, 1, 2, 3]
    ).all():

        raise ValueError(
            "Mã phân chia không hợp lệ."
        )

    # Mã 0: Train được giữ lại.
    # Mã 1: Validation.
    # Mã 2: Test.
    # Mã 3: Train bị loại bởi Undersampling.

    # ========================================================
    # 6. BẢO TOÀN SẢN PHẨM LỖI
    # ========================================================

    if np.any(
        (assignment == 3)
        & (labels == 1)
    ):

        raise ValueError(
            "Undersampling đã loại sản phẩm lỗi."
        )

    masks = assignment_masks(
        assignment
    )

    # ========================================================
    # 7. BẢO TOÀN TỔNG SỐ DÒNG
    # ========================================================

    total_rows = (

        masks["train_full"].sum()

        + masks["validation"].sum()

        + masks["test"].sum()

    )

    if total_rows != len(ids):

        raise ValueError(
            "Tổng số dòng không được bảo toàn."
        )

    # ========================================================
    # 8. KIỂM TRA ĐỦ HAI LỚP
    # ========================================================

    split_codes = {

        "Train": 0,

        "Validation": 1,

        "Test": 2

    }

    for name, code in split_codes.items():

        split_labels = labels[
            assignment == code
        ]

        if set(
            np.unique(split_labels)
        ) != {0, 1}:

            raise ValueError(
                f"{name} không đủ hai lớp."
            )

    # ========================================================
    # 9. KIỂM TRA GIAO NHÓM
    # ========================================================

    overlaps = group_overlap(

        signatures,

        assignment

    )

    if any(overlaps.values()):

        raise ValueError(
            f"Phát hiện nhóm giao tập: {overlaps}"
        )

    # ========================================================
    # 10. TRẢ VỀ KẾT QUẢ KIỂM TOÁN
    # ========================================================

    # Giữ nguyên cấu trúc kết quả cũ
    # để tương thích notebook và báo cáo.

    result = {

        "duplicate_ids": 0,

        "overlapping_ids": 0,

        "group_overlap": overlaps,

        "overlapping_sensor_hashes": 0,

        "all_rows_preserved": True,

        "all_defects_preserved": True,

        "undersampling_train_only": True

    }

    return result



# ============================================================
# 12. KIỂM TOÁN PARQUET ĐÃ XUẤT
# ============================================================

def verify_exports(
    staging: Path,
    ids: np.ndarray,
    labels: np.ndarray,
    assignment: np.ndarray,
    signatures=None,
    sensors=None
) -> dict:

    masks = assignment_masks(assignment)

    exports = {}

    for name in (
        "train",
        "validation",
        "test"
    ):

        expected = np.flatnonzero(
            masks[name]
        )

        offset = 0

        path = staging / f"{name}.parquet"

        with pq.ParquetFile(path) as parquet:

            check_columns = (
                ["Id", "Response"]
                if signatures is None
                else ["Id", "Response", *sensors]
            )

            for batch in parquet.iter_batches(
                batch_size=2048,
                columns=check_columns,
                use_threads=False
            ):

                end = offset + batch.num_rows

                rows = expected[offset:end]

                actual_ids = batch.column(
                    "Id"
                ).to_numpy()

                actual_labels = batch.column(
                    "Response"
                ).to_numpy()

                if not np.array_equal(
                    actual_ids,
                    ids[rows]
                ):

                    raise ValueError(
                        f"Id sai trong {name}."
                    )

                if not np.array_equal(
                    actual_labels,
                    labels[rows]
                ):

                    raise ValueError(
                        f"Nhãn sai trong {name}."
                    )

                if signatures is not None:

                    actual_hashes = sensor_hash(
                        batch.to_pandas(
                            use_threads=False
                        ),
                        sensors
                    )

                    if not np.array_equal(
                        actual_hashes,
                        signatures[rows]
                    ):

                        raise ValueError(
                            f"Hồ sơ đo sai trong {name}."
                        )

                offset = end

            if offset != len(expected):

                raise ValueError(
                    f"Số dòng sai trong {name}."
                )

            exports[name] = {
                "rows": offset,
                "row_groups": parquet.num_row_groups,
                "status": "PASS",
            }

        print(
            f"PASS: {name}.parquet "
            f"({offset:,} dòng)",
            flush=True
        )

    return {
        "exports": exports,
        "duplicate_ids": 0,
        "overlapping_ids": 0,
    }


# ============================================================
# 13. THỐNG KÊ NHÓM TRÙNG VÀ XUNG ĐỘT NHÃN
# ============================================================

def duplicate_statistics(
    signatures,
    labels
):

    frame = pd.DataFrame({
        "fingerprint": signatures,
        "Response": labels,
    })

    groups = frame.groupby(
        "fingerprint",
        sort=False
    )["Response"].agg(
        products="size",
        defects="sum"
    )

    duplicated = groups[
        groups["products"] > 1
    ]

    conflicts = duplicated[
        (duplicated["defects"] > 0) &
        (
            duplicated["defects"] <
            duplicated["products"]
        )
    ]

    return {
        "unique_fingerprints": int(len(groups)),

        "duplicate_groups": int(len(duplicated)),

        "duplicate_products": int(
            duplicated["products"].sum()
        ),

        "repeated_sensor_hashes": int(
            len(signatures) - len(groups)
        ),

        "label_conflict_groups": int(
            len(conflicts)
        ),

        "label_conflict_products": int(
            conflicts["products"].sum()
        ),
    }


# ============================================================
# 14. QUY TRÌNH XỬ LÝ CHÍNH
# ============================================================

def build_week1(
    source: Path,
    output: Path,
    chunk_size: int = CHUNK_SIZE,
    seed: int = SEED,
    normal_fraction: float = NORMAL_FRACTION
) -> dict:

    source = Path(source)
    output = Path(output)

    if not source.is_file():

        raise FileNotFoundError(
            f"Không tìm thấy dataset: {source}"
        )

    if chunk_size < 1:

        raise ValueError(
            "chunk_size phải lớn hơn 0."
        )

    if not 0 < normal_fraction <= 1:

        raise ValueError(
            "normal_fraction phải thuộc (0, 1]."
        )

    if output.exists():

        raise FileExistsError(
            f"Thư mục đã tồn tại: {output}"
        )

    started = perf_counter()

    print("=" * 65)
    print("DM26-12 - BOSCH DATA PIPELINE V2")
    print("=" * 65)

    dtypes = read_schema(source)

    columns = list(dtypes)

    structure = production_structure(
        columns
    )

    sensors = structure[
        "column"
    ].tolist()

    if len(sensors) != len(columns) - 2:

        raise ValueError(
            "Có tên cột cảm biến không hợp lệ."
        )

    if not sensors:

        raise ValueError(
            "Không tìm thấy cột cảm biến."
        )

    station_columns = {
        key: group["column"].tolist()

        for key, group in structure.groupby(
            ["line", "station"],
            sort=True
        )
    }

    print(f"Dataset: {source}")
    print(f"Số cột: {len(columns)}")
    print(f"Cảm biến: {len(sensors)}")
    print(f"Chunk size: {chunk_size:,}")

    # --------------------------------------------------------
    # LƯỢT 1: ID, NHÃN, FINGERPRINT
    # --------------------------------------------------------

    print("\n[1/6] Đọc dữ liệu và tạo fingerprint")

    id_blocks = []
    label_blocks = []
    hash_blocks = []

    empty_products = 0
    empty_defects = 0

    scanned = 0

    for number, chunk in enumerate(
        read_chunks(
            source,
            chunk_size,
            dtypes
        ),
        start=1
    ):

        chunk_labels = labels_from(chunk)

        id_blocks.append(
            chunk["Id"].to_numpy()
        )

        label_blocks.append(
            chunk_labels
        )

        hash_blocks.append(
            sensor_hash(chunk, sensors)
        )

        empty_mask = chunk[
            sensors
        ].isna().all(axis=1).to_numpy()

        empty_products += int(
            empty_mask.sum()
        )

        empty_defects += int(
            chunk_labels[empty_mask].sum()
        )

        scanned += len(chunk)

        if number == 1 or number % 10 == 0:

            print(
                f"Đã quét {scanned:,} dòng",
                flush=True
            )

    if not label_blocks:

        raise ValueError("Dataset rỗng.")

    ids = np.concatenate(id_blocks)

    labels = np.concatenate(label_blocks)

    signatures = np.concatenate(hash_blocks)

    del id_blocks
    del label_blocks
    del hash_blocks

    if len(ids) == 0:

        raise ValueError("Dataset rỗng.")

    if len(np.unique(ids)) != len(ids):

        raise ValueError(
            "Phát hiện Id trùng lặp."
        )

    scan_seconds = perf_counter() - started

    print(f"Tổng sản phẩm: {len(ids):,}")
    print(f"Tổng lỗi: {int(labels.sum()):,}")

    # --------------------------------------------------------
    # THỐNG KÊ TRÙNG LẶP
    # --------------------------------------------------------

    print("\n[2/6] Phân tích hồ sơ trùng")

    duplicates = duplicate_statistics(
        signatures,
        labels
    )

    for key, value in duplicates.items():

        print(f"{key}: {value:,}")

    # --------------------------------------------------------
    # GROUP SPLIT
    # --------------------------------------------------------

    print("\n[3/6] Chia Train/Validation/Test")

    assignment = grouped_assignment(
        labels,
        signatures,
        seed,
        normal_fraction
    )

    audit = verify_assignment(
        ids,
        labels,
        signatures,
        assignment
    )

    # --------------------------------------------------------
    # KHỞI TẠO THỐNG KÊ
    # --------------------------------------------------------

    missing = np.zeros(
        len(columns),
        dtype=np.int64
    )

    coverage = dict.fromkeys(
        station_columns,
        0
    )

    counts = {
        name: np.zeros(
            2,
            dtype=np.int64
        )

        for name in SPLITS
    }

    blocks = 0

    max_chunk_rows = 0
    max_chunk_bytes = 0

    schema = pa.schema([
        (
            column,
            {
                "int64": pa.int64(),
                "Int8": pa.int8(),
                "float32": pa.float32(),
            }[dtypes[column]]
        )

        for column in columns
    ])

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # LƯỢT 2: XUẤT PARQUET
    # --------------------------------------------------------

    print("\n[4/6] Xuất dữ liệu Parquet")

    with TemporaryDirectory(
        dir=output.parent
    ) as temporary:

        staging = Path(temporary) / "results"

        staging.mkdir()

        offset = 0

        with ExitStack() as stack:

            writers = {

                name: stack.enter_context(
                    pq.ParquetWriter(
                        staging / f"{name}.parquet",
                        schema,
                        compression="snappy"
                    )
                )

                for name in (
                    "train",
                    "validation",
                    "test"
                )
            }

            for chunk in read_chunks(
                source,
                chunk_size,
                dtypes
            ):

                blocks += 1

                max_chunk_rows = max(
                    max_chunk_rows,
                    len(chunk)
                )

                max_chunk_bytes = max(
                    max_chunk_bytes,
                    int(
                        chunk.memory_usage().sum()
                    )
                )

                end = offset + len(chunk)

                chunk_labels = labels_from(
                    chunk
                )

                if not np.array_equal(
                    chunk["Id"].to_numpy(),
                    ids[offset:end]
                ):

                    raise ValueError(
                        "Id thay đổi giữa hai lượt đọc."
                    )

                if not np.array_equal(
                    chunk_labels,
                    labels[offset:end]
                ):

                    raise ValueError(
                        "Nhãn thay đổi giữa hai lượt đọc."
                    )

                current_hashes = sensor_hash(
                    chunk,
                    sensors
                )

                if not np.array_equal(
                    current_hashes,
                    signatures[offset:end]
                ):

                    raise ValueError(
                        "Hồ sơ đo thay đổi giữa hai lượt đọc."
                    )

                nulls = chunk.isna()

                missing += (
                    nulls.sum()
                    .reindex(columns)
                    .to_numpy(dtype=np.int64)
                )

                for key, features in (
                    station_columns.items()
                ):

                    coverage[key] += int(
                        (
                            ~nulls[features].all(
                                axis=1
                            )
                        ).sum()
                    )

                masks = assignment_masks(
                    assignment[offset:end]
                )

                for name, mask in masks.items():

                    counts[name] += np.bincount(
                        chunk_labels[mask],
                        minlength=2
                    )

                    if (
                        name in writers and
                        mask.any()
                    ):

                        table = pa.Table.from_pandas(
                            chunk.loc[
                                mask,
                                columns
                            ],
                            schema=schema,
                            preserve_index=False
                        )

                        writers[name].write_table(
                            table
                        )

                offset = end

                if blocks == 1 or blocks % 10 == 0:

                    print(
                        f"{offset:,}/{len(ids):,} dòng",
                        flush=True
                    )

        if offset != len(ids):

            raise ValueError(
                "Số dòng thay đổi giữa hai lượt đọc."
            )

        # ----------------------------------------------------
        # KIỂM TOÁN DỮ LIỆU ĐÃ XUẤT
        # ----------------------------------------------------

        print("\n[5/6] Kiểm toán Parquet")

        audit.update(
            verify_exports(
                staging,
                ids,
                labels,
                assignment,
                signatures=signatures,
                sensors=sensors
            )
        )

        original_counts = np.bincount(
            labels,
            minlength=2
        )

        reconstructed_counts = (
            counts["train_full"] +
            counts["validation"] +
            counts["test"]
        )

        if not np.array_equal(
            original_counts,
            reconstructed_counts
        ):

            raise ValueError(
                "Không bảo toàn số lượng nhãn."
            )

        if (
            counts["train"][1] !=
            counts["train_full"][1]
        ):

            raise ValueError(
                "Undersampling làm mất nhãn lỗi."
            )

        # ----------------------------------------------------
        # XUẤT BÁO CÁO
        # ----------------------------------------------------

        print("\n[6/6] Xuất báo cáo")

        pd.DataFrame({
            "column": columns,

            "dtype": [
                dtypes[column]
                for column in columns
            ],

            "missing_count": missing,

            "missing_rate": missing / offset,

        }).to_csv(
            staging / "columns.csv",
            index=False
        )

        structure.to_csv(
            staging / "features.csv",
            index=False
        )

        pd.DataFrame(
            [
                (
                    line,
                    station,
                    len(features),
                    coverage[(line, station)],
                    coverage[(line, station)] / offset
                )

                for (line, station), features
                in station_columns.items()
            ],

            columns=[
                "line",
                "station",
                "features",
                "observed_rows",
                "observed_rate"
            ]

        ).to_csv(
            staging / "stations.csv",
            index=False
        )

        # Lưu phép phân chia để truy vết
        assignment_names = np.array([
            "train",
            "validation",
            "test",
            "train_excluded"
        ])

        pd.DataFrame({
            "Id": ids,
            "Response": labels,
            "fingerprint": signatures,
            "assignment": assignment,
            "split": assignment_names[assignment],
        }).to_parquet(
            staging / "assignments.parquet",
            index=False
        )

        # Thống kê từng tập
        split_records = []

        for name, total in counts.items():

            normal = int(total[0])
            defects = int(total[1])

            rows = normal + defects

            split_records.append({
                "split": name,
                "rows": rows,
                "normal": normal,
                "defects": defects,

                "defect_rate": (
                    defects / rows
                    if rows else 0
                ),

                "dataset_fraction": (
                    rows / len(ids)
                ),
            })

        pd.DataFrame(
            split_records
        ).to_csv(
            staging / "split_statistics.csv",
            index=False
        )

        actual_ratios = {

            name: float(
                counts[name].sum() /
                len(ids)
            )

            for name in (
                "train_full",
                "validation",
                "test"
            )
        }

        # Báo cáo tổng hợp
        summary = {
            "pipeline_version": "2.0",

            "split_method":
                "stratified_group_5fold",

            "fingerprint_bits": 64,

            "rows": offset,

            "csv_bytes":
                source.stat().st_size,

            "id_range": [
                int(ids.min()),
                int(ids.max())
            ],

            "columns": len(columns),

            "sensor_columns": len(sensors),

            "seed": seed,

            "chunk_size": chunk_size,

            "normal_fraction":
                normal_fraction,

            "target_split_ratios": {
                "train_full": 0.6,
                "validation": 0.2,
                "test": 0.2,
            },

            "actual_split_ratios":
                actual_ratios,

            "first_scan_seconds":
                scan_seconds,

            "elapsed_seconds":
                perf_counter() - started,

            "repeated_sensor_hashes":
                duplicates["repeated_sensor_hashes"],

            "duplicate_statistics":
                duplicates,

            "empty_products":
                empty_products,

            "empty_defects":
                empty_defects,

            "chunk_metrics": {
                "blocks": blocks,

                "max_rows":
                    max_chunk_rows,

                "max_dataframe_bytes":
                    max_chunk_bytes,
            },

            "labels":
                original_counts.tolist(),

            "splits": {

                name: total.tolist()

                for name, total
                in counts.items()
            },

            "audit": audit,
        }

        (staging / "summary.json").write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False
            ) + "\n",

            encoding="utf-8"
        )

        if output.exists():

            raise FileExistsError(
                f"Thư mục đã tồn tại: {output}"
            )

        staging.rename(output)

    print("\n" + "=" * 65)

    print("HOÀN THÀNH PIPELINE V2")

    print("=" * 65)

    print(f"Output: {output}")

    print(
        f"Thời gian: "
        f"{perf_counter() - started:.2f} giây"
    )

    print(
        "PASS: Bảo toàn sản phẩm và nhãn "
        "trong phép phân chia."
    )

    print(
        "PASS: Không giao nhóm fingerprint."
    )

    print(
        "PASS: Undersampling chỉ trên Train."
    )

    return summary


# ============================================================
# 15. COMMAND LINE INTERFACE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/raw/train_numeric.csv"
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/week1_v2"
        )
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED
    )

    parser.add_argument(
        "--normal-fraction",
        type=float,
        default=NORMAL_FRACTION
    )

    args = parser.parse_args()

    summary = build_week1(
        source=args.input,
        output=args.output,
        chunk_size=args.chunk_size,
        seed=args.seed,
        normal_fraction=args.normal_fraction
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":

    main()
