"""Kiểm thử quy trình tuần 1 bằng dữ liệu mẫu nhỏ trên máy chính."""

import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src.download import CSV_NAME, download
from src.week1 import assignment_masks, build_week1, labels_from, stratified_assignment


def test_stratification_then_sampling():
    labels = np.repeat([0, 1], [100, 25])
    assignment = stratified_assignment(labels, seed=42)
    np.testing.assert_array_equal(assignment, stratified_assignment(labels, seed=42))
    masks = assignment_masks(assignment)
    assert np.all(sum(masks[name].astype(int) for name in ("train_full", "validation", "test")) == 1)
    assert np.all(~masks["train"] | masks["train_full"])
    expected = {"train_full": [60, 15], "validation": [20, 5], "test": [20, 5], "train": [6, 15]}
    for name, counts in expected.items():
        assert np.bincount(labels[masks[name]], minlength=2).tolist() == counts


@pytest.mark.parametrize("invalid", [None, -1, 2])
def test_invalid_labels(invalid):
    frame = pd.DataFrame({"Response": pd.array([0, invalid], dtype="Int8")})
    with pytest.raises(ValueError, match="Response"):
        labels_from(frame)



def test_chunked_exports(tmp_path):
    """
    Kiểm thử quy trình xuất dữ liệu V2.

    Kiểm tra:
    - Đọc CSV theo từng chunk.
    - Chia dữ liệu theo nhóm fingerprint.
    - Không rò rỉ Id và fingerprint.
    - Undersampling chỉ trên Train.
    - Bảo toàn toàn bộ sản phẩm lỗi.
    - Thống kê dữ liệu thiếu.
    - Không ghi đè kết quả đã tồn tại.
    """

    source = tmp_path / "train_numeric.csv"
    output = tmp_path / "results"

    # ==================================================
    # 1. TẠO DỮ LIỆU GIẢ LẬP
    # ==================================================

    with source.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as handle:

        handle.write(
            "Id,L0_S0_F0,L0_S0_F1,L1_S2_F2,Response\n"
        )

        for index in range(125):

            # Tạo 125 mẫu cảm biến khác nhau.
            # Giữ nguyên cấu trúc dữ liệu thiếu.

            first = (
                str(1.5 + index)
                if index % 2 == 0
                else ""
            )

            second = (
                str(2.5 + index)
                if index % 2 == 1
                else ""
            )

            response = int(index >= 100)

            handle.write(
                f"{index},{first},{second},,{response}\n"
            )

    # ==================================================
    # 2. CHẠY PIPELINE
    # ==================================================

    summary = build_week1(
        source,
        output,
        chunk_size=17
    )

    assert summary == json.loads(
        (output / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    # ==================================================
    # 3. KIỂM TRA THÔNG TIN DATASET
    # ==================================================

    assert summary["rows"] == 125
    assert summary["columns"] == 5
    assert summary["labels"] == [100, 25]

    assert summary["chunk_metrics"]["blocks"] == 8
    assert summary["chunk_metrics"]["max_rows"] == 17

    # ==================================================
    # 4. KIỂM TRA MANIFEST
    # ==================================================

    manifest = pd.read_parquet(
        output / "assignments.parquet"
    )

    required_columns = {
        "Id",
        "Response",
        "fingerprint",
        "assignment"
    }

    assert required_columns.issubset(
        manifest.columns
    )

    assert len(manifest) == 125
    assert manifest["Id"].is_unique

    assert manifest[
        list(required_columns)
    ].notna().all().all()

    assert manifest["fingerprint"].nunique() == 125

    assert manifest["assignment"].isin(
        [0, 1, 2, 3]
    ).all()

    train = manifest[
        manifest["assignment"] == 0
    ]

    validation = manifest[
        manifest["assignment"] == 1
    ]

    test = manifest[
        manifest["assignment"] == 2
    ]

    excluded = manifest[
        manifest["assignment"] == 3
    ]

    train_full = manifest[
        manifest["assignment"].isin([0, 3])
    ]

    # ==================================================
    # 5. KIỂM TRA CHIA DỮ LIỆU
    # ==================================================

    assert (
        len(train_full)
        + len(validation)
        + len(test)
        == 125
    )

    for frame in (
        train_full,
        validation,
        test
    ):
        assert set(frame["Response"]) == {0, 1}

    # Kiểm tra tỷ lệ chia xấp xỉ 60/20/20.
    # Không ép số lượng tuyệt đối vì chia theo nhóm.

    assert abs(len(train_full) / 125 - 0.60) <= 0.05

    assert abs(len(validation) / 125 - 0.20) <= 0.05

    assert abs(len(test) / 125 - 0.20) <= 0.05

    # ==================================================
    # 6. KIỂM TRA RÒ RỈ DỮ LIỆU
    # ==================================================

    train_ids = set(train_full["Id"])
    val_ids = set(validation["Id"])
    test_ids = set(test["Id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    train_groups = set(
        train_full["fingerprint"]
    )

    val_groups = set(
        validation["fingerprint"]
    )

    test_groups = set(
        test["fingerprint"]
    )

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    # ==================================================
    # 7. KIỂM TRA UNDERSAMPLING
    # ==================================================

    assert len(excluded) > 0

    # Chỉ loại bớt sản phẩm bình thường.

    assert (excluded["Response"] == 0).all()

    # Không loại bỏ bất kỳ sản phẩm lỗi nào.

    assert train["Response"].sum() == (
        train_full["Response"].sum()
    )

    normal_full = int(
        (train_full["Response"] == 0).sum()
    )

    normal_sampled = int(
        (train["Response"] == 0).sum()
    )

    assert normal_sampled == max(
        1,
        int(normal_full * 0.1)
    )

    # ==================================================
    # 8. KIỂM TRA THỐNG KÊ CỘT
    # ==================================================

    columns = pd.read_csv(
        output / "columns.csv"
    ).set_index("column")

    assert columns.loc[
        "L0_S0_F0", "missing_count"
    ] == 62

    assert columns.loc[
        "L1_S2_F2", "missing_rate"
    ] == 1

    assert columns.loc[
        "L0_S0_F0", "dtype"
    ] == "float32"

    # ==================================================
    # 9. KIỂM TRA THỐNG KÊ TRẠM
    # ==================================================

    stations = pd.read_csv(
        output / "stations.csv"
    ).set_index(["line", "station"])

    assert stations.loc[
        (0, 0), "observed_rows"
    ] == 125

    assert stations.loc[
        (1, 2), "observed_rows"
    ] == 0

    # ==================================================
    # 10. KIỂM TRA FILE PARQUET
    # ==================================================

    exported_ids = set()
    exported_defects = set()

    expected_frames = {
        "train": train,
        "validation": validation,
        "test": test
    }

    for name, expected in expected_frames.items():

        frame = pd.read_parquet(
            output / f"{name}.parquet"
        )

        assert len(frame) == len(expected)

        assert frame["Id"].is_unique

        assert exported_ids.isdisjoint(
            frame["Id"]
        )

        exported_ids.update(
            frame["Id"]
        )

        actual_metadata = frame[
            ["Id", "Response"]
        ].sort_values("Id").reset_index(drop=True)

        expected_metadata = expected[
            ["Id", "Response"]
        ].sort_values("Id").reset_index(drop=True)

        np.testing.assert_array_equal(
            actual_metadata.to_numpy(),
            expected_metadata.to_numpy()
        )

        counts = frame["Response"].value_counts()

        counts = counts.reindex(
            [0, 1],
            fill_value=0
        )

        assert counts.tolist() == (
            summary["splits"][name]
        )

        exported_defects.update(
            frame.loc[
                frame["Response"] == 1,
                "Id"
            ]
        )

    assert exported_defects == set(
        range(100, 125)
    )

    assert len(exported_ids) == (
        125 - len(excluded)
    )

    # ==================================================
    # 11. KIỂM TRA AUDIT
    # ==================================================

    assert summary["audit"]["duplicate_ids"] == 0

    assert summary["audit"]["overlapping_ids"] == 0

    # ==================================================
    # 12. CHỐNG GHI ĐÈ KẾT QUẢ
    # ==================================================

    with pytest.raises(FileExistsError):
        build_week1(source, output)



def test_duplicate_ids(tmp_path):
    source = tmp_path / "train_numeric.csv"
    source.write_text("Id,L0_S0_F0,Response\n1,3,0\n1,4,1\n", encoding="utf-8")
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Id"):
        build_week1(source, output, chunk_size=1)
    assert not output.exists()


def test_download_uses_local_archive(tmp_path):
    payload = "Id,L0_S0_F0,Response\n1,3,0\n"
    archive_path = tmp_path / f"{CSV_NAME}.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(f"bosch/{CSV_NAME}", payload)

    csv_path = download(tmp_path)

    assert csv_path == tmp_path / CSV_NAME
    assert csv_path.read_text(encoding="utf-8") == payload
    assert archive_path.is_file()


def test_download_uses_competition_bundle(tmp_path):
    nested = BytesIO()
    with ZipFile(nested, "w") as archive:
        archive.writestr(CSV_NAME, "Id,Response\n10,1\n")
    with ZipFile(tmp_path / "bosch-production-line-performance.zip", "w") as outer:
        outer.writestr(f"{CSV_NAME}.zip", nested.getvalue())
    assert download(tmp_path).read_text() == "Id,Response\n10,1\n"
