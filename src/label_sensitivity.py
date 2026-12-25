"""Đối chiếu độ nhạy với cách chọn nhãn lỗi; chỉ chấm trên Validation."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from src.study_data import metadata
from src.study_models import assess, label_rows, predict


def sensitivity(data, study, output):
    lock = json.loads((study / "models/lock.json").read_text(encoding="utf8"))
    params = json.loads(lock["RF10"]["params"])
    train = np.load(study / "prepare/train.npy", mmap_mode="r")
    validation = np.load(study / "prepare/validation.npy", mmap_mode="r")
    y = metadata(data, "train").Response.to_numpy()
    truth = metadata(data, "validation").Response.to_numpy()
    metrics = ("hits", "precision", "recall", "pr_auc", "mcc")
    rows = []
    with threadpool_limits(limits=1):
        for level in (10, 25, 50, 100):
            primary = lock[f"RF{level}"]
            rows.append(dict(seed=42, level=level, labels=primary["labels_used"], fit_s=primary["fit_s"],
                             **{m: primary[m] for m in metrics}))
            # Ở mức 100%, mọi hoán vị đều trả đúng cùng các hàng theo thứ tự gốc.
            if level == 100:
                continue
            for seed in (43, 44):
                idx, count = label_rows(y, level, seed)
                model = RandomForestClassifier(**params, random_state=42, n_jobs=1)
                start = perf_counter()
                model.fit(train[idx], y[idx])
                elapsed = perf_counter() - start
                scores, _ = predict(model, validation)
                result = assess(truth, scores)[1]
                rows.append(dict(seed=seed, level=level, labels=count, fit_s=elapsed,
                                 **{m: result[m] for m in metrics}))
                print(f"Validation · seed {seed} · {level}% · {result['hits']} lỗi", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "validation_seeds.csv", index=False)
    ranges = frame.groupby("level").hits.agg(["min", "max", "mean"])
    out = ["# Độ nhạy với mẫu nhãn lỗi trên Validation", "",
           "Phân tích bổ sung sau thí nghiệm chính. Giữ seed của rừng bằng 42 và chỉ thay đổi hoán vị nhãn Train. Dùng cùng 2.367 lượt kiểm tra. Các kết quả này không tham gia lựa chọn cấu hình hoặc chấm lại Test.", "",
           "| Mức nhãn | Lỗi ít nhất | Lỗi nhiều nhất | Trung bình |", "| --- | ---: | ---: | ---: |"]
    for level, row in ranges.iterrows():
        out.append(f"| {level}% | {row['min']:.0f} | {row['max']:.0f} | {row['mean']:.1f} |")
    out.extend(["", "Mức 100% có một kết quả vì tất cả các hoán vị cho cùng tập lỗi. Ba seed mô tả biến thiên do chọn nhãn trên lần chia đã cố định. Độ bất định trên lô sản xuất mới cần một tập xác nhận độc lập."])
    (output / "README.md").write_text("\n".join(out), encoding="utf8")


# ============================================================
# LABEL SENSITIVITY V2.4
# Phân tích hiệu quả sử dụng nhãn lỗi
# ============================================================

from pathlib import Path


ROOT_V24 = Path(__file__).resolve().parents[1]

LABEL_DIR_V24 = (
    ROOT_V24
    / "results"
    / "study_v2"
    / "label_budget"
)

MODELS_V24 = (
    "RF",
    "LightGBM",
    "XGBoost"
)

LEVELS_V24 = (
    10,
    25,
    50,
    100
)


def load_label_budget_v24():
    """
    Đọc kết quả Label Budget V2.4.

    Chỉ sử dụng kết quả Validation đã lưu.
    Không huấn luyện lại.
    Không đọc Test.
    """

    summary_path = (
        LABEL_DIR_V24
        / "label_budget_summary.json"
    )

    summary = json.loads(
        summary_path.read_text(
            encoding="utf-8"
        )
    )

    if summary.get("status") != "PASS":
        raise RuntimeError(
            "Label Budget chưa nghiệm thu PASS."
        )

    if summary.get("test_used") is not False:
        raise RuntimeError(
            "Label Budget không được sử dụng Test."
        )

    if (
        summary.get("expected_trials") != 12
        or summary.get("completed_trials") != 12
    ):
        raise RuntimeError(
            "Chưa hoàn thành đủ 12 thực nghiệm."
        )

    frame = pd.read_csv(
        LABEL_DIR_V24 / "label_budget.csv"
    )

    required = {

        "model",
        "configuration",
        "label_percent",
        "labels_used",
        "seed",
        "budget",
        "k",
        "hits",
        "missed",
        "false_checks",
        "precision",
        "recall",
        "mcc",
        "lift",
        "ap",
        "pr_auc",
        "roc_auc"

    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Thiếu các cột: {sorted(missing)}"
        )

    # Chỉ phân tích ngân sách kiểm tra 1%.

    frame = frame.loc[
        np.isclose(frame["budget"], 1.0)
    ].copy()

    if len(frame) != 12:
        raise ValueError(
            "Cần đúng 12 kết quả tại ngân sách 1%."
        )

    if set(frame["model"]) != set(MODELS_V24):
        raise ValueError(
            "Danh sách mô hình không hợp lệ."
        )

    if not frame["seed"].eq(42).all():
        raise ValueError(
            "Seed thực nghiệm không đúng."
        )

    if frame.duplicated(
        ["model", "label_percent"]
    ).any():
        raise ValueError(
            "Kết quả thực nghiệm bị trùng."
        )

    numeric_columns = [

        "label_percent",
        "labels_used",
        "k",
        "hits",
        "missed",
        "false_checks",
        "precision",
        "recall",
        "mcc",
        "lift",
        "ap",
        "pr_auc",
        "roc_auc"

    ]

    if not np.isfinite(
        frame[numeric_columns].to_numpy()
    ).all():
        raise ValueError(
            "Kết quả chứa NaN hoặc Infinity."
        )

    expected_labels = {
        10: 412,
        25: 1031,
        50: 2063,
        100: 4127
    }

    expected_configs = {
        "RF": "F1",
        "LightGBM": "F3",
        "XGBoost": "F3"
    }

    for model in MODELS_V24:

        group = frame.loc[
            frame["model"] == model
        ]

        if set(group["label_percent"]) != set(
            LEVELS_V24
        ):
            raise ValueError(
                f"{model} thiếu mức nhãn."
            )

        if not group["configuration"].eq(
            expected_configs[model]
        ).all():
            raise ValueError(
                f"{model} sai cấu hình đặc trưng."
            )

        for level, count in expected_labels.items():

            selected = group.loc[
                group["label_percent"] == level
            ]

            if int(
                selected["labels_used"].iloc[0]
            ) != count:
                raise ValueError(
                    f"{model}: sai số nhãn {level}%."
                )

    # Kiểm tra ngân sách Validation.

    if not frame["k"].eq(2367).all():
        raise ValueError(
            "Sai ngân sách kiểm tra."
        )

    if not (
        frame["hits"] + frame["missed"]
    ).eq(1376).all():
        raise ValueError(
            "Sai tổng số lỗi Validation."
        )

    if not (
        frame["hits"] + frame["false_checks"]
    ).eq(frame["k"]).all():
        raise ValueError(
            "Sai số sản phẩm được kiểm tra."
        )

    np.testing.assert_allclose(
        frame["precision"],
        frame["hits"] / frame["k"],
        rtol=1e-10,
        atol=1e-12
    )

    np.testing.assert_allclose(
        frame["recall"],
        frame["hits"] / 1376,
        rtol=1e-10,
        atol=1e-12
    )

    return frame.sort_values(
        ["model", "label_percent"]
    ).reset_index(drop=True)


def analyze_label_efficiency_v24():
    """
    Phân tích hiệu quả sử dụng nhãn lỗi.

    Retained Effectiveness:
        Hiệu quả duy trì so với mức 100%.

    Label Saving:
        Tỷ lệ nhãn lỗi được tiết kiệm.

    Marginal Benefit:
        Lợi ích khi bổ sung thêm nhãn lỗi.

    Không đánh đồng số nhãn lỗi với
    tổng số nhãn huấn luyện.
    """

    frame = load_label_budget_v24()

    rows = []

    for model in MODELS_V24:

        group = frame.loc[
            frame["model"] == model
        ].sort_values(
            "label_percent"
        )

        full = group.loc[
            group["label_percent"] == 100
        ].iloc[0]

        full_labels = int(
            full["labels_used"]
        )

        full_hits = int(
            full["hits"]
        )

        if full_hits <= 0:
            raise ValueError(
                f"{model}: baseline 100% không hợp lệ."
            )

        previous_labels = None
        previous_hits = None

        for _, row in group.iterrows():

            labels = int(
                row["labels_used"]
            )

            hits = int(
                row["hits"]
            )

            retained = (
                hits / full_hits * 100
            )

            saved = (
                full_labels - labels
            )

            saved_percent = (
                saved / full_labels * 100
            )

            additional_labels = np.nan
            additional_hits = np.nan
            hits_per_100 = np.nan

            if previous_labels is not None:

                additional_labels = (
                    labels - previous_labels
                )

                additional_hits = (
                    hits - previous_hits
                )

                if additional_labels <= 0:
                    raise ValueError(
                        "Số nhãn không tăng."
                    )

                hits_per_100 = (
                    additional_hits
                    / additional_labels
                    * 100
                )

            rows.append({

                "model": model,

                "configuration": row[
                    "configuration"
                ],

                "label_percent": int(
                    row["label_percent"]
                ),

                "labels_used": labels,

                "hits": hits,

                "full_label_hits": full_hits,

                "retained_effectiveness_percent":
                    retained,

                "defect_labels_saved":
                    saved,

                "defect_labels_saved_percent":
                    saved_percent,

                "hits_lost_vs_full":
                    full_hits - hits,

                "additional_labels":
                    additional_labels,

                "additional_hits":
                    additional_hits,

                "hits_per_100_extra_labels":
                    hits_per_100,

                "precision": row["precision"],

                "recall": row["recall"],

                "ap": row["ap"],

                "pr_auc": row["pr_auc"],

                "roc_auc": row["roc_auc"],

                "mcc": row["mcc"],

                "seed": int(row["seed"]),

                "evaluation_split": "validation"

            })

            previous_labels = labels
            previous_hits = hits

    return pd.DataFrame(rows)


def compare_low_label_v24():
    """
    So sánh các mô hình tại cùng mức nhãn lỗi.

    Xếp hạng theo:
        1. Số lỗi phát hiện.
        2. Average Precision.

    Chỉ mang tính mô tả trên Validation.
    Không thay đổi Champion đã khóa.
    """

    frame = analyze_label_efficiency_v24()

    rows = []

    for level in LEVELS_V24:

        group = frame.loc[
            frame["label_percent"] == level
        ].sort_values(

            ["hits", "ap"],

            ascending=[False, False],

            kind="stable"

        )

        best = group.iloc[0]

        rows.append({

            "label_percent": level,

            "best_model": best["model"],

            "labels_used": int(
                best["labels_used"]
            ),

            "hits": int(
                best["hits"]
            ),

            "precision": float(
                best["precision"]
            ),

            "recall": float(
                best["recall"]
            ),

            "ap": float(
                best["ap"]
            ),

            "evaluation_split": "validation"

        })

    return pd.DataFrame(rows)


def label_sensitivity_summary_v24():
    """
    Tổng hợp nghiên cứu độ nhạy nhãn lỗi.

    Chỉ sử dụng một seed.
    Không tuyên bố độ ổn định nhiều seed.
    """

    frame = analyze_label_efficiency_v24()

    comparison = compare_low_label_v24()

    return {

        "version": "2.4",

        "models": list(MODELS_V24),

        "label_levels": list(LEVELS_V24),

        "completed_trials": len(frame),

        "inspection_budget_percent": 1.0,

        "evaluation_split": "validation",

        "seed": 42,

        "multi_seed_validated": False,

        "normal_labels_retained": True,

        "full_label_tuned_parameters": True,

        "test_used": False,

        "model_refitted": False,

        "champion_changed": False,

        "best_per_level": json.loads(
            comparison.to_json(
                orient="records"
            )
        ),

        "status": "PASS"

    }
