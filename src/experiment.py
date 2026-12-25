
"""Điều phối và nghiệm thu nghiên cứu Bosch V2.4."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/week1_v2"
STUDY = ROOT / "results/study_v2"

VERSION = "2.4"

MODELS = (
    "IF",
    "LOF",
    "RF",
    "LightGBM",
    "XGBoost",
    "LightGBM_L10",
    "XGBoost_L50",
)

BUDGETS = (0.5, 1.0, 2.0)


def read_json(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def development(root=STUDY, data=DATA, only_prepare=False):
    """Kiểm tra các kết quả phát triển đã lưu."""

    root = Path(root)
    data = Path(data)

    required = [
        data / "assignments.parquet",
        data / "train.parquet",
        data / "validation.parquet",
        data / "test.parquet",
        data / "summary.json",
        root / "prepare/prepare_summary.json",
        root / "feature_sets/multi_feature_summary.json",
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    for path in required[-2:]:
        report = read_json(path)

        if report.get("status") != "PASS":
            raise RuntimeError(f"FAIL: {path}")

        if report.get("test_materialized") is not False:
            raise RuntimeError(f"Test đã được materialize: {path}")

        print(f"PASS: {path.name}")

    if only_prepare:
        return

    stages = [
        "model_screening/screening_summary.json",
        "model_tuning/tuning_summary.json",
        "label_budget/label_budget_summary.json",
        "mining/mining_summary.json",
    ]

    for name in stages:
        report = read_json(root / name)

        if report.get("status") != "PASS":
            raise RuntimeError(f"FAIL: {name}")

        if report.get("test_used") is not False:
            raise RuntimeError(f"Test leakage: {name}")

        print(f"PASS: {name}")

    lock = read_json(root / "model_lock/lock.json")

    if lock.get("version") != VERSION:
        raise RuntimeError("Sai phiên bản Model Lock.")

    if lock.get("status") != "LOCKED":
        raise RuntimeError("Mô hình chưa được khóa.")

    if lock.get("champion") != "XGBoost":
        raise RuntimeError("Sai Champion.")

    if set(lock["selected"]) != set(MODELS):
        raise RuntimeError("Sai danh sách mô hình.")

    if lock.get("test_used") is not False:
        raise RuntimeError("Test leakage trong Model Lock.")

    print("PASS: MODEL LOCK V2.4")


def final(root=STUDY, data=DATA):
    """Kiểm toán Final Test đã lưu, không gọi lại mô hình."""

    root = Path(root)
    data = Path(data)

    from src.evaluation import assess
    from src.preprocessing import file_sha256

    summary = read_json(
        root / "final/final_summary.json"
    )

    lock = read_json(
        root / "model_lock/lock.json"
    )

    if (
        summary.get("version") != VERSION
        or summary.get("status") != "PASS"
        or summary.get("champion") != "XGBoost"
        or summary.get("test_used") is not True
        or summary.get("model_refitted") is not False
    ):
        raise RuntimeError("Final Summary không hợp lệ.")

    scores = pd.read_parquet(
        root / "final/scores.parquet"
    )

    budgets = pd.read_csv(
        root / "final/budgets.csv"
    )

    metadata = pd.read_parquet(
        data / "test.parquet",
        columns=["Id", "Response"]
    )

    assert scores.Id.is_unique
    assert len(scores) == len(metadata) == 236750

    assert np.array_equal(
        scores.Id.to_numpy(),
        metadata.Id.to_numpy()
    )

    y = metadata.Response.to_numpy()

    assert np.isin(y, [0, 1]).all()
    assert y.sum() == 1376

    assert np.array_equal(
        scores.Response.to_numpy(), y
    )

    names = ("Random", *MODELS)

    expected = {
        (model, budget)
        for model in names
        for budget in BUDGETS
    }

    actual = set(
        zip(budgets.model, budgets.budget)
    )

    assert len(budgets) == 24
    assert actual == expected

    integer_metrics = [
        "k", "hits", "missed", "false_checks"
    ]

    float_metrics = [
        "precision", "recall", "mcc",
        "lift", "expected_hits",
        "ap", "pr_auc", "roc_auc"
    ]

    checked = 0

    for model in names:

        result = pd.DataFrame(
            assess(y, scores[model].to_numpy())
        )

        saved = budgets[
            budgets.model == model
        ].sort_values("budget")

        result = result.sort_values("budget")

        for col in integer_metrics:

            assert np.array_equal(
                saved[col].to_numpy(),
                result[col].to_numpy()
            ), (model, col)

        for col in float_metrics:

            assert np.allclose(
                saved[col].to_numpy(),
                result[col].to_numpy(),
                rtol=1e-9,
                atol=1e-12
            ), (model, col)

        checked += len(result)

        print(f"PASS: {model}")

    assert checked == 24

    print("FINAL TEST V2.4: PASS")
    print("Products:", len(scores))
    print("Defects:", int(y.sum()))
    print("Budget records:", checked)
    print("Champion: XGBoost")

    return summary
