"""Chọn cấu hình trên Validation, sau đó chấm điểm Test ở ngân sách 1%."""
import json
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, precision_recall_curve
from threadpoolctl import threadpool_limits

from src import isolation_forest, lof
from src.baseline import random_ranking
from src.preprocessing import FIGURES, METRICS, MODELS, ROOT, SEED, TABLES, inputs, prepare


def metrics(y, scores):
    y = np.asarray(y)
    scores = np.asarray(scores)
    if scores.shape != y.shape or not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Điểm và nhãn không hợp lệ.")
    k = len(y) // 100
    if k == 0 or not y.sum():
        raise ValueError("Cần ít nhất 100 dòng và có sản phẩm lỗi.")
    ranked = np.argsort(-scores, kind="stable")[:k]
    predicted = np.zeros(len(y), dtype=bool)
    predicted[ranked] = True
    hits = int(y[ranked].sum())
    return dict(k=k, hits=hits, precision=hits/k, recall=hits/int(y.sum()),
                AP=float(average_precision_score(y, scores)), MCC=float(matthews_corrcoef(y, predicted)))


def score(model, matrix):
    start = perf_counter()
    # scikit-learn trả điểm thấp cho ngoại lệ. Đổi dấu để xếp giảm dần.
    scores = np.concatenate([-model.score_samples(matrix[i:i+2048]) for i in range(0, len(matrix), 2048)])
    return scores, perf_counter() - start


def validation_baseline():
    _, y = inputs("validation")
    scores, seconds = random_ranking(len(y))
    result = dict(model="Random", **metrics(y, scores), fit_seconds=0., infer_seconds=seconds)
    (METRICS / "Random.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def normal_sample(matrix, labels, limit):
    normal = np.flatnonzero(labels == 0)
    chosen = np.random.default_rng(SEED).choice(normal, min(limit, len(normal)), replace=False)
    return matrix[np.sort(chosen)]


def tune(name):
    train, labels = inputs("train")
    val, y = inputs("validation")
    if name == "IF":
        grid, limit = isolation_forest.candidates(), 16384
    elif name == "LOF":
        grid, limit = lof.candidates(), 2048
    else:
        raise ValueError(name)
    reference = normal_sample(train, labels, limit)
    best_key = None
    records = []
    with threadpool_limits(limits=1):
        for params, model in grid:
            start = perf_counter()
            model.fit(reference)
            elapsed = perf_counter() - start
            scores, inference = score(model, val)
            row = dict(model=name, params=params, normal_rows=len(reference), **metrics(y, scores),
                       fit_seconds=elapsed, infer_seconds=inference)
            records.append(row)
            print(name, params, row["hits"], flush=True)
            key = (row["precision"], row["AP"])
            if best_key is None or key > best_key:
                best_key, selected, best_model = key, row, model
    joblib.dump(best_model, MODELS / f"{name}.joblib")
    (METRICS / f"{name}.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    TABLES.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(records).to_csv(TABLES / f"{name}_validation.csv", index=False)
    return pd.DataFrame(records), selected


def draw_results(y, scores, comparison):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    for name, values in scores.items():
        p, r, _ = precision_recall_curve(y, values)
        ax.plot(r, p, label=name)
    ax.axhline(y.mean(), linestyle=":", color="black", label="Tỷ lệ lỗi")
    ax.set(xlabel="Recall (độ bao phủ lỗi)", ylabel="Precision (tỷ lệ đúng)", title="Đường chính xác – bao phủ trên Test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "pr_curve.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(scores), figsize=(12, 4))
    for ax, (name, values) in zip(axes, scores.items()):
        # Cắt phần đuôi chỉ khi vẽ để vùng tập trung điểm vẫn đọc được.
        high = np.quantile(values, .99)
        edges = np.linspace(values.min(), max(high, values.min()+1e-10), 45)
        for label, legend in [(0,"Đạt"), (1,"Lỗi")]:
            ax.hist(np.minimum(values[y==label], high), bins=edges, density=True, histtype="step", label=legend)
        ax.set(title=name, xlabel="Điểm bất thường", ylabel="Mật độ")
        ax.legend()
    fig.suptitle("Phân phối điểm Test theo nhãn (gộp đuôi trên phân vị 99%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "scores.png")
    plt.close(fig)

    for cols, filename, title in [
        (["precision"], "precision", "Tỷ lệ sản phẩm lỗi trong nhóm kiểm tra 1%"),
        (["recall"], "recall", "Tỷ lệ lỗi được phát hiện tại ngân sách 1%"),
        (["AP", "MCC"], "overall", "Hiệu quả xếp hạng và quyết định kiểm tra"),
    ]:
        ax = comparison.set_index("model")[cols].plot.bar(rot=0, title=title, xlabel="Mô hình", ylabel="Giá trị chỉ số")
        ax.figure.tight_layout()
        ax.figure.savefig(FIGURES / f"{filename}.png")
        plt.close(ax.figure)


def final_evaluation():
    selected = {name: json.loads((METRICS / f"{name}.json").read_text(encoding="utf8"))
                for name in ("Random", "IF", "LOF")}
    models = {name: joblib.load(MODELS / f"{name}.joblib") for name in ("IF", "LOF")}
    transform = prepare("test")
    matrix, y = inputs("test")
    rows, scores = [], {}
    with threadpool_limits(limits=1):
        for name, row in selected.items():
            if name == "Random":
                values, seconds = random_ranking(len(y))
            else:
                values, seconds = score(models[name], matrix)
            scores[name] = values
            rows.append(dict(model=name, **metrics(y, values), fit_seconds=row["fit_seconds"], infer_seconds=seconds))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(TABLES / "test.csv", index=False)
    (METRICS / "test.json").write_text(json.dumps(dict(transform=transform, models=rows), indent=2), encoding="utf8")
    draw_results(y, scores, comparison)
    return comparison


# ============================================================
# EVALUATION V2.4
# Đánh giá thống nhất theo ngân sách kiểm tra sản phẩm
# ============================================================

from sklearn.metrics import (
    auc,
    roc_auc_score
)


# Đơn vị: phần nghìn.
# 5  = 0.5%
# 10 = 1.0%
# 20 = 2.0%

BUDGETS = (5, 10, 20)


def validate_scores(labels, scores):
    """
    Kiểm tra tính hợp lệ của nhãn và điểm dự đoán.

    Labels:
        0 - Sản phẩm bình thường.
        1 - Sản phẩm lỗi.

    Scores:
        Điểm rủi ro.
        Điểm càng cao, mức ưu tiên kiểm tra càng lớn.
    """

    y = np.asarray(labels)
    values = np.asarray(scores)

    if y.ndim != 1:
        raise ValueError(
            "Nhãn phải là mảng một chiều."
        )

    if values.ndim != 1:
        raise ValueError(
            "Điểm phải là mảng một chiều."
        )

    if y.shape != values.shape:
        raise ValueError(
            "Số lượng nhãn và điểm không khớp."
        )

    if len(y) == 0:
        raise ValueError(
            "Dữ liệu đánh giá rỗng."
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            "Nhãn chỉ được chứa 0 hoặc 1."
        )

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Dữ liệu phải chứa đủ hai lớp."
        )

    if values.dtype.kind not in "fiu":
        raise ValueError(
            "Điểm dự đoán phải là dữ liệu số thực."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Điểm chứa NaN hoặc Infinity."
        )

    # Chuyển kiểu sau khi kiểm tra hợp lệ.
    y = y.astype(np.uint8, copy=False)

    # Tránh lỗi đổi dấu trên số nguyên không dấu.
    if values.dtype.kind in "iu":
        values = values.astype(np.float64)

    return y, values


def assess(labels, scores):
    """
    Đánh giá mô hình theo ngân sách kiểm tra.

    Ngân sách:
        0.5%, 1%, 2%.

    Chỉ số:
        TP - True Positive.
        FP - False Positive.
        FN - False Negative.
        TN - True Negative.

        Precision - Độ chính xác trong nhóm kiểm tra.
        Recall - Tỷ lệ lỗi được phát hiện.
        MCC - Hệ số tương quan Matthews.
        Lift - Mức cải thiện so với ngẫu nhiên.
        Expected Hits - Số lỗi kỳ vọng ngẫu nhiên.
        AP - Average Precision.
        PR-AUC - Diện tích dưới đường Precision-Recall.
        ROC-AUC - Diện tích dưới đường ROC.

    Giữ nguyên công thức thực nghiệm V2.4.
    """

    y, scores = validate_scores(
        labels,
        scores
    )

    # Stable Sort bảo toàn thứ tự ban đầu
    # khi nhiều sản phẩm có cùng điểm.

    order = np.argsort(
        -scores,
        kind="stable"
    )

    total = len(y)
    total_defects = int(y.sum())
    total_normal = total - total_defects

    prevalence = y.mean()

    # ========================================================
    # CHỈ SỐ CHẤT LƯỢNG XẾP HẠNG
    # ========================================================

    precision_curve, recall_curve, _ = (
        precision_recall_curve(
            y,
            scores
        )
    )

    common = {
        "ap": float(
            average_precision_score(
                y,
                scores
            )
        ),

        "pr_auc": float(
            auc(
                recall_curve,
                precision_curve
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y,
                scores
            )
        )
    }

    rows = []

    # ========================================================
    # ĐÁNH GIÁ THEO TỪNG NGÂN SÁCH
    # ========================================================

    for budget in BUDGETS:

        k = total * budget // 1000

        if k < 1:
            raise ValueError(
                "Cần ít nhất 200 sản phẩm "
                "để đánh giá ngân sách 0,5%."
            )

        predicted = np.zeros(
            total,
            dtype=bool
        )

        predicted[order[:k]] = True

        # Confusion Matrix - Ma trận nhầm lẫn.

        tp = int(y[predicted].sum())
        fp = k - tp
        fn = total_defects - tp
        tn = total_normal - fp

        if min(tp, fp, fn, tn) < 0:
            raise ValueError(
                "Confusion Matrix không hợp lệ."
            )

        if tp + fp + fn + tn != total:
            raise ValueError(
                "Sai tổng số sản phẩm."
            )

        rows.append({

            # Các trường gốc của V2.4.
            "budget": budget / 10,
            "k": k,
            "hits": tp,
            "missed": fn,
            "false_checks": fp,

            "precision": tp / k,
            "recall": tp / y.sum(),

            "mcc": float(
                matthews_corrcoef(
                    y,
                    predicted
                )
            ),

            "lift": tp / k / prevalence,

            "expected_hits": (
                k * prevalence
            ),

            **common

        })

    return rows


def confusion_at_budget(labels, scores, budget=1.0):
    """
    Trả về đầy đủ Confusion Matrix
    tại ngân sách kiểm tra được chọn.
    """

    rows = assess(labels, scores)

    selected = next(
        (
            row for row in rows
            if row["budget"] == budget
        ),
        None
    )

    if selected is None:
        raise ValueError(
            "Ngân sách phải là 0.5, 1.0 hoặc 2.0."
        )

    tp = selected["hits"]
    fp = selected["false_checks"]
    fn = selected["missed"]

    tn = len(labels) - tp - fp - fn

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }
