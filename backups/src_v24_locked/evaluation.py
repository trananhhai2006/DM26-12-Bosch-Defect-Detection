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
