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
