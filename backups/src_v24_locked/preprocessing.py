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
