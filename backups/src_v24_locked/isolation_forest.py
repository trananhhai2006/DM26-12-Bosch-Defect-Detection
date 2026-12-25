"""Rừng cô lập học các phép chia ngẫu nhiên trên sản phẩm đạt."""
from sklearn.ensemble import IsolationForest
from src.preprocessing import SEED


def candidates():
    for samples in (128, 512):
        yield {"n_estimators": 64, "max_samples": samples}, IsolationForest(
            n_estimators=64, max_samples=samples, n_jobs=1, random_state=SEED
        )
