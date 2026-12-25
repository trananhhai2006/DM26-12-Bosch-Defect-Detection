"""Xếp hạng ngẫu nhiên tái lập để ước lượng lợi ích của mô hình."""
from time import perf_counter

import numpy as np
from src.preprocessing import SEED


def random_ranking(size, seed=SEED):
    start = perf_counter()
    scores = np.random.default_rng(seed).random(size)
    return scores, perf_counter() - start
