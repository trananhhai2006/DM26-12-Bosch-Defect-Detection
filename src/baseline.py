
"""
Random Baseline - Mô hình đối chứng ngẫu nhiên.

Mục đích:
    Đánh giá lợi ích của các mô hình phát hiện lỗi
    so với phương pháp lựa chọn sản phẩm ngẫu nhiên.

Nguyên tắc:
    - Không huấn luyện.
    - Không sử dụng nhãn.
    - Có khả năng tái lập với seed cố định.
    - Điểm càng cao, mức ưu tiên kiểm tra càng lớn.
"""

from time import perf_counter

import numpy as np


SEED = 42


def random_ranking(size, seed=SEED):
    """
    Tạo điểm xếp hạng ngẫu nhiên.

    Parameters
    ----------
    size : int
        Số lượng sản phẩm.

    seed : int
        Hạt giống ngẫu nhiên (Random Seed).

    Returns
    -------
    scores : numpy.ndarray
        Điểm ngẫu nhiên trong khoảng [0, 1).

    elapsed : float
        Thời gian thực thi, tính bằng giây.
    """

    if isinstance(size, (bool, np.bool_)):
        raise TypeError(
            "size phải là số nguyên."
        )

    if not isinstance(size, (int, np.integer)):
        raise TypeError(
            "size phải là số nguyên."
        )

    if size < 0:
        raise ValueError(
            "size không được âm."
        )

    start = perf_counter()

    rng = np.random.default_rng(seed)

    scores = rng.random(size)

    elapsed = perf_counter() - start

    return scores, elapsed
