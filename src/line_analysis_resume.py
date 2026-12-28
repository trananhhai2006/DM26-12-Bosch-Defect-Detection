
# src/line_analysis_resume.py

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests


# ==========================================================
# 1. CONFIG
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

OUT = (
    ROOT / "results" / "data_understanding"
    / "line_analysis"
)

FIGURES = OUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

LINES = ["L0", "L1", "L2", "L3"]

MIN_SAMPLES = 100

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

print("=" * 60)
print("LINE ANALYSIS RESUME - HÌNH 36, 37, 38")
print("=" * 60)


def save_plot(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[OK] {name}.png")


# ==========================================================
# 2. ĐỌC KẾT QUẢ ĐÃ LƯU
# ==========================================================

required_files = [
    "station_count_statistics.csv",
    "line_per_product.csv",
    "transition_gap_defect_rate.csv"
]

for name in required_files:

    if not (OUT / name).exists():
        raise FileNotFoundError(OUT / name)


station_stats = pd.read_csv(
    OUT / "station_count_statistics.csv"
)

product_df = pd.read_csv(
    OUT / "line_per_product.csv",
    usecols=[
        "Id",
        "Response",
        "line_count",
        "line_route",
        "line_combination",
        "timestamp_span",
        "L0_observed",
        "L1_observed",
        "L2_observed",
        "L3_observed",
        "L0_span",
        "L1_span",
        "L2_span",
        "L3_span"
    ]
)

gap_df = pd.read_csv(
    OUT / "transition_gap_defect_rate.csv"
)

assert product_df["Id"].is_unique

assert product_df["Response"].isin([0, 1]).all()

TOTAL = len(product_df)

FAIL = int(product_df["Response"].sum())

BASE_RATE = FAIL / TOTAL * 100

assert station_stats["Products"].sum() == TOTAL

assert station_stats["Defects"].sum() == FAIL

print(f"Tổng sản phẩm: {TOTAL:,}")
print(f"Tổng lỗi: {FAIL:,}")
print(f"Tỷ lệ lỗi chung: {BASE_RATE:.4f}%")

print("[OK] Đọc kết quả đã xử lý")
print("[OK] Không đọc lại dữ liệu raw")


# ==========================================================
# 3. HÌNH 36 - WILSON CONFIDENCE INTERVAL
# ==========================================================

station_stats = station_stats.sort_values(
    "station_count"
).copy()

station_stats["DefectRate"] = (
    station_stats["Defects"]
    / station_stats["Products"]
    * 100
)

lower, upper = proportion_confint(
    count=station_stats["Defects"],
    nobs=station_stats["Products"],
    alpha=0.05,
    method="wilson"
)

station_stats["CI_Lower"] = np.clip(
    lower * 100, 0, 100
)

station_stats["CI_Upper"] = np.clip(
    upper * 100, 0, 100
)

station_stats["Lift"] = (
    station_stats["DefectRate"] / BASE_RATE
)

station_stats["EnoughSamples"] = (
    station_stats["Products"] >= MIN_SAMPLES
)

# Kiểm tra và xử lý sai số số thực
rates = station_stats["DefectRate"].to_numpy()

ci_lower = station_stats["CI_Lower"].to_numpy()

ci_upper = station_stats["CI_Upper"].to_numpy()

assert np.isfinite(rates).all()

assert (ci_lower <= rates + 1e-10).all()

assert (ci_upper >= rates - 1e-10).all()

lower_errors = np.maximum(
    rates - ci_lower, 0.0
)

upper_errors = np.maximum(
    ci_upper - rates, 0.0
)

assert (lower_errors >= 0).all()
assert (upper_errors >= 0).all()

fig, ax = plt.subplots(figsize=(15, 7))

for i, row in enumerate(
    station_stats.itertuples(index=False)
):

    color = (
        "tomato"
        if row.EnoughSamples
        else "gray"
    )

    ax.errorbar(
        row.station_count,
        row.DefectRate,
        yerr=np.array([
            [lower_errors[i]],
            [upper_errors[i]]
        ]),
        fmt="o",
        color=color,
        capsize=4,
        markersize=5
    )

ax.axhline(
    BASE_RATE,
    color="red",
    linestyle="--",
    label=f"Tỷ lệ lỗi chung: {BASE_RATE:.4f}%"
)

ax.set_xlabel("Số trạm có ghi nhận Date")
ax.set_ylabel("Tỷ lệ lỗi (%)")

ax.set_title(
    "Tỷ lệ lỗi theo số trạm và khoảng tin cậy Wilson 95%"
)

ax.grid(alpha=0.2)

ax.legend()

save_plot("36_station_count_confidence_interval")

station_stats.to_csv(
    OUT / "station_count_statistics_resume.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== NHÓM 12 TRẠM =====")

print(
    station_stats.loc[
        station_stats["station_count"] == 12
    ].to_string(index=False)
)


# ==========================================================
# 4. HÀM KIỂM ĐỊNH CHI-SQUARE
# ==========================================================

tests = []


def test_contingency(name, table):

    table = table.copy()

    table = table.loc[
        table.sum(axis=1) > 0
    ]

    table = table.loc[
        :, table.sum(axis=0) > 0
    ]

    if min(table.shape) < 2:

        print(f"[SKIP] {name}: Không đủ nhóm")

        return

    values = table.to_numpy(dtype=float)

    assert (values >= 0).all()

    chi2, p, dof, expected = chi2_contingency(
        values,
        correction=False
    )

    n = values.sum()

    r, k = values.shape

    cramer_v = np.sqrt(
        chi2 / (n * min(r - 1, k - 1))
    )

    assumption_ok = (
        expected.min() >= 1
        and (expected < 5).mean() <= 0.20
    )

    tests.append({
        "Feature": name,
        "Samples": int(n),
        "Groups": r,
        "ChiSquare": chi2,
        "PValue": p,
        "DOF": dof,
        "CramersV": cramer_v,
        "ExpectedMin": expected.min(),
        "ExpectedBelow5Pct": (
            (expected < 5).mean() * 100
        ),
        "AssumptionOK": assumption_ok
    })

    print(
        f"[OK] {name}: "
        f"Cramer's V = {cramer_v:.6f}"
    )


# ==========================================================
# 5. GỘP CÁC NHÓM HIẾM
# ==========================================================

def merge_rare_groups(table):

    table = table.reindex(
        columns=[0, 1],
        fill_value=0
    ).copy()

    total = table.to_numpy().sum()

    defects = table[1].sum()

    if total == 0 or defects == 0:
        return table

    rate = defects / total

    min_group = max(
        MIN_SAMPLES,
        int(np.ceil(5 / rate)),
        int(np.ceil(5 / max(1 - rate, 1e-9)))
    )

    counts = table.sum(axis=1)

    rare = counts < min_group

    if rare.any():

        other = table.loc[rare].sum(axis=0)

        table = table.loc[~rare].copy()

        table.loc["OTHER_RARE"] = other

    return table


def test_feature(name, feature, target):

    data = pd.DataFrame({
        "Feature": feature,
        "Response": target
    }).dropna()

    if data.empty:
        return

    data["Feature"] = (
        data["Feature"].astype(str)
    )

    table = pd.crosstab(
        data["Feature"],
        data["Response"]
    )

    table = merge_rare_groups(table)

    test_contingency(name, table)


def test_continuous(name, feature, target):

    if feature.dropna().nunique() < 2:

        print(f"[SKIP] {name}: Biến hằng")

        return

    groups = pd.qcut(
        feature,
        q=10,
        duplicates="drop"
    )

    if len(groups.cat.categories) < 2:

        print(f"[SKIP] {name}: Không đủ nhóm phân vị")

        return

    test_feature(
        name,
        groups,
        target
    )


# ==========================================================
# 6. KIỂM ĐỊNH SỐ TRẠM TỪ BẢNG ĐÃ LƯU
# ==========================================================

station_table = pd.DataFrame({

    0: (
        station_stats["Products"]
        - station_stats["Defects"]
    ).to_numpy(),

    1: station_stats["Defects"].to_numpy()

}, index=station_stats["station_count"].astype(str))

station_table = merge_rare_groups(
    station_table
)

test_contingency(
    "station_count",
    station_table
)


# ==========================================================
# 7. KIỂM ĐỊNH ĐẶC TRƯNG DÂY CHUYỀN
# ==========================================================

target = product_df["Response"]

test_feature(
    "line_count",
    product_df["line_count"],
    target
)

test_feature(
    "line_pattern",
    product_df["line_combination"],
    target
)

test_feature(
    "line_route",
    product_df["line_route"],
    target
)

test_continuous(
    "timestamp_span",
    product_df["timestamp_span"],
    target
)

for line in LINES:

    test_feature(
        f"has_{line}",
        product_df[f"{line}_observed"],
        target
    )

    test_continuous(
        f"{line}_span",
        product_df[f"{line}_span"],
        target
    )


# ==========================================================
# 8. KIỂM ĐỊNH GAP TỪ BẢNG ĐÃ LƯU
# ==========================================================

required_gap_columns = {
    "Transition",
    "GapGroup",
    "Products",
    "Defects"
}

assert required_gap_columns.issubset(
    gap_df.columns
), f"Cột hiện tại: {gap_df.columns.tolist()}"

assert (
    gap_df["Defects"] <= gap_df["Products"]
).all()

for transition, sub in gap_df.groupby(
    "Transition"
):

    sub = sub.groupby(
        "GapGroup"
    )[["Products", "Defects"]].sum()

    table = pd.DataFrame({

        0: sub["Products"] - sub["Defects"],

        1: sub["Defects"]

    })

    table = merge_rare_groups(table)

    test_contingency(
        f"Gap {transition}",
        table
    )


# ==========================================================
# 9. HIỆU CHỈNH HOLM
# ==========================================================

test_df = pd.DataFrame(tests)

if test_df.empty:

    raise ValueError(
        "Không có kiểm định hợp lệ"
    )

test_df["PAdjusted"] = multipletests(
    test_df["PValue"],
    method="holm"
)[1]

test_df["Significant"] = (
    (test_df["PAdjusted"] < 0.05)
    & test_df["AssumptionOK"]
)

test_df["LogP"] = -np.log10(
    test_df["PAdjusted"].clip(
        lower=1e-300
    )
)

test_df = test_df.sort_values(
    "CramersV",
    ascending=False
)

test_df.to_csv(
    OUT / "chi_square_cramers_v.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================================
# 10. HÌNH 37 - CHI-SQUARE
# ==========================================================

fig, ax = plt.subplots(
    figsize=(13, max(8, len(test_df) * 0.45))
)

bars = ax.barh(
    test_df["Feature"],
    test_df["LogP"],
    color=[
        "steelblue" if ok else "gray"
        for ok in test_df["AssumptionOK"]
    ]
)

ax.axvline(
    -np.log10(0.05),
    color="red",
    linestyle="--",
    label="Ngưỡng p = 0.05"
)

ax.invert_yaxis()

ax.set_xlabel(
    "-log10(p-value đã hiệu chỉnh Holm)"
)

ax.set_title(
    "Kiểm định Chi-square giữa đặc trưng và Response"
)

ax.grid(axis="x", alpha=0.2)

ax.legend()

save_plot("37_chi_square_significance")


# ==========================================================
# 11. HÌNH 38 - CRAMER'S V
# ==========================================================

fig, ax = plt.subplots(
    figsize=(13, max(8, len(test_df) * 0.45))
)

bars = ax.barh(
    test_df["Feature"],
    test_df["CramersV"],
    color=[
        "steelblue" if ok else "gray"
        for ok in test_df["AssumptionOK"]
    ]
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=4
)

ax.invert_yaxis()

ax.set_xlabel("Cramér's V")

ax.set_title(
    "Mức độ liên hệ giữa đặc trưng và Response"
)

ax.margins(x=0.15)

ax.grid(axis="x", alpha=0.2)

save_plot("38_cramers_v_association")


# ==========================================================
# 12. TỔNG KẾT
# ==========================================================

print("\n===== KẾT QUẢ KIỂM ĐỊNH =====")

print(
    test_df[[
        "Feature",
        "Samples",
        "ChiSquare",
        "PAdjusted",
        "CramersV",
        "AssumptionOK",
        "Significant"
    ]].to_string(index=False)
)

print("\n===== TOP 5 ĐẶC TRƯNG =====")

print(
    test_df.head(5)[[
        "Feature",
        "CramersV",
        "PAdjusted"
    ]].to_string(index=False)
)

print("\n" + "=" * 60)
print("HOÀN THÀNH LINE ANALYSIS RESUME")
print("[PASS] Hình 36 - Wilson 95%")
print("[PASS] Hình 37 - Chi-square")
print("[PASS] Hình 38 - Cramer's V")
print("[PASS] Không đọc lại dữ liệu raw")
print("[PASS] Không chạy lại hình 01-35")
print(f"Output: {FIGURES}")
print("=" * 60)
