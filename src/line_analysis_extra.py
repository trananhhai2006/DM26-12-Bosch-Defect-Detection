
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


# ==========================================
# 1. CẤU HÌNH
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "results" / "data_understanding"

OUTPUT = BASE / "line_analysis"

FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

LINES = ["L0", "L1", "L2", "L3"]

MIN_SUPPORT = 100

plt.rcParams["font.family"] = "DejaVu Sans"

print("=" * 60)
print("LINE ANALYSIS EXTRA")
print("=" * 60)


# ==========================================
# 2. ĐỌC KẾT QUẢ ĐÃ XỬ LÝ
# ==========================================

required_files = [
    "02_line_summary.csv",
    "06_line_routes.csv",
    "07_line_transitions.csv",
    "line_per_product.csv"
]

for name in required_files:

    path = OUTPUT / name

    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu kết quả đã xử lý: {path}"
        )

line_df = pd.read_csv(
    OUTPUT / "02_line_summary.csv"
)

route_df = pd.read_csv(
    OUTPUT / "06_line_routes.csv"
)

transition_df = pd.read_csv(
    OUTPUT / "07_line_transitions.csv"
)

product_df = pd.read_csv(
    OUTPUT / "line_per_product.csv",
    usecols=[
        "Id",
        "Response",
        "line_count",
        "timestamp_start",
        "timestamp_span",
        "L0_observed",
        "L1_observed",
        "L2_observed",
        "L3_observed",
        "L0_first",
        "L1_first",
        "L2_first",
        "L3_first"
    ]
)

assert product_df["Id"].is_unique

assert product_df["Response"].isin([0, 1]).all()

TOTAL = len(product_df)

FAIL = int(product_df["Response"].sum())

BASELINE = FAIL / TOTAL * 100

assert route_df["products"].sum() == TOTAL

assert route_df["defects"].sum() == FAIL

print(f"Tổng sản phẩm: {TOTAL:,}")
print(f"Tổng sản phẩm lỗi: {FAIL:,}")
print(f"Tỷ lệ lỗi chung: {BASELINE:.4f}%")

print("Đã đọc kết quả cũ.")
print("Không đọc lại train_date.csv.")


# ==========================================
# 3. HÀM HỖ TRỢ
# ==========================================

created = []
skipped = []


def save_figure(filename):

    path = FIGURES / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    created.append(filename)

    print(f"[OK] {filename}")


def summarize(data, group):

    table = (
        data.groupby(group, observed=True)
        .agg(
            products=("Response", "size"),
            defects=("Response", "sum")
        )
        .reset_index()
    )

    table["defect_rate_pct"] = (
        table["defects"]
        / table["products"] * 100
    )

    table["coverage_pct"] = (
        table["products"] / TOTAL * 100
    )

    table["defect_coverage_pct"] = (
        table["defects"] / FAIL * 100
    )

    table["lift"] = (
        table["defect_rate_pct"] / BASELINE
    )

    return table


def baseline(ax):

    ax.axhline(
        BASELINE,
        color="red",
        linestyle="--",
        label=f"Tỷ lệ lỗi chung: {BASELINE:.4f}%"
    )

    ax.legend()


# ==========================================
# 4. HÌNH 16 - SANKEY PRODUCTION FLOW
# ==========================================

try:

    import plotly.graph_objects as go

    flow_counts = Counter()

    for row in route_df.itertuples(index=False):

        if row.route == "NO_DATE":
            continue

        stages = row.route.split(">")

        # Phân biệt vị trí trong tuyến để tránh
        # tạo chu trình giả khi gộp các Line.

        steps = ["START"]

        steps += [
            f"Bước {i + 1}: {stage}"
            for i, stage in enumerate(stages)
        ]

        steps.append("END")

        for source, target in zip(
            steps[:-1], steps[1:]
        ):

            flow_counts[(source, target)] += int(
                row.products
            )

    if flow_counts:

        nodes = list(dict.fromkeys(
            node
            for edge in flow_counts
            for node in edge
        ))

        node_index = {
            node: i
            for i, node in enumerate(nodes)
        }

        colors = {
            "L0": "#2563eb",
            "L1": "#16a34a",
            "L2": "#f59e0b",
            "L3": "#9333ea",
            "START": "#64748b",
            "END": "#475569"
        }

        node_colors = [
            colors.get(
                node.split(": ")[-1],
                "#0891b2"
            )
            for node in nodes
        ]

        fig = go.Figure(go.Sankey(

            arrangement="snap",

            node=dict(
                pad=20,
                thickness=20,
                label=nodes,
                color=node_colors
            ),

            link=dict(
                source=[
                    node_index[s]
                    for s, t in flow_counts
                ],

                target=[
                    node_index[t]
                    for s, t in flow_counts
                ],

                value=list(flow_counts.values()),

                color="rgba(100,116,139,0.25)"
            )
        ))

        fig.update_layout(
            title="Luồng dây chuyền theo timestamp đầu tiên",
            font_size=13,
            width=1500,
            height=850
        )

        html_name = "16_production_flow_sankey.html"

        fig.write_html(
            str(FIGURES / html_name)
        )

        created.append(html_name)

        print(f"[OK] {html_name}")

        try:

            png_name = "16_production_flow_sankey.png"

            fig.write_image(
                str(FIGURES / png_name),
                scale=2
            )

            created.append(png_name)

            print(f"[OK] {png_name}")

        except Exception:

            print(
                "[INFO] Sankey đã lưu HTML. "
                "Chưa xuất được PNG."
            )

    else:

        skipped.append("16 - Không có tuyến hợp lệ")

except ImportError:

    skipped.append("16 - Chưa cài plotly")

    print("[SKIP] Cần cài plotly")


# ==========================================
# 5. HÌNH 17 - MA TRẬN TỶ LỆ LỖI
# ==========================================

valid = transition_df[
    transition_df["products"] >= MIN_SUPPORT
].copy()

if not valid.empty:

    matrix = valid.pivot(
        index="from_group",
        columns="to_group",
        values="defect_rate_pct"
    )

    support = valid.pivot(
        index="from_group",
        columns="to_group",
        values="products"
    )

    matrix.to_csv(
        OUTPUT / "extra_transition_defect_rate.csv"
    )

    fig, ax = plt.subplots(figsize=(14, 10))

    cmap = plt.get_cmap("YlOrRd").copy()

    cmap.set_bad("#eeeeee")

    im = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy()),
        cmap=cmap,
        aspect="auto"
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))

    ax.set_xticklabels(
        matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(matrix.index)

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            if pd.notna(value):

                n = support.iloc[i, j]

                ax.text(
                    j, i,
                    f"{value:.2f}%\nn={n:,.0f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    ax.set_title(
        "Tỷ lệ lỗi theo chuyển tiếp dây chuyền"
    )

    ax.set_xlabel("Nhóm dây chuyền tiếp theo")
    ax.set_ylabel("Nhóm dây chuyền trước đó")

    fig.colorbar(
        im,
        label="Tỷ lệ lỗi (%)"
    )

    save_figure("17_transition_defect_rate.png")

else:

    skipped.append("17 - Không đủ MIN_SUPPORT")


# ==========================================
# 6. HÌNH 18 - TỔNG KHOẢNG THỜI GIAN
# ==========================================

duration = product_df["timestamp_span"].dropna()

assert (duration >= 0).all()

if not duration.empty:

    p99 = duration.quantile(0.99)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        duration[duration <= p99],
        bins=70,
        color="steelblue",
        edgecolor="white"
    )

    ax.axvline(
        duration.median(),
        color="red",
        linestyle="--",
        label=f"Median: {duration.median():.4f}"
    )

    ax.set_title(
        "Phân phối tổng khoảng thời gian quan sát"
    )

    ax.set_xlabel("Timestamp span (đơn vị gốc)")
    ax.set_ylabel("Số sản phẩm")

    ax.legend()

    ax.text(
        0.98, 0.95,
        "Hiển thị đến P99",
        transform=ax.transAxes,
        ha="right"
    )

    save_figure("18_total_duration_distribution.png")

    duration.describe(
        percentiles=[
            0.01, 0.05, 0.25,
            0.5, 0.75, 0.95, 0.99
        ]
    ).to_csv(
        OUTPUT / "extra_total_duration_statistics.csv"
    )


# ==========================================
# 7. HÌNH 19 - BOXPLOT TỔNG THỜI GIAN
# ==========================================

normal = product_df.loc[
    product_df["Response"] == 0,
    "timestamp_span"
].dropna()

defect = product_df.loc[
    product_df["Response"] == 1,
    "timestamp_span"
].dropna()

if not normal.empty and not defect.empty:

    fig, ax = plt.subplots(figsize=(10, 7))

    bp = ax.boxplot(
        [normal, defect],
        showfliers=False,
        patch_artist=True
    )

    for patch, color in zip(
        bp["boxes"],
        ["steelblue", "tomato"]
    ):
        patch.set_facecolor(color)

    ax.set_xticks([1, 2])

    ax.set_xticklabels([
        f"Không lỗi\nn={len(normal):,}",
        f"Có lỗi\nn={len(defect):,}"
    ])

    ax.set_title(
        "So sánh tổng khoảng thời gian quan sát"
    )

    ax.set_ylabel("Timestamp span (đơn vị gốc)")

    save_figure("19_total_duration_boxplot.png")


# ==========================================
# 8. HÌNH 20 - TỶ LỆ LỖI THEO THỜI GIAN
# ==========================================

duration_data = product_df[
    ["Response", "timestamp_span"]
].dropna().copy()

if duration_data["timestamp_span"].nunique() > 1:

    duration_data["duration_group"] = pd.qcut(
        duration_data["timestamp_span"],
        q=10,
        duplicates="drop"
    )

    duration_summary = summarize(
        duration_data,
        "duration_group"
    )

    duration_summary.to_csv(
        OUTPUT / "extra_duration_defect_rate.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(15, 7))

    bars = ax.bar(
        duration_summary["duration_group"].astype(str),
        duration_summary["defect_rate_pct"],
        color="tomato"
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    baseline(ax)

    ax.set_title(
        "Tỷ lệ lỗi theo khoảng thời gian quan sát"
    )

    ax.set_xlabel("Nhóm phân vị thời gian")
    ax.set_ylabel("Tỷ lệ lỗi (%)")

    ax.tick_params(
        axis="x",
        labelrotation=45
    )

    ax.margins(y=0.15)

    save_figure("20_defect_rate_by_duration.png")


# ==========================================
# 9. HÌNH 21 - TỶ LỆ LỖI THEO SỐ TRẠM
# ==========================================

# Tận dụng flow_per_product.csv của Production Flow.
# Không đọc lại train_date.csv.

flow_candidates = list(
    BASE.rglob("flow_per_product.csv")
)

station_data = None

for path in sorted(
    flow_candidates,
    key=lambda p: p.stat().st_mtime,
    reverse=True
):

    columns = pd.read_csv(
        path, nrows=0
    ).columns

    required = {"Id", "Response", "station_count"}

    if not required.issubset(columns):
        continue

    candidate = pd.read_csv(
        path,
        usecols=[
            "Id",
            "Response",
            "station_count"
        ]
    )

    if (
        len(candidate) != TOTAL
        or not candidate["Id"].is_unique
    ):
        continue

    aligned = product_df[
        ["Id", "Response"]
    ].merge(
        candidate,
        on="Id",
        how="left",
        validate="one_to_one",
        suffixes=("_line", "_flow")
    )

    if aligned["station_count"].isna().any():
        continue

    if not (
        aligned["Response_line"]
        == aligned["Response_flow"]
    ).all():
        continue

    station_data = candidate

    print(f"Tận dụng: {path}")

    break

if station_data is not None:

    station_summary = summarize(
        station_data,
        "station_count"
    )

    station_summary.to_csv(
        OUTPUT / "extra_station_count_defect_rate.csv",
        index=False
    )

    valid = station_summary[
        station_summary["products"] >= MIN_SUPPORT
    ]

    if not valid.empty:

        fig, ax = plt.subplots(figsize=(14, 6))

        ax.bar(
            valid["station_count"].astype(str),
            valid["defect_rate_pct"],
            color="tomato"
        )

        baseline(ax)

        ax.set_title(
            "Tỷ lệ lỗi theo số trạm có ghi nhận"
        )

        ax.set_xlabel("Số trạm")
        ax.set_ylabel("Tỷ lệ lỗi (%)")

        save_figure("21_defect_rate_by_station_count.png")

else:

    skipped.append(
        "21 - Không tìm thấy flow_per_product.csv phù hợp"
    )

    print(
        "[SKIP] Chưa có kết quả Production Flow phù hợp."
    )


# ==========================================
# 10. HÌNH 22 - SỐ SẢN PHẨM LỖI THEO TUYẾN
# ==========================================

top_defects = route_df[
    route_df["route"] != "NO_DATE"
].nlargest(
    15, "defects"
).sort_values(
    "defects"
)

if not top_defects.empty:

    fig, ax = plt.subplots(figsize=(13, 8))

    bars = ax.barh(
        top_defects["route"],
        top_defects["defects"],
        color="tomato"
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
        padding=4
    )

    ax.set_title(
        "Top 15 tuyến ghi nhận nhiều sản phẩm lỗi nhất"
    )

    ax.set_xlabel("Số sản phẩm lỗi")

    ax.margins(x=0.15)

    save_figure("22_top_routes_by_defects.png")


# ==========================================
# 11. HÌNH 23 - TỶ LỆ LỖI THEO THỜI GIAN
# ==========================================

# Timestamp đã được ẩn danh.
# Chia thành 20 khoảng thời gian có độ rộng bằng nhau.

temporal_tables = []

all_first = product_df[
    [f"{line}_first" for line in LINES]
].to_numpy()

valid_times = all_first[np.isfinite(all_first)]

if (
    valid_times.size
    and valid_times.min() < valid_times.max()
):

    edges = np.linspace(
        valid_times.min(),
        valid_times.max(),
        21
    )

    fig, ax = plt.subplots(figsize=(15, 7))

    for line in LINES:

        data = product_df[
            ["Response", f"{line}_first"]
        ].dropna().copy()

        data["time_bin"] = pd.cut(
            data[f"{line}_first"],
            bins=edges,
            include_lowest=True,
            labels=False
        )

        summary = summarize(
            data,
            "time_bin"
        )

        summary["line"] = line

        temporal_tables.append(summary)

        valid = summary[
            summary["products"] >= MIN_SUPPORT
        ]

        ax.plot(
            valid["time_bin"],
            valid["defect_rate_pct"],
            marker="o",
            label=line
        )

    baseline(ax)

    ax.set_title(
        "Biến động tỷ lệ lỗi theo dây chuyền và thời gian"
    )

    ax.set_xlabel("Khoảng timestamp (0–19)")
    ax.set_ylabel("Tỷ lệ lỗi (%)")

    ax.legend()

    save_figure("23_line_defect_rate_over_time.png")

    pd.concat(
        temporal_tables,
        ignore_index=True
    ).to_csv(
        OUTPUT / "extra_temporal_defect_rate.csv",
        index=False
    )

    pd.DataFrame({
        "time_bin": range(20),
        "start": edges[:-1],
        "end": edges[1:]
    }).to_csv(
        OUTPUT / "extra_temporal_bin_edges.csv",
        index=False
    )


# ==========================================
# 12. HÌNH 24 - MA TRẬN ĐỒNG XUẤT HIỆN
# ==========================================

observed = product_df[
    [f"{line}_observed" for line in LINES]
].to_numpy(dtype=np.int64)

co_occurrence = observed.T @ observed

co_df = pd.DataFrame(
    co_occurrence,
    index=LINES,
    columns=LINES
)

co_df.to_csv(
    OUTPUT / "extra_line_co_occurrence.csv"
)

fig, ax = plt.subplots(figsize=(8, 7))

im = ax.imshow(
    co_occurrence / TOTAL * 100,
    cmap="Blues"
)

ax.set_xticks(range(4))
ax.set_yticks(range(4))

ax.set_xticklabels(LINES)
ax.set_yticklabels(LINES)

for i in range(4):

    for j in range(4):

        n = co_occurrence[i, j]

        pct = n / TOTAL * 100

        ax.text(
            j, i,
            f"{n:,}\n{pct:.2f}%",
            ha="center",
            va="center",
            color="white" if pct > 55 else "black"
        )

ax.set_title(
    "Ma trận đồng xuất hiện giữa các dây chuyền"
)

fig.colorbar(
    im,
    label="Tỷ lệ trên toàn bộ sản phẩm (%)"
)

save_figure("24_line_co_occurrence.png")


# ==========================================
# 13. HÌNH 25 - XÁC SUẤT CHUYỂN TIẾP
# ==========================================

probability = transition_df.copy()

probability["transition_probability_pct"] = (
    probability["products"]
    / probability.groupby(
        "from_group"
    )["products"].transform("sum")
    * 100
)

probability.to_csv(
    OUTPUT / "extra_transition_probability.csv",
    index=False
)

if not probability.empty:

    matrix = probability.pivot(
        index="from_group",
        columns="to_group",
        values="transition_probability_pct"
    )

    fig, ax = plt.subplots(figsize=(13, 9))

    im = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy()),
        cmap="Blues",
        aspect="auto",
        vmin=0,
        vmax=100
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_yticks(range(len(matrix.index)))

    ax.set_xticklabels(
        matrix.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(matrix.index)

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            if pd.notna(value):

                ax.text(
                    j, i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=(
                        "white"
                        if value > 55
                        else "black"
                    )
                )

    ax.set_title(
        "Xác suất chuyển tiếp có điều kiện"
    )

    ax.set_xlabel("Nhóm dây chuyền tiếp theo")
    ax.set_ylabel("Nhóm dây chuyền trước đó")

    fig.colorbar(im, label="Xác suất (%)")

    save_figure("25_transition_probability.png")


# ==========================================
# 14. HÌNH 26 - KHOẢNG TIN CẬY TỶ LỆ LỖI
# ==========================================

# Wilson confidence interval 95%

n = line_df["products"].to_numpy(dtype=float)

p = np.divide(
    line_df["defects"].to_numpy(dtype=float),
    n,
    out=np.full(len(n), np.nan),
    where=n > 0
)

z = 1.95996398454

with np.errstate(divide="ignore", invalid="ignore"):

    denominator = 1 + z**2 / n

    center = (
        p + z**2 / (2 * n)
    ) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / n
            + z**2 / (4 * n**2)
        )
        / denominator
    )

lower = np.maximum(0, center - margin)

upper = np.minimum(1, center + margin)

line_df["ci_lower_pct"] = lower * 100

line_df["ci_upper_pct"] = upper * 100

line_df.to_csv(
    OUTPUT / "extra_line_confidence_interval.csv",
    index=False
)

valid = n > 0

if valid.any():

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        line_df.loc[valid, "line"],
        p[valid] * 100,
        yerr=[
            np.maximum(
                0, (p[valid] - lower[valid]) * 100
            ),
            np.maximum(
                0, (upper[valid] - p[valid]) * 100
            )
        ],
        fmt="o",
        color="tomato",
        capsize=7,
        markersize=8
    )

    baseline(ax)

    ax.set_title(
        "Tỷ lệ lỗi và khoảng tin cậy Wilson 95%"
    )

    ax.set_xlabel("Dây chuyền")
    ax.set_ylabel("Tỷ lệ lỗi (%)")

    save_figure("26_line_defect_confidence_interval.png")


# ==========================================
# 15. HÌNH 27 - PARETO TUYẾN SẢN XUẤT
# ==========================================

pareto = route_df[
    route_df["route"] != "NO_DATE"
].sort_values(
    "products",
    ascending=False
).copy()

if not pareto.empty:

    observed_total = pareto["products"].sum()

    pareto["cumulative_pct"] = (
        pareto["products"].cumsum()
        / observed_total * 100
    )

    pareto.to_csv(
        OUTPUT / "extra_route_pareto.csv",
        index=False
    )

    top = pareto.head(15)

    fig, ax1 = plt.subplots(figsize=(15, 7))

    ax1.bar(
        top["route"],
        top["products"],
        color="steelblue"
    )

    ax1.set_ylabel("Số sản phẩm")

    ax1.yaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    ax1.tick_params(
        axis="x",
        labelrotation=45
    )

    ax2 = ax1.twinx()

    ax2.plot(
        top["route"],
        top["cumulative_pct"],
        color="tomato",
        marker="o"
    )

    ax2.axhline(
        80,
        color="gray",
        linestyle="--"
    )

    ax2.set_ylim(0, 105)

    ax2.set_ylabel("Độ bao phủ tích lũy (%)")

    ax1.set_title(
        "Pareto - Độ bao phủ các tuyến sản xuất"
    )

    save_figure("27_route_pareto.png")


# ==========================================
# 16. TỔNG KẾT
# ==========================================

report = [
    "# LINE ANALYSIS EXTRA",
    "",
    f"Tổng sản phẩm: {TOTAL:,}",
    f"Sản phẩm lỗi: {FAIL:,}",
    f"Tỷ lệ lỗi chung: {BASELINE:.4f}%",
    "",
    "## Biểu đồ đã xuất",
    ""
]

report.extend(
    f"- {name}" for name in created
)

report.extend([
    "",
    "## Hạng mục bỏ qua",
    ""
])

report.extend(
    f"- {name}" for name in skipped
)

report.extend([
    "",
    "## Lưu ý phương pháp",
    "",
    "- Không đọc lại dữ liệu gốc.",
    "- Không sửa kết quả phân tích cũ.",
    "- Timestamp sử dụng đơn vị gốc đã ẩn danh.",
    "- Khoảng thời gian quan sát không đồng nghĩa "
    "thời gian gia công thực tế.",
    "- Xác suất chuyển tiếp được tính có điều kiện "
    "trên các chuyển tiếp đi ra đã quan sát.",
    "- Khoảng tin cậy Wilson giả định các sản phẩm "
    "là quan sát Bernoulli độc lập.",
    "- Tỷ lệ lỗi cao không chứng minh quan hệ nhân quả.",
    "- Các dây chuyền không phải nhóm độc lập."
])

(OUTPUT / "extra_analysis_report.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("HOÀN THÀNH LINE ANALYSIS EXTRA")
print(f"Số file biểu đồ đã xuất: {len(created)}")
print(f"Số hạng mục bỏ qua: {len(skipped)}")
print(f"Thư mục kết quả: {FIGURES}")
print("=" * 60)

for item in skipped:
    print(f"[SKIP] {item}")
