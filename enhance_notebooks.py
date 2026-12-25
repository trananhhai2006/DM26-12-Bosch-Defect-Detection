
from pathlib import Path
from datetime import datetime
import shutil
import nbformat as nb

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"

BACKUP = ROOT / "backups" / (
    "before_enhancement_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

shutil.copytree(NOTEBOOKS, BACKUP)

COMMON = '''
from IPython.display import display, Markdown
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 120,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def comment(text):
    display(Markdown("**Nhận xét kết quả:** " + text))

def chart_bar(frame, x, y, title):
    fig, ax = plt.subplots()
    bars = ax.bar(
        frame[x].astype(str),
        frame[y],
        color="#2563eb"
    )
    ax.bar_label(bars, fmt="%.3g", padding=4)
    ax.set_title(title, pad=20)
    ax.set_ylabel(y)
    ax.tick_params(axis="x", rotation=30)
    ax.margins(y=0.15)
    plt.tight_layout()
    plt.show()

def chart_heatmap(frame, title):
    fig, ax = plt.subplots(figsize=(12, 7))
    values = frame.to_numpy(dtype=float)
    im = ax.imshow(values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(frame.columns)),
                  frame.columns, rotation=30)
    ax.set_yticks(range(len(frame.index)), frame.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i,j]):
                ax.text(j, i, f"{values[i,j]:.3g}",
                        ha="center", va="center")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
'''

def enhance(filename, sections):
    path = NOTEBOOKS / filename
    book = nb.read(path, as_version=4)

    # Không thêm trùng nếu chạy lại.
    book.cells = [
        c for c in book.cells
        if c.metadata.get("enhancement") != "v24"
    ]

    def add(cell):
        cell.metadata["enhancement"] = "v24"
        book.cells.append(cell)

    add(nb.v4.new_markdown_cell(
        "# Phân tích chuyên sâu V2.4\n\n"
        "Trực quan hóa kết quả nghiên cứu đã lưu. "
        "Không huấn luyện lại mô hình."
    ))

    add(nb.v4.new_code_cell(COMMON))

    for title, theory, source in sections:
        add(nb.v4.new_markdown_cell(
            "## " + title + "\n\n" + theory
        ))
        compile(source, filename, "exec")
        add(nb.v4.new_code_cell(source.strip()))

    nb.validate(book)
    nb.write(book, path)
    print("ENHANCED:", filename)


# ==================================================
# 01. TỔNG QUAN DỮ LIỆU
# ==================================================

enhance("01_load_data.ipynb", [
    (
        "Phân bố và mức mất cân bằng",
        "Class Imbalance: hiện tượng mất cân bằng "
        "số lượng sản phẩm giữa hai lớp.",
        '''
labels = pd.Series(s["labels"], index=["Đạt","Lỗi"])

fig, ax = plt.subplots()
ax.pie(
    labels.values,
    labels=labels.index,
    autopct="%.3f%%",
    colors=["#2563eb","#ef4444"],
    startangle=90
)
ax.set_title("Phân bố nhãn sản phẩm Bosch")
plt.show()

rate = labels.iloc[1] / labels.sum()

comment(
    f"Tổng số sản phẩm là {labels.sum():,}, "
    f"trong đó có {labels.iloc[1]:,} lỗi. "
    f"Tỷ lệ lỗi chỉ {rate:.3%}. "
    f"Nếu luôn dự đoán đạt, Accuracy vẫn đạt "
    f"{1-rate:.3%} nhưng Recall lớp lỗi bằng 0. "
    "Do đó cần sử dụng Precision, Recall, AP "
    "và hiệu quả kiểm tra Top-k."
)
'''
    ),
    (
        "Phân bố mức thiếu của cảm biến",
        "Missing Rate: tỷ lệ giá trị thiếu trên một cột.",
        '''
columns = pd.read_csv(DATA / "columns.csv")
sensors = columns[
    columns.column.str.fullmatch(r"L\\d+_S\\d+_F\\d+")
]

plt.hist(
    sensors.missing_rate * 100,
    bins=25, color="#2563eb", edgecolor="white"
)
plt.xlabel("Tỷ lệ thiếu (%)")
plt.ylabel("Số cảm biến")
plt.title("Phân bố tỷ lệ thiếu của 968 cảm biến")
plt.show()

comment(
    f"Trung vị tỷ lệ thiếu là "
    f"{sensors.missing_rate.median():.2%}. "
    f"Có {(sensors.missing_rate > .95).sum()} "
    "cảm biến thiếu trên 95% khi mô tả toàn bộ dữ liệu. "
    "Không dùng thống kê toàn bộ này để học bộ lọc. "
    "Bộ lọc chính thức chỉ học trên Train đạt."
)
'''
    )
])


# ==================================================
# 02. EDA
# ==================================================

enhance("01_week1_bosch.ipynb", [
    (
        "Phân bố dữ liệu sau chia tập",
        "So sánh số lượng và tỷ lệ lỗi giữa các tập.",
        '''
a = pd.read_parquet(
    DATA / "assignments.parquet",
    columns=["assignment","Response"]
)

counts = pd.crosstab(a.assignment, a.Response)
counts = counts.reindex([0,1,2,3])
counts.index = [
    "Train","Validation","Test","Train excluded"
]

counts.plot.bar(
    logy=True,
    color=["#2563eb","#ef4444"]
)
plt.ylabel("Số sản phẩm - log scale")
plt.title("Phân bố nhãn theo tập dữ liệu")
plt.xticks(rotation=20)
plt.show()

rates = counts[1] / counts.sum(axis=1)

display(rates.rename("Tỷ lệ lỗi").to_frame())

comment(
    f"Train có tỷ lệ lỗi {rates.iloc[0]:.3%}, "
    f"Validation {rates.iloc[1]:.3%} và "
    f"Test {rates.iloc[2]:.3%}. "
    "Tỷ lệ Train tăng do giảm mẫu hàng đạt, "
    "không phải chất lượng nhà máy suy giảm."
)
'''
    ),
    (
        "Boxplot tỷ lệ thiếu",
        "Boxplot: biểu đồ hộp thể hiện trung vị, "
        "tứ phân vị và độ phân tán.",
        '''
c = pd.read_csv(DATA / "columns.csv")
c = c[c.column.str.fullmatch(r"L\\d+_S\\d+_F\\d+")]
c = c.copy()
c["line"] = c.column.str.split("_").str[0]

c.boxplot(column="missing_rate", by="line")
plt.suptitle("")
plt.title("Tỷ lệ thiếu theo dây chuyền")
plt.ylabel("Missing Rate")
plt.show()

display(c.groupby("line").missing_rate.describe())

comment(
    "Các dây chuyền có cấu trúc ghi đo khác nhau. "
    "Mức thiếu cao có thể liên quan đến tuyến sản xuất, "
    "không nhất thiết là lỗi thiết bị."
)
'''
    )
])


# ==================================================
# 03. PREPROCESSING
# ==================================================

enhance("02_preprocessing.ipynb", [
    (
        "Cấu trúc đặc trưng F1",
        "Phân biệt phép đo gốc, phép đo giữ lại "
        "và đặc trưng được tạo.",
        '''
frame = pd.DataFrame({
    "Nhóm": ["Gốc","Giữ lại","Loại bỏ","Route","F1"],
    "Số cột": [968,476,492,60,536]
})

display(frame)
chart_bar(frame, "Nhóm", "Số cột",
          "Cấu trúc đầu vào sau tiền xử lý")

comment(
    f"Giữ {476/968:.2%} cảm biến gốc. "
    f"Loại {492/968:.2%} cảm biến theo bộ lọc. "
    "F1 gồm 476 phép đo và 60 biến tuyến. "
    "Giảm chiều giúp tiết kiệm RAM nhưng có nguy cơ "
    "mất tín hiệu của cảm biến hiếm."
)
'''
    )
])


# ==================================================
# 04. FEATURE ENGINEERING
# ==================================================

enhance("03_feature_engineering.ipynb", [
    (
        "So sánh dung lượng đặc trưng",
        "Mỗi phần tử float32 chiếm 4 byte.",
        '''
f = pd.DataFrame({
    "Configuration": ["F1","F2","F3","F4","F5","F6"],
    "Features": [536,603,968,1028,1095,127]
})

f["Train MiB"] = f.Features * 74739 * 4 / 2**20
f["Validation MiB"] = f.Features * 236749 * 4 / 2**20

display(f)

f.set_index("Configuration")[
    ["Train MiB","Validation MiB"]
].plot.bar()

plt.title("Dung lượng ma trận float32")
plt.ylabel("MiB")
plt.xticks(rotation=0)
plt.show()

comment(
    "F5 có số chiều lớn nhất, F6 nhỏ nhất. "
    "Dung lượng trên chỉ tính các phần tử ma trận, "
    "không phải toàn bộ RAM của tiến trình. "
    "Cấu hình tối ưu phải được chọn theo Validation."
)
'''
    )
])


# ==================================================
# 05-07. BASELINE, IF, LOF
# ==================================================

for filename, model in [
    ("04_baseline.ipynb", "Random"),
    ("05_isolation_forest.ipynb", "IF"),
    ("06_lof.ipynb", "LOF")
]:
    enhance(filename, [
        (
            "Hiệu quả theo ngân sách kiểm tra",
            "So sánh số lỗi tìm được với kỳ vọng ngẫu nhiên.",
            f'''
b = read("final/budgets")
b = b[b.model == {model!r}].sort_values("budget")

display(b)

b.set_index("budget")[
    ["hits","expected_hits"]
].plot.bar(color=["#2563eb","#94a3b8"])

plt.title("Hiệu quả kiểm tra - {model}")
plt.ylabel("Số lỗi")
plt.xlabel("Ngân sách (%)")
plt.show()

r = b[np.isclose(b.budget, 1)].iloc[0]

comment(
    f"Ở ngân sách 1%, mô hình kiểm {{int(r.k):,}} "
    f"sản phẩm và tìm được {{int(r.hits)}} lỗi. "
    f"Precision đạt {{r.precision:.2%}}, "
    f"Recall đạt {{r.recall:.2%}}, "
    f"Lift đạt {{r.lift:.3f}}. "
    "Lift lớn hơn 1 thể hiện hiệu quả cao hơn "
    "kỳ vọng kiểm tra ngẫu nhiên."
)
'''
        )
    ])


# ==================================================
# 08. EVALUATION
# ==================================================

enhance("07_evaluation.ipynb", [
    (
        "So sánh toàn bộ chỉ số",
        "Đánh giá đa tiêu chí thay vì chỉ dùng Accuracy.",
        '''
b = final_budget()

for metric in [
    "precision","recall","mcc",
    "ap","pr_auc","roc_auc","lift"
]:
    chart_bar(
        b.sort_values(metric, ascending=False),
        "model", metric,
        f"So sánh {metric} tại ngân sách 1%"
    )

    best = b.loc[b[metric].idxmax()]

    comment(
        f"Trên Test, {best.model} có {metric} "
        f"cao nhất, đạt {best[metric]:.4f}. "
        "Kết quả này dùng để báo cáo, "
        "không thay đổi Champion đã khóa."
    )
'''
    ),
    (
        "ROC Curve và Precision-Recall Curve",
        "ROC đo khả năng phân biệt hai lớp. "
        "PR tập trung vào hiệu quả phát hiện lớp lỗi.",
        '''
from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score
)

scores = pd.read_parquet(STUDY / "final/scores.parquet")
y = scores.Response.to_numpy()

models = [
    "Random","IF","LOF","RF",
    "LightGBM","XGBoost",
    "LightGBM_L10","XGBoost_L50"
]

fig, ax = plt.subplots(figsize=(11,7))

for model in models:
    fpr, tpr, _ = roc_curve(y, scores[model])
    auc = roc_auc_score(y, scores[model])
    ax.plot(fpr,tpr,label=f"{model}: {auc:.3f}")

ax.plot([0,1],[0,1],"--",color="gray")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve - Final Test")
ax.legend()
plt.show()

fig, ax = plt.subplots(figsize=(11,7))

for model in models:
    p,r,_ = precision_recall_curve(y,scores[model])
    ap = average_precision_score(y,scores[model])
    ax.plot(r,p,label=f"{model}: AP={ap:.3f}")

ax.axhline(y.mean(),linestyle="--",color="gray")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve - Final Test")
ax.legend()
plt.show()

comment(
    "PR Curve đặc biệt quan trọng vì tỷ lệ lỗi rất thấp. "
    "Đường tham chiếu PR bằng tỷ lệ lỗi nền. "
    "AP và PR-AUC hình thang không hoàn toàn giống nhau. "
    "XGBoost được giữ nguyên là Champion."
)
'''
    )
])


# ==================================================
# 09. RANDOM FOREST
# ==================================================

enhance("08_random_forest.ipynb", [
    (
        "Phân bố điểm dự đoán RF",
        "So sánh điểm xếp hạng của hai lớp thực tế.",
        '''
a = pd.read_parquet(
    STUDY / "final/scores.parquet",
    columns=["Response","RF"]
)

for label,name in [(0,"Đạt"),(1,"Lỗi")]:
    plt.hist(
        a.loc[a.Response == label,"RF"],
        bins=40,density=True,
        alpha=.5,label=name
    )

plt.legend()
plt.title("Phân bố điểm Random Forest")
plt.xlabel("Score")
plt.ylabel("Mật độ")
plt.show()

display(a.groupby("Response").RF.describe())

comment(
    "Hai phân bố chồng lấn thể hiện khó khăn "
    "khi phân biệt hàng đạt và lỗi. "
    "Điểm RF không mặc nhiên là xác suất lỗi "
    "đã hiệu chuẩn theo tỷ lệ thực tế."
)
'''
    )
])


# ==================================================
# 10. LABEL BUDGET
# ==================================================

enhance("09_label_budget.ipynb", [
    (
        "Hiệu quả giữ lại và tiết kiệm nhãn",
        "Đo hiệu quả mô hình khi giảm số nhãn lỗi.",
        '''
from src.label_sensitivity import (
    analyze_label_efficiency_v24
)

a = analyze_label_efficiency_v24()

for metric in [
    "retained_effectiveness_percent",
    "defect_labels_saved_percent",
    "hits_per_100_extra_labels",
    "ap"
]:
    p = a.pivot(
        index="label_percent",
        columns="model",
        values=metric
    )

    display(p)
    p.plot(marker="o")
    plt.title(metric)
    plt.xlabel("Phần trăm nhãn lỗi")
    plt.show()

comment(
    "LightGBM giữ được hiệu quả cao ngay cả "
    "khi chỉ dùng 10% nhãn lỗi Train. "
    "Kết quả chưa chứng minh tính ổn định nhiều seed. "
    "Các siêu tham số được chọn từ thí nghiệm "
    "đầy đủ nhãn nên đây là phân tích có điều kiện."
)
'''
    )
])


# ==================================================
# 11. CASE ANALYSIS
# ==================================================

enhance("10_cases.ipynb", [
    (
        "Confusion Matrix của Champion",
        "Ma trận nhầm lẫn tại ngân sách 1% trên Test.",
        '''
r = final_budget("XGBoost").iloc[0]

tp = int(r.hits)
fp = int(r.false_checks)
fn = int(r.missed)
tn = 236750 - tp - fp - fn

cm = pd.DataFrame(
    [[tn,fp],[fn,tp]],
    index=["Thực tế đạt","Thực tế lỗi"],
    columns=["Không gọi kiểm","Gọi kiểm"]
)

display(cm)
chart_heatmap(cm, "Confusion Matrix - XGBoost")

comment(
    f"Phát hiện đúng {tp} lỗi, bỏ sót {fn} lỗi, "
    f"gọi kiểm nhầm {fp} hàng đạt. "
    f"Recall là {tp/(tp+fn):.2%}. "
    "Mô hình hỗ trợ ưu tiên kiểm tra, "
    "chưa thể thay thế toàn bộ hệ thống kiểm định."
)
'''
    )
])


# ==================================================
# 12. ASSOCIATION RULES
# ==================================================

enhance("11_rules.ipynb", [
    (
        "Phân bố Lift của các luật",
        "Lift đo mức liên hệ so với tỷ lệ lỗi nền.",
        '''
a = read("mining/rules")

plt.hist(
    a.val_lift,bins=10,
    color="#2563eb",edgecolor="white"
)
plt.axvline(1,color="red",linestyle="--")
plt.xlabel("Validation Lift")
plt.ylabel("Số luật")
plt.title("Phân bố Lift trên Validation")
plt.show()

display(a.sort_values("val_lift",ascending=False))

comment(
    f"Có {(a.val_lift > 1).sum()}/{len(a)} luật "
    "có liên hệ dương trên Validation. "
    f"Lift lớn nhất đạt {a.val_lift.max():.3f}. "
    "Luật có Lift cao là ứng viên rà soát, "
    "không chứng minh trạm gây lỗi."
)
'''
    )
])


# ==================================================
# 13. BOOSTING
# ==================================================

enhance("12_lightgbm.ipynb", [
    (
        "So sánh LightGBM và XGBoost",
        "So sánh hai mô hình Boosting đã khóa.",
        '''
a = final_budget().query(
    "model in ['LightGBM','XGBoost']"
)

for metric in [
    "hits","precision","recall","ap",
    "roc_auc","fit_s","infer_s"
]:
    chart_bar(a,"model",metric,
              f"LightGBM và XGBoost - {metric}")

comment(
    "LightGBM phát hiện nhiều hơn XGBoost 4 lỗi "
    "ở ngân sách 1% trên Test. "
    "XGBoost có AP cao hơn và vẫn là Champion "
    "được chọn trước khi mở Test. "
    "Thời gian huấn luyện và suy luận cần được "
    "diễn giải theo phần cứng và cấu hình thực nghiệm."
)
'''
    )
])


# ==================================================
# 14. FEATURE ABLATION
# ==================================================

enhance("13_feature_ablation.ipynb", [
    (
        "Heatmap kết quả Screening",
        "So sánh số lỗi phát hiện trên Validation "
        "giữa các cấu hình F1-F6.",
        '''
screening = pd.DataFrame({
    "F1":[24,23,275,83,129],
    "F2":[16,28,264,82,107],
    "F3":[np.nan,np.nan,np.nan,286,273],
    "F4":[np.nan,np.nan,np.nan,85,142],
    "F5":[np.nan,np.nan,np.nan,83,145],
    "F6":[16,49,204,79,75]
},index=["IF","LOF","RF","LightGBM","XGBoost"])

display(screening)
chart_heatmap(screening,"Screening - Validation Hits")

comment(
    "Bảng tổng hợp 21 lượt Screening đã nghiệm thu. "
    "Ô NaN là cấu hình không được thực nghiệm, "
    "không phải số lỗi bằng 0. "
    "F3 giữ cảm biến gốc và NaN, phù hợp với "
    "khả năng xử lý thiếu của Boosting. "
    "Bảng này dùng số liệu Screening đã xác nhận."
)
'''
    )
])


# ==================================================
# 15. DATA INTEGRITY
# ==================================================

enhance("14_data_integrity.ipynb", [
    (
        "Kiểm tra bảo toàn sản phẩm",
        "Phân biệt sản phẩm giữ lại và loại khỏi Train.",
        '''
a = pd.read_parquet(
    DATA / "assignments.parquet",
    columns=["assignment","Response"]
)

frame = pd.DataFrame({
    "Tập": [
        "Train","Validation",
        "Test","Train excluded"
    ],
    "Sản phẩm": [
        int((a.assignment == i).sum())
        for i in range(4)
    ]
})

display(frame)
chart_bar(frame,"Tập","Sản phẩm",
          "Bảo toàn dữ liệu qua phép chia")

assert frame["Sản phẩm"].sum() == len(a)

comment(
    f"Manifest bảo toàn {len(a):,} sản phẩm. "
    "Train excluded là hàng đạt không được lấy "
    "vào tập huấn luyện. "
    "Fingerprint giúp hạn chế hồ sơ cảm biến "
    "giống nhau xuất hiện ở nhiều tập. "
    "Không đồng nghĩa đã loại bỏ mọi dạng rò rỉ."
)
'''
    )
])

print("=" * 60)
print("ENHANCEMENT: 15/15")
print("BACKUP:", BACKUP)
print("No model retrained.")
print("No research results overwritten.")
print("=" * 60)
