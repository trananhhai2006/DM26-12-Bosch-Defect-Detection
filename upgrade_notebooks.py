
from pathlib import Path
from datetime import datetime
import shutil
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"

BACKUP = (
    ROOT / "backups" /
    ("notebooks_before_v24_" +
     datetime.now().strftime("%Y%m%d_%H%M%S"))
)

STAGING = ROOT / "backups/notebooks_v24_staging"

COMMON = '''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display, Markdown

ROOT = next(
    p for p in (Path.cwd(), *Path.cwd().parents)
    if (p / "src/week1.py").is_file()
)

sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/processed/week1_v2"
STUDY = ROOT / "results/study_v2"

pd.set_option("display.max_columns", 30)

def read(name):
    return pd.read_csv(STUDY / (name + ".csv"))

def report(name):
    return json.loads(
        (STUDY / name).read_text(encoding="utf-8")
    )

def show(frame, title):
    display(Markdown("### " + title))
    display(frame)

def final_budget(model=None):
    a = read("final/budgets")
    a = a[np.isclose(a.budget, 1.0)]
    if model is not None:
        a = a[a.model == model]
    return a.sort_values("hits", ascending=False)

def plot_bar(frame, x, y, title):
    ax = frame.plot.bar(
        x=x, y=y,
        figsize=(11, 5),
        legend=False,
        color="#247580",
        rot=30
    )
    ax.set_title(title)
    ax.set_ylabel(y)
    plt.tight_layout()
    plt.show()

print("Bosch V2.4")
print("Project:", ROOT)
print("Mode: Read-only")
'''

GENERAL = """
## Quy ước nghiên cứu V2.4

- Id: mã định danh sản phẩm.
- Response = 0: sản phẩm đạt.
- Response = 1: sản phẩm lỗi.
- Train: tập huấn luyện.
- Validation: tập xác thực và lựa chọn mô hình.
- Test: tập kiểm tra cuối cùng.
- StratifiedGroupKFold: chia phân tầng theo nhóm
  dấu vân tay cảm biến.
- Undersampling: giảm mẫu lớp đa số,
  chỉ áp dụng trên Train.
- Seed: 42.
- Ngân sách kiểm tra chính: 1%.

Notebook sử dụng kết quả đã lưu.
Không huấn luyện lại, không lựa chọn lại Champion
dựa trên Test.
"""

def md(text):
    return nbf.v4.new_markdown_cell(text.strip())

def code(text):
    return nbf.v4.new_code_cell(text.strip())

def section(title, theory, source, comment):
    return [
        md("## " + title + "\n\n" + theory),
        code(source),
        md("### Nhận xét\n\n" + comment)
    ]

def create(name, title, objective, sections, questions):
    cells = [
        md("# " + title +
           "\n\n**Phiên bản nghiên cứu: V2.4**"),
        md("## Mục tiêu\n\n" + objective),
        md(GENERAL),
        code(COMMON)
    ]

    for item in sections:
        cells.extend(section(*item))

    cells.append(
        md("## Câu hỏi vấn đáp\n\n" + questions)
    )

    nb = nbf.v4.new_notebook(cells=cells)

    nb.metadata["kernelspec"] = {
        "display_name": "Python (dm12)",
        "language": "python",
        "name": "python3"
    }

    nbf.validate(nb)
    nbf.write(nb, STAGING / name)
    print("CREATED:", name)


def main():
    if not NOTEBOOKS.is_dir():
        raise FileNotFoundError(NOTEBOOKS)

    STAGING.mkdir(parents=True, exist_ok=False)

    # 01 - LOAD DATA
    create(
        "01_load_data.ipynb",
        "Tổng quan dữ liệu Bosch",
        "Xác định đơn vị phân tích, lược đồ và độ hiếm lỗi.",
        [
            (
                "Đọc dữ liệu gốc",
                "Chỉ đọc năm dòng để kiểm tra cấu trúc.",
                '''
raw = ROOT / "data/raw/train_numeric.csv"
preview = pd.read_csv(raw, nrows=5)
show(preview, "Dữ liệu xem trước")
print("Số cột:", preview.shape[1])
print("Dung lượng GiB:", raw.stat().st_size / 2**30)
''',
                "Mỗi dòng là một sản phẩm. "
                "Không suy ra tỷ lệ lỗi từ năm dòng xem trước."
            ),
            (
                "Phân bố nhãn",
                "Imbalance Ratio là tỷ số giữa lớp đạt và lỗi.",
                '''
s = json.loads(
    (DATA / "summary.json").read_text(encoding="utf-8")
)
display(s)

labels = pd.Series(
    s["labels"], index=["Đạt", "Lỗi"]
)
display(labels)
print("Tỷ lệ lỗi:", labels.iloc[1] / labels.sum())
print("Imbalance Ratio:", labels.iloc[0] / labels.iloc[1])

labels.plot.bar(logy=True, rot=0)
plt.ylabel("Số sản phẩm - log scale")
plt.show()
''',
                "Accuracy không phù hợp làm chỉ số chính "
                "vì lỗi là lớp rất hiếm."
            )
        ],
        """
1. Vì sao bỏ Id khỏi đầu vào? — Id dùng truy vết.
2. Vì sao đọc theo khối? — Giảm RAM.
3. Vì sao không dùng Accuracy riêng lẻ?
   — Có thể bỏ sót mọi lỗi mà Accuracy vẫn cao.
"""
    )

    # 02 - EDA
    create(
        "01_week1_bosch.ipynb",
        "Khám phá dữ liệu và phân bố sản xuất",
        "Phân tích lớp hiếm, độ phủ trạm và cảm biến.",
        [
            (
                "Phân bố các tập",
                "Chia theo nhóm trước khi giảm mẫu Train.",
                '''
a = pd.read_parquet(
    DATA / "assignments.parquet",
    columns=["assignment", "Response"]
)
a["split"] = a.assignment.map({
    0:"Train", 1:"Validation",
    2:"Test", 3:"Train excluded"
})
counts = pd.crosstab(a.split, a.Response)
counts["total"] = counts.sum(axis=1)
counts["defect_rate"] = counts[1] / counts.total
display(counts)
''',
                "Validation và Test giữ phân bố tự nhiên. "
                "Train có tỷ lệ lỗi cao hơn do Undersampling."
            ),
            (
                "Thống kê cảm biến",
                "Khảo sát đặc trưng theo lớp.",
                '''
display(read("mining/sensor_statistics_by_class"))
display(read("mining/descriptive").head(20))
''',
                "Không tự động xóa ngoại lệ vì chúng "
                "có thể mang thông tin về lỗi."
            ),
            (
                "Thống kê trạm",
                "Độ phủ trạm không đồng nghĩa với nguyên nhân lỗi.",
                '''
display(read("mining/train_station_statistics"))
display(read("mining/validation_station_statistics"))
''',
                "Cần xem mẫu số và số lỗi khi so sánh các trạm."
            ),
            (
                "Tương quan Pearson",
                "Pearson đo mức liên hệ tuyến tính.",
                '''
corr = pd.read_csv(
    STUDY / "mining/correlation.csv", index_col=0
)
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
fig.colorbar(im)
ax.set_xticks(range(len(corr)), corr.columns,
              rotation=90)
ax.set_yticks(range(len(corr)), corr.index)
plt.tight_layout()
plt.show()
''',
                "Tương quan cao không chứng minh quan hệ nhân quả."
            )
        ],
        """
1. EDA là gì? — Exploratory Data Analysis,
   phân tích khám phá dữ liệu.
2. Tại sao chia trước khi lấy mẫu?
   — Giữ tập đánh giá tự nhiên.
3. Có nên xóa mọi ngoại lệ? — Không.
"""
    )

    # 03 - PREPROCESSING
    create(
        "02_preprocessing.ipynb",
        "Tiền xử lý dữ liệu",
        "Kiểm tra bộ xử lý học từ sản phẩm đạt của Train.",
        [
            (
                "Bộ xử lý đã khóa",
                "Median là trung vị, ít nhạy với cực trị.",
                '''
from src.preprocessing import load_processor_v24
p = load_processor_v24()

display(report("prepare/prepare_summary.json"))
print("Raw sensors:", len(p.sensors))
print("Normal reference rows:", p.baseline.rows)
print("Route patterns:", len(p.baseline.patterns))
''',
                "Bộ xử lý không học thống kê từ Validation "
                "hoặc Test."
            ),
            (
                "Kiểm tra trước và sau xử lý",
                "So sánh các thống kê tiền xử lý đã lưu.",
                '''
display(read("prepare/before"))
display(read("prepare/after"))
display(read("prepare/schema"))
''',
                "F1 sử dụng 476 phép đo giữ lại và "
                "60 biến tuyến, tổng cộng 536 đặc trưng."
            )
        ],
        """
1. Vì sao dùng Median thay Mean?
   — Ít bị ảnh hưởng bởi cực trị.
2. Vì sao học trên Train đạt?
   — Tạo mẫu tham chiếu cho trạng thái bình thường.
3. Có điền toàn bộ F3 bằng Median không?
   — Không, F3 giữ NaN gốc.
"""
    )

    # 04 - FEATURE ENGINEERING
    create(
        "03_feature_engineering.ipynb",
        "Kỹ thuật xây dựng đặc trưng F1-F6",
        "So sánh sáu cách biểu diễn sản phẩm.",
        [
            (
                "Sáu cấu hình đặc trưng",
                "Feature Engineering tạo thông tin "
                "tuyến, độ thiếu và ngoại lệ.",
                '''
a = pd.DataFrame({
    "configuration": ["F1","F2","F3","F4","F5","F6"],
    "features": [536,603,968,1028,1095,127],
    "description": [
        "Median + Route",
        "F1 + Extended",
        "Raw sensors",
        "Raw + Route",
        "Raw + Route + Extended",
        "Route + Extended"
    ]
})
display(a)
plot_bar(a, "configuration", "features",
         "Số đặc trưng theo cấu hình")
display(report(
    "feature_sets/multi_feature_summary.json"
))
''',
                "Nhiều đặc trưng hơn chưa chắc tốt hơn. "
                "Cấu hình được chọn bằng Validation."
            ),
            (
                "IQR và tham chiếu bền vững",
                "IQR = Q3 - Q1. Hàng rào Tukey dùng "
                "Q1 - 1.5 IQR và Q3 + 1.5 IQR.",
                '''
display(read("feature_sets/robust_reference").head(20))
display(read("feature_sets/feature_matrix_audit"))
''',
                "Đặc trưng ngoại lệ mô tả độ lệch "
                "so với sản phẩm đạt."
            )
        ],
        """
1. Route Feature là gì? — Đặc trưng dấu vết tuyến.
2. IQR là gì? — Khoảng tứ phân vị.
3. F3 có bao nhiêu biến? — 968.
4. F6 có bao nhiêu biến? — 127.
"""
    )

    # 05 - BASELINE
    create(
        "04_baseline.ipynb",
        "Random Baseline",
        "Xây dựng chuẩn so sánh ngẫu nhiên.",
        [
            (
                "Kết quả xếp hạng ngẫu nhiên",
                "Số lỗi kỳ vọng khi kiểm k sản phẩm "
                "là k nhân tỷ lệ lỗi nền.",
                '''
a = read("final/budgets")
a = a[a.model == "Random"]
display(a)
plot_bar(a, "budget", "hits",
         "Random Baseline")
''',
                "Random là mốc so sánh, không học đặc trưng."
            )
        ],
        """
1. Baseline là gì? — Phương pháp tham chiếu.
2. Random có học mô hình không? — Không.
3. Tại sao cần Seed? — Để tái lập kết quả.
"""
    )

    # 06 - IF
    create(
        "05_isolation_forest.ipynb",
        "Isolation Forest",
        "Phát hiện sản phẩm bất thường bằng rừng cô lập.",
        [
            (
                "Kết quả IF",
                "Mẫu bất thường thường cần ít lần "
                "phân chia hơn để được cô lập.",
                '''
a = read("final/budgets")
display(a[a.model == "IF"])
display(final_budget().query(
    "model in ['IF','Random']"
))
''',
                "IF học từ mẫu đạt. Kết quả thấp hơn "
                "Random ở ngân sách chính trên Test."
            )
        ],
        """
1. IF là gì? — Rừng cô lập.
2. IF dựa vào đâu? — Độ dễ cô lập mẫu.
3. Bất thường có chắc chắn là lỗi? — Không.
"""
    )

    # 07 - LOF
    create(
        "06_lof.ipynb",
        "Local Outlier Factor",
        "Phát hiện ngoại lệ theo mật độ lân cận.",
        [
            (
                "Kết quả LOF",
                "LOF so mật độ cục bộ của một mẫu "
                "với các mẫu lân cận.",
                '''
a = read("final/budgets")
display(a[a.model == "LOF"])
display(final_budget().query(
    "model in ['LOF','IF','Random']"
))
''',
                "LOF phát hiện nhiều lỗi hơn IF "
                "trong thực nghiệm Test hiện tại."
            )
        ],
        """
1. LOF là gì? — Hệ số ngoại lệ cục bộ.
2. LOF dựa trên gì? — Mật độ lân cận.
3. Vì sao chuẩn hóa? — Giảm ảnh hưởng khác thang đo.
"""
    )

    # 08 - EVALUATION
    create(
        "07_evaluation.ipynb",
        "Đánh giá mô hình V2.4",
        "So sánh tám phương pháp trên Final Test.",
        [
            (
                "Ngân sách kiểm tra 1%",
                "Precision = TP/(TP+FP). "
                "Recall = TP/(TP+FN).",
                '''
a = final_budget()
display(a)
plot_bar(a, "model", "hits",
         "Số lỗi phát hiện tại ngân sách 1%")
''',
                "LightGBM phát hiện nhiều lỗi nhất trên Test. "
                "XGBoost vẫn là Champion đã chọn trên Validation."
            ),
            (
                "Average Precision",
                "AP tổng hợp chất lượng xếp hạng "
                "theo đường Precision-Recall.",
                '''
plot_bar(a, "model", "ap",
         "Average Precision trên Test")
display(report("final/final_summary.json"))
''',
                "Không chọn lại mô hình sau khi xem Test."
            ),
            (
                "So sánh các ngân sách",
                "Ngân sách lớn hơn cho phép kiểm nhiều sản phẩm.",
                '''
b = read("final/budgets")
p = b.pivot(index="budget", columns="model", values="hits")
display(p)
p.plot(marker="o", figsize=(11,6))
plt.ylabel("Số lỗi phát hiện")
plt.show()
''',
                "Cần cân đối khả năng phát hiện lỗi "
                "với chi phí kiểm tra."
            )
        ],
        """
1. Precision là gì? — Tỷ lệ lỗi trong nhóm gọi kiểm.
2. Recall là gì? — Tỷ lệ lỗi thực được phát hiện.
3. Champion là mô hình nào? — XGBoost.
4. Vì sao không chọn lại bằng Test?
   — Tránh thiên lệch lựa chọn.
"""
    )

    # 09 - RF
    create(
        "08_random_forest.ipynb",
        "Random Forest",
        "Đánh giá mô hình rừng ngẫu nhiên.",
        [
            (
                "Kết quả RF",
                "Random Forest tổng hợp nhiều cây quyết định.",
                '''
display(final_budget("RF"))
''',
                "RF sử dụng F1 và toàn bộ nhãn lỗi "
                "thuộc Train trong bản khóa đầy đủ."
            ),
            (
                "Feature Importance",
                "Mức giảm độ hỗn tạp của các cây.",
                '''
a = read("mining/RF_feature_importance")
display(a.head(20))
plot_bar(a.head(10), "feature", "importance",
         "Top 10 đặc trưng Random Forest")
''',
                "Importance không chứng minh "
                "đặc trưng trực tiếp gây lỗi."
            )
        ],
        """
1. RF là gì? — Rừng ngẫu nhiên.
2. RF học có giám sát không? — Có.
3. Vì sao dùng nhiều cây? — Giảm phương sai dự đoán.
"""
    )

    # 10 - LABEL BUDGET
    create(
        "09_label_budget.ipynb",
        "Phân tích ngân sách nhãn lỗi",
        "Đánh giá hiệu quả khi giảm số nhãn lỗi Train.",
        [
            (
                "Hiệu quả sử dụng nhãn",
                "So sánh 10%, 25%, 50% và 100% nhãn lỗi.",
                '''
from src.label_sensitivity import (
    analyze_label_efficiency_v24
)

a = analyze_label_efficiency_v24()
display(a)

p = a.pivot(
    index="label_percent",
    columns="model",
    values="hits"
)
p.plot(marker="o", figsize=(9,5))
plt.ylabel("Lỗi phát hiện trên Validation")
plt.xlabel("Phần trăm nhãn lỗi")
plt.show()
''',
                "Các mô hình giữ toàn bộ nhãn đạt. "
                "Chỉ giảm nhãn lỗi; thí nghiệm dùng seed 42 "
                "và tham số đã chọn từ dữ liệu đầy đủ."
            )
        ],
        """
1. Label Budget là gì? — Ngân sách nhãn.
2. Có giảm nhãn đạt không? — Không trong bước này.
3. Đã kiểm chứng nhiều seed chưa? — Chưa.
"""
    )

    # 11 - CASES
    create(
        "10_cases.ipynb",
        "Phân tích trường hợp dự đoán",
        "Giải thích TP, FP, FN và TN.",
        [
            (
                "Confusion Matrix trên Validation",
                "TP: phát hiện đúng lỗi. FP: gọi kiểm nhầm. "
                "FN: bỏ sót lỗi. TN: đúng hàng đạt.",
                '''
a = read("mining/error_summary")
display(a)
display(read("mining/validation_cases"))
''',
                "Các hồ sơ phân tích được lấy từ Validation, "
                "không phải hồ sơ Test."
            )
        ],
        """
1. FN là gì? — Lỗi bị bỏ sót.
2. FP là gì? — Sản phẩm đạt bị gọi kiểm.
3. Có nên chỉ phân tích TP không?
   — Không, cần xem cả lỗi mô hình.
"""
    )

    # 12 - RULES
    create(
        "11_rules.ipynb",
        "Khai phá luật kết hợp phân lớp",
        "So sánh Apriori và FP-Growth.",
        [
            (
                "Đối chiếu hai thuật toán",
                "Support = P(A và B). "
                "Confidence = P(B|A). "
                "Lift = Confidence/P(B).",
                '''
display(report("mining/association_audit.json"))
display(read("mining/association_comparison"))
display(read("mining/filtered_rules").head(20))
''',
                "Hai thuật toán tạo cùng 2.736 itemsets "
                "trong phạm vi thiết lập hiện tại."
            ),
            (
                "Kiểm chứng trên Validation",
                "Lift lớn hơn 1 biểu thị liên hệ dương.",
                '''
a = read("mining/rules")
display(a)
plot_bar(
    a.sort_values("val_lift", ascending=False),
    "stations", "val_lift",
    "Lift trên Validation"
)
print("Positive associations:",
      a.positive_association.sum(), "/", len(a))
''',
                "Confidence Train chịu ảnh hưởng Undersampling. "
                "Luật kết hợp không chứng minh nhân quả."
            )
        ],
        """
1. Apriori là gì? — Khai phá tập phổ biến.
2. FP-Growth là gì? — Khai phá bằng cây FP.
3. Lift lớn hơn 1 nghĩa là gì? — Liên hệ dương.
4. Luật có chứng minh nguyên nhân lỗi không? — Không.
"""
    )

    # 13 - BOOSTING
    create(
        "12_lightgbm.ipynb",
        "LightGBM, XGBoost và SHAP",
        "So sánh Gradient Boosting và giải thích mô hình.",
        [
            (
                "Kết quả Boosting",
                "Boosting xây dựng các cây tuần tự "
                "để cải thiện dự đoán.",
                '''
display(final_budget().query(
    "model in ['LightGBM','XGBoost']"
))
''',
                "XGBoost được chọn trên Validation. "
                "LightGBM có số lỗi phát hiện cao hơn "
                "trên Test tại ngân sách 1%."
            ),
            (
                "SHAP",
                "SHAP phân rã đầu ra mô hình thành "
                "đóng góp của từng đặc trưng.",
                '''
display(report("mining/XGBoost_shap_summary.json"))
display(read("mining/XGBoost_shap_importance").head(20))

values = np.load(
    STUDY / "mining/XGBoost_shap_values.npy",
    allow_pickle=False
)
sample = read("mining/XGBoost_shap_sample")
margin = values.sum(axis=1) + sample.bias.to_numpy()

print("SHAP shape:", values.shape)
print("Additivity:",
      np.allclose(margin, sample.margin,
                  rtol=1e-4, atol=1e-4))
''',
                "SHAP được tính trên Raw Margin. "
                "Mẫu 1.024 sản phẩm chỉ chứa ba sản phẩm lỗi, "
                "nên chưa đủ phân tích riêng lớp lỗi."
            )
        ],
        """
1. Boosting là gì? — Học tuần tự các mô hình yếu.
2. SHAP là gì? — Phương pháp giải thích đóng góp biến.
3. SHAP có chứng minh nhân quả không? — Không.
"""
    )

    # 14 - ABLATION
    create(
        "13_feature_ablation.ipynb",
        "So sánh đặc trưng và tối ưu mô hình",
        "Tổng hợp Screening và Hyperparameter Tuning.",
        [
            (
                "Model Screening",
                "Screening sàng lọc các cấu hình mô hình.",
                '''
display(report(
    "model_screening/screening_summary.json"
))
display(report(
    "feature_sets/multi_feature_summary.json"
))
''',
                "Có 21 thực nghiệm Screening trên Validation."
            ),
            (
                "Hyperparameter Tuning",
                "Tuning là tối ưu siêu tham số.",
                '''
display(report(
    "model_tuning/tuning_summary.json"
))
display(read("model_tuning/before_after_tuning"))
''',
                "Có 64 thực nghiệm Tuning. "
                "Không dùng Test để lựa chọn tham số."
            ),
            (
                "Mô hình đã khóa",
                "Model Lock bảo toàn mô hình được chọn.",
                '''
lock = report("model_lock/lock.json")
display(pd.DataFrame(lock["selected"]).T)
print("Champion:", lock["champion"])
''',
                "XGBoost F3 là Champion được chọn "
                "trước Final Test."
            )
        ],
        """
1. Ablation là gì? — So sánh khi thay đổi nhóm biến.
2. Tuning là gì? — Tối ưu siêu tham số.
3. Dùng tập nào để chọn mô hình? — Validation.
"""
    )

    # 15 - INTEGRITY
    create(
        "14_data_integrity.ipynb",
        "Kiểm toán dữ liệu và chống rò rỉ",
        "Kiểm tra nhóm Fingerprint và mô hình đã khóa.",
        [
            (
                "Kiểm tra Manifest",
                "Fingerprint là dấu vân tay hồ sơ đo.",
                '''
from src.week1 import verify_assignment

a = pd.read_parquet(DATA / "assignments.parquet")
result = verify_assignment(
    a.Id.to_numpy(),
    a.Response.to_numpy(),
    a.fingerprint.to_numpy(),
    a.assignment.to_numpy()
)
display(result)
''',
                "Các nhóm Fingerprint không giao nhau "
                "giữa Train, Validation và Test. "
                "Đây là kiểm toán manifest đã lưu, "
                "không phải tính lại hash từ CSV gốc."
            ),
            (
                "Kiểm toán mô hình",
                "Model Lock bảo vệ kết quả đã chọn.",
                '''
display(read("model_lock/processor_audit"))
display(read("model_lock/manifest_audit"))
display(read("model_lock/validation_audit"))
display(report("final/final_summary.json"))
''',
                "Không huấn luyện lại sau khi khóa mô hình."
            )
        ],
        """
1. Data Leakage là gì? — Rò rỉ dữ liệu.
2. Vì sao chia theo Fingerprint?
   — Tránh hồ sơ đo giống nhau giao tập.
3. Test dùng khi nào? — Sau khi khóa mô hình.
"""
    )

    # Kiểm tra đủ tên file trước khi thay thế.
    old_names = {
        p.name for p in NOTEBOOKS.glob("*.ipynb")
    }

    new_names = {
        p.name for p in STAGING.glob("*.ipynb")
    }

    if old_names != new_names or len(new_names) != 15:
        raise RuntimeError("Notebook list mismatch")

    # Sao lưu nguyên bản.
    shutil.copytree(NOTEBOOKS, BACKUP)

    # Kiểm tra cú pháp toàn bộ code cell.
    for path in STAGING.glob("*.ipynb"):
        nb = nbf.read(path, as_version=4)
        nbf.validate(nb)

        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                compile(
                    cell.source,
                    f"{path.name}:cell{i+1}",
                    "exec"
                )

    # Chỉ thay notebook sau khi kiểm tra cấu trúc.
    for path in STAGING.glob("*.ipynb"):
        shutil.copy2(path, NOTEBOOKS / path.name)

    print("=" * 60)
    print("NOTEBOOK UPGRADE: 15/15")
    print("STRUCTURE AND SYNTAX: PASS")
    print("BACKUP:", BACKUP)
    print("No model retrained.")
    print("No research results overwritten.")
    print("=" * 60)


if __name__ == "__main__":
    main()
