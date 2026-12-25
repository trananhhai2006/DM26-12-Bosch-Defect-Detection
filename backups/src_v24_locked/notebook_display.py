"""Trình bày bảng, hình và diễn giải từ dữ liệu của notebook, không chạy mô hình."""
from io import BytesIO

import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display


def note(text, *, interpretation=None, next_step=None, evidence=None):
    """Gửi phép đối chiếu cho ô Markdown liền sau khi xuất bản notebook."""
    paragraphs = ["**Nhận xét.** " + text]
    if interpretation:
        paragraphs.append("**Ý nghĩa của kết quả.** " + interpretation)
    if next_step:
        paragraphs.append("**Hướng phát triển.** " + next_step)
    display(Markdown("\n\n".join(paragraphs)), metadata={"bosch_check": evidence} if evidence else {})


def table(frame, title, formats=None):
    styled = frame.style.hide(axis="index").set_caption(title).format(formats or {}, precision=4, na_rep="—")
    display(styled.set_table_styles([
        {"selector": "caption", "props": "text-align:left;font-weight:600;color:#174b5c;padding:8px"},
        {"selector": "th", "props": "background-color:#edf4f4;text-align:left"},
        {"selector": "td", "props": "padding:4px 8px;vertical-align:top"},
    ]))


def figure(ax, title, xlabel, ylabel):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.figure.tight_layout()
    with BytesIO() as buffer:
        ax.figure.savefig(buffer, format="png", dpi=115, bbox_inches="tight")
        display(Image(data=buffer.getvalue()))
    plt.close(ax.figure)


def span(values, unit="", fmt=".0f"):
    """Khoảng biến thiên và hai đối tượng biên trong chính bảng đang hiển thị."""
    s = values.dropna()
    if s.empty:
        return "Chưa có quan sát hợp lệ để so sánh."
    low, high = s.min(), s.max()
    if low == high:
        return f"Cả {len(s)} mục cùng đạt {low:{fmt}}{unit}, chênh lệch bằng 0."
    def labels(value):
        tied = s.index[s.eq(value)]
        shown = ", ".join(map(str, tied[:2]))
        return shown if len(tied) <= 2 else f"{shown} và {len(tied)-2} mục khác"
    return (f"Thấp nhất là {labels(low)} ({low:{fmt}}{unit}), cao nhất là "
            f"{labels(high)} ({high:{fmt}}{unit}). Chênh lệch {high-low:{fmt}}{unit}.")


METRICS = {"model":"Phương án","budget":"Ngân sách (%)","k":"Lượt kiểm","hits":"Lỗi bắt được",
           "precision":"Precision (tỷ lệ đúng)","recall":"Recall (độ bao phủ)","pr_auc":"Diện tích PR",
           "roc_auc":"Diện tích ROC","ap":"AP (chính xác trung bình)","mcc":"MCC","lift":"Độ nâng",
           "missed":"Lỗi bỏ sót","false_checks":"Hàng đạt gọi kiểm","fit_s":"Học (s)","infer_s":"Chấm (s)"}


def metric_table(frame, columns, title):
    table(frame[columns].rename(columns=METRICS), title,
          {METRICS[c]: "{:.2%}" for c in ("precision","recall") if c in columns})


def confusion(row, total):
    import pandas as pd
    tp, fp, fn = int(row.hits), int(row.false_checks), int(row.missed)
    tn = total - tp - fp - fn
    if min(tp, fp, fn, tn) < 0 or tp + fp != row.k:
        raise ValueError("Số đếm không khớp ngân sách.")
    return pd.DataFrame({"Thực tế":["Lỗi","Đạt"],"Gọi kiểm":[tp,fp],"Bỏ qua":[fn,tn]})
