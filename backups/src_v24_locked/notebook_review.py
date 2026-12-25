"""Chạy bộ notebook chính thức từ dữ liệu đã khóa, lưu đầu ra tại notebooks/."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from PIL import Image

from src.study_stage import digest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/study"
SOURCE = ROOT / "notebooks"
ORDER = ("01_load_data", "01_week1_bosch", "02_preprocessing", "03_feature_engineering",
         "04_baseline", "05_isolation_forest", "06_lof", "08_random_forest",
         "09_label_budget", "07_evaluation", "10_cases", "11_rules")


def manifest_path(study):
    """Đường dẫn bản ghi dấu vân tay của lần thực thi notebook."""
    return study / "notebooks_manifest.json"


def output_folder(study):
    """Bộ chính thức nằm ở notebooks/; lần chạy khác giữ bản riêng trong results/<tên>/notebooks."""
    return SOURCE if study.resolve() == STUDY.resolve() else study/"notebooks"


def dependencies(study, folder=SOURCE):
    deps = {name+".ipynb": folder/(name+".ipynb") for name in ORDER}
    for name in ("audit", "prepare", "mining", "models", "sensitivity", "final"):
        deps[name] = study/name/"manifest.json"
    deps["notebook_display.py"] = ROOT/"src/notebook_display.py"
    deps["notebook_review.py"] = Path(__file__)
    deps["week2_original_test"] = ROOT / "results/tables/test.csv"
    for name in ("summary.json", "columns.csv"):
        deps[name] = ROOT / "data/processed/week1" / name
    return deps


def snapshot(study=STUDY):
    """Đối chiếu SHA-256 của tệp thực, gồm cả mô hình, điểm và Test gốc."""
    records = {}
    for name in ("audit", "prepare", "mining", "models", "sensitivity", "final", "figures"):
        folder = study/name
        manifest = folder/"manifest.json"
        records[manifest] = digest(manifest)
        for filename, expected in json.loads(manifest.read_text(encoding="utf8"))["files"].items():
            path = folder/filename
            actual = digest(path)
            if actual != expected:
                raise ValueError(f"Sai dấu vân tay đã nghiệm thu: {path}")
            records[path] = actual
    audit = json.loads((study/"audit/manifest.json").read_text(encoding="utf8"))
    for name in ("train", "validation", "test"):
        path = ROOT/"data/processed/week1"/(name+".parquet")
        records[path] = digest(path)
        if records[path] != audit["inputs"][name]:
            raise ValueError(f"Sai Parquet gốc: {name}")
    return records


def refresh_checks(notebook):
    """Cập nhật phần tính đối chiếu từ đúng lần chạy vừa hoàn thành."""
    for current, following in zip(notebook.cells, notebook.cells[1:]):
        for out in current.get("outputs", []):
            check = out.get("metadata", {}).get("bosch_check")
            if check:
                if following.cell_type != "markdown" or not following.source.startswith("**Nhận xét"):
                    raise ValueError("Thiếu ô diễn giải sau kết quả.")
                marker = "\n\n**Tính đối chiếu.** "
                following.source = following.source.partition(marker)[0] + marker + check


def inspect(notebook):
    cells = notebook.cells
    stats = dict(cells=len(cells), markdown=sum(c.cell_type == "markdown" for c in cells),
                 tables=0, figures=0, notes=0, questions=0)
    questions = re.findall(r"(?m)^(\d+)\. \*\*[^\n]+?\?\*\* .+", cells[-2].source)
    stats["questions"] = len(questions)
    if (len(questions) < 15 or list(map(int, questions)) != list(range(1, len(questions)+1))
            or "1–2 phút" not in cells[-1].source):
        raise ValueError("Kiểm tra lại phần vấn đáp và tóm tắt.")
    for i, cell in enumerate(cells):
        if cell.cell_type != "code":
            continue
        if not i or cells[i-1].cell_type != "markdown" or len(cells[i-1].source) < 100:
            raise ValueError(f"Thiếu hướng dẫn trước ô {i+1}.")
        if cell.outputs and (i+1 == len(cells) or cells[i+1].cell_type != "markdown"
                             or not cells[i+1].source.startswith("**Nhận xét")):
            raise ValueError(f"Thiếu nhận xét Markdown sau ô {i+1}.")
        if cell.execution_count is None:
            raise ValueError("Có ô mã chưa chạy.")
        pending = False
        for out in cell.outputs:
            if out.output_type in ("error", "stream"):
                raise ValueError(f"Đầu ra chưa được diễn giải: {out.get('ename', out.get('text',''))}")
            data = out.get("data", {})
            table = "<table" in data.get("text/html", "")
            figure = "image/png" in data
            note = data.get("text/markdown", "").startswith("**Nhận xét.**")
            if pending and not note:
                raise ValueError("Bảng hoặc hình thiếu nhận xét liền sau.")
            if table or figure:
                if table:
                    html = data["text/html"]
                    if "<caption>" not in html or "<td " not in html or "<th " not in html:
                        raise ValueError("Bảng rỗng hoặc thiếu tiêu đề.")
                if figure:
                    with Image.open(BytesIO(base64.b64decode(data["image/png"]))) as image:
                        image.load()
                        if min(image.size) < 150 or image.convert("L").getextrema()[0] == 255:
                            raise ValueError("Hình trống hoặc quá nhỏ.")
                stats["tables"] += int(table)
                stats["figures"] += int(figure)
                pending = True
            elif note:
                check = out["metadata"].get("bosch_check")
                if not check or not cells[i+1].source.endswith(check):
                    raise ValueError(f"Phép đối chiếu chưa đồng bộ ở ô {i+1}.")
                commentary = data["text/markdown"]
                if not all(label in commentary for label in ("**Ý nghĩa của kết quả.**", "**Hướng phát triển.**")):
                    raise ValueError("Nhận xét thiếu diễn giải kết quả hoặc hướng phát triển.")
                stats["notes"] += 1
                pending = False
            elif not data.get("text/markdown", "").startswith("**Kết luận.**"):
                raise ValueError("Đầu ra không có chú thích.")
        if pending:
            raise ValueError("Kết thúc ô nhưng còn thiếu nhận xét.")
    if min(stats["tables"], stats["figures"]) < 1 or stats["notes"] != stats["tables"]+stats["figures"]:
        raise ValueError(f"Số lượng đầu ra không hợp lệ: {stats}")
    return stats


def verify_score_tables(study=STUDY):
    """Tái lập các chỉ số từ điểm đã lưu, không nạp bộ ước lượng."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef
    from sklearn.metrics import precision_recall_curve, roc_auc_score

    checked = 0
    for directory, score_file, table_file in (
        ("models", "validation_scores.parquet", "validation.csv"),
        ("final", "scores.parquet", "budgets.csv"),
    ):
        scores = pd.read_parquet(study / directory / score_file)
        truth = scores.Response.to_numpy()
        metrics = pd.read_csv(study / directory / table_file)
        for name, group in metrics.groupby("model"):
            points = scores[name]
            order = points.sort_values(ascending=False, kind="stable").index
            precision, recall, _ = precision_recall_curve(truth, points)
            area = np.sum((recall[:-1] - recall[1:]) * (precision[:-1] + precision[1:]) / 2)
            ap = average_precision_score(truth, points)
            roc = roc_auc_score(truth, points)
            for row in group.itertuples():
                k = int(round(row.budget * 10)) * len(scores) // 1000
                selected = scores.index.isin(order[:k])
                tn, fp, fn, tp = confusion_matrix(truth, selected, labels=[0, 1]).ravel()
                if (k, tp, fp, fn) != (row.k, row.hits, row.false_checks, row.missed):
                    raise ValueError(f"Sai số đếm {directory} / {name} / {row.budget}%")
                np.testing.assert_allclose(
                    [row.precision, row.recall, row.mcc, row.pr_auc, row.ap, row.roc_auc],
                    [tp/(tp+fp), tp/(tp+fn), matthews_corrcoef(truth, selected), area, ap, roc],
                    rtol=1e-7, atol=1e-10,
                )
                checked += 1
    return checked


def execute_books(study, out, source=SOURCE):
    stats = {}
    out.mkdir(parents=True, exist_ok=True)
    for name in ORDER:
        path = source/(name+".ipynb")
        notebook = nbformat.read(path, 4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv[0] = sys.executable
        env = dict(os.environ, BOSCH_STUDY=str(study), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        try:
            NotebookClient(notebook, km=manager, timeout=300, record_timing=False).execute(
                cwd=str(source.resolve()), env=env
            )
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        refresh_checks(notebook)
        nbformat.validate(notebook)
        stats[path.name] = inspect(notebook)
        nbformat.write(notebook, out/path.name)
        print("PASS", path.name, stats[path.name], flush=True)
    return stats


def acceptance(stats, seconds, locked, checked):
    rows = ["# Nghiệm thu notebook học thuật DM26-12", "",
            f"Đã chạy tuần tự bằng Python {sys.version.split()[0]} trong Conda dm12. "
            f"Mỗi notebook dùng nhân mới, xóa toàn bộ đầu ra cũ trước khi chạy. Thời gian chạy notebook {seconds:.1f} giây.",
            "", "| Notebook theo thứ tự thực thi | Ô | Markdown | Bảng | Hình | Nhận xét động | Câu hỏi | Thực thi | Lỗi |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    keys = ("cells", "markdown", "tables", "figures", "notes", "questions")
    totals = {key: sum(s[key] for s in stats.values()) for key in keys}
    for name, s in [*stats.items(), ("Tổng", totals)]:
        title = f"[{name}](notebooks/{name})" if name in stats else f"**Tổng {len(stats)} notebook**"
        rows.append(f"| {title} | " + " | ".join(str(s[k]) for k in keys) + " | PASS | 0 |")
    rows.extend(["", "Bảng và hình được đếm từ đầu ra HTML và PNG thực tế. Mỗi đầu ra có đúng một nhận xét Markdown ngay sau trong cùng ô, gồm kết quả quan sát, ý nghĩa và hướng phát triển cụ thể. Kết luận và đáp án vấn đáp được tính riêng khỏi số nhận xét.",
                 "Mỗi bảng có tiêu đề và ô dữ liệu, mỗi hình được giải mã và kiểm tra kích thước. Sau mỗi ô có kết quả là một ô Markdown riêng. Nhận xét động cập nhật khi chạy trong Jupyter. Phần Tính đối chiếu trong ô Markdown được cập nhật bằng lệnh nghiệm thu bên dưới từ siêu dữ liệu của chính kết quả đó.",
                 f"Đã xác minh {locked} dấu vân tay trước và sau thực thi. Các bảng so sánh, cấu hình, mô hình, điểm Test và Parquet gốc khớp bản đã nghiệm thu. Bộ notebook chính thức duy nhất nằm tại `notebooks/`, gồm cả đầu ra, và được ghi dấu vân tay tại `results/study/notebooks_manifest.json`.",
                 f"Đối chiếu độc lập {checked} dòng kết quả Validation và Test từ các điểm đã lưu. Đã kiểm tra số lượt, TP/FP/FN, precision, recall, MCC, AP, diện tích PR hình thang và ROC-AUC.",
                 "", "## Chạy lại", "", "Từ thư mục dự án, thực hiện:", "", "```powershell", "conda activate dm12",
                 "python -m src.notebook_review", "```", "",
                 "Trong JupyterLab, mở notebook trong `notebooks/`, chọn nhân dùng môi trường dm12 rồi chọn **Restart Kernel and Run All Cells** (khởi động lại nhân và chạy tất cả các ô). Để đăng ký nhân có tên riêng khi cần, dùng `python -m ipykernel install --user --name dm12 --display-name \"Python (dm12)\"`. Các notebook tự tìm gốc dự án từ thư mục hiện tại, dùng các tệp của nghiên cứu đã lưu cục bộ. Chạy lệnh nghiệm thu trên để cập nhật bộ notebook chính thức và manifest sau khi sửa nguồn.",
                 "", "Nhận xét so sánh cao nhất, thấp nhất và chênh lệch trên các đại lượng cùng đơn vị. Độ hiếm, tầm quan trọng của biến và sự đồng xuất hiện của các trạm chỉ cung cấp giả thuyết cần đối chiếu tại nhà máy."])
    return "\n".join(rows)+"\n"


def run_books(study=STUDY, source=SOURCE, target=None):
    """Thực thi 12 notebook bằng nhân mới, kiểm tra và cập nhật bản đích."""
    if Path(sys.prefix).name.casefold() != "dm12" or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Kích hoạt Conda dm12 (Python 3.11) trước khi nghiệm thu.")
    target = target or output_folder(study)
    before = snapshot(study)
    with TemporaryDirectory(dir=ROOT/"data/processed") as temp:
        folder = Path(temp)
        start = perf_counter()
        stats = execute_books(study, folder, source)
        elapsed = perf_counter()-start
        checked = verify_score_tables(study)
        if before != snapshot(study):
            raise ValueError("Kết quả thực nghiệm đã thay đổi giữa hai lượt đối chiếu.")
        hashes = {name: digest(folder/name) for name in stats}
        inputs = {key: hashes[key] if key in hashes else digest(p) for key,p in dependencies(study, source).items()}
        manifest = dict(inputs=inputs, files=hashes, seconds=elapsed)
        target.mkdir(parents=True, exist_ok=True)
        for name in stats:
            destination = target/name
            tmp = destination.with_suffix(".sync.tmp")
            shutil.copyfile(folder/name, tmp)
            tmp.replace(destination)
            if digest(destination) != hashes[name]:
                raise ValueError(f"Sai bản sao {destination}")
        record = manifest_path(study)
        tmp = record.with_suffix(".sync.tmp")
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf8")
        tmp.replace(record)
        if target.resolve() == SOURCE.resolve():
            (ROOT/"NOTEBOOK_ACCEPTANCE.md").write_text(acceptance(stats, elapsed, len(before), checked), encoding="utf8")
    return stats, manifest


def notebook_stage(study=STUDY, source=SOURCE):
    """Dùng lại notebook đã nghiệm thu nếu đầu vào và đầu ra chưa đổi."""
    deps = dependencies(study, source)
    signature = {key: digest(path) for key,path in deps.items()}
    record = manifest_path(study)
    target = output_folder(study)
    names = {name+".ipynb" for name in ORDER}
    if record.is_file() and all((target/name).is_file() for name in names):
        saved = json.loads(record.read_text(encoding="utf8"))
        if saved.get("inputs") == signature and set(saved.get("files", {})) == names and all(
            digest(target/name) == saved["files"][name] for name in names
        ):
            print("PASS · dùng lại notebooks", flush=True)
            return target
    _, manifest = run_books(study, source, target)
    print(f"PASS · notebooks · {manifest['seconds']:.1f} giây", flush=True)
    return target


def review(source):
    run_books(STUDY, source, SOURCE)
    print("PASS · đã kiểm tra và cập nhật bộ notebook chính thức trong notebooks/.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Thư mục notebook nguồn cần nghiệm thu")
    review(parser.parse_args().source.resolve())
