"""Allowlist of evidence. Run in the working repository, not in the extracted ZIP."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
from hashlib import sha256
import csv
import io
import json
import re

DEST = Path("DM12_V3_Nghiem_thu_Cuoi_cung.zip")
files = {}
rows = {}
internal = "Đối chứng nội bộ theo Date"
historical = "Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ"


def add(name, purpose, status="PASS", limit=internal):
    path = Path(name)
    key = path.as_posix()
    assert not path.is_absolute() and ".." not in path.parts and not path.is_symlink()
    assert path.suffix in {".md",".MD",".ipynb",".py",".txt",".csv",".log",".json",".png",".parquet",".sha256"}
    data = path.read_bytes()
    if path.name=="05_source_manifest.csv":
        table = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(table[0]))
        writer.writeheader()
        for line in table:
            line["path"] = "data/raw/"+line["source"]+".csv"
            line["input_used"] = ""
            writer.writerow(line)
        data = buf.getvalue().encode()
        limit="Đã thay đường dẫn bằng đường dẫn tương đối và bỏ input_used"
    if path.suffix not in (".png",".parquet"):
        assert not re.search(rb'(?i)(?:[a-z]:[\\/]+users[\\/]|-----BEGIN [A-Z ]*PRIVATE KEY|ghp_[a-zA-Z0-9]{30}|sk-[a-zA-Z0-9]{32})',data),key
    files[key] = data
    rows[key] = purpose,status,limit


def collect():
    for path,purpose in {
        "BAO_CAO_NGHIEM_THU_DM12_V3.md":"Báo cáo và trả lời PLAN tại §24.4",
        "README.md":"Tóm tắt và phân công đề xuất",
        "PLAN.MD":"Yêu cầu kiểm toán gốc",
        "RUNBOOK.md":"Hướng dẫn xem lại và tái lập",
        "notebooks/DM12_V3_FINAL.ipynb":"91 ô mã đã chạy, gồm EDA và kết quả mới",
        "tests/test_stage4.py":"Sáu kiểm thử khóa, điểm, bootstrap và học phần",
        "tests/test_delivery.py":"Kiểm tra notebook, Id, 108 ma trận và 96 dòng ngân sách",
        "tests/test_past_only.py":"Kiểm thử thời gian đã nghiệm thu ở §21"
    }.items():
        partial=path in ("README.md","BAO_CAO_NGHIEM_THU_DM12_V3.md","RUNBOOK.md")
        add(path,purpose,"PARTIAL" if partial else "PASS",
            "Còn thiếu bằng chứng nêu tại §24 và chưa chạy lại từ đầu" if partial else
            ("Ca Bosch cần cache §21" if "past_only" in path else internal))
    for file,purpose in {
        "advanced_feature_engineering":"Hàm xử lý lịch sử, lân cận và chuỗi",
        "baseline_modeling":"Phụ thuộc mã mô hình lịch sử","data_splitting":"Chia Date và lấy mẫu",
        "data_understanding":"Phụ thuộc đọc dữ liệu","stage3_source":"Chiếu CSV và tái lập phân tập",
        "stage3_replay":"Nạp Final và dựng 30 biến","past_only":"17 cột Past-only đã khóa",
        "stage3_filter":"Đối chiếu một phần sàng lọc cũ","stage3_analysis":"Thống kê và khóa §21",
        "stage4":"Chọn ngưỡng Validation, khóa và đo fit","stage4_evaluate":"Chấm và đo Test hai giao thức",
        "stage4_ci":"Bootstrap ghép cặp theo Date","course_data":"Đọc khối numeric và gộp trạm",
        "course_benchmark":"M1–M7, ngân sách và luật","stage6_summary":"Vẽ hình và phân tích ví dụ",
        "rebuild_final":"Điều phối tái lập ở đích mới","package_final":"Đóng gói theo danh sách cho phép"
    }.items():
        partial=file in ("rebuild_final","stage3_filter")
        add("src/"+file+".py",purpose,"PARTIAL" if partial else "PASS",
            "Chưa chạy lại từ đầu" if file=="rebuild_final" else
            "Chỉ 1.180 cột trực tiếp" if partial else "Cần CSV hoặc cache cho tác vụ dữ liệu")
    nb=json.loads(files["notebooks/DM12_V3_FINAL.ipynb"])
    source="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    paths=set(re.findall(r"""["'](results/[^"'\n]+?\.(?:png|csv|json|txt))["']""",source))
    for folder,names in {
        "data_preparation/data_splitting":"01_split_manifest.csv 05_source_manifest.csv",
        "data_preparation/missing_value_handling":"03_fit_missing_policy.csv",
        "data_preparation/v4_history_1_1":"source.json competition_fixed/competition_ranking.csv competition_fixed/feature_quality_audit.csv",
        "modeling/competition_fixed":"no_membership_top30.txt sets.json model_comparison.csv",
        "modeling/competition_holdout":"00_summary.json test_metrics.csv"
    }.items():
        paths.update("results/"+folder+"/"+n for n in names.split())
    for path in sorted(paths):
        if not path.startswith(("results/data_","results/modeling/")):
            continue
        p=Path(path)
        label={"01_split_manifest":"Đối chiếu phân tập theo Id","05_source_manifest":"Kích thước nguồn",
               "03_fit_missing_policy":"Lọc thiếu theo Fit","source":"Băm membership lịch sử",
               "no_membership_top30":"Mô hình Final gốc","sets":"Thứ tự biến Final",
               "competition_ranking":"Đối chiếu thứ hạng","feature_quality_audit":"Kiểm kê sàng lọc cũ"}.get(p.stem)
        add(path,label or ("Biểu đồ " if p.suffix==".png" else "Bảng ")+p.stem.replace("_"," "),"PASS",historical)
    purposes={"metrics":"Bảng điểm từng cấu hình","budget":"Hiệu quả theo ngân sách","scores":"Điểm dự đoán ghép theo Id",
      "metrics_summary":"Trung bình và SD chỉ số","budget_summary":"Trung bình và SD ngân sách",
      "validation":"Điểm và ngưỡng Validation","sensitivity":"Đổi mẫu âm 1:1","sensitivity_summary":"Độ nhạy mẫu âm",
      "intervals":"Khoảng 95% ghép cặp","fit_cost":"Thời gian và RSS fit","test_cost":"Chi phí dựng biến và chấm",
      "test_start":"Mốc mở Test","test_end":"Băm điểm Test","lock":"Khóa giao thức và mô hình",
      "fields":"Kiểm kê cột được giữ","cases":"20 trường hợp theo quy tắc khóa","routes":"Tập trạm phổ biến trên Fit",
      "rules":"Luật kết hợp trạm và lỗi","completed":"Băm điểm học phần","comparison":"Ma trận công trình và nguồn",
      "interpretation":"Giải thích từng trường hợp","positive_examples":"Ví dụ lỗi được bắt và bỏ sót",
      "paired":"Biểu đồ CI ghép cặp","past_lock":"Khóa 17 cột","replay":"Tái lập baseline",
      "cache_manifest":"Băm cache §21","correlation":"Tương quan","errors":"Phân tích sai số","duplicates":"Trùng lặp",
      "filter_probe":"Đối chiếu sàng lọc","final_profile":"Thống kê 30 biến","past_quality":"Chất lượng 17 biến",
      "profile":"Phân bố đặc trưng","pytest_results":"21 kiểm thử §21","retained":"So sánh biến giữ lại","sources":"Băm CSV gốc"}
    for folder in ("stage3","stage4","stage5","stage6","course"):
        for p in sorted(Path("results",folder).rglob("*")):
            if not p.is_file() or p.name=="station_features.parquet":continue
            if p.suffix==".log" and p.stem in ("ci","fit","evaluate","tests","project","run","delivery"):
                purpose="Nhật ký "+p.stem
            elif p.parent.name=="models":
                assert p.stem in json.loads(Path("results/stage4/lock.json").read_text())["models"]
                purpose="LightGBM "+p.stem
            elif p.name=="budget.png":purpose="So sánh số lỗi bắt được"
            else:purpose=purposes[p.stem]
            partial=p.stem in ("comparison","filter_probe")
            add(p,purpose,"PARTIAL" if partial else "PASS",
                "Thiếu thông tin nguồn hoặc ma trận gốc" if partial else
                "Một seed, thiếu mô hình học phần tuần tự hóa" if folder=="course" else internal)


def bundle():
    collect()
    rows["MANIFEST.md"]=("Danh mục ZIP","PASS","Không bao gồm dữ liệu gốc")
    rows["SHA256SUMS.txt"]=("Băm SHA-256 từng tệp","PASS","Loại chính SHA256SUMS.txt")
    lines=["# DM12 V3 · Bàn giao cuối cùng · 31/12/2026","",
        f"{len(rows)} tệp. Giữ đường dẫn tương đối. Đọc báo cáo §§22–24 và RUNBOOK.md trước khi tái lập.",
        "PASS ở từng dòng xác nhận phạm vi minh chứng của tệp. Past-only FAIL mục tiêu 70%. Kiểm định độc lập, triển khai và fixture V4/V5 BLOCKED. Hồ sơ cá nhân và một số chi tiết tài liệu PARTIAL. Không có dữ liệu thô, môi trường ảo hoặc cache đặc trưng.",
        "","| Đường dẫn | Chức năng | Trạng thái | Hạn chế hoặc phạm vi |","|---|---|---|---|"]
    for key,(purpose,status,limit) in sorted(rows.items()):
        lines.append(f"| `{key}` | {purpose} | {status} | {limit} |")
    files["MANIFEST.md"]=("\n".join(lines)+"\n").encode()
    files["SHA256SUMS.txt"]="".join(sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    with TemporaryDirectory(dir=".") as tmp:
        path=Path(tmp)/DEST
        with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
            for key,v in sorted(files.items()):z.writestr(key,v)
        work=Path(tmp)/"extracted"
        with ZipFile(path) as z:
            assert z.testzip() is None and len(z.namelist())==len(rows)
            z.extractall(work)
        sums=(work/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
        assert len(sums)==len(files)-1
        for line in sums:
            h,key=line.split("  ",1)
            assert sha256((work/key).read_bytes()).hexdigest()==h,key
        for key in ["MANIFEST.md","SHA256SUMS.txt"]:
            Path(key).write_bytes(files[key])
        path.replace(DEST)
    print(DEST.resolve(),DEST.stat().st_size,len(files),len(sums),sha256(DEST.read_bytes()).hexdigest())


if __name__=="__main__":
    bundle()
