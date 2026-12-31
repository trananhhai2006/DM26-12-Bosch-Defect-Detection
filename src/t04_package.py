"""Build and verify a separate task 04 release. Keep the previous release unchanged."""
import json,re,os,subprocess,sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
from xml.etree import ElementTree as et
import pandas as pd
import package_final as old

R=Path("results/task04")
DEST=Path("DM12_V3_Nghiem_thu_Nhiem_vu_04.zip")
files=old.files
rows=old.rows

def put(p,purpose,status="PASS",limit="Nội bộ theo Date"):
    p=Path(p)
    assert p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path.cwd())
    key=p.as_posix()
    data=p.read_bytes()
    if p.suffix in (".log",".csv",".py",".txt",".md",".mjs",".json",".ipynb"):
        assert not re.search(rb"(?i)(?:[a-z]:[\\/]+users[\\/]|-----BEGIN [A-Z ]*PRIVATE KEY|ghp_[a-zA-Z0-9]{30}|sk-[a-zA-Z0-9]{32})",data),key
    files[key]=data
    rows[key]=(purpose,status,limit)

def gather():
    old.collect()
    for k in ("RUNBOOK.md","src/rebuild_final.py"):
        rows[k]=(rows[k][0],"PASS","V3 đã chạy từ sáu nguồn. Đọc bổ sung hướng dẫn 04")
    for k in ("src/stage3_filter.py","results/stage3/filter_probe.csv"):
        rows[k]=(rows[k][0],"PASS","Kiểm tra lịch sử giới hạn. Đã đối chiếu toàn bộ ở §25")
    put("notebooks/DM12_V3_NV04.ipynb","Notebook tổng hợp 95 ô chạy đạt")
    for k in ["acceptance","v4_features","v4_modeling","v5_modeling","feature_engineering","feature_selection","categorical_encoding"]:
        put("src/"+k+".py","Hàm gốc "+k+" dùng trong kiểm toán và kiểm thử","PASS","Giữ nguyên mã cũ, thiếu một phần fixture")
    for name in ["test_thresholds","test_acceptance"]:
        put("tests/"+name+".py","Kiểm thử gốc "+name,"BLOCKED" if name=="test_acceptance" else "PASS",
            "8 lỗi kho V4/V5" if name=="test_acceptance" else "Ca cách ly đã chạy riêng với population tái dựng")
    put("tests/test_task04.py","6 kiểm thử hồi quy và tính nhất quán của bản 04")
    for k in ["data_preparation/feature_engineering/02_numeric_fit_scales.csv",
              "data_preparation/categorical_encoding/02_fit_vocabulary.csv",
              "data_understanding/station_analysis/02_station_missing_summary.csv",
              "modeling/kaggle_reproduction/splits.csv",
              "data_preparation/v4_history_1_1/00_summary.json","data_preparation/v4_history_1_1/history.json",
              "data_preparation/v4_history_1_1/mining.json","modeling/v4_history_1_1/00_summary.json",
              "modeling/v5_history_1_1/00_summary.json","modeling/mv_20261228_01/legacy/Legacy_E00.json","acceptance/training.json"]:
        put("results/"+k,"Đầu vào đối chiếu "+k.split("/")[-2]+" / "+Path(k).stem,"PASS","Trích kho gốc, không kèm toàn bộ cache")
    for p in Path("results/modeling/competition_fixed").glob("*.txt"):
        put(p,"Mô hình tham chiếu "+p.stem,"PASS","Hồi cứu, chỉ tái chấm Validation")
    for k,n in [("mixed_candidates",2875),("mixed_retained",2315)]:
        put("data/task04/audit/"+k+".parquet",f"Ma trận dẫn xuất {n} biến Fit và Validation","PASS","Tái tạo, chưa có checksum của ma trận nguyên bản")
    tasks=dict(assemble="Ghép 2.875 biến và đối chứng float32",audit="Phục hồi mẫu và 126 biến khai phá",
        control="Ngưỡng phụ trên Validation cho 17 biến",data="Gộp Numeric theo từng sản phẩm",deck="Mã tạo 11 slide",
        evaluate="Chấm sau khóa, ma trận và bootstrap",fit="Cuốn chiếu, lọc, huấn luyện và khóa",fixture="Phục hồi quần thể và kiểm tra fixture biệt lập",
        history="Tái lập 318 biến ở hai chế độ",legacy="Khôi phục CRLF và bảng prior160",notebook="Tạo và thực thi notebook mới",
        package="Đóng gói và kiểm tra giải nén",pdf="Dàn trang PDF từ Word",pipeline="Điều phối toàn chuỗi 04",
        precision="Lọc với kiểu số gốc",rank="Gọi lại hàm xếp hạng Fit",reference="Công thức R1 đến R6 chuyển nguồn",
        replay="Tái chấm 22 mô hình và dựng active",results="Đối chiếu ngưỡng và vẽ hình",retro="Chuẩn bị ngữ cảnh hồi cứu",
        verify="Đối soát tệp V3 vừa dựng",word="Tạo bản thảo Word")
    for p in Path("src").glob("t04_*.*"):
        t=p.stem[4:]
        put(p,tasks[t],"PARTIAL" if t in ["pipeline","legacy","fixture"] else "PASS",
            "Chưa chạy gộp một lệnh cho 04" if t=="pipeline" else
            "Chưa đủ fixture gốc" if t in ["fixture","legacy"] else "Cần runtime hoặc dữ liệu theo REPRODUCE.md")
    names=dict(audit="Đối chiếu 1.831 cột",audit_extended="Đối chiếu 2.145 cột",audit_complete="Đối chứng 2.875 cột khi ép float32",
      alignment30="So 30 biến với replay trước",control="Ngưỡng bổ sung 17 biến",document_check="Kiểm tra định dạng bàn giao",
      fixture_inventory="Kiểm kê trước phục hồi CRLF",historical_hashes="Băm các bảng đầu tiên",verified_artifacts="Danh sách 58 tệp và trạng thái hiện hành",
      precision_audit="Kiểm tra lọc đúng kiểu số",precision_matrices="Băm ma trận hỗn hợp",matrices="Băm đối chứng float32",
      ranking_checks="Đối soát 22 trường theo từng biến",ranking_rebuilt="Điểm Fit tái dựng",replay22="Sai số Validation trên 22 mô hình",
      reproducibility="Kiểm SHA 37 tệp",reference_splits="Chín phần chia tái dựng",retrospective_validation="Dự đoán 22 mô hình dựng lại",
      woe_check="Kiểm thời gian và nhãn mã hóa",matched="Cùng ngưỡng theo quy tắc 1:1",matched_ci="Chênh lệch ghép cặp 1:1",
      course_check="Đối chiếu đề cương và đóng góp",research="Đối chiếu nguồn bổ sung",requirements="Phiên bản môi trường",
      REPRODUCE="Cách chạy và giới hạn",Bao_cao_DM26_12="Báo cáo học phần",Thuyet_trinh_DM26_12="Bài trình bày 11 slide",
      cohort="Số lỗi theo trạng thái F3850",coverage="Độ thưa theo trạm",labels="Đường hiệu năng theo lượng nhãn",
      mcc="MCC ba nhánh",methods="Lỗi tìm được theo phương pháp",missing="Độ thưa ba loại dữ liệu",prevalence="Tỷ lệ lỗi theo tập",
      routes="Năm tập trạm đầu",station="Tỷ lệ lỗi theo trạm",rolling="18 lượt kiểm định cuốn chiếu",selection="Tiêu chí chọn sáu phương án",
      train_cost="Thời gian và RAM tìm kiếm và fit",test_cost="Chi phí Test",projection_cost="Chi phí đọc Numeric",
      lock="Khóa hoặc băm cấu hình 99",metrics="192 hàng kết quả",metrics_summary="Trung bình và SD",budget="102 dòng ngân sách",
      budget_summary="Trung bình và SD theo ngân sách",intervals="1.288 khoảng bootstrap",scores="Điểm 5 seed trên cùng Id",
      validation="Điểm Validation trước khóa",test_start="Giờ mở Test",test_end="Giờ kết thúc và băm dự đoán")
    for p in R.rglob("*"):
        if not p.is_file():continue
        t=p.stem
        status,limit="PASS","Đối chứng nội bộ"
        if p.parent.name=="models":purpose=("Isolation Forest" if p.suffix==".joblib" else "LightGBM")+" "+t
        elif p.parent.name=="rebuild":purpose="Nhật ký hoặc khóa dựng lại "+t
        elif p.suffix==".log":purpose="Nhật ký "+t
        elif t.startswith("filter_"):purpose="Lọc trên phần học cửa sổ "+t[-1]
        else:purpose=names[t]
        if t in ["archive"]:status,limit="BLOCKED","Thiếu sáu tệp lưu trữ"
        if t in ["verified_artifacts","fixture_inventory","fixture","legacy","pytest_full","historical_hashes"]:
            status,limit="PARTIAL","Xem verified_artifacts.csv và §25.5"
        if t in ["research","course_check"]:status,limit="PARTIAL","Còn thiếu chứng cứ đã ghi trong tệp"
        if t in ["audit","audit_extended","audit_complete","matrices","reference"]:limit="Bước trung gian, dùng precision_audit.csv để kết luận"
        if t in ["Bao_cao_DM26_12","Thuyet_trinh_DM26_12"]:limit="Bản học phần chờ xác nhận cá nhân"
        put(p,purpose,status,limit)
    rows["MANIFEST.md"]=("Danh mục từng tệp","PASS","Trạng thái kỹ thuật theo phạm vi")
    rows["SHA256SUMS.txt"]=("Băm mọi tệp khác","PASS","Không tự băm")
    lines=["# DM12 V3 · Nhiệm vụ 04 · 31/12/2026","",
        f"Gói gồm {len(rows)} tệp. Bắt đầu ở [báo cáo §25](BAO_CAO_NGHIEM_THU_DM12_V3.md#task04) và [hướng dẫn](results/task04/REPRODUCE.md).",
        "PASS xác nhận chức năng hoặc kết quả kiểm tra của tệp. Mục tiêu 70% FAIL. Tám ca cũ và lô độc lập BLOCKED. Đóng góp cá nhân và tài liệu ngoài PARTIAL. Hai ma trận dẫn xuất là minh chứng hồi cứu. Không có sáu CSV thô, môi trường ảo hoặc cache chạy máy.",
        "","| Tệp | Chức năng | Trạng thái | Hạn chế hoặc phạm vi |","|---|---|---|---|"]
    for k,(purpose,status,limit) in sorted(rows.items()):
        lines.append(f"| `{k}` | {purpose} | {status} | {limit} |")
    files["MANIFEST.md"]=("\n".join(lines)+"\n").encode()
    files["SHA256SUMS.txt"]="".join(sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    assert set(files)==set(rows)

def deliver():
    gather()
    with TemporaryDirectory(dir=".") as d:
        tmp=Path(d)
        archive=tmp/DEST
        with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
            for k,data in sorted(files.items()):z.writestr(k,data)
        target=tmp/"unpacked"
        with ZipFile(archive) as z:
            assert len(set(z.namelist()))==len(files) and z.testzip() is None
            z.extractall(target)
        lines=(target/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
        assert len(lines)==len(files)-1
        for line in lines:
            digest,key=line.split("  ",1)
            assert sha256((target/key).read_bytes()).hexdigest()==digest,key
        assert (target/"MANIFEST.md").read_bytes()==files["MANIFEST.md"]
        for p in (target/R).glob("*.??[ct]x"):
            with ZipFile(p) as z:
                assert z.testzip() is None
                for k in z.namelist():
                    if k.endswith(".xml"):et.fromstring(z.read(k))
        assert (target/R/"Bao_cao_DM26_12.pdf").read_bytes().startswith(b"%PDF")
        for m in pd.read_csv(target/R/"precision_matrices.csv").iloc[:2].itertuples():
            x=target/"data/task04/audit"/m.file
            assert sha256(x.read_bytes()).hexdigest()==m.sha256 and pd.read_parquet(x).shape==(m.rows,m.features)
        env=dict(os.environ,PYTHONPATH=str(Path("data/audit_deps").resolve())+os.pathsep+str((target/"src").resolve()),
                 PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1")
        subprocess.run([sys.executable,"-m","pytest","tests/test_task04.py","tests/test_delivery.py","tests/test_stage4.py",
                        "--tb=short","-q","-p","no:cacheprovider"],cwd=target,check=True,env=env)
        Path("MANIFEST.md").write_bytes(files["MANIFEST.md"])
        archive.replace(DEST)
    print("PASS",len(files),"files",len(lines),"checksums",DEST.stat().st_size,sha256(DEST.read_bytes()).hexdigest())
    print(DEST.resolve())

if __name__=="__main__":deliver()
