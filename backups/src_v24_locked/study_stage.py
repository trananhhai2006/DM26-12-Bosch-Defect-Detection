"""Ghi từng công đoạn vào thư mục mới, xác minh nội dung trước khi tái sử dụng."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from threading import Event, Thread

import psutil


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def stage(root, name, dependencies, action):
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    signature = {key: digest(path) for key,path in dependencies.items()}
    if dest.exists():
        record = json.loads((dest/"manifest.json").read_text(encoding="utf8"))
        if record["inputs"] != signature or any(digest(dest/file)!=h for file,h in record["files"].items()):
            raise ValueError(f"{name}: đầu vào hoặc kết quả đã thay đổi. Chọn --run mới để giữ bản cũ.")
        print("PASS · dùng lại", name, flush=True)
        return dest
    work = Path(mkdtemp(dir=root,prefix=name+"-"))
    start = perf_counter()
    stop = Event()
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    def monitor():
        while not stop.wait(.15):
            peak[0] = max(peak[0],proc.memory_info().rss)
    thread = Thread(target=monitor,daemon=True)
    thread.start()
    try:
        action(work)
    finally:
        stop.set()
        thread.join()
    files = {p.relative_to(work).as_posix():digest(p) for p in work.rglob("*") if p.is_file()}
    if not files:
        raise ValueError(f"{name}: thiếu đầu ra")
    record = dict(inputs=signature, files=files, seconds=perf_counter()-start, peak_rss_mib=peak[0]/2**20)
    (work/"manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    work.rename(dest)
    print(f"PASS · {name} · {record['seconds']:.1f} giây · {record['peak_rss_mib']:.0f} MiB",flush=True)
    return dest
