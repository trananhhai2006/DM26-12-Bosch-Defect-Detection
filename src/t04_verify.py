"""Compare clean rebuild to the previous distribution without changing it."""
import sys,json,shutil,hashlib
import pandas as pd
from pathlib import Path
from t04_data import OUT,sha

def compare(root):
    check=[]
    def compare_file(rel):
        a=Path("results")/rel
        b=root/a
        x,y=sha(a),sha(b)
        same=x==y
        if not same and rel.endswith(".csv"):
            pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),rtol=1e-8,atol=1e-10)
            same=True
        check.append(dict(file=rel,original=x,rebuild=y,bytes_identical=x==y,match=same))
    for name in ["stage4/metrics.csv","stage4/budget.csv","stage4/intervals.csv","stage4/scores.parquet",
                 "course/metrics.csv","course/budget.csv","course/scores.parquet","stage3/sources.csv",
                 "stage3/replay.csv","stage4/validation.csv","stage4/sensitivity.csv","course/cases.csv"]:
        compare_file(name)
    for p in sorted(Path("results/stage4/models").glob("*.txt")):compare_file("stage4/models/"+p.name)
    pd.DataFrame(check).to_csv(OUT/"reproducibility.csv",index=False)
    print(len(check),sum(r["match"] for r in check),sum(r["bytes_identical"] for r in check))
    folder=OUT/"rebuild"
    folder.mkdir(exist_ok=True)
    for p in root.glob("*.log"):shutil.copyfile(p,folder/p.name)
    for n in ["stage4/lock.json","stage4/test_start.json","stage4/test_end.json","course/completed.json"]:
        shutil.copyfile(root/"results"/n,folder/n.replace("/","_"))
    assert all(r["match"] for r in check)

if __name__=="__main__":compare(Path(sys.argv[1]))
