"""Fresh workspace only. Reproduce V3 first, then task 04 without modifying the distribution."""
from pathlib import Path
import argparse,subprocess,sys,os,shutil
import pandas as pd

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("destination",type=Path)
    args=cli.parse_args()
    raw=args.raw.resolve()
    dst=args.destination.resolve()
    root=Path(__file__).resolve().parents[1]
    if not __debug__ or dst.exists():raise ValueError("Use normal Python and a new destination")
    subprocess.run([sys.executable,"-u","src/rebuild_final.py",raw,dst],cwd=root,check=True)
    env=dict(os.environ,PYTHONPATH=str(dst/"src"),PYTHONUTF8="1",OMP_NUM_THREADS="3",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for k in ("results/data_understanding/20261226_211436/dataset_summary.csv", "results/data_understanding/station_analysis/02_station_missing_summary.csv", "results/data_understanding/station_analysis/03_station_summary.csv"):
        (dst/k).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(root/k,dst/k)
    steps=[("data",raw/"train_numeric.csv"),("fit",),("control",),("evaluate",),
        ("results",),("audit",raw),("history",raw),("retro",raw),("reference",raw),
        ("assemble",),("precision",),("rank",),("replay",)]
    # Rebuild does not need the original machine's raw files at relative paths.
    for task,*params in steps:
        print(task,flush=True)
        with (dst/("t04_"+task+".log")).open("wb") as log:
            subprocess.run([sys.executable,"-u","src/t04_"+task+".py",*params],
                cwd=dst,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ["selection","matched","metrics","budget","intervals","precision_audit","ranking_checks","replay22"]:
        path=Path("results/task04")/(name+".csv")
        pd.testing.assert_frame_equal(pd.read_csv(root/path),pd.read_csv(dst/path),rtol=1e-7,atol=1e-10)
    print("PASS task 04 comparisons")

if __name__=="__main__":main()

