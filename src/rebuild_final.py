"""Rebuild in a NEW folder from the verified distribution and six supplied CSVs."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Use Python without -O")
    root = Path(__file__).resolve().parents[1]
    raw = args.raw.resolve()
    work = args.destination.resolve()
    sources = pd.read_csv(root/"results/stage3/sources.csv")
    assert len(sources)==6
    paths = {}
    for row in sources.itertuples():
        path = raw/(row.source+".csv")
        if path.is_dir():
            path = path/path.name
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=row.sha256:
                raise ValueError(row.source)
        paths[row.source] = path
    work.mkdir(parents=True,exist_ok=False)
    for line in (root/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest,rel = line.split("  ",1)
        if not rel.startswith(("src/","tests/","results/stage3/","results/data_preparation/","results/modeling/")):
            continue
        src = (root/rel).resolve()
        dest = (work/rel).resolve()
        assert src.is_relative_to(root) and dest.is_relative_to(work)
        with src.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==digest,rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    # Only the label lookup from the historical EDA snapshot is read by stage3_source.
    lookup = work/"results/data_understanding/rebuild/missing_per_product.csv"
    lookup.parent.mkdir(parents=True)
    pd.read_csv(paths["train_numeric"],usecols=["Id","Response"]).to_csv(lookup,index=False)
    env = dict(os.environ,OMP_NUM_THREADS="3",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
               PYTHONPATH=str(work/"src"),PYTHONUTF8="1")
    jobs = [("stage3_source",raw),("past_only",),("stage3_replay",),("stage4",),
            ("stage4_evaluate",),("stage4_ci",),("course_data",paths["train_numeric"]),
            ("course_benchmark",),("stage6_summary",)]
    for job,*params in jobs:
        print(job,flush=True)
        with (work/(job+".log")).open("wb") as log:
            subprocess.run([sys.executable,"-u","src/"+job+".py",*params],env=env,
                           cwd=work,check=True,stdout=log,stderr=subprocess.STDOUT)
    for rel in ["stage4/metrics","stage4/budget","stage4/intervals","course/metrics","course/budget"]:
        name = "results/"+rel+".csv"
        pd.testing.assert_frame_equal(pd.read_csv(root/name),pd.read_csv(work/name),rtol=1e-8,atol=1e-10)
    print("PASS numerical comparison")


if __name__=="__main__":
    main()
