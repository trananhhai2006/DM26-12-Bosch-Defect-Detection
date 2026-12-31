"""Project the Bosch CSVs read-only. Keep caches outside the Final tree."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import data_splitting as ds

CACHE = Path("data/stage3")
OUT = Path("results/stage3")
PREP = Path("results/data_preparation")
SPLITS = PREP / "data_splitting"
SENSORS = ["L3_S33_F3857", "L3_S33_F3865", "L3_S33_F3855", "L3_S33_F3859",
           "L3_S30_F3494", "L3_S30_F3754", "L3_S30_F3744", "L3_S38_F3952"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dates(path, reps):
    # Legacy R2 and R5 keys are only for retrospective replay.
    parts = []
    for chunk in pd.read_csv(path, chunksize=4000):
        ids = chunk.pop("Id").to_numpy()
        a = chunk.to_numpy(float)
        finite = np.isfinite(a)
        j = finite.argmax(axis=1)
        s33 = chunk.filter(regex="^L3_S33_").min(axis=1).to_numpy()
        parts.append(pd.DataFrame(dict(
            Id=ids, start=chunk.min(axis=1).to_numpy(), end=chunk.max(axis=1).to_numpy(),
            s33=s33, rep_start=chunk[reps].min(axis=1).to_numpy(np.float32),
            first_time=a[np.arange(len(a)),j].astype(np.float32),
            first_col=np.where(finite.any(axis=1),j,np.nan))))
    rows = pd.concat(parts, ignore_index=True)
    rows["first_col"] = rows.first_col.bfill().fillna(-1).astype("int16")
    return rows


def split_train(df):
    masks, _, _ = ds.make_splits(dict(first=df.start.to_numpy(),last=df.end.to_numpy()),.6,.2,0.)
    return np.select(list(masks.values()),list(masks),default="invalid")


def sample(rows, seed=42):
    rng = np.random.default_rng(seed)
    parts = []
    for key in ds.ACTIVE:
        part = rows.loc[rows.split == key, ["Id","Response","split"]]
        parts.append(part.iloc[ds.sample_good(part.Response.to_numpy(),rng)])
    return pd.concat(parts, ignore_index=True)


def main(raw):
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    def locate(key):
        p = raw / (key+".csv")
        return p / p.name if p.is_dir() else p

    pilot = pd.read_csv(locate("train_date"),nrows=10000).drop(columns="Id")
    order = pilot.count().reset_index().sort_values(0,ascending=False)["index"]
    reps = order[~order.str.split("_").str[1].duplicated()].tolist()
    assert len(reps)==52
    del pilot
    sizes = pd.read_csv(SPLITS/"05_source_manifest.csv").set_index("source")
    manifest = pd.read_csv(SPLITS/"01_split_manifest.csv").set_index("Id",verify_integrity=True)
    schemas, log = {}, []
    for split in ("train","test"):
        expected = manifest.loc[manifest.source==split].sort_index()
        for kind in ("date","numeric","categorical"):
            key = split+"_"+kind
            path = locate(key)
            meta = sizes.loc[key]
            print("Reading", key, flush=True)
            assert path.stat().st_size == meta.size_bytes
            header = pd.read_csv(path,nrows=0).columns.tolist()
            has_label = key=="train_numeric"
            assert header[0]=="Id" and ("Response" in header)==has_label
            features = [c for c in header if c not in ("Id","Response")]
            assert len(features)==meta.features and schemas.setdefault(kind,features)==features
            if kind=="date":
                frame = dates(path,reps)
                data = frame
            elif kind=="numeric":
                frame = pd.read_csv(path,usecols=["Id",*SENSORS,"L3_S32_F3850"]+
                                    (["Response"] if has_label else []),float_precision="round_trip")
                data = data.join(frame.drop(columns="Id"))
            else:
                frame = pd.read_csv(path,usecols=["Id"])
            assert len(frame)==meta.rows and np.array_equal(frame.Id,expected.index)
            log.append(dict(source=key,rows=len(frame),features=len(features),
                            bytes=path.stat().st_size,sha256=sha(path),
                            schema_sha256=hashlib.sha256(",".join(header).encode()).hexdigest()))
            print(log[-1],flush=True)
            if kind=="numeric":
                if split=="train":
                    data["split"] = split_train(data)
                    assert np.array_equal(data.split,expected.split)
                    labels = pd.read_csv(next(Path("results/data_understanding").glob("*/missing_per_product.csv")),
                                         usecols=["Id","Response"]).set_index("Id")
                    assert np.array_equal(labels.loc[data.Id,"Response"],data.Response)
                    member = sample(data)[["Id","split"]]
                    member.to_parquet(CACHE/"membership.parquet",index=False)
                    print("membership",sha(CACHE/"membership.parquet"),flush=True)
                data.to_parquet(CACHE/(split+".parquet"),index=False)
    pd.DataFrame(log).to_csv(OUT/"sources.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    main(parser.parse_args().raw)
