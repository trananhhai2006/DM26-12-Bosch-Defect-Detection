"""Historical reconstruction only, isolated from prediction and feature selection."""
from pathlib import Path
import sys,hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc
import advanced_feature_engineering as af
from t04_history import D,CACHE,src

def prepare(raw):
    pa.set_cpu_count(3)
    for split in ("test","train"):
        def file(kind):
            p=raw/(split+"_"+kind+".csv")
            return p/p.name if p.is_dir() else p
        dest=D/(split+"_order.parquet")
        cols=["Id","start","end","rep_start","first_col","first_time"]
        a=pd.read_parquet(CACHE/(split+".parquet"),columns=cols)
        if not dest.exists():
            sig=np.empty(len(a),dtype="V16")
            keys=a.Id.values
            with file("numeric").open("rb") as f:
                next(f)
                for j,line in enumerate(f):
                    key,body=line.rstrip(b"\r\n").split(b",",1)
                    if split=="train":body=body.rsplit(b",",1)[0]
                    assert int(key)==keys[j]
                    sig[j]=hashlib.blake2b(body,digest_size=16).digest()
            assert j+1==len(a)
            a["sig1"],a["sig2"]=sig.view("uint64").reshape(-1,2).T
            a["Id"]=a.Id.astype("int32")
            a.to_parquet(dest,index=False)
            print("Signature",split)
        dest=D/(split+"_sensors.parquet")
        if not dest.exists():
            parts=[]
            for b in pc.open_csv(str(file("numeric")),read_options=pc.ReadOptions(block_size=8388608),
                convert_options=pc.ConvertOptions(include_columns=["Id"]+af.R3_SENSORS,
                    column_types={s:pa.float32() for s in af.R3_SENSORS})):
                parts.append(b.to_pandas())
            pd.concat(parts,ignore_index=True).to_parquet(dest,index=False)
            print("Sensors",split)
        if split=="test" and not (D/"test_masks.npy").exists():
            # Only date presence is needed. Empty fields are missing.
            masks=[]
            keys=a.Id.values
            with file("date").open("rb") as f:
                stations=[int(k.split(b"_")[1][1:]) for k in next(f).strip().split(b",")[1:]]
                first=np.flatnonzero(np.r_[True,np.diff(stations)!=0])
                assert np.array_equal(np.array(stations)[first],np.arange(52))
                bits=(np.uint64(1)<<np.arange(52,dtype=np.uint64))
                for j,line in enumerate(f):
                    fields=line.rstrip(b"\r\n").split(b",")
                    assert int(fields[0])==keys[j]
                    v=np.array(fields[1:],dtype=object).astype(bool)
                    masks.append(np.logical_or.reduceat(v,first).astype(np.uint64)@bits)
            np.save(D/"test_masks.npy",masks)
            print("Test masks",len(masks))
    print("Prepared")

if __name__=="__main__":prepare(Path(sys.argv[1]))
