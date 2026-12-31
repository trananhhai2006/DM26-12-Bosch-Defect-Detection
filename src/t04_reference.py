"""Adapted from advanced_feature_engineering.py R1-R6. Only I/O and fixed metadata are redirected."""
import gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import baseline_modeling as bm
from advanced_feature_engineering import bosch_series,competition_neighbors,reference_woe
from t04_history import D,src
from types import SimpleNamespace

def inputs():
    a=pd.read_parquet(D/"active.parquet")
    rows=pd.read_parquet("data/stage3/train.parquet").set_index("Id")
    ids=pd.read_parquet("data/stage3/membership.parquet").query("split!='holdout'")
    a["Id"]=ids.Id.values
    a["split"]=ids.split.values
    a["Response"]=rows.loc[a.Id,"Response"].to_numpy()
    return SimpleNamespace(folder=D,meta=a)

def reference_sort_views(root,out,x):
    """Culligan's six sort keys and 21 numeric sensors. Never shift target labels."""
    src=root/"data/raw"
    raw=pd.concat([pd.read_parquet(out/f"{s}_order.parquet",columns=["Id","start","end"])
                   for s in ("train","test")],ignore_index=True)
    ids=raw.Id.to_numpy()
    pos=np.searchsorted(ids[:1183747],x.Id)
    bm.need(np.array_equal(ids[pos],x.Id),"sort order")
    t=raw.start.to_numpy()
    e=raw.end.to_numpy()
    span=e-t
    original=np.arange(len(ids),dtype=np.int32)
    sorts=[original,np.lexsort((ids,t)),np.lexsort((ids,e,t)),np.lexsort((ids,e)),
           np.lexsort((ids,span)),np.argsort(ids)]
    neighbors={}
    extra={}
    for j,order in enumerate(sorts):
        rank=np.empty(len(order),np.int32)
        rank[order]=original
        for step,way in [(-1,"prev"),(1,"next")]:
            idx=rank[pos]+step
            valid=(idx>=0)&(idx<len(ids))
            at=order[idx.clip(0,len(order)-1)]
            neighbors[f"s{j}_{way}"]=(at,valid)
            for key,v in (("Id",ids),("Start",t),("End",e),("Duration",span)):
                delta=np.where(valid,v[pos]-v[at],np.nan)
                extra[f"s{j}_{way}_{key}Diff"]=np.trunc(delta).astype(np.float32)
                if key!="Id":
                    extra[f"s{j}_{way}_{key}"]=np.trunc(np.where(valid,v[at],np.nan)).astype(np.float32)
    pd.DataFrame(extra).assign(Id=x.Id).to_parquet(out/"R3sort2.parquet",index=False)
    del extra,sorts,raw
    # Only a 21-sensor projection, read without Response.
    values={}
    for split in ("train","test"):
        values[split]=pd.read_parquet(D/(split+"_sensors.parquet"))
    sensors=pd.concat(list(values.values()),ignore_index=True)
    del values
    bm.need(np.array_equal(sensors.pop("Id"),ids),"Sort3 ordering")
    sensors.iloc[pos].reset_index(drop=True).assign(Id=x.Id).to_parquet(out/"R3num.parquet",index=False)
    for j in range(6):
        z={}
        for direction in ("prev","next"):
            at,valid=neighbors[f"s{j}_{direction}"]
            for k in sensors:
                v=sensors[k].to_numpy()
                near=np.where(valid,v[at],np.nan)
                z[f"s{j}_{direction}_{k}"]=near
                # The original Index*Diff columns are overwritten on every sort.
                if j==5:
                    z[f"s{j}_{direction}_{k}_diff"]=v[pos]-near
        pd.DataFrame(z).assign(Id=x.Id).to_parquet(out/f"R3neighbor{j}.parquet",index=False)

def reference_station_series(root,out,x):
    """Unlabelled F# station set and start=end flags in station header order."""
    a=pd.read_parquet(out/"train_order.parquet",columns=["Id","start"])
    b=pd.read_parquet(out/"test_order.parquet",columns=["Id","start"])
    time=pd.read_parquet(D/"stream_date.parquet")
    assert np.array_equal(time.index,a.Id)
    masks=np.isfinite(time.to_numpy()).astype(np.uint64)@(np.uint64(1)<<np.arange(52,dtype=np.uint64))
    pos=np.searchsorted(a.Id,x.Id)
    df=pd.read_parquet(D/"date.parquet")
    details={}
    for j in range(52):
        v=df.filter(like=f"_S{j}_")
        first,last=v.min(axis=1),v.max(axis=1)
        details[f"StartEndSame{j}"]=np.where(first.notna(),first==last,-1).astype(np.int8)
    buf=np.load(D/"test_masks.npy")
    assert len(buf)==len(b)
    both=pd.concat([a,b],ignore_index=True)
    order=np.argsort(both.Id.to_numpy())
    begin,_,_=bosch_series(both.Id.to_numpy()[order],both.start.to_numpy()[order])
    v=np.r_[masks,buf][order]
    g=x.series.to_numpy()
    union=np.bitwise_or.reduceat(v,begin)[g]
    details["StationPathsSame"]=union==np.bitwise_and.reduceat(v,begin)[g]
    for j in range(52):
        details[f"StationUnion{j}"]=((union>>j)&1).astype(np.int8)
    details["StationPath"]=masks[pos]
    details["LinePath"]=sum((((masks[pos]>>lo)&((1<<(hi-lo))-1))>0).astype(np.uint8)<<j
                            for j,(lo,hi) in enumerate([(0,24),(24,26),(26,29),(29,52)]))
    pd.DataFrame(details).assign(Id=x.Id).to_parquet(out/"R1stations.parquet",index=False)

def reference_csr(root,out,x):
    """Reproduce CSR indptr including the loss of real zero-valued dates."""
    frames=[]
    log=[]
    for split in ("train","test"):
        z=pd.read_parquet(out/f"{split}_order.parquet",columns=["Id","first_col","first_time"])
        todo=set(np.flatnonzero(z.first_time.to_numpy()==0))
        if todo:
            with raw_file(root,split+"_date").open("rb") as stream:
                next(stream)
                for i,line in enumerate(stream):
                    if i not in todo:
                        continue
                    key,*values=line.strip().split(b",")
                    bm.need(int(key)==z.at[i,"Id"],"CSR alignment")
                    j=next((k for k,v in enumerate(values) if v and float(v)!=0),None)
                    z.at[i,"first_time"]=np.nan if j is None else float(values[j])
                    z.at[i,"first_col"]=-1 if j is None else j
                    log.append(dict(split=split,Id=int(key),column=j))
                    todo.remove(i)
                    if not todo:
                        break
        bm.need(not todo,"Unresolved CSR entries")
        z["first_col"]=z.first_col.where(z.first_time.notna()).bfill()
        frames.append(z)
    raw=pd.concat(frames,ignore_index=True)
    ids=raw.Id.to_numpy()
    pos=np.searchsorted(frames[0].Id.to_numpy(),x.Id)
    bm.need(np.array_equal(ids[pos],x.Id),"CSR keys")
    t=raw.first_time.to_numpy().astype(float).round(2)
    order=np.lexsort((ids,t,raw.first_col.to_numpy()))
    z=pd.read_parquet(out/"R2.parquet")
    z["station_prev"],z["station_next"]=competition_neighbors(ids,order,pos)
    z["start_time"]=t[pos]
    pd.DataFrame(log).to_csv(out/"csr_corrections.csv",index=False)
    z.to_parquet(out/"R2csr.parquet",index=False)

def competition_fixed_1_1(root):
    """Retrospective R1-R4 features for frozen Fit/Validation IDs."""


    d = inputs()
    source = D
    dest = d.folder/"competition_fixed"
    dest.mkdir(exist_ok=True, parents=True)

    raw = pd.concat([
        pd.read_parquet(source/"train_order.parquet"),
        pd.read_parquet(source/"test_order.parquet")
    ], ignore_index=True)

    ids = raw.Id.to_numpy()
    start = raw.start.to_numpy()
    end = raw.end.to_numpy()
    ntrain = 1183747

    target = d.meta.Id.to_numpy()
    pos = pd.Index(ids).get_indexer(target)

    bm.need(raw.Id.is_unique, "Duplicate source IDs")
    bm.need((pos >= 0).all(), "Missing target IDs")
    bm.need((pos < ntrain).all(), "Unexpected test ID")
    bm.need(np.array_equal(ids[pos], target), "ID mismatch")

    order = np.argsort(ids)
    original = np.arange(len(ids), dtype=np.int32)

    rank = np.empty(len(ids), dtype=np.int32)
    rank[order] = original

    begin, lens, g = bosch_series(ids[order], start[order])
    gid = g[rank[pos]]

    def reduce_col(arr, op):
        return op.reduceat(arr[order], begin)[gid]

    def save(name, values):
        frame = pd.DataFrame(values)
        frame["Id"] = target
        bm.need(len(frame) == 11606, "Wrong row count")
        frame.to_parquet(dest/(name+".parquet"), index=False)
        print(name, frame.shape, flush=True)

    def append_pair(z, prefix, values, sort, **kwargs):
        z[prefix+"_prev"], z[prefix+"_next"] = (
            competition_neighbors(values, sort, pos, **kwargs)
        )

    a = reduce_col(end, np.fmin)
    b = reduce_col(end, np.fmax)
    train_count = reduce_col(
        (original < ntrain).astype(np.int32), np.add
    )

    save("R1", dict(
        StartDate=start[pos],
        MinEndDate=a,
        MaxEndDate=b,
        MinTime=a-start[pos],
        MaxTime=b-start[pos],
        SeriesLen=lens[gid],
        SeriesTrainLen=train_count,
        SeriesTestLen=lens[gid]-train_count,
        EndDatesSame=a==b,
        NumAllSame=np.logical_and.reduce([
            reduce_col(raw[k].to_numpy(), np.minimum) ==
            reduce_col(raw[k].to_numpy(), np.maximum)
            for k in ("sig1","sig2")
        ])
    ))

    first_time = np.round(
        raw.first_time.to_numpy().astype(float), 2
    )
    joost = np.lexsort((
        ids, first_time, raw.first_col.to_numpy()
    ))

    z = {}
    append_pair(z, "index", ids, original)
    append_pair(z, "station", ids, joost)
    z["start_time"] = first_time[pos]
    save("R2", z)

    duration = end-start
    z = dict(
        StartTime=start[pos],
        EndTime=end[pos],
        TotalTime=duration[pos]
    )

    for name, arr in (
        ("index", original),
        ("start", start),
        ("end", end),
        ("total", duration)
    ):
        sort = original if name == "index" else np.lexsort((ids, arr))
        append_pair(z, name, ids, sort, boundary=9999999)

    save("R3", z)

    z = {}
    for key, arr in (("start", start), ("stop", end)):
        for lag in (1, 2):
            append_pair(
                z, key+str(lag), arr, order,
                reverse=True, lag=lag, boundary=np.nan
            )

    append_pair(z, "magic12", ids, original, reverse=True)
    append_pair(
        z, "magic34", ids,
        np.lexsort((ids, start)), reverse=True
    )

    save("R4", z)

    print("FIXED R1-R4 COMPLETE", flush=True)

def competition_extended_fixed_1_1(root):
    """Restore existing retrospective feature groups on frozen 1:1 IDs."""
    import shutil


    d = inputs()
    source = D
    dest = d.folder/"competition_fixed"
    dest.mkdir(parents=True, exist_ok=True)

    x = d.meta[["Id"]].copy().reset_index(drop=True)

    bm.need(len(x)==11606, "Fixed population size")
    bm.need(x.Id.is_unique, "Duplicate target IDs")
    bm.need((dest/"R2.parquet").exists(), "Run R1-R4 first")

    for split in ("train", "test"):
        name = split+"_order.parquet"
        shutil.copy2(source/name, dest/name)

    raw = pd.concat([
        pd.read_parquet(dest/"train_order.parquet",
                        columns=["Id","start"]),
        pd.read_parquet(dest/"test_order.parquet",
                        columns=["Id","start"])
    ], ignore_index=True)

    ids = raw.Id.to_numpy()
    order = np.argsort(ids)
    rank = np.empty(len(ids), np.int32)
    rank[order] = np.arange(len(ids), dtype=np.int32)

    pos = pd.Index(ids).get_indexer(x.Id)
    bm.need((pos>=0).all(), "Missing target IDs")
    bm.need((pos<1183747).all(), "Unexpected official test ID")
    bm.need(np.array_equal(ids[pos],x.Id), "Target alignment")

    begin, lengths, groups = bosch_series(
        ids[order], raw.start.to_numpy()[order]
    )
    x["series"] = groups[rank[pos]]

    del raw, ids, order, rank, begin, lengths, groups, pos
    gc.collect()

    print("STEP 1/3: Sort and neighbor features", flush=True)
    reference_sort_views(root, dest, x)
    gc.collect()

    print("STEP 2/3: Station series features", flush=True)
    reference_station_series(root, dest, x)
    gc.collect()

    print("STEP 3/3: CSR features", flush=True)
    reference_csr(root, dest, x)
    gc.collect()

    expected = {
        "R3sort2":84,
        "R3num":21,
        "R1stations":107,
        "R2csr":5
    }

    for j in range(6):
        expected[f"R3neighbor{j}"] = 84 if j==5 else 42

    total = 0
    for name, count in expected.items():
        frame = pd.read_parquet(dest/(name+".parquet"))
        bm.need(frame.shape==(11606,count+1), name+" shape")
        bm.need(frame.Id.is_unique, name+" duplicate IDs")
        bm.need(np.array_equal(frame.Id,x.Id), name+" ID order")
        total += count
        print(name, frame.shape, "PASS", flush=True)

    bm.need(total==511, "Feature count")
    print("EXTENDED FEATURES:", total, flush=True)
    print("FIXED EXTENDED COMPLETE", flush=True)

def competition_remaining_fixed_1_1(root):
    """Restore remaining feature families on frozen 1:1 IDs."""
    import hashlib


    d = inputs()
    x = d.meta.reset_index(drop=True).copy()
    dest = d.folder/"competition_fixed"
    source = D
    base = root/"results/data_understanding"
    cache = base/"cross_modality_analysis/cache"

    n = len(x)
    fit = x.split.eq("fit").to_numpy()
    target = x.Id.to_numpy()

    bm.need(n==11606 and fit.sum()==10182, "Fixed split")
    bm.need(x.Id.is_unique, "Duplicate IDs")

    def save(name, values):
        frame = pd.DataFrame(values)
        bm.need(len(frame)==n, name+" rows")
        frame["Id"] = target
        frame.to_parquet(dest/(name+".parquet"),index=False)
        print(name,frame.shape,"PASS",flush=True)

    print("STEP 1/4: Numeric and categorical views",flush=True)

    station_count = np.zeros((n,52),np.int16)
    cat_count = np.zeros((n,52),np.int16)
    encoded_sum = np.zeros(n,np.float64)
    numeric_sum = np.zeros(n,np.float64)
    signs = np.zeros((n,3),np.int16)
    cat_sum = np.zeros(n,np.int32)
    numeric_kept = 0

    for kind in ("numeric","categorical"):
        raw_frame=pd.read_parquet(D/(kind+".parquet"))
        seen,codes=set(),set()
        for k in raw_frame:
            s=int(k.split("_")[1][1:])
            values=raw_frame[k].to_numpy()
            ids=np.flatnonzero(np.isfinite(values)).astype(np.int32)
            v=np.rint(values[ids]*(1e6 if kind=="numeric" else 1)).astype(np.int32)
            ix = fit[ids]

            if kind=="categorical":
                cat_count[ids,s] += 1

            digest = hashlib.sha256(
                ids[ix].tobytes()+v[ix].tobytes()
            ).digest()

            if digest in seen:
                continue
            seen.add(digest)

            station_count[ids,s] += 1

            if kind=="numeric":
                numeric_kept += 1
                numeric_sum[ids] += v/1e6
                encoded_sum[ids] += v/1e6+2

                for j2,flag in enumerate((v>0,v<0,v==0)):
                    signs[ids[flag],j2] += 1
            else:
                levels = pd.unique(v[ix])
                num = pd.Index(levels).get_indexer(v)+1

                key = hashlib.sha256(
                    ids[ix].tobytes()+num[ix].tobytes()
                ).digest()

                if key not in codes:
                    codes.add(key)
                    cat_sum[ids] += num

        del raw_frame
        gc.collect()
        print(kind,"COMPLETE",flush=True)

    r3 = dict(
        num_sum=numeric_sum,
        positive=signs[:,0],
        negative=signs[:,1],
        zero=signs[:,2],
        missing=numeric_kept-signs.sum(axis=1)
    )

    path = np.zeros(n,np.uint64)
    for j in range(52):
        path |= (station_count[:,j]>0).astype(np.uint64)<<j
        r3[f"S{j}"] = station_count[:,j]

    freq = pd.Series(path[fit]).value_counts()
    r3["path_count"] = pd.Series(path).map(freq).fillna(0).to_numpy()

    save("R3path",r3)
    save("R4enc",dict(
        num_plus2=encoded_sum,
        cat_factor_sum=cat_sum
    ))

    print("STEP 2/4: Station timestamps",flush=True)

    dates=pd.read_parquet(D/"date.parquet")
    date={}
    for j in range(52):
        part=dates.filter(like=f"_S{j}_")
        st=part.columns[0].rsplit("_",1)[0]
        date[st+"_first"]=part.min(axis=1).astype("float32")
        if j in (24,25):date[st+"_last"]=part.max(axis=1).astype("float32")
    save("R4date",date)

    print("STEP 3/4: Representative dates",flush=True)

    raw = pd.concat([
        pd.read_parquet(source/f"{s}_order.parquet",
                        columns=["Id","rep_start"])
        for s in ("train","test")
    ],ignore_index=True)

    ids = raw.Id.to_numpy()
    pos = pd.Index(ids).get_indexer(target)
    bm.need((pos>=0).all() and (pos<1183747).all(),"R5 IDs")

    pilot=pd.read_csv(src(root,"date"),nrows=10000).drop(columns="Id")
    order=pilot.count().reset_index().sort_values(0,ascending=False)["index"]
    chosen=order[~order.str.split("_").str[1].duplicated()]
    rep_names=[k for k in dates if k in set(chosen)]
    bm.need(len(rep_names)==52,"R5 columns")

    order = np.lexsort((ids,raw.rep_start.to_numpy()))
    prev,nxt = competition_neighbors(ids,order,pos,boundary=0)

    rep=dates[rep_names].to_numpy(np.float32)
    station = np.array([
        int(k.split("_")[1][1:]) for k in rep_names
    ])
    ok = np.isfinite(rep)&(rep>=0)

    rep_frame = pd.DataFrame(rep,columns=rep_names)

    save("R5",dict(
        min_Id_prev=prev,
        min_Id_next=nxt,
        start_station=np.where(ok.any(axis=1),station[ok.argmax(axis=1)],-1),
        end_station=np.where(ok.any(axis=1),station[51-ok[:,::-1].argmax(axis=1)],-1),
        mindate=rep_frame.min(axis=1),
        maxdate=rep_frame.max(axis=1),
        min_time_station=np.where(ok.any(axis=1),station[np.where(ok,rep,np.inf).argmin(axis=1)],-1),
        max_time_station=np.where(ok.any(axis=1),station[np.where(ok,rep,-np.inf).argmax(axis=1)],-1)
    ))

    print("STEP 4/4: Purged train-only WoE",flush=True)

    lines = np.zeros((n,4),np.int16)
    keys = np.zeros(n,np.uint64)

    for j in range(52):
        lines[:,np.searchsorted([23,25,28],j)] += cat_count[:,j]
        keys |= (cat_count[:,j]>0).astype(np.uint64)<<j

    code = pd.factorize(keys)[0]
    total = lines.sum(axis=1)
    start = x.start.to_numpy()
    end = x.end.to_numpy()
    y = x.Response.to_numpy()

    cuts = np.unique(np.quantile(
        start[fit],[.25,.5,.75],method="higher"
    ))

    features = {
        k+"_"+s:np.full(n,np.nan,np.float32)
        for k in ("station","line","path")
        for s in ("min","max","mean","std")
    }

    audit = []

    def encode(current,lower):
        train = np.flatnonzero(fit&(end<lower))

        if not len(current) or len(np.unique(y[train]))<2:
            return

        bm.need(fit[train].all(),"WoE train-only")
        bm.need(end[train].max()<start[current].min(),"WoE purge")

        audit.append(dict(
            n_train=len(train),
            n_target=len(current),
            max_end=int(end[train].max()),
            min_start=int(start[current].min()),
            validation_labels_used=0
        ))

        for key,weights in (
            ("station",cat_count),
            ("line",lines),
            ("path",None)
        ):
            def freq(label):
                ix = train[y[train]==label]
                if weights is None:
                    return np.bincount(
                        code[ix],weights=total[ix],
                        minlength=int(code.max())+1
                    )
                return weights[ix].sum(axis=0)

            good,bad = freq(0),freq(1)
            if good.sum()==0 or bad.sum()==0:
                continue

            w = reference_woe(good,bad)

            if weights is None:
                avg = w[code[current]]
                stats = [avg,avg,avg,np.where(
                    (total[current]>1)&np.isfinite(avg),0.,np.nan
                )]
            else:
                valid = np.isfinite(w)
                if not valid.any():
                    continue

                a = weights[current][:,valid]
                v = w[valid]
                mass = a.sum(axis=1)
                avg = a@v/np.maximum(mass,1)
                sq = a@(v**2)

                sd = np.sqrt(
                    np.maximum(0,sq-mass*avg**2)/
                    np.maximum(mass-1,1)
                )

                stats = [
                    np.where(a>0,v,np.inf).min(axis=1),
                    np.where(a>0,v,-np.inf).max(axis=1),
                    np.where(mass>0,avg,np.nan),
                    np.where(mass>1,sd,np.nan)
                ]

            for suffix,values in zip(
                ("min","max","mean","std"),stats
            ):
                features[key+"_"+suffix][current] = np.where(
                    np.isfinite(values)&(total[current]>0),
                    values,np.nan
                )

    edges = np.r_[-np.inf,cuts,np.inf]

    for lo,hi in zip(edges[:-1],edges[1:]):
        current = np.flatnonzero(fit&(start>=lo)&(start<hi))
        encode(current,lo)

    valid = np.flatnonzero(~fit)
    encode(valid,start[valid].min())

    save("R6",features)
    pd.DataFrame(audit).to_csv(dest/"woe_fixed_audit.csv",index=False)

    expected = dict(R3path=58,R4enc=2,R4date=54,R5=8,R6=12)

    for name,count in expected.items():
        frame = pd.read_parquet(dest/(name+".parquet"))
        bm.need(frame.shape==(n,count+1),name+" shape")
        bm.need(np.array_equal(frame.Id,target),name+" IDs")

    print("REMAINING FEATURES:",sum(expected.values()),flush=True)
    print("FIXED REMAINING COMPLETE",flush=True)

def raw_file(root,key):
    p=root/(key+".csv")
    return p/p.name if p.is_dir() else p

if __name__=="__main__":
    import sys
    from pathlib import Path
    root=Path(sys.argv[1])
    competition_fixed_1_1(root)
    competition_extended_fixed_1_1(root)
    competition_remaining_fixed_1_1(root)

