# -*- coding: utf-8 -*-
"""Bosch V3 - Data Preparation 02: fit-only missing-value policy and masks.

Run: python -u src/missing_value_handling.py
Requires numpy and pandas; matplotlib optional. No PyArrow/Parquet needed.
Requires the DONE data_splitting manifest and unchanged raw CSVs.

Primary tree policy: preserve numeric NaN (including normalized +/-inf),
categorical missing and absent Date events. Fit-only Numeric mean is saved
for optional later use by models requiring imputation. Date is never filled.
All row/feature observation masks are stored losslessly in compressed NPZ
shards, keyed by Id. No target values or categorical values are exported.
No feature removal, model training, or resampling.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 1
MODS = ("numeric", "categorical", "date")
GROUPS = ("fit", "validation", "holdout", "purged_fit",
          "purged_validation", "undated_train", "test")
CODE = {g:i for i,g in enumerate(GROUPS)}
ACTIVE = ("fit","validation","holdout","test")
RE = {"numeric": re.compile(r"^L\d+_S\d+_F\d+$"),
      "categorical": re.compile(r"^L\d+_S\d+_F\d+$"),
      "date": re.compile(r"^L\d+_S\d+_D\d+$")}
BITS = np.array([bin(i).count("1") for i in range(256)],dtype=np.uint8)


def log(s):
    print(time.strftime("[%H:%M:%S]"),s,flush=True)


def require(ok,msg):
    if not ok: raise ValueError(msg)


def fp(p):
    st=p.stat()
    return [str(p.resolve()),st.st_size,st.st_mtime_ns]


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def js(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def put_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def put_csv(p,rows,columns=None):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows,columns=columns)
    d.to_csv(p,index=False,encoding="utf-8-sig")


def pct(k,n):
    return 100*k/n if n else None


def read_policy(path):
    """Read the fitted policy produced by this step, not EDA statistics."""
    p=pd.read_csv(path,encoding="utf-8-sig")
    require(set(["modality","feature","fit_observed","fit_numeric_mean"])<=set(p.columns)
            and not p.duplicated(["modality","feature"]).any(),"Invalid fit policy")
    return p


def normalize_numeric(values):
    """Normalize nonfinite numeric observations to NaN; return original mask.

    Zero is an observed value. Input is not modified.
    """
    x=np.asarray(values,dtype=np.float64).copy()
    observed=np.isfinite(x)
    x[~observed]=np.nan
    return x,observed


def apply_numeric_policy(values,features,policy,mode="native"):
    """Apply a frozen Fit policy to any row matrix; never fit on these rows.

    mode='native' retains NaN; mode='mean' fills missing only if a finite
    Fit-derived mean exists. Fit-empty columns remain unfilled for review.
    Always return the pre-imputation mask so missingness is not lost.
    """
    require(mode in ("native","mean"),"Unknown numeric missing mode")
    features=list(features)
    require(len(features)==len(set(features)),"Duplicate input features")
    good=policy[policy.modality=="numeric"].set_index("feature")
    require(good.index.is_unique and set(features)<=set(good.index),"Missing fitted Numeric policy")
    x,mask=normalize_numeric(values)
    require(x.ndim==2 and x.shape[1]==len(features),"Numeric matrix shape mismatch")
    if mode=="mean":
        means=good.loc[features,"fit_numeric_mean"].to_numpy(dtype=np.float64)
        fit_n=good.loc[features,"fit_observed"].to_numpy(dtype=np.int64)
        eligible=(fit_n>0)&np.isfinite(means)
        for j in np.flatnonzero(eligible):
            x[~mask[:,j],j]=means[j]
    return x,mask


def normalize_categorical(frame):
    """Missing is null or exact empty string; no mode fill/ordinal encoding.

    Literal tokens such as 'NA', '0', 'T1', and '[MISSING]' remain observed.
    """
    missing=frame.isna()|frame.eq("").fillna(False)
    return frame.mask(missing),~missing.to_numpy(dtype=bool)


def normalize_date(values):
    """Keep recorded timestamps (including 0); absent events stay NaN."""
    return normalize_numeric(values)


def header(path,split,mode):
    cols=pd.read_csv(path,nrows=0).columns.tolist()
    keys={"Id","Response"} if (split,mode)==("train","numeric") else {"Id"}
    require(keys<=set(cols),f"{path.name}: Id/Response missing")
    f=[x for x in cols if x not in keys]
    require(f and len(cols)==len(set(cols)) and all(RE[mode].fullmatch(x) for x in f),
            f"{path.name}: invalid source schema")
    return f


def load_split(split_dir):
    sp=split_dir/"00_summary.json"
    op=split_dir/"06_output_manifest.csv"
    mp=split_dir/"01_split_manifest.csv"
    for p in (sp,op,mp):require(p.is_file(),f"Missing split prerequisite: {p}")
    s=js(sp)
    require(s.get("status")=="DONE" and s.get("checks_failed")==0,"Data splitting must be DONE")
    require(s.get("output_manifest_sha256")==sha(op),"Split output manifest hash mismatch")
    checks=pd.read_csv(op)
    row=checks[checks.relative_path=="01_split_manifest.csv"]
    require(len(row)==1 and sha(mp)==row.sha256.iloc[0],"Split assignment CSV hash mismatch")
    d=pd.read_csv(mp,dtype={"Id":"int64","split":str,"source":str})
    require(set(d.columns)=={"Id","split","source"},"Unexpected split manifest schema")
    require(d.Id.is_unique and d.split.isin(GROUPS).all()
            and d.source.isin(["train","test"]).all(),"Invalid manifest Id/split/source")
    require((d.source.eq("test")==d.split.eq("test")).all(),"Official Test assignment mismatch")
    require(set(s["split_rows"])==set(GROUPS),"Unexpected split names in summary")
    counts=d.split.value_counts().reindex(GROUPS,fill_value=0)
    require(all(int(counts[g])==s["split_rows"][g] for g in GROUPS),
            "Manifest counts disagree with split summary")
    require(int(d.source.eq("train").sum())==s["train_rows"]
            and int(d.source.eq("test").sum())==s["test_rows"],"Population mismatch")
    require(all(counts[g]>0 for g in ACTIVE),"Empty active split")
    result={}
    for split in ("train","test"):
        a=d[d.source==split]
        result[split]=(pd.Index(a.Id.to_numpy()),a.split.map(CODE).to_numpy(dtype=np.uint8))
    info={"split_summary_sha256":sha(sp),"split_output_manifest_sha256":sha(op),
          "split_assignment_sha256":sha(mp)}
    return s,result,info


class MaskWriter:
    """Write row-aligned compressed shards. All feature order lives in schema JSON."""
    def __init__(self,stage,split,mod,features,shard_rows,enabled):
        self.stage=stage; self.split=split; self.mod=mod; self.features=features
        self.size=shard_rows; self.enabled=enabled; self.buff=[]; self.n=0; self.part=0
        self.records=[]; self.total=0
        self.folder=stage/"masks"/f"{split}_{mod}"
        if enabled:self.folder.mkdir(parents=True,exist_ok=True)

    def add(self,ids,codes,observed,row_counts):
        if not self.enabled:return
        packed=np.packbits(observed,axis=1,bitorder="little")
        self.buff.append((ids.copy(),codes.copy(),packed,row_counts.astype(np.uint16,copy=True)))
        self.n+=len(ids)
        if self.n>=self.size:self.flush()

    def flush(self):
        if not self.n:return
        ids,code,packed,counts=[np.concatenate([b[i] for b in self.buff],axis=0) for i in range(4)]
        require(packed.shape==(len(ids),(len(self.features)+7)//8),"Packed mask size mismatch")
        # Bit-count QA without materializing full unpacked matrices.
        require(np.array_equal(BITS[packed].sum(axis=1),counts),"Packed mask bit count mismatch")
        rem=len(self.features)%8
        if rem:
            require(not (packed[:,-1] >> rem).any(),"Nonzero packed padding bits")
        self.part+=1
        p=self.folder/f"part_{self.part:04d}.npz"
        np.savez_compressed(p,ids=ids,partition_code=code,
                           observed_bits=packed,observed_count=counts)
        self.records.append(dict(source=self.split,modality=self.mod,
            relative_path=p.relative_to(self.stage).as_posix(),rows=len(ids),
            observed_cells=int(counts.sum(dtype=np.int64)),feature_count=len(self.features),
            bytes=p.stat().st_size,sha256=sha(p)))
        self.total+=len(ids)
        self.buff=[];self.n=0

    def finish(self):
        self.flush()
        return self.records


def scan_source(path,split,mod,features,index,groupcodes,stage,args):
    k=len(features); n=len(index); g=len(GROUPS)
    rows=np.zeros(g,dtype=np.int64)
    obs=np.zeros((g,k),dtype=np.int64)
    inf=np.zeros((g,k),dtype=np.int64)
    zero=np.zeros((g,k),dtype=np.int64)
    coverage=np.zeros((g,k+1),dtype=np.int64)
    fit_sum=np.zeros(k,dtype=np.float64) if mod=="numeric" and split=="train" else None
    seen=np.zeros(n,dtype=bool)
    mw=MaskWriter(stage,split,mod,features,args.shard_rows,not args.no_masks)
    dtype={"Id":"int64",**dict.fromkeys(features,str if mod=="categorical" else "float64")}
    read_args=dict(usecols=["Id",*features],dtype=dtype,
                   chunksize=args.categorical_chunksize if mod=="categorical" else args.chunksize,
                   low_memory=False)
    if mod=="categorical":
        # Matches prior categorical EDA. Do not turn literal 'NA' into missing.
        read_args.update(keep_default_na=False,na_values=[""])
    log(f"Scanning {path.name}: {k:,} features, {n:,} expected Ids")
    done=0
    for i,d in enumerate(pd.read_csv(path,**read_args),1):
        ids=d.Id.to_numpy(copy=True)
        require(pd.Index(ids).is_unique,f"{path.name}: duplicate within chunk {i}")
        pos=index.get_indexer(ids)
        require(not (pos<0).any(),f"{path.name}: unexpected Id")
        require(not seen[pos].any(),f"{path.name}: duplicate Id across chunks")
        seen[pos]=True
        codes=groupcodes[pos]
        if mod=="categorical":
            # Exact empty strings already mapped to null by parser.
            observed=d[features].notna().to_numpy(dtype=bool)
            nonfinite=None;iszero=None;values=None
        else:
            values=d[features].to_numpy(dtype=np.float64,copy=False)
            observed=np.isfinite(values)
            nonfinite=np.isinf(values)
            iszero=values==0
        rc=observed.sum(axis=1,dtype=np.int64)
        for t in np.unique(codes):
            q=codes==t; n_q=int(q.sum())
            rows[t]+=n_q
            obs[t]+=observed[q].sum(axis=0,dtype=np.int64)
            coverage[t]+=np.bincount(rc[q],minlength=k+1)
            if mod!="categorical":
                inf[t]+=nonfinite[q].sum(axis=0,dtype=np.int64)
                zero[t]+=iszero[q].sum(axis=0,dtype=np.int64)
            if fit_sum is not None and t==CODE["fit"]:
                # Only Fit records contribute. Do not impute or learn on any other split.
                v=values[q]
                fit_sum+=np.sum(v,axis=0,where=np.isfinite(v),initial=0,dtype=np.float64)
                require(np.isfinite(fit_sum).all(),"Overflow in fit-only Numeric sum")
        mw.add(ids,codes,observed,rc)
        done+=len(ids)
        if i==1 or i%max(1,args.log_chunks)==0:
            log(f"{path.name}: {done:,}/{n:,} ({100*done/n:.1f}%)")
        del d,observed,nonfinite,iszero,values
    require(done==n and seen.all(),f"{path.name}: Id coverage incomplete")
    require(np.array_equal(rows,np.bincount(groupcodes,minlength=g)),f"{path.name}: split count mismatch")
    require((obs>=0).all() and (obs<=rows[:,None]).all(),f"{path.name}: invalid observation counts")
    require(np.array_equal(coverage.sum(axis=1),rows),f"{path.name}: coverage row mismatch")
    require(np.array_equal(coverage@np.arange(k+1,dtype=np.int64),obs.sum(axis=1)),
            f"{path.name}: row-vs-feature observation totals mismatch")
    require((inf<=rows[:,None]-obs).all() and (zero<=obs).all(),
            f"{path.name}: infinity/zero counters invalid")
    records=mw.finish()
    if not args.no_masks:
        require(mw.total==n and sum(r["observed_cells"] for r in records)==int(obs.sum()),
                f"{path.name}: exported masks incomplete")
    return dict(rows=rows,obs=obs,inf=inf,zero=zero,coverage=coverage,
                fit_sum=fit_sum,mask_records=records)


def tables(results,features,sparse_pct,min_observed):
    detail=[];aggregate=[];row_hist=[];policy=[];shift=[]
    for m in MODS:
        cols=features[m];k=len(cols)
        a=results[("train",m)];b=results[("test",m)]
        R=a["rows"]+b["rows"]
        O=a["obs"]+b["obs"]
        I=a["inf"]+b["inf"]
        Z=a["zero"]+b["zero"]
        H=a["coverage"]+b["coverage"]
        jfit=CODE["fit"];nfit=int(R[jfit])
        for g in GROUPS:
            i=CODE[g];n=int(R[i]);total=n*k;known=int(O[i].sum())
            aggregate.append(dict(split=g,modality=m,rows=n,features=k,cells=total,
                observed_cells=known,missing_cells=total-known,missing_pct=pct(total-known,total),
                infinite_cells=int(I[i].sum()) if m!="categorical" else None,
                observed_zero_cells=int(Z[i].sum()) if m!="categorical" else None,
                products_all_missing=int(H[i,0]),
                products_any_observed=n-int(H[i,0]),
                products_all_observed=int(H[i,-1]),
                mean_observed_features=known/n if n else None))
            for c,num in enumerate(H[i]):
                if num:
                    row_hist.append(dict(split=g,modality=m,observed_features=c,products=int(num)))
            for j,f in enumerate(cols):
                o=int(O[i,j]);missing=n-o
                detail.append(dict(split=g,modality=m,feature=f,rows=n,observed=o,missing=missing,
                    missing_pct=pct(missing,n),infinity_count=int(I[i,j]) if m!="categorical" else None,
                    zero_count=int(Z[i,j]) if m!="categorical" else None))
        for j,f in enumerate(cols):
            o=int(O[jfit,j]);p=pct(nfit-o,nfit)
            mean=float(a["fit_sum"][j]/o) if m=="numeric" and o else None
            if mean is not None:require(math.isfinite(mean),"Invalid fitted mean")
            if o==0:
                risk="FIT_EMPTY_REVIEW"
            elif o<min_observed:
                risk="FIT_LOW_SUPPORT_REVIEW"
            elif p>=sparse_pct:
                risk="FIT_SPARSE_REVIEW"
            else:
                risk="STANDARD"
            policy.append(dict(modality=m,feature=f,fit_rows=nfit,fit_observed=o,fit_missing=nfit-o,
                fit_missing_pct=p,fit_numeric_mean=mean,
                missing_indicator_constant_on_fit=(o==0 or o==nfit),
                fit_only_risk=risk,
                default_action={"numeric":"PRESERVE_NAN_NATIVE_TREE","categorical":"PRESERVE_NULL_DISTINCT_FROM_TOKENS",
                                "date":"PRESERVE_ABSENT_TIMESTAMP_NO_IMPUTE"}[m],
                optional_numeric_action=("FIT_MEAN_AVAILABLE" if o else "NO_FIT_MEAN_REVIEW") if m=="numeric" else "NOT_APPLICABLE",
                automatic_drop=False))
            for g in ("validation","holdout","test"):
                i=CODE[g];n=int(R[i]);gp=pct(n-int(O[i,j]),n)
                shift.append(dict(modality=m,feature=f,comparison=g,fit_missing_pct=p,other_missing_pct=gp,
                    difference_pp=gp-p if gp is not None else None,
                    evidence_type="DESCRIPTIVE_ONLY; NOT_FEATURE_SELECTION"))
    return list(map(pd.DataFrame,(detail,aggregate,row_hist,policy,shift)))


def plots(stage,agg,policy):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib not installed; skipping plots")
        return []
    saved=[]
    colors=["#2878a9","#db8a37","#359069","#8d6bb1"]
    fig,ax=plt.subplots(figsize=(10,5))
    v=np.arange(3);width=.19
    for i,g in enumerate(ACTIVE):
        x=agg[agg.split==g].set_index("modality").loc[list(MODS),"missing_pct"]
        ax.bar(v+(i-1.5)*width,x,width,label=g,color=colors[i])
    ax.set(xticks=v,xticklabels=MODS,ylim=(0,105),ylabel="Missing cells (%)",
           title="Missingness across frozen chronological splits")
    ax.legend();fig.tight_layout();fig.savefig(stage/"P01_missing_by_split.png",dpi=150)
    plt.close(fig);saved.append("P01_missing_by_split.png")
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=False)
    edges=[0,20,40,60,80,90,95,99,100.000001]
    for ax,m in zip(axs,MODS):
        x=policy[policy.modality==m].fit_missing_pct
        ax.hist(x,bins=edges,color="#2878a9",edgecolor="white")
        ax.set(title=m,xlabel="Fit missing cells (%)",ylabel="Features")
    fig.suptitle("Fit-only distribution of feature sparsity")
    fig.tight_layout();fig.savefig(stage/"P02_fit_missing_distribution.png",dpi=150)
    plt.close(fig);saved.append("P02_fit_missing_distribution.png")
    fig,ax=plt.subplots(figsize=(10,5))
    for i,g in enumerate(ACTIVE):
        x=agg[agg.split==g].set_index("modality").loc[list(MODS)]
        ax.bar(v+(i-1.5)*width,100*x.products_all_missing/x.rows,width,label=g,color=colors[i])
    ax.set(xticks=v,xticklabels=MODS,ylabel="Products with entire modality missing (%)",
           title="Row-level missing coverage (diagnostic)")
    ax.legend();fig.tight_layout();fig.savefig(stage/"P03_all_missing_products.png",dpi=150)
    plt.close(fig);saved.append("P03_all_missing_products.png")
    return saved


def report(summary,agg):
    lines=["# Missing Value Handling — Bosch V3","","**Status:** "+summary["status"],"",
           "## Phương pháp và phạm vi","",
           "- Giữ NaN cho mô hình cây hỗ trợ missing; +/-inf được xem là missing, không đồng nhất zero với NaN.",
           "- Categorical: null và ô trống là thiếu; giữ nguyên mã literal, không điền mode hoặc encode tại bước này.",
           "- Date: không điền trung bình/0 cho sự kiện không ghi nhận. Zero timestamp là giá trị hợp lệ.",
           "- Mean Numeric chỉ học từ Fit, lưu để dùng tùy chọn với model cần impute; cột Fit rỗng không có mean.",
           "- Không tự động loại thuộc tính. Các nhãn sparse/empty là đề xuất rà soát Fit-only.",
           "- Không sử dụng nhãn hoặc giá trị mã hóa từ cache EDA. Không chọn đặc trưng từ Holdout/Test.",
           "", "## Tỷ lệ thiếu theo các tập chính","",
           "| Split | Modality | Rows | Missing cells (%) | Products all missing |",
           "| --- | --- | ---: | ---: | ---: |"]
    for r in agg[agg.split.isin(ACTIVE)].itertuples():
        lines.append(f"| {r.split} | {r.modality} | {r.rows:,} | {r.missing_pct:.6f} | {r.products_all_missing:,} |")
    lines += ["","## Chính sách Fit-only","",
              f"- Cột không quan sát trên Fit: {summary['fit_empty_features']:,}.",
              f"- Cột thiếu >= {summary['sparse_threshold_pct']:g}% trên Fit: {summary['fit_sparse_features_including_empty']:,}.",
              f"- Cột Numeric có mean hợp lệ: {summary['numeric_means_available']:,}.",
              f"- Số shard missing masks: {summary['mask_shards']:,}.",
              "", "## Sử dụng trong bước tiếp theo","",
              "- 03_fit_missing_policy.csv là chính sách đóng băng; chỉ tìm tham số từ Fit.",
              "- Để đọc mask: lấy thứ tự cột từ mask_schema.json, dùng np.unpackbits(observed_bits, axis=1, bitorder='little', count=feature_count). 1=observed, 0=missing.",
              "- Mỗi shard gồm ids, partition_code, observed_bits và observed_count. Dùng Id để ghép, không giả định thứ tự hàng.",
              "- Các mask được quan sát hồi cứu toàn bản ghi; dự đoán sớm cần dựng mask as-of, không dùng thông tin tương lai.",
              "- Không xuất ma trận feature hoàn chỉnh; raw không sửa. Hàm apply_numeric_policy tái sử dụng mean Fit-only hoặc giữ NaN ở bước materialization/mô hình.",
              "- Validation/Holdout/Test missing-rate chỉ là chẩn đoán drift; không tối ưu theo các tập này ở bước này.",
              ""]
    return "\n".join(lines)


def run(args):
    start=time.time()
    root=args.root.resolve()
    raw=(args.raw_dir or root/"data/raw").resolve()
    split_dir=(args.split_dir or root/"results/data_preparation/data_splitting").resolve()
    out=(args.output_dir or root/"results/data_preparation/missing_value_handling").resolve()
    for protected in (raw,split_dir,(root/"results/data_understanding").resolve()):
        require(not (out==protected or out.is_relative_to(protected) or protected.is_relative_to(out)),
                "Output directory must be separate from raw, splitting, and EDA sources")
    s,lookup,split_info=load_split(split_dir)
    paths={(st,m):raw/f"{st}_{m}.csv" for st in ("train","test") for m in MODS}
    fingerprints={f"{st}_{m}":fp(p) for (st,m),p in paths.items()}
    require(fingerprints==s["configuration"]["source_fingerprints"],
            "Raw file metadata differs from data_splitting; rebuild splitting first")
    headers={(st,m):header(p,st,m) for (st,m),p in paths.items()}
    features={m:headers[("train",m)] for m in MODS}
    require(sum(map(len,features.values()))==s["raw_features"],"Feature count mismatch")
    require(all(set(headers[("test",m)])==set(features[m]) for m in MODS),"Train/Test schema mismatch")
    require(all(len(f)<65536 for f in features.values()),"Too many features for uint16 observed_count")
    config=dict(version=VERSION,source_fingerprints=fingerprints,**split_info,
                sparse_threshold_pct=args.sparse_pct,min_observed=args.min_observed,
                masks_enabled=not args.no_masks,shard_rows=args.shard_rows,
                tables_only=args.tables_only)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        old=out/"00_summary.json";om=out/"09_output_manifest.csv"
        require(old.is_file() and js(old).get("stage")=="missing_value_handling",
                "Existing output not recognized as missing_value_handling; will not overwrite")
        prev=js(old)
        if not args.force:
            if (prev.get("status")=="DONE" and prev.get("configuration")==config and om.is_file()
                    and sha(om)==prev.get("output_manifest_sha256")):
                mf=pd.read_csv(om)
                if len(mf) and not mf.relative_path.duplicated().any() and all(
                    (out/r.relative_path).resolve().is_relative_to(out)
                    and (out/r.relative_path).is_file()
                    and sha(out/r.relative_path)==r.sha256 for r in mf.itertuples()):
                    log("Existing DONE output verified; no changes made")
                    print(json.dumps(prev,indent=2,ensure_ascii=False),flush=True);return
            raise FileExistsError("Existing output differs or is invalid; use --force to preserve backup and rebuild")
    if not args.no_masks:
        # Conservative estimate assumes no compression plus row-level metadata.
        estimated=(s["train_rows"]+s["test_rows"])*sum((len(f)+7)//8+11 for f in features.values())
        free=shutil.disk_usage(out.parent).free
        require(free>=estimated+64*1024**2,
                f"Insufficient disk for mask export (conservative {estimated/1024**3:.2f} GiB + headroom). "
                "Free disk or use --no-masks for policy/report only.")
        log(f"Mask disk estimate before compression: {estimated/1024**3:.2f} GiB")
    stage=Path(tempfile.mkdtemp(prefix=".missing_value_",dir=out.parent))
    try:
        results={};source_report=[];mask_records=[]
        for mod in MODS:
            for split in ("train","test"):
                path=paths[(split,mod)];index,codes=lookup[split]
                r=scan_source(path,split,mod,features[mod],index,codes,stage,args)
                results[(split,mod)]=r
                require(fp(path)==fingerprints[f"{split}_{mod}"],f"{path.name} changed during scan")
                mask_records+=r["mask_records"]
                source_report.append(dict(source=split,modality=mod,path=str(path),
                    rows=len(index),features=len(features[mod]),read_raw_values=True,
                    fit_rows=int(r["rows"][CODE["fit"]]),size_bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
        detail,agg,hist,policy,shift=tables(results,features,args.sparse_pct,args.min_observed)
        checks=[]
        def check(name,ok,details=""):
            checks.append(dict(check=name,status="PASS" if ok else "FAIL",details=str(details)))
            require(ok,"Validation failed: "+name)
        for g in GROUPS:
            d=agg[agg.split==g]
            check(f"{g}_modality_row_counts",len(d)==3 and (d.rows==s["split_rows"][g]).all())
        check("feature_policy_unique",len(policy)==s["raw_features"] and not policy.duplicated(["modality","feature"]).any())
        check("policy_fitted_on_fit_counts",(policy.fit_rows==s["split_rows"]["fit"]).all()
              and (policy.fit_observed+policy.fit_missing==policy.fit_rows).all())
        check("all_feature_cell_counts",((detail.observed+detail.missing)==detail.rows).all())
        check("zero_remains_observed",bool((detail.zero_count.fillna(0)<=detail.observed).all()))
        check("infinity_is_missing",bool((detail.infinity_count.fillna(0)<=detail.missing).all()))
        check("categorical_and_date_not_imputed",policy.loc[policy.modality!="numeric","fit_numeric_mean"].isna().all())
        numeric=policy[policy.modality=="numeric"]
        check("numeric_fit_means_only_with_observed_values",
              np.array_equal(numeric.fit_numeric_mean.notna().to_numpy(),(numeric.fit_observed>0).to_numpy()))
        check("no_feature_dropped",not policy.automatic_drop.any())
        check("each_source_Id_verified",len(source_report)==6)
        check("masks_complete_or_explicitly_disabled",args.no_masks or
              sum(r["rows"] for r in mask_records)==3*(s["train_rows"]+s["test_rows"]),
              "Disabled by --no-masks" if args.no_masks else f"{len(mask_records)} shards")
        check("source_fingerprints_unchanged",all(fp(p)==fingerprints[f"{st}_{m}"] for (st,m),p in paths.items()))
        _,_,end_split_info=load_split(split_dir)
        check("split_manifest_unchanged",end_split_info==split_info)
        # Unit-level application sanity: genuine 0 remains, NaN stays native,
        # optional mean is frozen and Fit-empty does not use non-Fit data.
        sample=pd.DataFrame([dict(modality="numeric",feature="x",fit_observed=1,fit_numeric_mean=3.0),
                             dict(modality="numeric",feature="z",fit_observed=0,fit_numeric_mean=None)])
        a0,z0=apply_numeric_policy([[0,np.nan],[np.inf,np.nan]],["x","z"],sample,"native")
        a1,z1=apply_numeric_policy([[0,np.nan],[np.inf,np.nan]],["x","z"],sample,"mean")
        check("normalization_and_fit_policy_self_check",a0[0,0]==0 and np.isnan(a0[1,0])
              and a1[1,0]==3 and np.isnan(a1[1,1]) and np.array_equal(z0,z1))
        put_csv(stage/"01_feature_missing_by_split.csv",detail)
        put_csv(stage/"02_split_modality_summary.csv",agg)
        put_csv(stage/"03_fit_missing_policy.csv",policy)
        put_csv(stage/"04_row_coverage_histogram.csv",hist)
        put_csv(stage/"05_missing_shift_diagnostic.csv",shift)
        put_csv(stage/"06_validation_checks.csv",checks)
        put_csv(stage/"07_source_manifest.csv",source_report)
        put_csv(stage/"08_mask_manifest.csv",mask_records,
                ["source","modality","relative_path","rows","observed_cells","feature_count","bytes","sha256"])
        put_json(stage/"mask_schema.json",dict(format_version=1,masks_enabled=not args.no_masks,
                bitorder="little",one_means="observed",zero_means="missing",partition_codes=CODE,
                features=features,source_split_assignment_sha256=split_info["split_assignment_sha256"],
                arrays={"ids":"int64","partition_code":"uint8","observed_bits":"uint8, packed columns",
                        "observed_count":"uint16, number of observed features per row"}))
        saved=[] if args.tables_only else plots(stage,agg,policy)
        def group_metrics(g):
            d=agg[agg.split==g];total=int(d.cells.sum());miss=int(d.missing_cells.sum())
            return dict(rows=s["split_rows"][g],missing_pct=pct(miss,total),
                        modality_missing_pct={r.modality:r.missing_pct if pd.notna(r.missing_pct) else None for r in d.itertuples()})
        result=dict(status="DONE",stage="missing_value_handling",raw_features=len(policy),
            fit_rows=s["split_rows"]["fit"],validation_rows=s["split_rows"]["validation"],
            holdout_rows=s["split_rows"]["holdout"],test_rows=s["test_rows"],
            all_source_rows=s["train_rows"]+s["test_rows"],features_by_modality={m:len(features[m]) for m in MODS},
            split_missing={g:group_metrics(g) for g in GROUPS},
            fit_empty_features=int((policy.fit_observed==0).sum()),
            fit_empty_by_modality={m:int(((policy.modality==m)&(policy.fit_observed==0)).sum()) for m in MODS},
            sparse_threshold_pct=args.sparse_pct,
            fit_sparse_features_including_empty=int((policy.fit_missing_pct>=args.sparse_pct).sum()),
            fit_low_observed_nonempty=int(((policy.fit_observed>0)&(policy.fit_observed<args.min_observed)).sum()),
            numeric_means_available=int(numeric.fit_numeric_mean.notna().sum()),
            numeric_means_unavailable=int(numeric.fit_numeric_mean.isna().sum()),
            infinity_cells_normalized_as_missing_in_policy=int(agg.infinite_cells.fillna(0).sum()),
            mask_shards=len(mask_records),mask_bytes=sum(r["bytes"] for r in mask_records),
            masks_written=not args.no_masks,source_files_scanned=6,checks_passed=len(checks),checks_failed=0,
            raw_files_modified=False,automatic_feature_removal=False,numeric_mean_imputation_applied_to_saved_matrix=False,
            date_imputation_applied=False,categorical_encoding_applied=False,labels_used_for_fit_policy=False,
            test_used_to_fit=False,configuration=config,plots=saved,seconds=round(time.time()-start,2),
            notes=["No complete transformed feature matrix is materialized in this step; masks and frozen policy are the artifacts.",
                   "Cache EDA feature encodings are not reused; raw CSVs scanned in chunks.",
                   "Mean is optional for numeric-only models; native NaN is the primary policy.",
                   "Purged/undated and official Test rows are audited and masked but not used to learn parameters.",
                   "The mask is retrospective; for early prediction build it from available events only.",
                   "Holdout/Test missing-rate diagnostics are not used for automatic feature selection."])
        (stage/"MISSING_VALUE_REPORT.md").write_text(report(result,agg),encoding="utf-8")
        manifest=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,
                       sha256=sha(p)) for p in sorted(stage.rglob("*")) if p.is_file()]
        put_csv(stage/"09_output_manifest.csv",manifest)
        result["output_manifest_sha256"]=sha(stage/"09_output_manifest.csv")
        put_json(stage/"00_summary.json",result)
        require(all(fp(p)==fingerprints[f"{st}_{m}"] for (st,m),p in paths.items())
                and sha(split_dir/"00_summary.json")==split_info["split_summary_sha256"]
                and sha(split_dir/"01_split_manifest.csv")==split_info["split_assignment_sha256"]
                and sha(split_dir/"06_output_manifest.csv")==split_info["split_output_manifest_sha256"],
                "Inputs changed before publishing")
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            require(not backup.exists(),"Backup path exists")
            out.rename(backup)
        try:
            stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Previous output preserved at "+str(backup))
        log(f"DONE: {len(checks)}/{len(checks)} validation checks; {out}")
        print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    finally:
        if stage.exists():shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--raw-dir",type=Path,default=None)
    p.add_argument("--split-dir",type=Path,default=None)
    p.add_argument("--output-dir",type=Path,default=None)
    p.add_argument("--chunksize",type=int,default=4000)
    p.add_argument("--categorical-chunksize",type=int,default=2000)
    p.add_argument("--shard-rows",type=int,default=20000)
    p.add_argument("--log-chunks",type=int,default=20)
    p.add_argument("--sparse-pct",type=float,default=99.0)
    p.add_argument("--min-observed",type=int,default=100)
    p.add_argument("--no-masks",action="store_true",help="Report and frozen fit policy only; skip mask export")
    p.add_argument("--tables-only",action="store_true",help="Skip plotting, retain masks unless --no-masks")
    p.add_argument("--force",action="store_true",help="Back up previous output and rebuild")
    a=p.parse_args()
    if (min(a.chunksize,a.categorical_chunksize,a.shard_rows,a.log_chunks,a.min_observed)<1
            or not math.isfinite(a.sparse_pct) or not 0<=a.sparse_pct<=100):
        p.error("Invalid chunk sizes or review thresholds")
    try:run(a)
    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as exc:
        log(f"FAILED: {exc}")
        raise SystemExit(2)


if __name__=="__main__":
    main()
