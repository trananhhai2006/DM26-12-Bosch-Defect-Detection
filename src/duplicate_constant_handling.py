# -*- coding: utf-8 -*-
"""Bosch V3 Data Preparation 03: duplicate and constant feature handling.

Run: python -u src/duplicate_constant_handling.py
Requires numpy, pandas; matplotlib optional. Requires DONE data_splitting and
missing_value_handling (with masks), and finalized EDA candidate report.

All decisions use Fit only. Reuses train mask shards (verified hashes),
aligns by Id, and scans only the three raw Train CSVs in chunks. Values are
kept temporarily as compact per-column observed arrays on disk; no dense
full-feature matrix or Test values are loaded. Exact comparisons use both
identical masks and identical observed values; hashes are only candidate
indexes. Near-constant means a dominant literal/value among observed Fit
rows, not dominance of NaN. No raw columns are physically deleted.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

VERSION=1
STAGE="duplicate_constant_handling"
MODS=("numeric","categorical","date")
RE={"numeric":re.compile(r"^(L\d+_S\d+)_F\d+$"),
    "categorical":re.compile(r"^(L\d+_S\d+)_F\d+$"),
    "date":re.compile(r"^(L\d+_S\d+)_D\d+$")}
BITS=np.array([bin(i).count("1") for i in range(256)],dtype=np.uint8)
GROUPS=("fit","validation","holdout","purged_fit","purged_validation","undated_train","test")


def log(s):
    print(time.strftime("[%H:%M:%S]"),s,flush=True)


def need(ok,msg):
    if not ok:raise ValueError(msg)


def fp(p):
    s=p.stat()
    return [str(p.resolve()),s.st_size,s.st_mtime_ns]


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def js(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def put_json(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def csv(p,d,columns=None):
    if not isinstance(d,pd.DataFrame):d=pd.DataFrame(d,columns=columns)
    d.to_csv(p,index=False,encoding="utf-8-sig")


def station(mod,f):
    a=RE[mod].fullmatch(f)
    need(a is not None,"Unexpected feature name: "+str(f))
    return a.group(1)


def verify_manifest(folder,summary,filename):
    p=folder/filename
    need(p.is_file() and sha(p)==summary["output_manifest_sha256"],"Output manifest hash mismatch: "+str(p))
    d=pd.read_csv(p,dtype={"relative_path":str,"sha256":str})
    need({"relative_path","sha256","bytes"}<=set(d.columns) and not d.relative_path.duplicated().any(),"Invalid manifest "+str(p))
    return d.set_index("relative_path")


def file_in_manifest(folder, manifest, name):
    q=(folder/name).resolve()
    need(q.is_relative_to(folder.resolve()) and name in manifest.index and q.is_file(),
         "Missing/unsafe prerequisite: "+str(q))
    r=manifest.loc[name]
    need(q.stat().st_size==int(r["bytes"]) and sha(q)==r.sha256,"File hash/size mismatch: "+str(q))
    return q


def read_prerequisites(root,raw,split_dir,missing_dir,eda_dir):
    sp=split_dir/"00_summary.json";mp=missing_dir/"00_summary.json"
    ep=eda_dir/"00_summary.json";cp=eda_dir/"04_duplicate_candidates.csv"
    for p in (sp,mp,ep,cp):need(p.is_file(),"Missing prerequisite "+str(p))
    s,m,e=js(sp),js(mp),js(ep)
    need(s["status"]==m["status"]==e["status"]=="DONE","All prerequisite stages must be DONE")
    need(s["checks_failed"]==m["checks_failed"]==0 and m.get("masks_written") is True,
         "Missing masks or failed prerequisite checks")
    need(m["stage"]=="missing_value_handling","Wrong missing stage summary")
    need(m["fit_rows"]==s["split_rows"]["fit"] and m["raw_features"]==s["raw_features"]==e["raw_features"],
         "Prerequisite counts disagree")
    sm=verify_manifest(split_dir,s,"06_output_manifest.csv")
    mm=verify_manifest(missing_dir,m,"09_output_manifest.csv")
    assignment=file_in_manifest(split_dir,sm,"01_split_manifest.csv")
    fit_path=file_in_manifest(split_dir,sm,"ids/fit.csv")
    policy_path=file_in_manifest(missing_dir,mm,"03_fit_missing_policy.csv")
    masks_path=file_in_manifest(missing_dir,mm,"08_mask_manifest.csv")
    schema_path=file_in_manifest(missing_dir,mm,"mask_schema.json")
    need(sha(sp)==m["configuration"]["split_summary_sha256"]
         and sha(assignment)==m["configuration"]["split_assignment_sha256"]
         and sha(split_dir/"06_output_manifest.csv")==m["configuration"]["split_output_manifest_sha256"],
         "Missing policy refers to a different split")
    fit=pd.read_csv(fit_path,dtype={"Id":"int64"})
    need(list(fit.columns)==["Id"] and fit.Id.is_unique and len(fit)==m["fit_rows"],"Invalid Fit Id file")
    fit_ids=np.sort(fit.Id.to_numpy())
    full=pd.read_csv(assignment,dtype={"Id":"int64","split":str,"source":str})
    need(set(full.columns)=={"Id","split","source"} and full.Id.is_unique
         and full.split.isin(GROUPS).all() and full.source.isin(["train","test"]).all()
         and (full.source.eq("test")==full.split.eq("test")).all(),"Invalid split assignments")
    need(np.array_equal(np.sort(full.loc[full.split.eq("fit"),"Id"].to_numpy()),fit_ids),"Fit IDs differ from assignment")
    fulltrain=full[full.source=="train"]
    need(len(fulltrain)==s["train_rows"] and int(full.source.eq("test").sum())==s["test_rows"],"Source rows mismatch")
    schema=js(schema_path)
    need(schema["format_version"]==1 and schema["bitorder"]=="little"
         and schema["masks_enabled"] and schema["one_means"]=="observed"
         and schema["source_split_assignment_sha256"]==sha(assignment),"Unsupported mask schema")
    codes=schema["partition_codes"]
    need(set(codes)==set(GROUPS) and set(codes.values())==set(range(len(GROUPS))),"Invalid partition codes")
    train_idx=pd.Index(fulltrain.Id.to_numpy())
    train_codes=fulltrain.split.map(codes).to_numpy(dtype=np.uint8)
    del full,fulltrain
    features=schema["features"]
    need(set(features)==set(MODS) and sum(map(len,features.values()))==m["raw_features"],"Feature schema mismatch")
    p=pd.read_csv(policy_path,encoding="utf-8-sig")
    need(not p.duplicated(["modality","feature"]).any() and len(p)==m["raw_features"],"Invalid Fit missing policy")
    need((p.fit_rows==len(fit_ids)).all() and (p.fit_observed>=0).all()
         and (p.fit_observed+p.fit_missing==p.fit_rows).all(),"Fit counts invalid")
    for mod in MODS:
        need(len(features[mod])==len(set(features[mod]))
             and set(p.loc[p.modality==mod,"feature"])==set(features[mod]),"Feature lists differ")
        for f in features[mod]:station(mod,f)
    masks=pd.read_csv(masks_path,dtype={"relative_path":str,"sha256":str})
    need(not masks.relative_path.duplicated().any() and len(masks)==m["mask_shards"],"Mask metadata mismatch")
    need(masks.source.isin(["train","test"]).all() and masks.modality.isin(MODS).all(),"Unknown mask source/modality")
    for mod in MODS:
        for split,n in [("train",s["train_rows"]),("test",s["test_rows"])]:
            q=masks[(masks.modality==mod)&(masks.source==split)]
            need(len(q)>0 and q.rows.sum()==n and (q.feature_count==len(features[mod])).all(),"Incomplete mask metadata")
    candidates=pd.read_csv(cp,encoding="utf-8-sig")
    need({"modality","feature_a","feature_b","relationship"}<=set(candidates.columns)
         and len(candidates)==e["duplicate_candidate_pairs"],"EDA candidate report mismatch")
    paths={f"{st}_{mod}":raw/f"{st}_{mod}.csv" for st in ("train","test") for mod in MODS}
    signatures={k:fp(v) for k,v in paths.items()}
    need(signatures==m["configuration"]["source_fingerprints"]==s["configuration"]["source_fingerprints"],
         "Raw fingerprints changed; rebuild previous stages first")
    for mod in MODS:
        h=pd.read_csv(paths["train_"+mod],nrows=0).columns.tolist()
        expected={"Id",*features[mod]}
        if mod=="numeric":expected.add("Response")
        need(set(h)==expected and len(h)==len(expected),"Train CSV schema changed")
    hashes=dict(split_summary_sha256=sha(sp),split_assignment_sha256=sha(assignment),
        fit_ids_sha256=sha(fit_path),missing_summary_sha256=sha(mp),
        missing_output_manifest_sha256=sha(missing_dir/"09_output_manifest.csv"),
        eda_summary_sha256=sha(ep),eda_candidates_sha256=sha(cp))
    return dict(s=s,m=m,e=e,features=features,fit_ids=fit_ids,train_idx=train_idx,
                train_codes=train_codes,codes=codes,fit_policy=p,mask_meta=masks,
                manifest=mm,candidates=candidates,paths=paths,signatures=signatures,hashes=hashes,
                sha_paths={k:q for k,q in zip(hashes,[sp,assignment,fit_path,mp,missing_dir/"09_output_manifest.csv",ep,cp])})


def load_fit_masks(mod, info, missing_dir):
    """Load packed Fit rows aligned to sorted Fit Id, verifying shard coverage."""
    f=info["features"][mod];n=len(info["fit_ids"]);width=(len(f)+7)//8
    packed=np.empty((n,width),dtype=np.uint8)
    seen_fit=np.zeros(n,bool)
    seen_train=np.zeros(len(info["train_idx"]),bool)
    fi=pd.Index(info["fit_ids"])
    rows=info["mask_meta"].query("source == 'train' and modality == @mod")
    for r in rows.itertuples():
        p=file_in_manifest(missing_dir,info["manifest"],r.relative_path)
        need(r.sha256==info["manifest"].loc[r.relative_path,"sha256"] and int(r.bytes)==p.stat().st_size,
             "Mask manifest inconsistent with outer manifest")
        with np.load(p,allow_pickle=False) as z:
            ids=z["ids"];code=z["partition_code"];x=z["observed_bits"];counts=z["observed_count"]
        need(ids.ndim==1 and np.issubdtype(ids.dtype,np.integer)
             and code.shape==counts.shape==ids.shape and x.shape==(len(ids),width)
             and x.dtype==np.uint8 and len(ids)==r.rows and pd.Index(ids).is_unique,"Malformed mask shard")
        pos=info["train_idx"].get_indexer(ids)
        need(not (pos<0).any() and not seen_train[pos].any(),"Mask unknown/duplicate Train Id")
        seen_train[pos]=True
        need(np.array_equal(code,info["train_codes"][pos]),"Mask partition codes mismatch")
        need(np.array_equal(BITS[x].sum(axis=1),counts) and int(counts.sum(dtype=np.int64))==r.observed_cells,
             "Mask bit-count mismatch")
        if len(f)%8:need(not (x[:,-1] >> (len(f)%8)).any(),"Mask padding bits not zero")
        take=code==info["codes"]["fit"];ii=fi.get_indexer(ids[take])
        need(not (ii<0).any() and not seen_fit[ii].any(),"Duplicate/unrecognized Fit mask Id")
        seen_fit[ii]=True
        packed[ii]=x[take]
    need(seen_train.all() and seen_fit.all(),"Incomplete train/Fit mask shards")
    log(f"{mod}: {len(rows)} train mask shards verified, {n:,} Fit rows")
    return packed


class MaskGroups:
    """Exact, canonical Fit-ID ordered masks across all modalities."""
    def __init__(self,path,features,n):
        self.n=n
        self.data=np.memmap(path,mode="w+",dtype=np.uint8,
                            shape=(sum(map(len,features.values())),(n+7)//8))
        self.lookup=defaultdict(list)
        self.members=defaultdict(list)
        self.count=0
        self.next_row=0

    def register(self,mod,features,rows,observed_expected):
        ans=[];k=len(features)
        # Read small byte blocks, transpose to per-feature canonical packed masks.
        for a in range(0,rows.shape[1],4):
            b=min(a+4,rows.shape[1]);j0=a*8
            u=np.unpackbits(rows[:,a:b],axis=1,bitorder="little",count=min((b-a)*8,k-j0))
            need(np.array_equal(u.sum(axis=0,dtype=np.int64),observed_expected[j0:j0+u.shape[1]]),
                 "Packed mask-observation count differs from Fit policy")
            cols=np.packbits(u,axis=0,bitorder="little").T
            for j,z in enumerate(cols):
                fi=j0+j;row=self.next_row;self.next_row+=1
                self.data[row]=z
                h=hashlib.sha256(self.data[row].tobytes()).digest()
                match=None
                for r,group in self.lookup[h]:
                    if np.array_equal(self.data[r],self.data[row]):
                        match=group;break
                if match is None:
                    self.count+=1;match=f"M{self.count:05d}"
                    self.lookup[h].append((row,match))
                self.members[match].append((mod,features[fi]))
                ans.append(match)
            del u,cols
        need(len(ans)==k,"Mask group count mismatch")
        return ans

    def close(self):
        self.data.flush()
        self.data._mmap.close()


def full_fit_scan(mod,info,fit_packed,counts,work,args):
    """Fit-only observed values in raw row order, compact sparse column storage.

    Same-modality exact mask equality implies matched missing locations in the
    common raw row order. Values are then exactly compared as stored literals
    (shared categorical vocabulary) or float64, not merely hashed.
    """
    cols=info["features"][mod];K=len(cols);n=len(info["fit_ids"])
    offsets=np.concatenate(([0],np.cumsum(counts,dtype=np.int64)))
    dt=np.int32 if mod=="categorical" else np.float64
    vp=work/f"{mod}_observed.bin"
    store=np.memmap(vp,mode="w+",dtype=dt,shape=(max(int(offsets[-1]),1),))
    try:
        cursor=offsets[:-1].copy()
        seen=np.zeros(len(info["train_idx"]),bool)
        fit_seen=np.zeros(n,bool)
        ixfit=pd.Index(info["fit_ids"])
        global_vocab={} # Fit raw literals only, common encoding across categorical columns
        path=info["paths"]["train_"+mod]
        dtype={"Id":"int64",**dict.fromkeys(cols,str if mod=="categorical" else "float64")}
        opt=dict(usecols=["Id",*cols],dtype=dtype,
                 chunksize=args.categorical_chunksize if mod=="categorical" else args.chunksize,
                 low_memory=False)
        if mod=="categorical":opt.update(keep_default_na=False,na_values=[""])
        else:opt.update(float_precision="round_trip")
        log(f"{mod}: scan Train CSV; Fit observed storage {int(offsets[-1])*np.dtype(dt).itemsize/1024**2:.1f} MiB")
        scanned=0
        for i,df in enumerate(pd.read_csv(path,**opt),1):
            ids=df.Id.to_numpy();ii=info["train_idx"].get_indexer(ids)
            need(pd.Index(ids).is_unique and not (ii<0).any() and not seen[ii].any(),"Duplicate/unknown raw Id")
            seen[ii]=True;scanned+=len(ids)
            isfit=info["train_codes"][ii]==info["codes"]["fit"]
            if isfit.any():
                selected=ixfit.get_indexer(ids[isfit])
                need(not (selected<0).any() and not fit_seen[selected].any(),"Fit Id coverage mismatch")
                fit_seen[selected]=True
                sub=df.loc[isfit,cols]
                if mod=="categorical":
                    observed=sub.notna().to_numpy(dtype=bool);x=sub.to_numpy(copy=False)
                else:
                    x=sub.to_numpy(dtype=np.float64,copy=False);observed=np.isfinite(x)
                rawpack=np.packbits(observed,axis=1,bitorder="little")
                need(np.array_equal(rawpack,fit_packed[selected]),"Raw Fit missing masks disagree with frozen masks")
                for j in range(K):
                    vals=x[observed[:,j],j]
                    if not len(vals):continue
                    if mod=="categorical":
                        # Exact string equality, not arbitrary per-column code equality.
                        local,tokens=pd.factorize(vals,sort=False)
                        need((local>=0).all(),"Unexpected category null")
                        lut=np.empty(len(tokens),dtype=np.int32)
                        for b,token in enumerate(tokens):
                            val=str(token)
                            if val not in global_vocab:
                                need(len(global_vocab)<np.iinfo(np.int32).max-1,"Vocabulary exceeds int32")
                                global_vocab[val]=len(global_vocab)+1
                            lut[b]=global_vocab[val]
                        vals=lut[local]
                    else:
                        # Signed zero compares equal; canonicalize before value hashing.
                        vals[vals==0]=0.0
                    end=int(cursor[j])+len(vals)
                    need(end<=offsets[j+1],"Observed values exceed Fit policy count")
                    store[cursor[j]:end]=vals;cursor[j]=end
                del sub,x,observed,rawpack
            if i==1 or i%args.log_chunks==0:
                log(f"{path.name}: {scanned:,}/{len(seen):,}; Fit {int(fit_seen.sum()):,}/{n:,}")
        need(seen.all() and fit_seen.all() and np.array_equal(cursor,offsets[1:]),"Incomplete Fit value scan")
        need(fp(path)==info["signatures"]["train_"+mod],"Raw source changed during scan")
        store.flush()
        return store,offsets,vp
    except BaseException:
        store._mmap.close()
        raise


def analyze_values(mod,cols,counts,mask_ids,store,offsets,near_pct,start_group):
    """Determine exact observed modes; comparison is exact after digest indexing."""
    result=[];buckets=defaultdict(list);members=defaultdict(list);groupnum=start_group
    for j,f in enumerate(cols):
        n=int(counts[j]);group=None;unique=0;dominant_n=0
        if n:
            v=store[offsets[j]:offsets[j+1]]
            if np.all(v==v[0]):
                unique=1;dominant_n=n
            else:
                u,c=np.unique(v,return_counts=True)
                unique=len(u);dominant_n=int(c.max())
                del u,c
            digest=hashlib.sha256(v.tobytes()).digest()
            b=(mask_ids[j],digest)
            for r,gr in buckets[b]:
                if np.array_equal(v,store[offsets[r]:offsets[r+1]]):
                    group=gr;break
            if group is None:
                groupnum+=1;group=f"V{groupnum:05d}";buckets[b].append((j,group))
            members[group].append(f)
            del v
        dominance=100*dominant_n/n if n else None
        quality=("FIT_EMPTY" if n==0 else "CONSTANT_OBSERVED" if unique==1
                 else "NEAR_CONSTANT_OBSERVED" if dominance>=near_pct else "VARIABLE")
        result.append(dict(modality=mod,feature=f,station=station(mod,f),fit_observed=n,
                           fit_unique_observed=unique,dominant_observed_count=dominant_n,
                           dominant_observed_pct=dominance,value_quality=quality,
                           value_group=group,mask_group=mask_ids[j]))
    return result,members,groupnum


def make_policy(stats,fit_policy,mask_members,value_members,nfit):
    d=pd.DataFrame(stats).merge(fit_policy[["modality","feature","fit_missing_pct","fit_only_risk"]],
                               on=["modality","feature"],how="left",validate="one_to_one")
    need(d.fit_missing_pct.notna().all(),"Missing Fit-only policy information")
    d["mask_constant_on_fit"]=(d.fit_observed==0)|(d.fit_observed==nfit)
    d["mask_group_size"]=d.mask_group.map({g:len(v) for g,v in mask_members.items()})
    d["value_group_size"]=d.value_group.map({g:len(v) for g,v in value_members.items()}).fillna(0).astype(int)
    # Only same modality + same station gets an optional representative.
    # Use stable source feature order (not EDA ranking or targets).
    value_rep={}
    v=d[d.value_group.notna()].groupby(["modality","station","value_group"],sort=False)
    for _,r in v:
        rep=r.feature.iloc[0]
        for x in r.feature:value_rep[(r.modality.iloc[0],x)]=rep
    # Variable masks only. Retain one indicator per identical same-modality,
    # same-station group. Date remains available for downstream engineering.
    mask_rep={}
    for (mod,st,g),r in d[~d.mask_constant_on_fit].groupby(["modality","station","mask_group"],sort=False):
        rep=r.feature.iloc[0]
        for x in r.feature:mask_rep[(mod,x)]=rep
    action=[];value_include=[];mask_include=[];reps=[];mreps=[];reasons=[]
    for r in d.itertuples():
        key=(r.modality,r.feature)
        rep=value_rep.get(key);mr=mask_rep.get(key)
        # All Date source columns are retained for engineering (no direct raw
        # timestamp or individual retrospective mask features in default list).
        if r.modality=="date":
            a="DATE_ENGINEERING_ONLY";val=False
            reason="Preserve original timestamps for fit-safe/as-of feature engineering"
        elif r.value_quality=="FIT_EMPTY":
            a="EXCLUDE_FIT_EMPTY";val=False
            reason="No observed Fit value; later observations do not justify selection"
        elif r.value_quality=="CONSTANT_OBSERVED":
            a="MASK_ONLY" if not r.mask_constant_on_fit else "EXCLUDE_CONSTANT"
            val=False;reason="Observed value constant; variable mask can carry signal"
        elif rep!=r.feature:
            a="EXCLUDE_EXACT_DUPLICATE_VALUE";val=False
            reason="Same station/modality, exact Fit mask and observed values"
        elif r.value_quality=="NEAR_CONSTANT_OBSERVED":
            a="KEEP_REVIEW_NEAR_CONSTANT";val=True
            reason="Rare values may be predictive; no automatic near-constant removal"
        else:
            a="KEEP_REVIEW_SPARSE" if r.fit_only_risk!="STANDARD" else "KEEP_VARIABLE"
            val=True;reason="Fit value varies; no label-based selection at this step"
        mask_ok=bool(r.modality!="date" and not r.mask_constant_on_fit and mr==r.feature)
        action.append(a);value_include.append(bool(val));mask_include.append(mask_ok)
        reps.append(rep);mreps.append(mr);reasons.append(reason)
    d["raw_value_action"]=action
    d["include_raw_value_default"]=value_include
    d["include_explicit_mask_default"]=mask_include
    d["value_representative"]=reps;d["mask_representative"]=mreps
    d["decision_reason"]=reasons
    d["retain_raw_source_for_engineering"]=True
    d["decision_scope"]="FIT_ONLY_RETROSPECTIVE_CANDIDATE"
    return d


def review_eda(candidates,d):
    index={(r.modality,r.feature):r for r in d.itertuples()}
    out=[]
    for c in candidates.itertuples():
        a=index.get((c.modality,c.feature_a));b=index.get((c.modality,c.feature_b))
        need(a is not None and b is not None,"EDA candidate not present in Fit schema")
        same_mask=a.mask_group==b.mask_group
        same_values=bool(a.fit_observed>0 and b.fit_observed>0 and a.value_group==b.value_group)
        kind=("EXACT_FIT_NONEMPTY" if same_values else "BOTH_FIT_EMPTY" if a.fit_observed==b.fit_observed==0
              else "SAME_MASK_DIFFERENT_VALUES" if same_mask else "DIFFERENT_MASK")
        out.append(dict(modality=c.modality,feature_a=c.feature_a,feature_b=c.feature_b,
                        prior_relationship=c.relationship,fit_relationship=kind,
                        same_station=a.station==b.station,same_mask_fit=same_mask,
                        exact_nonempty_value_fit=same_values,fit_observed_a=a.fit_observed,
                        fit_observed_b=b.fit_observed,
                        action="FIT_POLICY_ONLY; NEVER_DROP_FROM_EDA_CANDIDATE_ALONE"))
    return pd.DataFrame(out,columns=["modality","feature_a","feature_b","prior_relationship","fit_relationship",
                                    "same_station","same_mask_fit","exact_nonempty_value_fit",
                                    "fit_observed_a","fit_observed_b","action"])


def check_policy(d,info,review):
    checks=[]
    def check(name,ok,detail=""):
        checks.append(dict(check=name,status="PASS" if ok else "FAIL",details=str(detail)))
        need(ok,"Validation failed: "+name)
    check("all_source_feature_keys_unique",len(d)==info["m"]["raw_features"]
          and not d.duplicated(["modality","feature"]).any())
    check("all_fit_observed_counts_match_previous",int(d.fit_observed.sum())==int(info["fit_policy"].fit_observed.sum()))
    check("fit_empty_has_no_raw_value_or_explicit_mask",
          not d.loc[d.value_quality=="FIT_EMPTY",["include_raw_value_default","include_explicit_mask_default"]].any().any())
    check("constant_values_not_in_raw_value_list",not d.loc[d.value_quality=="CONSTANT_OBSERVED","include_raw_value_default"].any())
    check("constant_masks_not_in_explicit_mask_list",not d.loc[d.mask_constant_on_fit,"include_explicit_mask_default"].any())
    check("date_kept_for_engineering_only",not d.loc[d.modality=="date",["include_raw_value_default","include_explicit_mask_default"]].any().any()
          and d.loc[d.modality=="date","retain_raw_source_for_engineering"].all())
    check("all_raw_sources_retained",d.retain_raw_source_for_engineering.all())
    idx={(r.modality,r.feature):r for r in d.itertuples()}
    dropped=d[d.raw_value_action=="EXCLUDE_EXACT_DUPLICATE_VALUE"]
    ok=True
    for r in dropped.itertuples():
        rep=idx.get((r.modality,r.value_representative))
        ok &= bool(rep is not None and rep.station==r.station and rep.mask_group==r.mask_group
                   and rep.value_group==r.value_group and rep.include_raw_value_default)
    check("duplicate_value_representatives_exact_and_retained",ok,len(dropped))
    ok=True
    for r in d[(d.modality!="date")&~d.mask_constant_on_fit].itertuples():
        rep=idx.get((r.modality,r.mask_representative))
        ok &= bool(rep is not None and rep.station==r.station and rep.mask_group==r.mask_group
                   and rep.include_explicit_mask_default)
    check("every_variable_nondate_mask_has_retained_representative",ok)
    kept=d[d.include_raw_value_default]
    check("no_duplicate_raw_values_within_station_modality",
          not kept.duplicated(["modality","station","value_group"]).any())
    keptmask=d[d.include_explicit_mask_default]
    check("no_duplicate_explicit_masks_within_station_modality",
          not keptmask.duplicated(["modality","station","mask_group"]).any())
    check("all_eda_pairs_reviewed",len(review)==len(info["candidates"]))
    check("all_input_fingerprints_unchanged",all(fp(p)==info["signatures"][k] for k,p in info["paths"].items()))
    check("all_prerequisite_hashes_unchanged",all(sha(p)==info["hashes"][k] for k,p in info["sha_paths"].items()))
    return checks


def plots(stage,d):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:return []
    names=[]
    quality=["FIT_EMPTY","CONSTANT_OBSERVED","NEAR_CONSTANT_OBSERVED","VARIABLE"]
    p=d.groupby(["modality","value_quality"]).size().unstack(fill_value=0).reindex(index=MODS,columns=quality,fill_value=0)
    ax=p.plot.bar(stacked=True,figsize=(9,5),color=["#a5a5a5","#dc9561","#eac66e","#2878b5"])
    ax.set(ylabel="Features",xlabel="",title="Fit-only observed value quality");ax.tick_params(axis="x",rotation=0)
    ax.legend(title="Fit value quality");fig=ax.get_figure();fig.tight_layout();fig.savefig(stage/"P01_fit_value_quality.png",dpi=150);plt.close(fig);names.append("P01_fit_value_quality.png")
    t=d.groupby("modality").agg(raw_value_candidates=("include_raw_value_default","sum"),explicit_masks=("include_explicit_mask_default","sum"),
                                   original_features=("feature","size")).reindex(MODS)
    ax=t.plot.bar(figsize=(9,5),color=["#2878b5","#34936d","#a4a4a4"])
    ax.set(ylabel="Features",xlabel="",title="Retrospective candidate policy (Date reserved for engineering)")
    ax.tick_params(axis="x",rotation=0);fig=ax.get_figure();fig.tight_layout();fig.savefig(stage/"P02_default_feature_policy.png",dpi=150);plt.close(fig);names.append("P02_default_feature_policy.png")
    return names


def report(s,counts):
    r=["# Duplicate & Constant Feature Handling — Bosch V3","","**Status:** "+s["status"],"",
       "## Phương pháp Fit-only","",
       "- Dùng Missing Mask đã đóng băng, căn chỉnh theo Fit Id. Kiểm tra SHA-256 từng train shard.",
       "- Quét ba CSV Train theo chunk, chỉ tích lũy giá trị quan sát của Fit. Không đọc Response hoặc giá trị Test.",
       "- Cùng Missing Mask không đồng nghĩa trùng giá trị. Exact duplicate cần mask giống và mọi giá trị quan sát giống.",
       "- Chỉ gộp ứng viên raw value/mask trong cùng modality và station. Cặp trùng khác trạm chỉ ghi nhận.",
       "- Gần hằng: tỷ lệ modal value trên phần quan sát >= ngưỡng; giữ để rà soát, không loại vì thưa/gần hằng.",
       "- Cột hằng trên phần quan sát vẫn có thể có missing mask biến thiên; giữ đại diện mask nếu có.",
       "- Date giữ nguyên nguồn cho Feature Engineering; mặc định không đưa timestamp thô vào ma trận model.",
       "- Không xóa file/cột gốc. Candidate policy chỉ dành cho mô hình hồi cứu, chưa xác nhận prediction-time availability.",
       "", "## Kết quả","",
       "| Loại | Gốc | Fit rỗng | Hằng quan sát | Gần hằng | Raw value candidates | Mask candidates |",
       "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for x in counts.itertuples():
        r.append(f"| {x.modality} | {x.features:,} | {x.fit_empty:,} | {x.constant_observed:,} | {x.near_constant_observed:,} | {x.raw_value_candidates:,} | {x.explicit_mask_candidates:,} |")
    r += ["",f"- Cặp EDA tái kiểm chứng: {s['eda_pairs_reviewed']:,}.",
          f"- Nhóm giá trị trùng có ít nhất 2 cột quan sát: {s['exact_value_duplicate_groups']:,}.",
          f"- Cột variable trùng giá trị loại khỏi danh sách raw mặc định: {s['duplicate_variable_raw_excluded']:,}.",
          "- Fit-only exact equality không bảo đảm tương đương ngoài Fit. Có thể đo drift sau khi chốt feature set, nhưng không chọn bằng Test/Holdout.",
          "- Dùng 08_model_feature_lists.json và 01_feature_policy.csv ở bước encoding/engineering. Không tự động dùng S32 cho dự đoán sớm.",
          "- Khi chọn lại cấu hình, kiểm tra Model Validation chỉ bằng Validation; Holdout đã từng được khảo sát trong EDA.",
          ""]
    return "\n".join(r)


def run(args):
    start=time.time();root=args.root.resolve()
    raw=(args.raw_dir or root/"data/raw").resolve()
    split=(args.split_dir or root/"results/data_preparation/data_splitting").resolve()
    missing=(args.missing_dir or root/"results/data_preparation/missing_value_handling").resolve()
    eda=(args.eda_dir or root/"results/data_understanding/eda_final_conclusion").resolve()
    out=(args.output_dir or root/"results/data_preparation/duplicate_constant_handling").resolve()
    for protected in (raw,split,missing,eda,(root/"results/data_understanding").resolve()):
        need(not(out==protected or out.is_relative_to(protected) or protected.is_relative_to(out)),
             "Output must be separate from source and prerequisite directories")
    info=read_prerequisites(root,raw,split,missing,eda)
    conf=dict(version=VERSION,source_fingerprints=info["signatures"],**info["hashes"],
              near_constant_threshold_pct=args.near_constant_pct,tables_only=args.tables_only)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        p=out/"00_summary.json";om=out/"09_output_manifest.csv"
        need(p.is_file() and js(p).get("stage")==STAGE,"Existing output is not this stage; will not overwrite")
        old=js(p)
        if not args.force:
            if old.get("status")=="DONE" and old.get("configuration")==conf and om.is_file() and sha(om)==old.get("output_manifest_sha256"):
                z=pd.read_csv(om)
                if len(z)>0 and not z.relative_path.duplicated().any() and all((out/r.relative_path).resolve().is_relative_to(out)
                     and (out/r.relative_path).is_file() and sha(out/r.relative_path)==r.sha256 for r in z.itertuples()):
                    log("Existing DONE output verified; no changes made")
                    print(json.dumps(old,indent=2,ensure_ascii=False));return
            raise FileExistsError("Existing results differ. Use --force to back up and rebuild.")
    n=len(info["fit_ids"]);K=info["m"]["raw_features"]
    per=info["fit_policy"].groupby("modality").fit_observed.sum()
    disk=K*((n+7)//8)+max(int(per[m])*(4 if m=="categorical" else 8) for m in MODS)
    need(shutil.disk_usage(out.parent).free>=disk+128*1024**2,
         f"Insufficient free disk: temporary compact storage requires about {disk/1024**3:.2f} GiB plus headroom")
    log(f"Temporary observed storage + mask index estimate: {disk/1024**3:.2f} GiB; removed after run")
    stage=Path(tempfile.mkdtemp(prefix=".duplicate_constant_",dir=out.parent))
    work=stage/"_work";work.mkdir()
    mg=None
    try:
        mg=MaskGroups(work/"fit_masks.bin",info["features"],n)
        stats=[];values={};gv=0;src=[]
        for mod in MODS:
            cols=info["features"][mod]
            p=info["fit_policy"].query("modality == @mod").set_index("feature").loc[cols]
            counts=p.fit_observed.to_numpy(dtype=np.int64)
            pack=load_fit_masks(mod,info,missing)
            masks=mg.register(mod,cols,pack,counts)
            store,offsets,vp=full_fit_scan(mod,info,pack,counts,work,args)
            try:
                r,v,gv=analyze_values(mod,cols,counts,masks,store,offsets,args.near_constant_pct,gv)
                stats+=r;values.update(v)
            finally:
                store._mmap.close();del store;vp.unlink()
            del pack
            log(f"{mod}: analyzed {len(cols):,} features, {sum(len(x)-1 for x in v.values()):,} excess exact value group members")
            src.append(dict(modality=mod,raw_source=str(info["paths"]["train_"+mod]),fit_rows=n,
                            all_train_rows_verified=info["s"]["train_rows"],feature_count=len(cols),
                            fit_observed_cells=int(counts.sum()),train_mask_shards=int(len(info["mask_meta"].query("source == 'train' and modality == @mod"))),
                            raw_nonfit_values_used_for_statistics=False,response_read=False,test_values_read=False))
        mg.close();mg=None
        shutil.rmtree(work)
        # Reconstruct mask members from stable statistics after closing memmap.
        members=defaultdict(list)
        for r in stats:members[r["mask_group"]].append((r["modality"],r["feature"]))
        d=make_policy(stats,info["fit_policy"],members,values,n)
        review=review_eda(info["candidates"],d)
        checks=check_policy(d,info,review)
        counts=[]
        for mod in MODS:
            t=d[d.modality==mod]
            counts.append(dict(modality=mod,features=len(t),fit_empty=int((t.value_quality=="FIT_EMPTY").sum()),
                constant_observed=int((t.value_quality=="CONSTANT_OBSERVED").sum()),
                near_constant_observed=int((t.value_quality=="NEAR_CONSTANT_OBSERVED").sum()),
                variable=int((t.value_quality=="VARIABLE").sum()),
                raw_value_candidates=int(t.include_raw_value_default.sum()),
                explicit_mask_candidates=int(t.include_explicit_mask_default.sum()),
                distinct_variable_masks=int(t.loc[~t.mask_constant_on_fit,"mask_group"].nunique()),
                duplicate_variable_raw_excluded=int((t.raw_value_action=="EXCLUDE_EXACT_DUPLICATE_VALUE").sum())))
        counts=pd.DataFrame(counts)
        vgroups=d[d.value_group_size>1][["modality","station","feature","value_quality","fit_observed",
                 "value_group","value_group_size","mask_group","value_representative","raw_value_action"]]
        mgroups=d[["modality","station","feature","fit_observed","mask_group","mask_group_size",
                   "mask_constant_on_fit","mask_representative","include_explicit_mask_default"]]
        lists=dict(scope="retrospective_fit_only_candidates_not_deployment_ready",
            numeric_raw=d.loc[(d.modality=="numeric")&d.include_raw_value_default,"feature"].tolist(),
            categorical_raw=d.loc[(d.modality=="categorical")&d.include_raw_value_default,"feature"].tolist(),
            explicit_masks=[dict(modality=r.modality,feature=r.feature,
                             output_name="mask__"+r.modality+"__"+r.feature) for r in d[d.include_explicit_mask_default].itertuples()],
            date_sources_for_engineering=info["features"]["date"],
            raw_sources_preserved=info["features"],
            exclude_raw_model_values=[dict(modality=r.modality,feature=r.feature,reason=r.raw_value_action)
                                      for r in d[~d.include_raw_value_default].itertuples()],
            fit_only_policy=True,semantic_leakage_status="NOT_DETERMINED")
        csv(stage/"01_feature_policy.csv",d)
        csv(stage/"02_value_duplicate_groups.csv",vgroups)
        csv(stage/"03_missing_mask_groups.csv",mgroups)
        csv(stage/"04_eda_candidate_review.csv",review)
        csv(stage/"05_policy_summary.csv",counts)
        csv(stage/"06_validation_checks.csv",checks)
        csv(stage/"07_source_manifest.csv",src)
        put_json(stage/"08_model_feature_lists.json",lists)
        files=[] if args.tables_only else plots(stage,d)
        s=dict(status="DONE",stage=STAGE,fit_rows=n,raw_features=K,features_by_modality={m:len(info["features"][m]) for m in MODS},
            fit_empty_features=int((d.value_quality=="FIT_EMPTY").sum()),
            constant_observed_features=int((d.value_quality=="CONSTANT_OBSERVED").sum()),
            near_constant_observed_features=int((d.value_quality=="NEAR_CONSTANT_OBSERVED").sum()),
            variable_observed_features=int((d.value_quality=="VARIABLE").sum()),
            near_constant_threshold_pct=args.near_constant_pct,
            exact_value_duplicate_groups=int(vgroups.value_group.nunique()),
            exact_value_duplicate_members=len(vgroups),
            distinct_mask_groups=int(d.mask_group.nunique()),
            distinct_variable_mask_groups=int(d.loc[~d.mask_constant_on_fit,"mask_group"].nunique()),
            constant_observed_with_variable_mask=int(((d.value_quality=="CONSTANT_OBSERVED")&~d.mask_constant_on_fit).sum()),
            duplicate_variable_raw_excluded=int((d.raw_value_action=="EXCLUDE_EXACT_DUPLICATE_VALUE").sum()),
            raw_value_candidates=int(d.include_raw_value_default.sum()),
            numeric_raw_candidates=len(lists["numeric_raw"]),categorical_raw_candidates=len(lists["categorical_raw"]),
            explicit_mask_candidates=len(lists["explicit_masks"]),date_sources_preserved=len(lists["date_sources_for_engineering"]),
            eda_pairs_reviewed=len(review),eda_pair_relationships={str(k):int(v) for k,v in review.fit_relationship.value_counts().items()},
            raw_train_csvs_scanned=3,train_mask_shards_verified=int(sum(x["train_mask_shards"] for x in src)),
            checks_passed=len(checks),checks_failed=0,raw_files_modified=False,raw_columns_deleted=False,
            test_values_read=False,labels_used=False,model_trained=False,
            configuration=conf,plots=files,seconds=round(time.time()-start,2),
            notes=["All value and mask decisions learned on Fit only. Non-Fit Train rows are parsed but never used in statistics.",
                   "Near constant and sparsity do not automatically remove a variable feature.",
                   "Exact duplicate value grouping requires identical Fit observation masks and exact literal/numeric equality.",
                   "Representative compression is only within the same station and modality; source columns stay available.",
                   "Date retained for engineering, no default raw timestamps or retrospective individual Date masks.",
                   "No claim of deployment safety or of equality on future data; prediction-time availability remains unresolved.",
                   "Temporary compact observed arrays and mask index removed after completion. No feature matrix was materialized."])
        (stage/"DUPLICATE_CONSTANT_REPORT.md").write_text(report(s,counts),encoding="utf-8")
        mf=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",mf);s["output_manifest_sha256"]=sha(stage/"09_output_manifest.csv")
        put_json(stage/"00_summary.json",s)
        need(all(fp(p)==info["signatures"][k] for k,p in info["paths"].items())
             and all(sha(p)==info["hashes"][k] for k,p in info["sha_paths"].items()),
             "Sources changed before publish")
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup path exists")
            out.rename(backup)
        try:stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Old output backed up at "+str(backup))
        log(f"DONE: {len(checks)}/{len(checks)} validation checks; {out}")
        print(json.dumps(s,indent=2,ensure_ascii=False),flush=True)
    finally:
        if mg is not None:mg.close()
        if stage.exists():shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    for key in ("raw-dir","split-dir","missing-dir","eda-dir","output-dir"):
        p.add_argument("--"+key,type=Path,default=None)
    p.add_argument("--chunksize",type=int,default=4000)
    p.add_argument("--categorical-chunksize",type=int,default=2000)
    p.add_argument("--log-chunks",type=int,default=20)
    p.add_argument("--near-constant-pct",type=float,default=99.0,
                   help="Observed dominant-value percent; only review, not removal")
    p.add_argument("--tables-only",action="store_true")
    p.add_argument("--force",action="store_true",help="Back up previous output and rebuild")
    a=p.parse_args()
    if min(a.chunksize,a.categorical_chunksize,a.log_chunks)<1 or not math.isfinite(a.near_constant_pct) or not 50<a.near_constant_pct<=100:
        p.error("Invalid chunk size or near-constant threshold")
    try:run(a)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
        log(f"FAILED: {exc}")
        raise SystemExit(2)


if __name__=="__main__":main()
