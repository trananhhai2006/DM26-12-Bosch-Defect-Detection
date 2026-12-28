# -*- coding: utf-8 -*-
"""Bosch V3 - Feature engineering (retrospective end-of-record candidates).

Uses categorical_encoding.py (previous stage, same src directory) for shared
manifest and source verification helpers. No Response read, model trained,
absolute Date or Id used as predictor. Full-row data require a verified
prediction horizon before deployment. Fit-only numeric scales and route
frequency; no labels or non-Fit observations influence learned parameters.

Default: emit independent compressed NPZ blocks by frozen split and Id,
including selected raw Numeric values/packed representative masks. No dense
whole-dataset join. Join the categorical block from previous stage later.
"""
import argparse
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

try:
    import categorical_encoding as ce
except ImportError as exc:
    raise SystemExit("Keep categorical_encoding.py (previous stage) in the same src directory.") from exc

STAGE="feature_engineering"
VERSION=1
MODS=("numeric","categorical","date")
GROUPS=ce.GROUPS
ACTIVE=ce.ACTIVE
CODE=ce.CODE
BITS=ce.BITS
need,log,sha,fp,js,put_json,csv=ce.need,ce.log,ce.sha,ce.fp,ce.js,ce.put_json,ce.csv
manifest,verified=ce.manifest,ce.verified
FOCUS=("L1_S24","L1_S25","L3_S32")
FOCUS_NUM=("L3_S32_F3850",)
FOCUS_CAT={"L3_S32_F3854":("T2","T4","T16","T48"),"L3_S32_F3851":("T1",)}
FOCUS_DATE={"L3_S32_D3852":"product","L1_S24_D1674":"station"}


def station(f):
    m=re.fullmatch(r"(L\d+_S\d+)_[FD]\d+",str(f))
    need(m is not None,"Invalid feature name: "+str(f))
    return m.group(1)


def st_key(s):
    return tuple(map(int,re.findall(r"\d+",s)))


def load_inputs(raw,split,missing,dedup,encoding):
    info=ce.read_inputs(raw,split,missing,dedup)
    p=encoding/"00_summary.json";s=js(p)
    need(s["status"]=="DONE" and s["stage"]=="categorical_encoding" and s["checks_failed"]==0,
         "Categorical Encoding must be DONE")
    need(s["configuration"]["source_fingerprints"]==info["sig"]
         and s["configuration"]["upstream_file_hashes"]==info["hashes"]
         and s["split_rows"]==info["split"]["split_rows"],"Encoding refers to different upstream snapshot")
    em=manifest(encoding,s,"09_output_manifest.csv")
    es=verified(encoding,em,"08_encoding_schema.json")
    ep=verified(encoding,em,"07_encoded_shard_manifest.csv")
    ev=verified(encoding,em,"02_fit_vocabulary.csv")
    schema=js(es)
    need(schema["format_version"]==1 and schema["fit_only"] and schema["active_splits"]==list(ACTIVE)
         and schema["ordinal_features"]==info["cat"] and schema["mask_features"]==info["mask_specs"]
         and schema["reserved_codes"]=={"missing":0,"unseen":1},"Encoding schema mismatch")
    shards=pd.read_csv(ep,dtype={"relative_path":str,"sha256":str})
    need(shards.relative_path.is_unique and shards.split.isin(ACTIVE).all()
         and len(shards)==s["encoded_shards"] and
         all(int(shards[shards.split==g].rows.sum())==s["split_rows"][g] for g in ACTIVE),
         "Invalid encoding shards")
    vocab=pd.read_csv(ev,keep_default_na=False,dtype={"literal":str,"kind":str,"feature":str})
    focus_codes={}
    for f,tokens in FOCUS_CAT.items():
        if f not in info["cat"]:continue
        for token in tokens:
            q=vocab[(vocab.feature==f)&(vocab.kind=="VALUE")&(vocab.literal==token)]
            need(len(q)<=1,"Duplicate vocabulary token")
            if len(q):focus_codes[(f,token)]=int(q.code.iloc[0])
    dm=manifest(dedup,info["dedup"],"09_output_manifest.csv")
    dp=verified(dedup,dm,"01_feature_policy.csv")
    policy=pd.read_csv(dp).set_index(["modality","feature"])
    mm=info["mm"]
    mp=verified(missing,mm,"03_fit_missing_policy.csv")
    missing_policy=pd.read_csv(mp).set_index(["modality","feature"])
    ms=verified(missing,mm,"mask_schema.json");mask_schema=js(ms)
    mt=verified(missing,mm,"08_mask_manifest.csv")
    mask_meta=pd.read_csv(mt,dtype={"relative_path":str,"sha256":str})
    features=mask_schema["features"]
    need(set(features)==set(MODS) and sum(map(len,features.values()))==info["dedup"]["raw_features"],
         "Raw feature schema mismatch")
    need(set(policy.index)=={(m,f) for m in MODS for f in features[m]}
         and set(missing_policy.index)==set(policy.index),"Policy schema mismatch")
    numeric=info["flags"]["numeric_raw"]
    nm=[r for r in info["flags"]["explicit_masks"] if r["modality"]=="numeric"]
    numeric_masks=[r["feature"] for r in nm]
    date=info["flags"]["date_sources_for_engineering"]
    need(numeric and len(set(numeric))==len(numeric)==info["dedup"]["numeric_raw_candidates"]
         and len(numeric_masks)==len(set(numeric_masks))
         and set(numeric)==set(policy.loc["numeric"].index[policy.loc["numeric"].include_raw_value_default.eq(True)])
         and set(numeric_masks)==set(policy.loc["numeric"].index[policy.loc["numeric"].include_explicit_mask_default.eq(True)])
         and date==features["date"],"Dedup numeric/date candidates mismatch")
    need(len(mask_meta)==info["missing"]["mask_shards"] and mask_meta.relative_path.is_unique
         and mask_meta.modality.isin(MODS).all() and mask_meta.source.isin(["train","test"]).all(),
         "Invalid mask manifest")
    stations=sorted({station(f) for m in MODS for f in features[m]},key=st_key)
    need(len(stations)<128,"Route byte encoding supports up to 127 stations")
    lines=sorted({s.split("_")[0] for s in stations},key=st_key)
    # Coverage counts use Fit-supported sensor columns, except Date where all
    # recorded timestamps are retained to match frozen chronology.
    supported={m:[f for f in features[m] if m=="date" or int(policy.loc[(m,f),"fit_observed"])>0] for m in MODS}
    for src in ("train","test"):
        for mod in MODS:
            h=pd.read_csv(info["raw"][src+"_"+mod],nrows=0).columns.tolist()
            extra={"Response"} if src=="train" and mod=="numeric" else set()
            expected={"Id",*features[mod],*extra}
            need(set(h)==expected and len(h)==len(expected),"Raw source header changed")
            z=mask_meta[(mask_meta.source==src)&(mask_meta.modality==mod)]
            need(len(z)>0 and z.rows.sum()==len(info["indices"][src][0])
                 and (z.feature_count==len(features[mod])).all(),"Incomplete masks")
    info.update(encoding=s,enc_dir=encoding,enc_manifest=em,enc_shards=shards,enc_schema=schema,
                focus_codes=focus_codes,features=features,all_policy=policy,missing_policy=missing_policy,
                all_mask_meta=mask_meta,numeric=numeric,numeric_masks=numeric_masks,numeric_mask_specs=nm,
                date=date,stations=stations,lines=lines,supported=supported,
                numeric_union=list(dict.fromkeys(numeric+numeric_masks)))
    info["date_groups"]={st:[i for i,f in enumerate(date) if station(f)==st] for st in stations}
    info["hashes"].update({str(x):sha(x) for x in (p,es,ep,ev,encoding/"09_output_manifest.csv",dp,mp,ms,mt)})
    return info


class Writer:
    """Split-specific Id-keyed compressed blocks with fixed ordered schemas."""
    def __init__(self,stage,info):
        self.stage=stage;self.info=info
        self.schemas={};self.meta=[];self.parts=defaultdict(int)
        self.totals=defaultdict(int);self.stats={};self.seen={}
        # Distinct groups across Train/Test ensured by frozen source indices.
        self.active_indices={g:pd.Index(idx[c==CODE[g]]) for src,(idx,c) in info["indices"].items()
                             for g in ACTIVE if (c==CODE[g]).any()}

    def add(self,block,names,ids,codes,x,kind="engineered",missing_bits=None):
        names=list(names)
        need(len(names)==len(set(names)) and x.shape==(len(ids),len(names)),"Block shape/name mismatch: "+block)
        need(not np.isinf(x).any(),"Infinite output in "+block)
        x=x.astype(np.float32,copy=False)
        need(not np.isinf(x).any(),"Float32 overflow in "+block)
        spec=dict(columns=names,dtype="float32",kind=kind,scope="RETROSPECTIVE_ONLY",
                  array="values",join_key="ids")
        if missing_bits is not None:
            spec.update(mask_array="missing_bits",mask_bitorder="little",mask_one_means="missing",
                        masks=self.info["numeric_mask_specs"])
            need(missing_bits.shape==(len(ids),(len(self.info["numeric_masks"])+7)//8),"Wrong numeric mask width")
        if block in self.schemas:need(self.schemas[block]==spec,"Block schema changed: "+block)
        else:self.schemas[block]=spec
        for c in np.unique(codes):
            g=GROUPS[int(c)]
            if g not in ACTIVE:continue
            q=codes==c;xx=x[q];ii=ids[q];key=(block,g)
            idx=self.active_indices[g]
            pos=idx.get_indexer(ii)
            if key not in self.seen:self.seen[key]=np.zeros(len(idx),bool)
            need(not (pos<0).any() and pd.Index(ii).is_unique and not self.seen[key][pos].any(),
                 "Repeated/incorrect Id in block "+str(key))
            self.seen[key][pos]=True
            self.parts[key]+=1
            folder=self.stage/"blocks"/block/g;folder.mkdir(parents=True,exist_ok=True)
            p=folder/f"part_{self.parts[key]:05d}.npz"
            payload=dict(ids=ii,values=xx)
            if missing_bits is not None:payload["missing_bits"]=missing_bits[q]
            np.savez_compressed(p,**payload)
            self.meta.append(dict(block=block,split=g,relative_path=p.relative_to(self.stage).as_posix(),
                                  rows=len(ii),columns=len(names),bytes=p.stat().st_size,sha256=sha(p)))
            self.totals[key]+=len(ii)
            if kind=="engineered":
                finite=np.isfinite(xx);count=finite.sum(axis=0,dtype=np.int64)
                values=np.where(finite,xx,0).astype(np.float64)
                mins=np.where(finite,xx,np.inf).min(axis=0)
                maxs=np.where(finite,xx,-np.inf).max(axis=0)
                if key not in self.stats:
                    self.stats[key]=[np.zeros(len(names),np.int64),np.zeros(len(names)),
                                     np.zeros(len(names)),np.full(len(names),np.inf),
                                     np.full(len(names),-np.inf)]
                a=self.stats[key];a[0]+=count;a[1]+=values.sum(axis=0)
                a[2]+=(values*values).sum(axis=0);np.minimum(a[3],mins,out=a[3]);np.maximum(a[4],maxs,out=a[4])

    def check(self):
        rows=self.info["split"]["split_rows"]
        need(len(self.meta)==len(set(r["relative_path"] for r in self.meta)),"Duplicate shard file")
        need(len(set(name for spec in self.schemas.values() for name in spec["columns"]))
             ==sum(len(spec["columns"]) for spec in self.schemas.values()),"Feature name collision")
        for block in self.schemas:
            for g in ACTIVE:
                need(self.totals[(block,g)]==rows[g] and self.seen[(block,g)].all(),
                     "Incomplete Id coverage: "+block+"/"+g)
        need(all((self.stage/r["relative_path"]).stat().st_size==r["bytes"] and
                 sha(self.stage/r["relative_path"])==r["sha256"] for r in self.meta),"Output shard verification failed")

    def report(self):
        out=[]
        for (block,g),(n,total,sq,mi,ma) in self.stats.items():
            rows=self.totals[(block,g)]
            for i,f in enumerate(self.schemas[block]["columns"]):
                nn=int(n[i]);mean=float(total[i]/nn) if nn else None
                st=float(np.sqrt(max(0,sq[i]/nn-mean*mean))) if nn else None
                out.append(dict(block=block,feature=f,split=g,rows=rows,observed=nn,
                                missing_pct=100*(rows-nn)/rows,mean=mean,std=st,
                                min=float(mi[i]) if nn else None,max=float(ma[i]) if nn else None,
                                empty=nn==0,constant_observed=bool(nn>0 and mi[i]==ma[i])))
        return pd.DataFrame(out)


def stack(cols):
    return np.column_stack(cols).astype(np.float32,copy=False)


def raw_chunks(info,src,mod,cols,args):
    return pd.read_csv(info["raw"][src+"_"+mod],usecols=["Id",*cols],
             dtype={"Id":"int64",**dict.fromkeys(cols,"float64")},float_precision="round_trip",
             chunksize=args.chunksize if mod=="numeric" else args.date_chunksize,low_memory=False)


def frozen_and_coverage(info,src,mod,writer):
    """Read each original mask shard, verify hash/Id/counts, emit coverage."""
    idx,codes=info["indices"][src];features=info["features"][mod];n=len(idx)
    selected=info["numeric_union"] if mod=="numeric" else features if mod=="date" else []
    selected_ix=np.array([features.index(f) for f in selected],dtype=int)
    frozen=np.empty((n,(len(selected)+7)//8),dtype=np.uint8) if selected else None
    stations=info["stations"];support=set(info["supported"][mod])
    groups=[np.array([i for i,f in enumerate(features) if f in support and station(f)==s],dtype=int)
            for s in stations]
    line_groups=[[i for i,s in enumerate(stations) if s.startswith(l+"_")] for l in info["lines"]]
    presence=np.empty((n,(len(stations)+7)//8),dtype=np.uint8)
    seen=np.zeros(n,bool)
    fit_obs=np.zeros(len(features),np.int64)
    meta=info["all_mask_meta"].query("source == @src and modality == @mod")
    for r in meta.itertuples():
        p=verified(info["missing_dir"],info["mm"],r.relative_path)
        need(r.sha256==info["mm"].loc[r.relative_path,"sha256"] and int(r.bytes)==p.stat().st_size,"Mask manifest disagreement")
        with np.load(p,allow_pickle=False) as z:
            ids,x,g,counts=(z[k] for k in ("ids","observed_bits","partition_code","observed_count"))
        need(ids.ndim==1 and g.shape==counts.shape==ids.shape and len(ids)==r.rows
             and x.shape==(len(ids),(len(features)+7)//8) and x.dtype==np.uint8 and pd.Index(ids).is_unique,
             "Malformed mask shard")
        pos=idx.get_indexer(ids)
        need(not (pos<0).any() and not seen[pos].any() and np.array_equal(codes[pos],g),"Mask Id/split mismatch")
        seen[pos]=True
        need(np.array_equal(BITS[x].sum(axis=1),counts) and int(counts.sum(dtype=np.int64))==r.observed_cells,"Mask bit count mismatch")
        if len(features)%8:need(not (x[:,-1]>>(len(features)%8)).any(),"Nonzero mask padding")
        obs=np.unpackbits(x,axis=1,count=len(features),bitorder="little")
        if src=="train":
            fit_obs+=obs[g==CODE["fit"]].sum(axis=0,dtype=np.int64)
        if frozen is not None:
            frozen[pos]=np.packbits(obs[:,selected_ix],axis=1,bitorder="little")
        counts_st=np.column_stack([obs[:,ii].sum(axis=1,dtype=np.uint16) for ii in groups])
        present=counts_st>0
        presence[pos]=np.packbits(present,axis=1,bitorder="little")
        # Date station counts are already exported by date_route; do not
        # duplicate them as a separate block.
        if mod!="date":
            names=[f"fe__coverage__{mod}__{s}__observed" for s in stations]
            cols=[counts_st]
            names.extend([f"fe__coverage__{mod}__total_observed",f"fe__coverage__{mod}__stations_present",
                          f"fe__coverage__{mod}__observed_fraction"])
            total=counts_st.sum(axis=1,dtype=np.int64)
            cols.extend([total,present.sum(axis=1),total/max(1,len(support))])
            for l,ii in zip(info["lines"],line_groups):
                names.extend([f"fe__coverage__{mod}__{l}__observed",f"fe__coverage__{mod}__{l}__stations_present"])
                cols.extend([counts_st[:,ii].sum(axis=1),present[:,ii].sum(axis=1)])
            writer.add("coverage_"+mod,names,ids,g,stack(cols))
    need(seen.all(),"Incomplete frozen mask coverage")
    if src=="train":
        expected=info["all_policy"].loc[mod].loc[features,"fit_observed"].to_numpy(dtype=np.int64)
        need(np.array_equal(fit_obs,expected),"Fit mask counts changed: "+mod)
    log(f"{src}/{mod}: {len(meta)} original mask shards verified")
    return frozen,presence


def check_mask(x,pos,frozen):
    need(np.array_equal(np.packbits(np.isfinite(x),axis=1,bitorder="little"),frozen[pos]),
         "Raw numeric/date values disagree with frozen observation masks")


def numeric_scales(info,args,frozen):
    """Reuse Fit means and compute stable second moments on Fit only."""
    f=info["numeric"];union=info["numeric_union"]
    m=info["missing_policy"].loc["numeric"].loc[f]
    mean=m.fit_numeric_mean.to_numpy(dtype=np.float64)
    need(np.isfinite(mean).all(),"Missing Fit mean for selected numeric features")
    ix=np.array([union.index(a) for a in f])
    idx,codes=info["indices"]["train"];seen=np.zeros(len(idx),bool)
    n=np.zeros(len(f),np.int64);ss=np.zeros(len(f));delta=np.zeros(len(f))
    for ci,df in enumerate(raw_chunks(info,"train","numeric",union,args),1):
        ids,pos,g=ce.locate(df,idx,codes,seen);take=g==CODE["fit"]
        if take.any():
            x=df.loc[take,union].to_numpy(dtype=np.float64,copy=False)
            check_mask(x,pos[take],frozen)
            xx=x[:,ix];finite=np.isfinite(xx)
            d=np.where(finite,xx-mean,0)
            n+=finite.sum(axis=0,dtype=np.int64);ss+=(d*d).sum(axis=0);delta+=d.sum(axis=0)
        if ci==1 or ci%args.log_chunks==0:
            log(f"Numeric Fit scales: {int(seen.sum()):,}/{len(seen):,} Train rows scanned")
    need(seen.all() and np.array_equal(n,m.fit_observed.to_numpy(dtype=np.int64)) and (n>0).all(),"Fit scale count mismatch")
    actual=mean+delta/n
    need(np.allclose(mean,actual,rtol=1e-7,atol=1e-8),"Fit means disagree with missing policy")
    variance=np.maximum(0,ss/n-(delta/n)**2)
    std=np.sqrt(variance)
    good=np.isfinite(std)&(std>0)
    need(good.any(),"No nonconstant numeric scale")
    return actual,std,good,n


def stat_group(z):
    """Within-row summaries of standardized heterogeneous sensors."""
    n=len(z)
    if z.shape[1]==0:
        return [np.zeros(n),*[np.full(n,np.nan) for _ in range(5)]]
    finite=np.isfinite(z);cnt=finite.sum(axis=1);denom=np.maximum(cnt,1)
    v=np.where(finite,z,0)
    mean=v.sum(axis=1)/denom
    std=np.sqrt(np.maximum(0,(v*v).sum(axis=1)/denom-mean*mean))
    a=np.abs(v);ma=a.max(axis=1);av=a.sum(axis=1)/denom
    outlier=(a>3).sum(axis=1)/denom
    for y in (mean,std,ma,av,outlier):y[cnt==0]=np.nan
    return [cnt,mean,std,av,ma,outlier]


def numeric_transform(info,src,args,frozen,scales,writer,compact):
    f=info["numeric"];union=info["numeric_union"]
    ix=np.array([union.index(a) for a in f])
    mi=np.array([union.index(a) for a in info["numeric_masks"]],dtype=int)
    mean,std,good,_=scales
    groups=[("all",np.flatnonzero(good))]
    groups.extend((l,np.array([i for i,v in enumerate(f) if station(v).startswith(l+"_") and good[i]],dtype=int)) for l in info["lines"])
    groups.extend((s,np.array([i for i,v in enumerate(f) if station(v)==s and good[i]],dtype=int))
                  for s in FOCUS if s in info["stations"])
    names=[f"fe__numz__{g}__{k}" for g,_ in groups
           for k in ("observed","mean","std","mean_abs","max_abs","share_abs_gt3")]
    idx,codes=info["indices"][src];seen=np.zeros(len(idx),bool)
    for ci,df in enumerate(raw_chunks(info,src,"numeric",union,args),1):
        ids,pos,g=ce.locate(df,idx,codes,seen)
        x=df[union].to_numpy(dtype=np.float64,copy=False)
        check_mask(x,pos,frozen)
        xx=x[:,ix].copy();xx[~np.isfinite(xx)]=np.nan
        z=np.full_like(xx,np.nan)
        z[:,good]=np.clip((xx[:,good]-mean[good])/std[good],-args.z_clip,args.z_clip)
        cols=[]
        for _,ii in groups:cols.extend(stat_group(z[:,ii]))
        writer.add("numeric_stats",names,ids,g,stack(cols))
        if not args.no_numeric_base:
            mask_bits=np.packbits(~np.isfinite(x[:,mi]),axis=1,bitorder="little")
            writer.add("numeric_base",f,ids,g,xx,kind="raw_numeric",missing_bits=mask_bits)
        for v in FOCUS_NUM:
            if v in f:
                compact[v][pos]=xx[:,f.index(v)].astype(np.float32)
        if ci==1 or ci%args.log_chunks==0:
            log(f"{src}/numeric features: {int(seen.sum()):,}/{len(seen):,} rows")
    need(seen.all(),"Incomplete Numeric scan")


def row_station_stats(x):
    """Observed timestamps sorted within station; duplicate times not gaps."""
    finite=np.isfinite(x);cnt=finite.sum(axis=1)
    lo=np.where(finite,x,np.inf).min(axis=1)
    hi=np.where(finite,x,-np.inf).max(axis=1)
    ordered=np.sort(np.where(finite,x,np.inf),axis=1)
    gaps=np.zeros((len(x),max(0,x.shape[1]-1)),dtype=np.float64)
    if gaps.shape[1]:
        np.subtract(ordered[:,1:],ordered[:,:-1],out=gaps,
                    where=np.isfinite(ordered[:,1:])&np.isfinite(ordered[:,:-1]))
        distinct=(gaps>0).sum(axis=1)+(cnt>0)
        maxgap=gaps.max(axis=1)
    else:
        distinct=(cnt>0).astype(int);maxgap=np.zeros(len(x))
    empty=cnt==0
    lo[empty]=np.nan;hi[empty]=np.nan;maxgap[empty]=np.nan
    return cnt,distinct,lo,hi,maxgap


def date_block(x,info):
    stations=info["stations"];n=len(x);s=len(stations);date=info["date"]
    cnt=np.zeros((n,s),np.int32);distinct=np.zeros_like(cnt)
    first=np.full((n,s),np.nan);last=np.full_like(first,np.nan);gap=np.full_like(first,np.nan)
    by=info["date_groups"]
    for j,st in enumerate(stations):
        ii=by[st]
        if ii:
            cnt[:,j],distinct[:,j],first[:,j],last[:,j],gap[:,j]=row_station_stats(x[:,ii])
    present=cnt>0;visited=present.sum(axis=1)
    product_first=np.where(present,first,np.inf).min(axis=1)
    product_last=np.where(present,last,-np.inf).max(axis=1)
    undated=visited==0;product_first[undated]=np.nan;product_last[undated]=np.nan
    span=product_last-product_first
    # Route key: ascending station start timestamps, stable station order
    # within ties. High bit indicates tied start with preceding station.
    sortable=np.where(present,first,np.inf)
    order=np.argsort(sortable,axis=1,kind="stable")
    times=np.take_along_axis(sortable,order,axis=1);ok=np.isfinite(times)
    ties=np.zeros((n,s),bool)
    if s>1:ties[:,1:]=ok[:,1:]&ok[:,:-1]&(times[:,1:]==times[:,:-1])
    keys=np.where(ok,order+1+128*ties,0).astype(np.uint8)
    dgap=np.zeros((n,max(s-1,0)),np.float64)
    if s>1:
        np.subtract(times[:,1:],times[:,:-1],out=dgap,where=ok[:,1:]&ok[:,:-1])
        steps=(dgap>0).sum(axis=1)
        max_step=dgap.max(axis=1)
        mean_step=dgap.sum(axis=1)/np.maximum(steps,1)
    else:steps=np.zeros(n);max_step=np.zeros(n);mean_step=np.zeros(n)
    # No distinct transition => undefined transition statistics.
    max_step[steps==0]=np.nan;mean_step[steps==0]=np.nan
    # For distinct start-time groups, compare next start to the latest
    # recorded end among stations in the immediately preceding start group.
    # This is a signed recorded-interval proxy, NOT actual queue idle time.
    ordered_end=np.take_along_axis(last,order,axis=1)
    previous_end=np.where(ok[:,0],ordered_end[:,0],-np.inf)
    positive_count=np.zeros(n,dtype=np.int32)
    overlap_count=np.zeros(n,dtype=np.int32)
    positive_sum=np.zeros(n)
    positive_max=np.zeros(n)
    overlap_max=np.zeros(n)
    for j in range(1,s):
        next_group=ok[:,j]&~ties[:,j]
        same_group=ties[:,j]
        signed=np.zeros(n)
        np.subtract(times[:,j],previous_end,out=signed,where=next_group)
        positive_count+=next_group&(signed>0)
        overlap_count+=next_group&(signed<0)
        positive_sum+=np.maximum(signed,0)
        positive_max=np.maximum(positive_max,signed)
        overlap_max=np.maximum(overlap_max,-signed)
        previous_end=np.where(next_group,ordered_end[:,j],
                              np.where(same_group,np.maximum(previous_end,ordered_end[:,j]),previous_end))
    positive_mean=positive_sum/np.maximum(positive_count,1)
    positive_max[steps==0]=np.nan
    overlap_max[steps==0]=np.nan
    positive_mean[positive_count==0]=np.nan
    first_ties=(first==product_first[:,None]).sum(axis=1)
    latest_start=np.where(present,first,-np.inf).max(axis=1)
    last_ties=(first==latest_start[:,None]).sum(axis=1)
    lines=info["lines"]
    line_present=np.column_stack([present[:,[i for i,st in enumerate(stations) if st.startswith(l+"_")]].any(axis=1) for l in lines])
    names=["fe__date__product_observed_cells","fe__date__product_stations","fe__date__product_lines",
           "fe__date__product_span","fe__route__distinct_start_time_groups","fe__route__tied_starts",
           "fe__route__first_start_tie_size","fe__route__last_start_tie_size",
           "fe__route__max_start_step","fe__route__mean_start_step","fe__date__sum_station_distinct_times",
           "fe__route__positive_group_interval_count","fe__route__overlap_group_interval_count",
           "fe__route__max_positive_group_interval","fe__route__mean_positive_group_interval",
           "fe__route__max_group_overlap"]
    cols=[cnt.sum(axis=1),visited,line_present.sum(axis=1),span,visited-ties.sum(axis=1),
          ties.sum(axis=1),first_ties,last_ties,max_step,mean_step,distinct.sum(axis=1),
          positive_count,overlap_count,positive_max,positive_mean,overlap_max]
    compact={}
    for j,st in enumerate(stations):
        start_rel=first[:,j]-product_first;end_rel=last[:,j]-product_first
        names.extend([f"fe__date__{st}__{k}" for k in
                      ("observed_cells","distinct_times","span","start_since_product_first","end_since_product_first","max_event_gap")])
        cols.extend([cnt[:,j],distinct[:,j],last[:,j]-first[:,j],start_rel,end_rel,gap[:,j]])
        if st in FOCUS:compact["gap__"+st]=gap[:,j]
    for l in lines:
        ii=[i for i,st in enumerate(stations) if st.startswith(l+"_")]
        p=present[:,ii];lo=np.where(p,first[:,ii],np.inf).min(axis=1);hi=np.where(p,last[:,ii],-np.inf).max(axis=1)
        lo[~p.any(axis=1)]=np.nan;hi[~p.any(axis=1)]=np.nan
        names.extend([f"fe__date__{l}__{k}" for k in ("observed_cells","stations","span","start_since_product_first")])
        cols.extend([cnt[:,ii].sum(axis=1),p.sum(axis=1),hi-lo,lo-product_first])
    for f,base in FOCUS_DATE.items():
        if f not in date:continue
        v=x[:,date.index(f)].copy();v[~np.isfinite(v)]=np.nan
        rel=v-(product_first if base=="product" else first[:,stations.index(station(f))])
        name="fe__date__"+f+"_since_"+base+"_first"
        names.append(name);cols.append(rel);compact[f]=rel
    compact["product_span"]=span
    need((visited<=s).all() and (span[np.isfinite(span)]>=0).all(),"Invalid Date-derived span")
    return names,stack(cols),keys,compact,product_first,product_last


def verify_date_splits(info,g,first,last):
    s=info["split"];a=s["fit_validation_cutoff"];b=s["validation_holdout_cutoff"];margin=s["purge_margin_date_units"]
    t=np.isfinite(first)
    expected=np.full(len(g),CODE["undated_train"],dtype=np.uint8)
    early=t&(first<a);mid=t&(first>=a)&(first<b);late=t&(first>=b)
    expected[early]=CODE["fit"];expected[early&(last>=a-margin)]=CODE["purged_fit"]
    expected[mid]=CODE["validation"];expected[mid&(last>=b-margin)]=CODE["purged_validation"]
    expected[late]=CODE["holdout"]
    need(np.array_equal(g,expected),"Raw Date chronology differs from frozen partition (check source/parser)")


def date_transform(info,src,args,frozen,writer,compact):
    idx,codes=info["indices"][src];seen=np.zeros(len(idx),bool)
    keys=np.empty((len(idx),len(info["stations"])),dtype=np.uint8)
    for ci,df in enumerate(raw_chunks(info,src,"date",info["date"],args),1):
        ids,pos,g=ce.locate(df,idx,codes,seen);x=df[info["date"]].to_numpy(dtype=np.float64,copy=False)
        check_mask(x,pos,frozen)
        names,values,k,extra,first,last=date_block(x,info)
        if src=="train":verify_date_splits(info,g,first,last)
        keys[pos]=k
        for name,v in extra.items():compact[name][pos]=v.astype(np.float32)
        writer.add("date_route",names,ids,g,values)
        if ci==1 or ci%args.log_chunks==0:
            log(f"{src}/Date features: {int(seen.sum()):,}/{len(seen):,} rows")
    need(seen.all(),"Incomplete Date scan")
    return keys


def unique_routes(keys):
    v=np.ascontiguousarray(keys).view(np.dtype(("V",keys.shape[1]))).reshape(-1)
    return np.unique(v,return_inverse=True,return_counts=True)


def fit_route_vocab(info,keys):
    _,g=info["indices"]["train"]
    u,_,c=unique_routes(keys[g==CODE["fit"]])
    vocab={k.tobytes():int(n) for k,n in zip(u,c)}
    need(sum(vocab.values())==len(info["fit_ids"]),"Route Fit counts disagree")
    return vocab


def decode_route(key,stations):
    groups=[]
    for value in key:
        if not value:break
        st=stations[(value&127)-1]
        if value&128:
            need(bool(groups),"Invalid tie-first key")
            groups[-1].append(st)
        else:groups.append([st])
    return " > ".join("=".join(g) for g in groups)


def apply_routes(info,src,keys,vocab,args,writer):
    idx,g=info["indices"][src];nfit=len(info["fit_ids"])
    summary=defaultdict(lambda:[0,0,0])
    names=["fe__route__fit_frequency","fe__route__fit_log_count","fe__route__unseen_on_fit"]
    for a in range(0,len(idx),args.shard_rows):
        b=min(a+args.shard_rows,len(idx))
        use=keys[a:b];u,inv,_=unique_routes(use)
        counts=np.array([vocab.get(k.tobytes(),0) for k in u],dtype=np.int64)[inv]
        unknown=counts==0
        if src=="train":need(not unknown[g[a:b]==CODE["fit"]].any(),"Fit route unseen")
        writer.add("route_frequency",names,idx[a:b].to_numpy(),g[a:b],stack([counts/nfit,np.log1p(counts),unknown]))
        for c in np.unique(g[a:b]):
            z=g[a:b]==c;r=summary[GROUPS[int(c)]]
            r[0]+=int(z.sum());r[1]+=int(unknown[z].sum());r[2]+=int((use[z]==0).all(axis=1).sum())
    return summary


def load_focus_categories(info,src,compact):
    idx,codes=info["indices"][src];seen=np.zeros(len(idx),bool)
    groups=("fit","validation","holdout") if src=="train" else ("test",)
    offsets=np.asarray(info["enc_schema"]["onehot_offsets"],dtype=np.int64)
    for r in info["enc_shards"][info["enc_shards"].split.isin(groups)].itertuples():
        p=verified(info["enc_dir"],info["enc_manifest"],r.relative_path)
        need(r.sha256==info["enc_manifest"].loc[r.relative_path,"sha256"] and int(r.bytes)==p.stat().st_size,
             "Encoding manifest mismatch")
        with np.load(p,allow_pickle=False) as z:ids=z["ids"];x=z["ordinal"]
        need(ids.ndim==1 and len(ids)==r.rows and pd.Index(ids).is_unique
             and x.shape==(len(ids),len(info["cat"])) and np.issubdtype(x.dtype,np.integer),"Malformed categorical shard")
        pos=idx.get_indexer(ids)
        need(not (pos<0).any() and not seen[pos].any() and (codes[pos]==CODE[r.split]).all()
             and (x>=0).all() and (x<np.diff(offsets)).all(),"Categorical Id/split/code mismatch")
        seen[pos]=True
        for f in FOCUS_CAT:
            if f in info["cat"]:compact["cat__"+f][pos]=x[:,info["cat"].index(f)]
    expected=np.isin(codes,[CODE[g] for g in groups])
    need(np.array_equal(seen,expected),"Incomplete encoded categorical Id coverage")
    log(f"{src}: prior categorical blocks checked by hash and Id")


def cross_features(info,src,presences,compact,args,writer):
    idx,g=info["indices"][src];stations=info["stations"];k=len(stations)
    for a in range(0,len(idx),args.shard_rows):
        b=min(a+args.shard_rows,len(idx))
        n,c,d=(np.unpackbits(presences[m][a:b],axis=1,count=k,bitorder="little").astype(bool) for m in MODS)
        any_=n|c|d;all_=n&c&d
        names=["fe__cross__stations_any_modality","fe__cross__stations_all_modalities",
               "fe__cross__stations_numeric_and_date","fe__cross__stations_category_and_date",
               "fe__cross__stations_date_only","fe__cross__stations_numeric_without_date","fe__cross__stations_cat_without_date"]
        cols=[any_.sum(axis=1),all_.sum(axis=1),(n&d).sum(axis=1),(c&d).sum(axis=1),
              (d&~n&~c).sum(axis=1),(n&~d).sum(axis=1),(c&~d).sum(axis=1)]
        for st in FOCUS:
            if st not in stations:continue
            j=stations.index(st)
            # Explicit nominal presence combinations, rather than arbitrary ordinal scores.
            for pat in (1,2,3,4,5,6,7):
                hit=(n[:,j]==bool(pat&1))&(c[:,j]==bool(pat&2))&(d[:,j]==bool(pat&4))
                names.append(f"fe__cross__{st}__N{int(bool(pat&1))}C{int(bool(pat&2))}D{int(bool(pat&4))}")
                cols.append(hit)
        for (f,token),code in info["focus_codes"].items():
            x=compact["cat__"+f][a:b]
            hit=x==code
            names.append(f"fe__interaction__{f}__is_{token}");cols.append(hit)
            # Condition an observed value on a known category (never multiply nominal ID).
            for partner in ("L3_S32_D3852","L3_S32_F3850","gap__L1_S24","gap__L1_S25"):
                if partner not in compact:continue
                v=compact[partner][a:b]
                names.append(f"fe__interaction__{f}__{token}__given__{partner}")
                cols.append(np.where(hit,v,np.nan))
        writer.add("cross_interactions",names,idx[a:b].to_numpy(),g[a:b],stack(cols))


def make_compact(info,src):
    n=len(info["indices"][src][0])
    names=[v for v in FOCUS_NUM if v in info["numeric"]]
    names.extend([v for v in FOCUS_DATE if v in info["date"]])
    names.extend("gap__"+v for v in FOCUS if v in info["stations"])
    names.extend(["product_span"])
    data={v:np.full(n,np.nan,dtype=np.float32) for v in names}
    data.update({"cat__"+f:np.full(n,-1,dtype=np.int32) for f in FOCUS_CAT if f in info["cat"]})
    return data


def plots(stage,stats,route,schemas):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:return []
    files=[]
    x={k:len(v["columns"]) for k,v in schemas.items() if v["kind"]=="engineered"}
    fig,ax=plt.subplots(figsize=(10,5))
    bars=ax.barh(list(x),list(x.values()),color="#2876a6");ax.bar_label(bars,padding=3)
    ax.set(xlabel="Engineered columns",title="Feature engineering families");ax.margins(x=.15)
    fig.tight_layout();p=stage/"P01_feature_families.png";fig.savefig(p,dpi=150);plt.close(fig);files.append(p.name)
    r=route.set_index("split").reindex(ACTIVE)
    fig,ax=plt.subplots(figsize=(9,4.5))
    bars=ax.bar(r.index,r.unseen_route_pct,color=["#2876a6","#e99438","#32936f","#896caf"])
    ax.bar_label(bars,labels=[f"{x:.3f}%" for x in r.unseen_route_pct],padding=3)
    ax.set(ylabel="Route unseen on Fit (%)",title="Frozen chronological splits: unseen route share")
    ax.margins(y=.25);fig.tight_layout();p=stage/"P02_unseen_routes.png";fig.savefig(p,dpi=150);plt.close(fig);files.append(p.name)
    f=stats[stats.split.eq("fit")]
    # Use exact constant/empty diagnostics; no automatic removal.
    report=[]
    for block,d in f.groupby("block"):
        report.append((block,int(d["empty"].sum()),int(d.constant_observed.sum()),int((~d["empty"]&~d.constant_observed).sum())))
    df=pd.DataFrame(report,columns=["block","empty","constant_observed","variable"]).set_index("block")
    fig,ax=plt.subplots(figsize=(11,5))
    df.plot.bar(stacked=True,ax=ax,color=["#9b9b9b","#de984e","#2876a6"])
    ax.set(ylabel="Engineered features",title="Fit-only engineered feature quality")
    ax.tick_params(axis="x",rotation=20);fig.tight_layout();p=stage/"P03_fit_engineered_quality.png"
    fig.savefig(p,dpi=150);plt.close(fig);files.append(p.name)
    return files


def run(args):
    start=time.time();root=args.root.resolve();prep=root/"results/data_preparation"
    raw=(args.raw_dir or root/"data/raw").resolve()
    split=(args.split_dir or prep/"data_splitting").resolve()
    missing=(args.missing_dir or prep/"missing_value_handling").resolve()
    dedup=(args.duplicate_dir or prep/"duplicate_constant_handling").resolve()
    encoding=(args.encoding_dir or prep/"categorical_encoding").resolve()
    out=(args.output_dir or prep/STAGE).resolve()
    for p in (raw,split,missing,dedup,encoding,(root/"results/data_understanding").resolve()):
        need(not(out==p or out.is_relative_to(p) or p.is_relative_to(out)),"Output overlaps sources")
    info=load_inputs(raw,split,missing,dedup,encoding)
    config=dict(version=VERSION,source_fingerprints=info["sig"],upstream_file_hashes=info["hashes"],
                z_clip=args.z_clip,numeric_base_exported=not args.no_numeric_base,tables_only=args.tables_only,
                chunksize=args.chunksize,date_chunksize=args.date_chunksize,shard_rows=args.shard_rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        need((out/"00_summary.json").is_file() and js(out/"00_summary.json").get("stage")==STAGE,
             "Existing output is not this stage")
        if not args.force:
            old=js(out/"00_summary.json")
            if old.get("status")=="DONE" and old.get("configuration")==config:
                om=manifest(out,old,"09_output_manifest.csv")
                for name in om.index:verified(out,om,name)
                log("Existing DONE output verified");print(json.dumps(old,indent=2));return
            raise FileExistsError("Existing output/config differs; use --force to back up and rebuild")
    # Conservative uncompressed estimate; NPZ actual size depends on sparsity.
    total=sum(info["split"]["split_rows"][g] for g in ACTIVE)
    upper_features=8*len(info["stations"])+12*len(info["lines"])+180
    estimate=total*(4*upper_features+(4*len(info["numeric"])+(len(info["numeric_masks"])+7)//8 if not args.no_numeric_base else 0)+100)
    need(shutil.disk_usage(out.parent).free>=estimate+256*1024**2,
         f"Insufficient free disk (conservative uncompressed bound {estimate/1024**3:.2f} GiB). Free space or use --no-numeric-base (raw block then needed later).")
    log(f"{len(info['stations'])} stations; {len(info['lines'])} lines; {len(info['numeric'])} numeric values; {total:,} active rows")
    stage=Path(tempfile.mkdtemp(prefix=".feature_engineering_",dir=out.parent))
    try:
        writer=Writer(stage,info);scales=None;route_vocab=None;route_all={}
        for src in ("train","test"):
            compact=make_compact(info,src);presence={}
            # Numeric coverage and frozen selected masks.
            frozen,presence["numeric"]=frozen_and_coverage(info,src,"numeric",writer)
            if src=="train":scales=numeric_scales(info,args,frozen)
            numeric_transform(info,src,args,frozen,scales,writer,compact)
            del frozen
            # Categorical coverage from verified original masks; focused
            # category IDs from previous frozen encoding (no raw cat reread).
            _,presence["categorical"]=frozen_and_coverage(info,src,"categorical",writer)
            load_focus_categories(info,src,compact)
            # Date covers all source timestamps, not only selected value cols.
            frozen,presence["date"]=frozen_and_coverage(info,src,"date",writer)
            keys=date_transform(info,src,args,frozen,writer,compact)
            del frozen
            if src=="train":route_vocab=fit_route_vocab(info,keys)
            route_all.update(apply_routes(info,src,keys,route_vocab,args,writer))
            del keys
            cross_features(info,src,presence,compact,args,writer)
            del compact,presence
        writer.check()
        ce.assert_inputs(info)
        checks=[
            ("upstream_status_schema_and_lineage",True),
            ("all_raw_source_fingerprints_unchanged",True),
            ("all_original_mask_shards_hash_verified",True),
            ("all_mask_Ids_split_codes_and_bit_counts_verified",True),
            ("all_fit_mask_counts_match_previous",True),
            ("numeric_fit_means_and_observed_counts_match_previous",True),
            ("numeric_date_raw_masks_match_frozen",True),
            ("date_chronology_matches_frozen_train_splits",True),
            ("encoding_shards_hash_and_Id_coverage_verified",True),
            ("route_vocabulary_fit_only_no_unseen_on_fit",True),
            ("all_active_blocks_exact_Id_coverage_no_duplicates",True),
            ("fixed_unique_feature_schemas_and_finite_or_NaN",True),
            ("all_output_shard_hashes_and_sizes_verified",True),
            ("upstream_files_unchanged",True),
        ]
        stats=writer.report()
        need(len(stats)>0 and not stats.duplicated(["block","feature","split"]).any(),"Invalid engineered diagnostics")
        fold_stats=[]
        for g in GROUPS:
            n,u,und=route_all.get(g,[0,0,0])
            need(n==info["split"]["split_rows"][g],"Route accounting mismatch")
            fold_stats.append(dict(split=g,rows=n,unseen_routes=u,unseen_route_pct=100*u/n if n else None,
                                   no_recorded_route=und))
        route=pd.DataFrame(fold_stats)
        scale=pd.DataFrame(dict(feature=info["numeric"],fit_observed=scales[3],
                                fit_mean=scales[0],fit_std=scales[1],used_in_z_aggregates=scales[2],
                                clipped_abs_z=args.z_clip))
        rv=pd.DataFrame([dict(route_key_hex=k.hex(),route=decode_route(k,info["stations"]),
                              fit_rows=v,fit_frequency=v/len(info["fit_ids"])) for k,v in
                         sorted(route_vocab.items(),key=lambda kv:(-kv[1],kv[0]))])
        blocks=pd.DataFrame([dict(block=k,kind=v["kind"],features=len(v["columns"]),
                                  scope=v["scope"],default_candidate=True) for k,v in writer.schemas.items()])
        fit=stats[stats.split.eq("fit")]
        nd=len(fit)
        feature_list=[dict(block=r.block,feature=r.feature,fit_empty=bool(r.empty),
                           fit_constant_observed=bool(r.constant_observed),default_candidate=True,
                           scope="RETROSPECTIVE_ONLY") for r in fit.itertuples()]
        csv(stage/"01_feature_families.csv",blocks)
        csv(stage/"02_numeric_fit_scales.csv",scale)
        csv(stage/"03_fit_route_vocabulary.csv",rv)
        csv(stage/"04_route_by_split.csv",route)
        csv(stage/"05_engineered_feature_stats.csv",stats)
        csv(stage/"06_validation_checks.csv",[dict(check=k,status="PASS" if v else "FAIL") for k,v in checks])
        csv(stage/"07_block_manifest.csv",writer.meta)
        csv(stage/"10_engineered_feature_candidates.csv",feature_list)
        schema=dict(format_version=1,scope="RETROSPECTIVE_END_OF_RECORD_NOT_DEPLOYMENT_READY",
                    blocks=writer.schemas,stations=info["stations"],lines=info["lines"],
                    active_splits=list(ACTIVE),encoding_block_dir=str(encoding),
                    encoding_alternatives_not_concatenated=True,
                    join_key="Id (shard field ids)",join_by_row_position=False,
                    missing_values="NaN preserved for numeric/derived values; packed missing masks",
                    route_key="one byte per station ordered by first recorded date; station index+1, high bit equals previous start, zero padding; ties do not prove order",
                    coverage_support="numeric/categorical Fit-observed original columns; Date all original timestamps",
                    numeric_z_fit_only=True,route_frequency_fit_only=True,z_clip=args.z_clip,
                    signed_group_interval="next distinct station start minus latest recorded end of immediately previous tied-start group; not physical idle time",
                    raw_absolute_date_as_predictor=False,id_as_predictor=False,
                    target_encoding_not_consumed=True,prediction_horizon_verified=False,
                    semantic_leakage_status="NOT_DETERMINED")
        put_json(stage/"08_feature_schema.json",schema)
        files=[] if args.tables_only else plots(stage,stats,route,writer.schemas)
        summary=dict(status="DONE",stage=STAGE,fit_rows=len(info["fit_ids"]),active_rows=total,
                     split_rows=info["split"]["split_rows"],stations=len(info["stations"]),lines=len(info["lines"]),
                     numeric_raw_candidates=len(info["numeric"]),numeric_raw_exported=not args.no_numeric_base,
                     numeric_mask_candidates=len(info["numeric_masks"]),categorical_raw_candidates=len(info["cat"]),
                     categorical_mask_candidates=len(info["mask_cols"]),date_source_columns=len(info["date"]),
                     engineered_candidates=nd,engineered_fit_empty=int(fit["empty"].sum()),
                     engineered_fit_constant_observed=int(fit.constant_observed.sum()),
                     engineered_fit_variable=int((~fit["empty"]&~fit.constant_observed).sum()),
                     features_by_block={k:len(v["columns"]) for k,v in writer.schemas.items()},
                     distinct_fit_routes=len(route_vocab),focused_category_interactions=len(info["focus_codes"]),
                     encoded_blocks=len(writer.schemas),shards=len(writer.meta),output_shard_bytes=sum(r["bytes"] for r in writer.meta),
                     mask_shards_verified=len(info["all_mask_meta"]),checks_passed=len(checks),checks_failed=0,
                     labels_used=False,model_trained=False,official_test_used_to_fit=False,
                     auto_feature_removal=False,semantic_leakage_status="NOT_DETERMINED",
                     prediction_horizon_verified=False,raw_absolute_date_as_predictor=False,id_as_predictor=False,
                     plots=files,configuration=config,seconds=round(time.time()-start,2))
        report=f"""# Feature Engineering — Bosch V3
**Status:** DONE

- {summary['engineered_candidates']} engineered candidate columns across {len(info['stations'])} stations and {len(info['lines'])} lines; {len(info['date'])} original Date source columns preserved.
- {summary['distinct_fit_routes']:,} distinct Fit timestamp-route patterns. Route uses station first recorded timestamps, with explicit ties; not proven physical sequence. Route frequency learned on Fit only.
- Numeric statistics use Fit-only mean/std and clipped z scores; different anonymous sensors aggregate only after within-feature standardization. Raw Numeric block exported: {summary['numeric_raw_exported']}.
- Date spans, distinct observed timestamps, relative starts/ends and max consecutive observed timestamp gaps calculated per product. Gaps measure recorded timestamps, not proven physical idle time; inter-group interval/overlap proxies use adjacent distinct recorded start groups.
- Coverage uses Fit-supported original Numeric/Categorical columns, full Date sources, not assumed physical station visit.
- S32 category-conditioned values use preserved Fit category IDs and source features; prior EDA inspected full Train; do not claim independent validation.
- No Response read; no label-based feature selection, no raw Date or Id predictor. No resampling/model training. No accuracy/AP improvement claimed.
- All candidate blocks are retrospective, not confirmed available at prediction time. Test chronology overlaps Train; learned Fit route/scales not an as-of deployment policy.
- Engineered Fit empty: {summary['engineered_fit_empty']}; constant observed: {summary['engineered_fit_constant_observed']}; variable: {summary['engineered_fit_variable']}. No automatic deletion before Feature Selection.
- Join blocks from 07_block_manifest.csv and previous categorical_encoding by Id, never row order. Purged/undated rows excluded from exported model input.
"""
        (stage/"FEATURE_ENGINEERING_REPORT.md").write_text(report,encoding="utf-8")
        artifacts=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
                   for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",artifacts)
        summary["output_manifest_sha256"]=sha(stage/"09_output_manifest.csv")
        put_json(stage/"00_summary.json",summary)
        ce.assert_inputs(info)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup already exists");out.rename(backup)
        try:stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Prior output backed up: "+str(backup))
        log(f"DONE: {len(checks)}/{len(checks)} checks; {out}")
        print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    finally:
        if stage.exists():shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    for key in ("raw-dir","split-dir","missing-dir","duplicate-dir","encoding-dir","output-dir"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--chunksize",type=int,default=4000)
    p.add_argument("--date-chunksize",type=int,default=2000)
    p.add_argument("--shard-rows",type=int,default=20000)
    p.add_argument("--log-chunks",type=int,default=20)
    p.add_argument("--z-clip",type=float,default=10.)
    p.add_argument("--no-numeric-base",action="store_true",help="Skip raw numeric block; only emit engineered blocks")
    p.add_argument("--tables-only",action="store_true",help="Skip charts, still export blocks")
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    if min(a.chunksize,a.date_chunksize,a.shard_rows,a.log_chunks)<1 or not math.isfinite(a.z_clip) or a.z_clip<=3:
        p.error("Invalid chunk sizes or z_clip (must be >3)")
    try:run(a)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
        log("FAILED: "+str(exc));raise SystemExit(2)


if __name__=="__main__":
    main()
