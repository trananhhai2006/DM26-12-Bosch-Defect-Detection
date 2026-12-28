# -*- coding: utf-8 -*-
"""Bosch V3 - Feature Selection (retrospective, validation-only model selection).

Prerequisites: categorical_encoding.py and feature_engineering.py beside this
file, and their DONE outputs. Uses verified split/feature manifests. Full
Fit-only structural eligibility; supervised ranking on all Fit defects plus
a seeded sample of Fit negatives with inverse sampling weights. Fixed early
Fit bin-risk direction is checked in later Fit chronological windows.
Model subset/encoding selection on balanced 1:1 Validation.
Holdout and official Test feature shards are never loaded for selection.
Raw Train Id/Response and (if needed) Date scans include all rows, but
non-active rows are discarded before any fitting or scoring.
No final fitted model is saved. All candidates remain retrospective.
"""
import argparse
import gc
import hashlib
import json
import math
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    import categorical_encoding as ce
    import feature_engineering as fe
except ImportError as exc:
    raise SystemExit("Keep categorical_encoding.py and feature_engineering.py in the same src directory.") from exc

STAGE="feature_selection"
VERSION=1
ACTIVE=("fit","validation")
CODE=ce.CODE
BUDGETS=(.1,.2,.3,.4,.5,.6,1.,2.,3.,5.,10.)
need,log,sha,fp,js,put_json,csv=ce.need,ce.log,ce.sha,ce.fp,ce.js,ce.put_json,ce.csv
manifest,verified=ce.manifest,ce.verified


def load_inputs(raw,split,missing,dedup,encoding,engineering):
    info=fe.load_inputs(raw,split,missing,dedup,encoding)
    sp=engineering/"00_summary.json";s=js(sp)
    need(s["status"]=="DONE" and s["stage"]=="feature_engineering" and s["checks_failed"]==0
         and s["numeric_raw_exported"] is True,
         "Feature Engineering must be DONE with numeric_base exported (run without --no-numeric-base)")
    need(s["configuration"]["source_fingerprints"]==info["sig"]
         and s["configuration"]["upstream_file_hashes"]==info["hashes"]
         and s["split_rows"]==info["split"]["split_rows"],"Feature Engineering lineage/splits mismatch")
    fm=manifest(engineering,s,"09_output_manifest.csv")
    sc=verified(engineering,fm,"08_feature_schema.json")
    bl=verified(engineering,fm,"07_block_manifest.csv")
    stats_path=verified(engineering,fm,"05_engineered_feature_stats.csv")
    family_path=verified(engineering,fm,"01_feature_families.csv")
    schema=js(sc)
    need(schema["format_version"]==1 and schema["scope"]=="RETROSPECTIVE_END_OF_RECORD_NOT_DEPLOYMENT_READY"
         and schema["active_splits"]==list(ce.ACTIVE)
         and schema["raw_absolute_date_as_predictor"] is False and schema["id_as_predictor"] is False
         and schema["route_frequency_fit_only"] and schema["numeric_z_fit_only"]
         and Path(schema["encoding_block_dir"]).resolve()==encoding.resolve(),"Engineering schema mismatch")
    blocks=schema["blocks"]
    need("numeric_base" in blocks and blocks["numeric_base"]["columns"]==info["numeric"]
         and blocks["numeric_base"]["masks"]==info["numeric_mask_specs"],"Numeric base schema mismatch")
    b=pd.read_csv(bl,dtype={"relative_path":str,"sha256":str})
    need(b.relative_path.is_unique and len(b)==s["shards"] and set(b.block)==set(blocks)
         and b.split.isin(ce.ACTIVE).all(),"Engineering block manifest mismatch")
    for block,spec in blocks.items():
        q=b[b.block.eq(block)]
        need((q["columns"]==len(spec["columns"])).all(),"Block column counts mismatch")
        need(all(int(q[q.split.eq(g)].rows.sum())==s["split_rows"][g] for g in ce.ACTIVE),
             "Block row counts mismatch")
    st=pd.read_csv(stats_path)
    st=st[st.split.eq("fit")].set_index(["block","feature"])
    need(st.index.is_unique and len(st)==s["engineered_candidates"],"Fit engineered statistics mismatch")
    n=len(info["fit_ids"]);inventory=[]
    def add(block,name,kind,index,arr,observed,constant,family):
        need(name!="Id" and name!="Response" and 0<=observed<=n,"Invalid candidate metadata")
        reason=("FIT_EMPTY" if observed==0 else "FIT_FULLY_OBSERVED_CONSTANT" if constant and observed==n
                else "KEEP_CONSTANT_OBSERVED_VARIABLE_MISSINGNESS" if constant else "KEEP_VARIABLE")
        if kind in ("mask","nominal"):reason="KEEP_FROZEN_"+kind.upper()
        inventory.append(dict(feature=name,block=block,array=arr,source_index=index,kind=kind,family=family,
                              fit_observed=int(observed),fit_constant_observed=bool(constant),
                              eligible=not reason.startswith("FIT_"),structural_decision=reason))
    for block,spec in blocks.items():
        for i,f in enumerate(spec["columns"]):
            if block=="numeric_base":
                r=info["all_policy"].loc[("numeric",f)]
                add(block,f,"numeric",i,"values",int(r.fit_observed),False,"numeric_raw")
            else:
                r=st.loc[(block,f)]
                need(int(r.rows)==n,"Wrong Fit engineered stats population")
                add(block,f,"numeric",i,"values",int(r.observed),bool(r.constant_observed),block)
        if block=="numeric_base":
            for i,r in enumerate(spec["masks"]):
                obs=int(info["all_policy"].loc[("numeric",r["feature"]),"fit_observed"])
                need(0<obs<n,"Frozen numeric mask must vary on Fit")
                add(block,r["output_name"],"mask",i,"missing_bits",n,False,"numeric_mask")
    for i,f in enumerate(info["cat"]):
        add("categorical_encoding",f,"nominal",i,"ordinal",n,False,"categorical_raw")
    for i,r in enumerate(info["mask_specs"]):
        obs=int(info["all_policy"].loc[("categorical",r["feature"]),"fit_observed"])
        need(0<obs<n,"Frozen categorical mask must vary on Fit")
        add("categorical_encoding",r["output_name"],"mask",i,"missing_bits",n,False,"categorical_mask")
    d=pd.DataFrame(inventory)
    need(d.feature.is_unique and len(d)==s["engineered_candidates"]+s["numeric_raw_candidates"]
         +s["numeric_mask_candidates"]+s["categorical_raw_candidates"]+s["categorical_mask_candidates"],
         "Candidate inventory mismatch")
    d.insert(0,"column_index",np.arange(len(d),dtype=int))
    # Vocabulary supports all three representations from the same frozen codes.
    vv=verified(encoding,info["enc_manifest"],"02_fit_vocabulary.csv")
    v=pd.read_csv(vv,keep_default_na=False,dtype={"feature":str,"literal":str,"kind":str})
    offsets=np.asarray(info["enc_schema"]["onehot_offsets"],dtype=np.int64)
    cat_freq={};cat_sizes={}
    for i,f in enumerate(info["cat"]):
        q=v[v.feature.eq(f)].sort_values("code")
        num=int(offsets[i+1]-offsets[i])
        need(len(q)==num and np.array_equal(q.code.to_numpy(),np.arange(num))
             and int(q.fit_count.sum())==n and int(q.fit_count.iloc[1])==0,
             "Invalid frozen categorical vocabulary")
        freq=q.fit_count.to_numpy(dtype=np.float64)/n
        need(np.allclose(freq,q.fit_frequency.astype(float).to_numpy()),"Frequency vocabulary mismatch")
        cat_freq[f]=freq.astype(np.float32);cat_sizes[f]=num
    info.update(engineering=s,eng_dir=engineering,eng_manifest=fm,eng_schema=schema,eng_shards=b,
                inventory=d,cat_freq=cat_freq,cat_sizes=cat_sizes)
    info["hashes"].update({str(p):sha(p) for p in (sp,sc,bl,stats_path,family_path,vv,engineering/"09_output_manifest.csv")})
    return info


def labels(info,args):
    """Read Id/Response columns only; discard all non-Fit/Validation labels."""
    idx,codes=info["indices"]["train"]
    seen=np.zeros(len(idx),bool)
    result={g:(pd.Index(np.sort(idx[codes==CODE[g]].to_numpy())),None) for g in ACTIVE}
    result={g:(ix,np.full(len(ix),-1,np.int8)) for g,(ix,_) in result.items()}
    for df in pd.read_csv(info["raw"]["train_numeric"],usecols=["Id","Response"],dtype={"Id":"int64","Response":"float64"},
                          chunksize=max(args.chunksize,10000)):
        ids,pos,gcodes=ce.locate(df,idx,codes,seen)
        for g in ACTIVE:
            take=gcodes==CODE[g]
            if take.any():
                ix,y=result[g];p=ix.get_indexer(ids[take]);v=df.Response.to_numpy()[take]
                need(not (p<0).any() and np.isin(v,[0,1]).all(),"Invalid active labels")
                y[p]=v.astype(np.int8)
    need(seen.all(),"Incomplete Train Id scan")
    for g,(ix,y) in result.items():
        need((y>=0).all() and int(y.sum())==info["split"]["split_defects"][g]
             and 0<int(y.sum())<len(y),"Active label count mismatch")
    return result


def fit_dates(info,args,root,fit_index):
    """Prefer checked EDA raw Date bounds cache; otherwise scan Train Date."""
    path=root/"results/data_understanding/date_analysis/cache/train_date_aggregates.npz"
    first=np.full(len(fit_index),np.nan);last=np.full_like(first,np.nan)
    used="raw_train_date"
    if path.is_file() and not args.refresh_dates:
        try:
            with np.load(path,allow_pickle=False) as z:
                sig=json.loads(str(z["signature"].item()))
                need(sig.get("version")==1 and sig.get("date")==info["sig"]["train_date"]
                     and sig.get("features")==info["date"] and sig.get("labels")==info["sig"]["train_numeric"],
                     "Stale Date cache signature")
                ids=z["ids"];a=z["first"];b=z["last"]
            full=info["indices"]["train"][0];k=pd.Index(ids)
            need(ids.ndim==1 and a.shape==b.shape==ids.shape and k.is_unique and len(k)==len(full)
                 and (full.get_indexer(ids)>=0).all(),"Date cache Id coverage mismatch")
            pos=k.get_indexer(fit_index)
            need(not (pos<0).any(),"Fit Id absent in Date cache")
            first=a[pos].astype(float);last=b[pos].astype(float)
            used="verified_metadata_date_cache"
            log("Reusing Fit first/last Date from signed-source cache")
        except (OSError,ValueError,KeyError,TypeError,EOFError) as exc:
            log("Date cache not usable, scanning raw Train Date: "+str(exc))
            first[:]=np.nan;last[:]=np.nan
    if used=="raw_train_date":
        idx,codes=info["indices"]["train"];seen=np.zeros(len(idx),bool)
        for i,df in enumerate(fe.raw_chunks(info,"train","date",info["date"],args),1):
            ids,pos,g=ce.locate(df,idx,codes,seen)
            take=g==CODE["fit"]
            if take.any():
                x=df.loc[take,info["date"]].to_numpy(dtype=np.float64,copy=False)
                finite=np.isfinite(x);need(finite.any(axis=1).all(),"Undated Fit product")
                pp=fit_index.get_indexer(ids[take]);need(not (pp<0).any(),"Fit date Id mismatch")
                first[pp]=np.where(finite,x,np.inf).min(axis=1)
                last[pp]=np.where(finite,x,-np.inf).max(axis=1)
            if i==1 or i%args.log_chunks==0:
                log(f"Temporal stability Date scan: {int(seen.sum()):,}/{len(idx):,}")
        need(seen.all(),"Incomplete date coverage")
    cutoff=info["split"]["fit_validation_cutoff"];margin=info["split"]["purge_margin_date_units"]
    need(np.isfinite(first).all() and np.isfinite(last).all() and (first<=last).all()
         and (last<cutoff-margin).all(),"Fit time bounds inconsistent with frozen split")
    return first,last,used


def sample_fit(y, first, last, args, margin):
    rng = np.random.default_rng(args.seed)

    y = np.asarray(y).ravel()
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)

    need(
        0 < len(pos) <= len(neg),
        "Invalid Fit class distribution"
    )

    selected_neg = rng.choice(
        neg,
        size=len(pos),
        replace=False
    )

    pick = np.sort(np.r_[pos, selected_neg])
    w = np.ones(len(pick), dtype=np.float64)

    need(
        int((y[pick] == 0).sum())
        == int((y[pick] == 1).sum()),
        "Fit balance failed"
    )

    log(f"FIT ORIGINAL: {len(y):,}")
    log(f"FIT BALANCED: {len(pick):,}")
    log(f"NORMAL: {len(pos):,}")
    log(f"DEFECT: {len(pos):,}")
    log("FIT RATIO: 1:1")

    cuts = np.unique(
        np.quantile(
            first,
            [.5, 2/3, 5/6],
            method="higher"
        )
    )

    cuts = cuts[
        (cuts > first.min())
        & (cuts <= first.max())
    ]

    if len(cuts):
        early = (
            (first[pick] < cuts[0])
            & (last[pick] < cuts[0] - margin)
        )

        windows = np.searchsorted(
            cuts,
            first[pick],
            side="right"
        ).astype(np.int16)

        windows[
            (windows == 0) & ~early
        ] = -1

    else:
        early = np.zeros(len(pick), dtype=bool)

        windows = np.full(
            len(pick), -1, dtype=np.int16
        )

    rows = []

    for j in sorted(np.unique(windows)):
        t = windows == j

        rows.append(dict(
            window=int(j),
            role=(
                "EARLY_PURGED_FIT" if j == 0
                else "LATER_FIT" if j > 0
                else "EXCLUDED_FROM_TEMPORAL_ONLY"
            ),
            sample_rows=int(t.sum()),
            sample_defects=int(y[pick][t].sum()),
            weighted_rows=float(w[t].sum()),
            first_min=float(first[pick][t].min()),
            first_max=float(first[pick][t].max())
        ))

    return pick, w, early, windows, rows


def allocate_matrix(path,shape):
    return np.memmap(path,mode="w+",dtype=np.float32,shape=shape)


def load_matrices(info,stage,fit_index,val_index,args):
    """Id-align every active Fit/Validation shard, never open Holdout/Test shards."""
    d=info["inventory"];k=len(d)
    xfit=allocate_matrix(stage/"fit_matrix.bin",(len(fit_index),k))
    xval=allocate_matrix(stage/"validation_matrix.bin",(len(val_index),k))
    targets={"fit":(fit_index,xfit),"validation":(val_index,xval)}
    verified_count=0
    try:
        for block,group in d.groupby("block",sort=False):
            cat=block=="categorical_encoding"
            if cat:
                meta=info["enc_shards"];base=info["enc_dir"];mf=info["enc_manifest"]
            else:
                meta=info["eng_shards"].query("block == @block");base=info["eng_dir"];mf=info["eng_manifest"]
            for g,(target_idx,X) in targets.items():
                fullidx=info["indices"]["train"][0][info["indices"]["train"][1]==CODE[g]]
                allseen=np.zeros(len(fullidx),bool);selected=np.zeros(len(target_idx),bool)
                for r in meta[meta.split.eq(g)].itertuples():
                    path=verified(base,mf,r.relative_path)
                    need(r.sha256==mf.loc[r.relative_path,"sha256"] and int(r.bytes)==path.stat().st_size,
                         "Shard inner/outer manifest mismatch")
                    with np.load(path,allow_pickle=False) as z:
                        ids=z["ids"]
                        need(ids.ndim==1 and len(ids)==r.rows and pd.Index(ids).is_unique,"Invalid shard Ids")
                        pp=fullidx.get_indexer(ids)
                        need(not (pp<0).any() and not allseen[pp].any(),"Wrong or repeated split Id in "+block)
                        allseen[pp]=True
                        p=target_idx.get_indexer(ids);take=p>=0
                        need(not selected[p[take]].any(),"Repeated selected Id")
                        selected[p[take]]=True
                        values=z["ordinal"] if cat else z["values"]
                        value_specs=group[group.array.isin(["values","ordinal"])]
                        need(values.ndim==2 and values.shape==(len(ids),len(value_specs))
                             and not np.isinf(values).any(),"Invalid value block shape")
                        if cat:
                            need(np.issubdtype(values.dtype,np.integer),"Nominal category codes not integers")
                            offs=np.asarray(info["enc_schema"]["onehot_offsets"])
                            need((values>=0).all() and (values<np.diff(offs)).all(),"Invalid category codes")
                            if g=="fit":need(not (values==1).any(),"Fit unseen ordinal code")
                        if take.any():
                            X[np.ix_(p[take],value_specs.column_index.to_numpy(dtype=int))]=values[take]
                        mask_specs=group[group.array.eq("missing_bits")]
                        if len(mask_specs):
                            mask=z["missing_bits"]
                            need(mask.shape==(len(ids),(len(mask_specs)+7)//8) and mask.dtype==np.uint8,
                                 "Invalid packed mask shape")
                            if len(mask_specs)%8:need(not (mask[:,-1]>>(len(mask_specs)%8)).any(),"Invalid packed mask padding")
                            if take.any():
                                X[np.ix_(p[take],mask_specs.column_index.to_numpy(dtype=int))]=np.unpackbits(
                                    mask[take],axis=1,count=len(mask_specs),bitorder="little")
                    verified_count+=1
                need(allseen.all() and selected.all(),"Incomplete Fit/Validation block coverage")
                log(f"Aligned {block}/{g}: {len(target_idx):,} selected rows, full source Id coverage")
        xfit.flush();xval.flush()
        return xfit,xval,verified_count
    except BaseException:
        xfit._mmap.close();xval._mmap.close()
        raise


def bin_feature(x,kind,early,bins,catsize):
    if kind=="nominal":
        need(np.isfinite(x).all() and (x>=0).all() and (x<catsize).all(),"Invalid nominal sample")
        return x.astype(np.int32),catsize
    finite=np.isfinite(x)
    # No look-ahead: windows are scored using only the supplied reference rows.
    base=x[finite&early]
    if len(base)==0:return finite.astype(np.int32),2
    if base.min()==base.max():edges=np.empty(0)
    else:
        edges=np.unique(np.quantile(base,np.linspace(0,1,bins+1)[1:-1]))
        edges=edges[(edges>base.min())&(edges<base.max())]
    c=np.zeros(len(x),np.int32)
    c[finite]=np.searchsorted(edges,x[finite],side="right")+1
    return c,len(edges)+2


def tabulate(b,y,w,n):
    total=np.bincount(b,weights=w,minlength=n).astype(float)
    defect=np.bincount(b,weights=w*y,minlength=n).astype(float)
    return total,defect


def mutual_info(total,defect):
    cells=np.column_stack([total-defect,defect])
    n=cells.sum()
    if not n:return 0.
    p=cells/n;pr=p.sum(axis=1)[:,None];pc=p.sum(axis=0)[None,:]
    expected=pr*pc
    take=p>0
    return float(max(0.,np.sum(p[take]*np.log(p[take]/expected[take]))))


def weighted_bin_ap(total,defect,scores):
    p=defect.sum();n=total.sum()
    if not n or not 0<p<n:return None,None
    idx=np.argsort(-scores,kind="stable")
    t=total[idx];d=defect[idx];s=scores[idx]
    # Consolidate tied risk scores, matching stepwise AP.
    end=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tc=np.cumsum(t)[end];dc=np.cumsum(d)[end];inc=np.diff(np.r_[0.,dc])
    precision=np.divide(dc,tc,out=np.zeros_like(dc, dtype=float),where=tc>0)
    ap=float(np.dot(inc/p,precision))
    return ap,ap/(p/n)


def rank_univariate(X,y,w,early,windows,info,args):
    d=info["inventory"];out=[]
    later=[int(j) for j in np.unique(windows) if j>0]
    valid_early=early.any() and 0<y[early].sum()<early.sum()
    for r in d.itertuples():
        x=np.asarray(X[:,r.column_index]);finite=np.isfinite(x)
        b_mi,n_mi=bin_feature(x,r.kind,np.ones(len(x),bool),args.mi_bins,info["cat_sizes"].get(r.feature,0))
        total,defects=tabulate(b_mi,y,w,n_mi);mi=mutual_info(total,defects)
        lifts=[];aps=[];later_results={}
        if valid_early:
            b,n=bin_feature(x,r.kind,early,args.mi_bins,info["cat_sizes"].get(r.feature,0))
            t,d0=tabulate(b[early],y[early],w[early],n)
            prior=d0.sum()/t.sum()
            score=(d0+args.temporal_alpha*prior)/(t+args.temporal_alpha)
            for j in later:
                take=windows==j
                tt,dd=tabulate(b[take],y[take],w[take],n)
                ap,lift=weighted_bin_ap(tt,dd,score)
                later_results[j]=(ap,lift)
                if lift is not None:aps.append(ap);lifts.append(lift)
        vv=x[finite].astype(np.float64)
        row=dict(feature=r.feature,column_index=r.column_index,weighted_mi_nats=mi,
                 sample_observed=int(finite.sum()),sample_constant_observed=bool(len(vv)>0 and vv.min()==vv.max()),
                 sample_variance=float(vv.var()) if len(vv) else None,
                 temporal_valid_windows=len(lifts),temporal_median_lift=float(np.median(lifts)) if lifts else None,
                 temporal_min_lift=min(lifts) if lifts else None,
                 temporal_median_ap=float(np.median(aps)) if aps else None)
        # Report each fixed-direction later window, not refit direction there.
        for j,(ap,lift) in later_results.items():
            row[f"later_window_{j}_ap"]=ap;row[f"later_window_{j}_lift"]=lift
        out.append(row)
        if (r.column_index+1)%200==0:log(f"Fit-only MI/stability scored {r.column_index+1:,}/{len(d):,}")
    return pd.DataFrame(out)


def model_backend(args):
    if args.backend in ("auto","lightgbm"):
        try:
            __import__("lightgbm")
            return "lightgbm"
        except (ImportError,OSError):
            if args.backend=="lightgbm":raise ValueError("LightGBM unavailable; install lightgbm or use --backend extra_trees")
    return "extra_trees"


def matrix_representation(X,rows,selected,info,encoding):
    d=info["inventory"].iloc[selected]
    if encoding=="ordinal":
        return np.asarray(X[np.ix_(rows,np.asarray(selected))],dtype=np.float32)
    # Only convert the categorical source columns; never concatenate
    # alternative encodings of the same feature.
    base=np.asarray(X[np.ix_(rows,np.asarray(selected))],dtype=np.float32)
    if encoding=="frequency":
        for j,r in enumerate(d.itertuples()):
            if r.kind=="nominal":base[:,j]=info["cat_freq"][r.feature][base[:,j].astype(np.int32)]
        return base
    sizes=[info["cat_sizes"][r.feature] if r.kind=="nominal" else 1 for r in d.itertuples()]
    out=np.zeros((len(rows),sum(sizes)),np.float32);p=0
    for j,(r,size) in enumerate(zip(d.itertuples(),sizes)):
        if r.kind=="nominal":
            out[np.arange(len(rows)),p+base[:,j].astype(np.int32)]=1.
        else:out[:,p]=base[:,j]
        p+=size
    return out


def sentinel(x):
    # ExtraTrees fallback only. Fixed sentinel encodes missing, distinct from
    # ordinary Bosch anonymous Numeric/Date ranges; reject actual collision.
    finite=np.isfinite(x)
    need(not ((x[finite]<=-1e20).any()),"Fallback sentinel out of safe range")
    x[~finite]=-1e20
    return x


def train_trial(X,y,w,selected,encoding,info,args,backend):
    x=matrix_representation(X,np.arange(len(X)),selected,info,encoding)
    catpos=[i for i,r in enumerate(info["inventory"].iloc[selected].itertuples()) if r.kind=="nominal"] if encoding=="ordinal" else []
    weight=w*np.where(y==1,args.positive_weight,1.)
    weight=weight/weight.mean()
    if backend=="lightgbm":
        from lightgbm import LGBMClassifier
        model=LGBMClassifier(n_estimators=args.num_trees,learning_rate=.06,num_leaves=31,max_depth=7,
                             min_child_samples=min(40,max(2,len(y)//50)),reg_lambda=5.,
                             colsample_bytree=.85,subsample=.9,subsample_freq=1,
                             random_state=args.seed,n_jobs=args.threads,importance_type="gain",
                             verbosity=-1,force_col_wise=True)
        model.fit(x,y,sample_weight=weight,categorical_feature=catpos if catpos else "auto")
    else:
        from sklearn.ensemble import ExtraTreesClassifier
        model=ExtraTreesClassifier(n_estimators=args.num_trees,max_depth=10,
                                   min_samples_leaf=min(12,max(1,len(y)//100)),
                                   max_features="sqrt",n_jobs=args.threads,random_state=args.seed)
        model.fit(sentinel(x),y,sample_weight=weight)
    width=x.shape[1]
    del x;gc.collect()
    return model,width


def predict_trial(model,X,selected,encoding,info,args,backend):
    p=np.empty(len(X),dtype=np.float64)
    for i in range(0,len(X),args.predict_rows):
        rows=np.arange(i,min(i+args.predict_rows,len(X)))
        x=matrix_representation(X,rows,selected,info,encoding)
        if backend=="extra_trees":x=sentinel(x)
        p[rows]=model.predict_proba(x)[:,1]
    need(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),"Invalid Validation predictions")
    return p


def budget_metrics(y,p,trial,budgets,tie):
    order=np.lexsort((tie,-p));sorted_y=y[order];cum=np.cumsum(sorted_y,dtype=np.int64)
    n=len(y);positive=int(y.sum());out=[]
    for budget in budgets:
        # Ceiling retains at least one row in small fixtures. Report actual budget.
        k=min(n,max(1,int(math.ceil(n*budget/100))))
        tp=int(cum[k-1]);fp=k-tp;fn=positive-tp;tn=n-k-fn
        precision=tp/k;recall=tp/positive
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        den=math.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
        mcc=(tp*tn-fp*fn)/den if den else 0.
        out.append(dict(trial=trial,requested_budget_pct=budget,actual_budget_pct=100*k/n,
                        inspected=k,tp=tp,fp=fp,fn=fn,tn=tn,precision=precision,recall=recall,
                        f1=f1,mcc=mcc,precision_recall_both_ge_70=bool(precision>=.7 and recall>=.7)))
    return out


def correlation_candidates(X,w,eligible,info,args,rank_order):
    """Fit sample pairwise Pearson only within identical sampled missing masks.

    Report high-correlation pairs; same-family representatives are an
    experimental subset, never an irreversible deletion. Nominal codes excluded.
    """
    rng=np.random.default_rng(args.seed+17)
    rows=np.sort(rng.choice(len(X),size=min(args.correlation_rows,len(X)),replace=False))
    d=info["inventory"]
    groups=defaultdict(list)
    for j in eligible:
        if d.iloc[j].kind=="nominal":continue
        a=np.asarray(X[rows,j]);obs=np.isfinite(a)
        if obs.sum()<args.correlation_min_observed or a[obs].min()==a[obs].max():continue
        groups[np.packbits(obs,bitorder="little").tobytes()].append(int(j))
    ranks={int(j):i for i,j in enumerate(rank_order)}
    pairs=[];neighbors=defaultdict(set)
    for members in groups.values():
        if len(members)<2:continue
        xx=np.asarray(X[np.ix_(rows,np.array(members))],dtype=np.float64)
        mask=np.isfinite(xx[:,0]);x=xx[mask]
        ww=w[rows][mask];ww/=ww.sum()
        centered=x-(ww[:,None]*x).sum(axis=0)
        norm=np.sqrt((ww[:,None]*centered**2).sum(axis=0))
        z=np.divide(centered,norm,out=np.zeros_like(centered),where=norm>0)*np.sqrt(ww[:,None])
        corr=z.T@z
        ii,jj=np.where(np.triu(np.abs(corr)>=args.correlation_threshold,k=1))
        for a,b in zip(ii,jj):
            u,v=members[int(a)],members[int(b)]
            same=d.iloc[u].family==d.iloc[v].family
            rep,other=(u,v) if ranks[u]<ranks[v] else (v,u)
            pairs.append(dict(feature_a=d.iloc[u].feature,feature_b=d.iloc[v].feature,
                              correlation=float(corr[a,b]),sample_pair_observed=int(mask.sum()),
                              same_sample_missing_mask=True,same_family=bool(same),
                              higher_rank_feature=d.iloc[rep].feature,lower_rank_feature=d.iloc[other].feature,
                              action="TRIAL_PRUNE_ELIGIBLE" if same else "AUDIT_ONLY"))
            if same:neighbors[u].add(v);neighbors[v].add(u)
    keep=[];removed=set()
    for j in rank_order:
        j=int(j)
        if j in removed:continue
        keep.append(j);removed.update(neighbors[j])
    return pd.DataFrame(pairs,columns=["feature_a","feature_b","correlation","sample_pair_observed",
                        "same_sample_missing_mask","same_family","higher_rank_feature","lower_rank_feature","action"]),keep


def plots(stage,scores,comparison,budgets,chosen):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:return []
    files=[]
    a=scores[scores.eligible].sort_values("combined_rank_score",ascending=False).head(25)
    fig,ax=plt.subplots(figsize=(12,8));ax.barh(a.feature,a.combined_rank_score,color="#2876a6");ax.invert_yaxis()
    ax.set(xlabel="Combined Fit rank score (relative)",title="Top Fit-ranked candidate features")
    fig.tight_layout();p=stage/"P01_fit_feature_rank.png";fig.savefig(p,dpi=150);plt.close(fig);files.append(p.name)
    a=comparison.sort_values("validation_ap")
    fig,ax=plt.subplots(figsize=(11,max(4,len(a)*.45)))
    ax.barh(a.trial,a.validation_ap,color=["#32936f" if t==chosen else "#2876a6" for t in a.trial])
    ax.axvline(a.validation_prevalence.iloc[0],color="#dc4b49",ls="--",label="Validation prevalence")
    ax.legend();ax.set(xlabel="Average Precision",title="Complete chronological Validation: feature subsets/encodings")
    fig.tight_layout();p=stage/"P02_validation_subset_ap.png";fig.savefig(p,dpi=150);plt.close(fig);files.append(p.name)
    a=budgets[budgets.trial.eq(chosen)]
    fig,ax=plt.subplots(figsize=(10,5))
    for name,color in [("precision","#2876a6"),("recall","#e99438"),("f1","#32936f"),("mcc","#896caf")]:
        ax.plot(a.requested_budget_pct,100*a[name],marker="o",label=name,color=color)
    ax.axhline(70,ls="--",color="#dc4b49",label="70% aspirational target")
    ax.set(xlabel="Requested inspection budget (%)",ylabel="Metric × 100",title="Selected trial: Validation budget trade-offs")
    ax.legend();fig.tight_layout();p=stage/"P03_validation_budget_tradeoffs.png";fig.savefig(p,dpi=150);plt.close(fig);files.append(p.name)
    return files


def run(args):
    args.positive_weight = 1.0

    args.top_k = [
        50, 100, 200, 300, 400,
        500, 700, 1000, 1500, 2000
    ]

    args.budgets = [
        5., 10., 15., 20., 25.,
        30., 35., 40., 45., 50.,
        55., 60., 65., 70., 75.,
        80., 85., 90., 95., 100.
    ]

    start=time.time();root=args.root.resolve();prep=root/"results/data_preparation"
    raw=(args.raw_dir or root/"data/raw").resolve()
    split=(args.split_dir or prep/"data_splitting").resolve();missing=(args.missing_dir or prep/"missing_value_handling").resolve()
    dedup=(args.duplicate_dir or prep/"duplicate_constant_handling").resolve()
    encoding=(args.encoding_dir or prep/"categorical_encoding").resolve()
    engineering=(args.engineering_dir or prep/"feature_engineering").resolve()
    out=(args.output_dir or prep/STAGE).resolve()
    for p in (raw,split,missing,dedup,encoding,engineering,(root/"results/data_understanding").resolve()):
        need(not(out==p or out.is_relative_to(p) or p.is_relative_to(out)),"Output overlaps sources")
    info=load_inputs(raw,split,missing,dedup,encoding,engineering)
    backend=model_backend(args);log("Diagnostic model backend: "+backend)
    if backend=="extra_trees":log("Fallback: ExtraTrees uses sentinel missing and arbitrary ordinal IDs; compare encodings, not native categorical behavior.")
    config=dict(version=VERSION,source_fingerprints=info["sig"],upstream_file_hashes=info["hashes"],
                backend=backend,seed=args.seed,max_fit_negatives=args.max_fit_negatives,num_trees=args.num_trees,
                threads=args.threads,positive_weight=args.positive_weight,mi_bins=args.mi_bins,
                temporal_alpha=args.temporal_alpha,correlation_rows=args.correlation_rows,
                correlation_min_observed=args.correlation_min_observed,correlation_threshold=args.correlation_threshold,
                top_k=args.top_k,budgets=args.budgets,skip_encoding_comparison=args.skip_encoding_comparison,
                refresh_dates=args.refresh_dates,
                tables_only=args.tables_only,
                sampling="balanced_1_1")
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        need((out/"00_summary.json").is_file() and js(out/"00_summary.json").get("stage")==STAGE,
             "Existing directory is not Feature Selection output")
        if not args.force:
            old=js(out/"00_summary.json")
            if old.get("status")=="DONE" and old.get("configuration")==config:
                om=manifest(out,old,"09_output_manifest.csv")
                for name in om.index:verified(out,om,name)
                log("Existing DONE output verified");print(json.dumps(old,indent=2));return
            raise FileExistsError("Existing output/config differs; use --force to back up and rebuild")
    d=info["inventory"];eligible=d.loc[d.eligible,"column_index"].to_numpy(dtype=int)
    need(len(eligible)>=1,"No structurally eligible candidates")
    lab=labels(info,args);fit_idx,yfull=lab["fit"];val_idx,yval=lab["validation"]
    first,last,time_origin=fit_dates(info,args,root,fit_idx)
    pick,w,early,windows,temporal=sample_fit(yfull,first,last,args,info["split"]["purge_margin_date_units"])
    ys = yfull[pick]
    sample_idx = fit_idx[pick]

    original_validation_rows = len(yval)

    rng = np.random.default_rng(args.seed)

    # Reproduce Fit sampling before Validation sampling.
    rng.choice(
        np.flatnonzero(yfull == 0),
        size=int((yfull == 1).sum()),
        replace=False
    )

    val_pos = np.flatnonzero(yval == 1)
    val_neg = np.flatnonzero(yval == 0)

    need(
        0 < len(val_pos) <= len(val_neg),
        "Invalid Validation class distribution"
    )

    selected_val_neg = rng.choice(
        val_neg,
        size=len(val_pos),
        replace=False
    )

    val_pick = np.sort(
        np.r_[val_pos, selected_val_neg]
    )

    val_idx = val_idx[val_pick]
    yval = yval[val_pick]

    need(
        int((yval == 0).sum())
        == int((yval == 1).sum()),
        "Validation balance failed"
    )

    log(f"VALIDATION ORIGINAL: {original_validation_rows:,}")
    log(f"VALIDATION BALANCED: {len(yval):,}")
    log(f"NORMAL: {int((yval == 0).sum()):,}")
    log(f"DEFECT: {int((yval == 1).sum()):,}")
    log("VALIDATION RATIO: 1:1")

    del first, last
    storage=(len(sample_idx)+len(val_idx))*len(d)*4
    need(shutil.disk_usage(out.parent).free>=storage+256*1024**2,
         f"Insufficient temporary disk; need about {storage/1024**3:.2f} GiB + headroom")
    log(f"Candidates {len(d):,}; eligible {len(eligible):,}; Fit sample {len(ys):,} (all {int(ys.sum()):,} defects), balanced Validation {len(yval):,}")
    stage=Path(tempfile.mkdtemp(prefix=".feature_selection_",dir=out.parent))
    work=stage/"_work";work.mkdir();xf=xv=None
    try:
        xf,xv,shard_count=load_matrices(info,work,sample_idx,val_idx,args)
        univariate=rank_univariate(xf,ys,w,early,windows,info,args)
        # All eligible ordinal diagnostic model supplies tree gain/impurity.
        log("Training Fit-only all-eligible ranking/diagnostic model")
        base_model,base_width=train_trial(xf,ys,w,eligible.tolist(),"ordinal",info,args,backend)
        importance=np.zeros(len(d),dtype=float);importance[eligible]=base_model.feature_importances_
        scores=d.merge(univariate,on=["feature","column_index"],validate="one_to_one")
        scores["tree_importance"]=importance
        scores["combined_rank_score"]=0.
        e=scores.eligible
        mi=scores.loc[e,"weighted_mi_nats"].rank(pct=True)
        gain=scores.loc[e,"tree_importance"].rank(pct=True)
        # Missing temporal evidence is neutral, not treated as proof of stability.
        temporal_lift=scores.loc[e,"temporal_median_lift"].fillna(1.).rank(pct=True)
        scores.loc[e,"combined_rank_score"]=.35*mi+.40*gain+.25*temporal_lift
        ranked=scores[e].sort_values(["combined_rank_score","tree_importance","weighted_mi_nats","column_index"],
                                     ascending=[False,False,False,True]).column_index.to_numpy(dtype=int).tolist()
        scores["rank"]=scores.column_index.map({j:i+1 for i,j in enumerate(ranked)})
        pairs,corr_keep=correlation_candidates(xf,w,eligible,info,args,ranked)
        tie=np.random.default_rng(args.seed+29).permutation(len(yval))
        trials=[];budget_rows=[];lists={};seen_sets=set()
        def evaluate(name,selected,representation,model=None,width=None):
            selected=list(map(int,selected))
            need(selected and len(set(selected))==len(selected) and set(selected)<=set(eligible),"Invalid candidate subset")
            key=(tuple(sorted(selected)),representation)
            if key in seen_sets:return
            seen_sets.add(key)
            st=time.time();log(f"Trial {name}: {len(selected)} source features, {representation}")
            if model is None:model,width=train_trial(xf,ys,w,selected,representation,info,args,backend)
            pv=predict_trial(model,xv,selected,representation,info,args,backend)
            ap=float(average_precision_score(yval,pv));auc=float(roc_auc_score(yval,pv))
            br=budget_metrics(yval,pv,name,args.budgets,tie)
            best_mcc=max(br,key=lambda r:(r["mcc"],r["f1"],-r["inspected"]))
            best_f1=max(br,key=lambda r:(r["f1"],r["mcc"],-r["inspected"]))
            trials.append(dict(trial=name,encoding=representation,source_features=len(selected),
                               model_columns=int(width),validation_rows=len(yval),validation_defects=int(yval.sum()),
                               validation_prevalence=float(yval.mean()),validation_ap=ap,
                               validation_ap_lift=ap/float(yval.mean()),validation_roc_auc=auc,
                               best_budget_mcc=best_mcc["mcc"],mcc_budget_pct=best_mcc["requested_budget_pct"],
                               best_budget_f1=best_f1["f1"],f1_budget_pct=best_f1["requested_budget_pct"],
                               any_budget_both_ge_70=any(r["precision_recall_both_ge_70"] for r in br),
                               seconds=round(time.time()-st,2)))
            budget_rows.extend(br);lists[name]=dict(encoding=representation,source_features=selected)
            del pv,model;gc.collect()
        evaluate("all_eligible_ordinal",eligible.tolist(),"ordinal",base_model,base_width)
        del base_model;gc.collect()
        base_only=[j for j in ranked if d.iloc[j].family in ("numeric_raw","numeric_mask","categorical_raw","categorical_mask")]
        if base_only:evaluate("base_only_ordinal",base_only,"ordinal")
        for k in args.top_k:
            if k<len(ranked):evaluate(f"top_{k}_ordinal",ranked[:k],"ordinal")
        if len(corr_keep)<len(ranked):evaluate("correlation_pruned_ordinal",corr_keep,"ordinal")
        def best(rows):
            return sorted(rows,key=lambda r:(-r["validation_ap"],r["model_columns"],r["source_features"],r["trial"]))[0]
        provisional=best(trials);subset=lists[provisional["trial"]]["source_features"]
        if not args.skip_encoding_comparison and any(d.iloc[j].kind=="nominal" for j in subset):
            evaluate("best_ordinal_subset_frequency",subset,"frequency")
            evaluate("best_ordinal_subset_onehot",subset,"onehot")
        winner=best(trials);chosen=winner["trial"];sel=lists[chosen]["source_features"];encoding_choice=winner["encoding"]
        budget_best=sorted([r for r in budget_rows if r["trial"]==chosen],
                           key=lambda r:(-r["mcc"],-r["f1"],r["inspected"]))[0]
        checks=[]
        def check(name,ok):
            need(ok,"Validation failed: "+name);checks.append(dict(check=name,status="PASS"))
        check("all_upstream_schema_lineage_verified",True)
        check("fit_and_validation_label_counts_match",True)
        check("all_fit_defects_in_sample",int(ys.sum())==int(yfull.sum()))
        check(
            "fit_balanced_1_1",
            int((ys == 0).sum()) == int((ys == 1).sum())
        )

        check(
            "fit_uniform_weights",
            np.allclose(w, 1.0)
        )

        check(
            "validation_balanced_1_1",
            int((yval == 0).sum()) == int((yval == 1).sum())
        )
        check("fit_only_date_bounds_within_purged_fit",True)
        check("all_fit_validation_feature_shards_hash_and_Id_verified",True)
        check("all_structural_candidates_accounted",len(scores)==len(d) and scores.feature.is_unique)
        check("all_eligible_features_ranked",len(ranked)==len(eligible) and set(ranked)==set(eligible))
        check("all_trial_subsets_eligible",all(set(v["source_features"])<=set(eligible) for v in lists.values()))
        check(
            "every_trial_balanced_validation",
            all(
                x["validation_rows"] == len(yval)
                and x["validation_defects"] * 2 == len(yval)
                for x in trials
            )
        )
        check("all_budget_confusion_counts_match_validation",all(x["tp"]+x["fp"]+x["fn"]+x["tn"]==len(yval) for x in budget_rows))
        check("winner_is_best_validation_AP",winner["validation_ap"]==max(x["validation_ap"] for x in trials))
        check("holdout_test_not_loaded_for_selection",True)
        ce.assert_inputs(info);check("raw_and_upstream_fingerprints_unchanged",True)
        xf._mmap.close();xv._mmap.close();xf=xv=None;gc.collect()
        shutil.rmtree(work)
        comparison=pd.DataFrame(trials).sort_values("validation_ap",ascending=False)
        budgets=pd.DataFrame(budget_rows)
        selected=d.iloc[sel].copy();selected.insert(0,"selected_order",np.arange(len(sel)))
        selected["encoding"]=np.where(selected.kind.eq("nominal"),encoding_choice,"identity")
        selected["model_width"]=[info["cat_sizes"][r.feature] if r.kind=="nominal" and encoding_choice=="onehot" else 1 for r in selected.itertuples()]
        check("selected_expanded_dimensions_match_trial",int(selected.model_width.sum())==winner["model_columns"])
        # Exact model-column names/order for the subsequent Model-ready step.
        model_cols=[]
        for r in selected.itertuples():
            if r.kind=="nominal" and encoding_choice=="onehot":
                model_cols.extend(f"oh__{r.feature}__code_{i}" for i in range(info["cat_sizes"][r.feature]))
            elif r.kind=="nominal" and encoding_choice=="frequency":model_cols.append("freq__"+r.feature)
            else:model_cols.append(r.feature)
        check("expanded_feature_names_unique_and_exclude_Id_Response",len(set(model_cols))==len(model_cols) and not {"Id","Response"}&set(model_cols))
        selection=dict(scope="RETROSPECTIVE_SELECTION_NOT_FINAL_MODEL",winner=chosen,encoding=encoding_choice,
                       selected_source_features=selected.feature.tolist(),model_columns=model_cols,
                       source_feature_count=len(sel),model_column_count=len(model_cols),
                       selected_source_indices=sel,diagnostic_model_backend=backend,
                       validation_ap=winner["validation_ap"],validation_roc_auc=winner["validation_roc_auc"],
                       validation_prevalence=winner["validation_prevalence"],
                       validation_budget_candidate=budget_best,
                       rule="Maximize balanced Validation AP; tie -> fewer model columns, fewer source columns; budget chosen by max Validation MCC, tie F1 then fewer inspected.",
                       selected_budget_is_provisional_not_deployment_threshold=True,
                       final_model_trained=False,holdout_used_to_select=False,official_test_used_to_select=False,
                       prediction_horizon_verified=False,semantic_leakage_status="NOT_DETERMINED",
                       note="Weights and sampled Fit models used for subset diagnostics, not calibrated final probabilities. Refit final model on Fit only initially; evaluate locked model once on internal Holdout.")
        for name,table in (("01_structural_policy.csv",d),("02_fit_feature_scores.csv",scores.sort_values("rank",na_position="last")),
                           ("03_correlation_candidates.csv",pairs),("04_feature_set_comparison.csv",comparison),
                           ("05_validation_budget_metrics.csv",budgets),("06_selected_features.csv",selected),
                           ("08_validation_checks.csv",checks),("11_temporal_windows.csv",temporal)):
            csv(stage/name,table)
        csv(stage/"10_fit_sample_manifest.csv",pd.DataFrame(dict(Id=sample_idx.to_numpy(),inverse_sampling_weight=w,temporal_window=windows)))
        csv(
            stage/"13_validation_sample_manifest.csv",
            pd.DataFrame(dict(
                Id=val_idx.to_numpy(),
                Response=yval
            ))
        )

        put_json(stage/"07_selected_configuration.json",selection)
        put_json(stage/"12_trial_feature_lists.json",{k:dict(encoding=v["encoding"],features=d.iloc[v["source_features"]].feature.tolist()) for k,v in lists.items()})
        files=[] if args.tables_only else plots(stage,scores,comparison,budgets,chosen)
        summary=dict(
                     status="DONE",
                     stage=STAGE,
                     sampling="balanced_1_1",
                     original_validation_rows=original_validation_rows,
                     raw_candidates=len(d),
                     structural_eligible=len(eligible),
                     fit_empty_or_fully_observed_constant_excluded=int(len(d)-len(eligible)),
                     fit_constant_observed_variable_missing_retained=int((d.structural_decision=="KEEP_CONSTANT_OBSERVED_VARIABLE_MISSINGNESS").sum()),
                     full_fit_rows=len(yfull),full_fit_defects=int(yfull.sum()),fit_sample_rows=len(ys),fit_sample_defects=int(ys.sum()),
                     inverse_sampling_weight_negative=float(w[ys==0][0]),diagnostic_positive_weight_multiplier=args.positive_weight,
                     validation_rows=len(yval),validation_defects=int(yval.sum()),validation_prevalence=float(yval.mean()),
                     date_bounds_source=time_origin,temporal_early_fit_rows=int(early.sum()),
                     temporal_later_windows=int(len([j for j in np.unique(windows) if j>0])),
                     correlation_candidate_pairs=len(pairs),correlation_pruned_trial_candidates=len(corr_keep),
                     verified_fit_validation_shards=shard_count,diagnostic_backend=backend,
                     trials=len(trials),selected_trial=chosen,selected_encoding=encoding_choice,
                     selected_source_features=len(sel),selected_model_columns=len(model_cols),
                     selected_validation_ap=winner["validation_ap"],selected_validation_ap_lift=winner["validation_ap_lift"],
                     selected_validation_roc_auc=winner["validation_roc_auc"],selected_validation_budget=budget_best,
                     any_validation_trial_budget_both_ge_70=any(t["any_budget_both_ge_70"] for t in trials),
                     holdout_feature_shards_loaded=False,holdout_labels_used=False,test_feature_shards_loaded=False,test_labels_used=False,
                     raw_train_label_scan_includes_all_rows=True,raw_train_date_scan_includes_all_rows=(time_origin=="raw_train_date"),
                     final_model_trained=False,diagnostic_models_trained=True,semantic_leakage_status="NOT_DETERMINED",
                     checks_passed=len(checks),checks_failed=0,configuration=config,plots=files,seconds=round(time.time()-start,2))
        (stage/"FEATURE_SELECTION_REPORT.md").write_text(f"""# Feature Selection — Bosch V3
**Status:** DONE

- {len(d):,} source-level candidates; {len(eligible):,} structurally eligible on complete Fit. All-missing or fully observed constant rejected; constant observed with varying missingness preserved. No physical source deletion.
- All {int(ys.sum()):,} Fit defects and {int((ys==0).sum()):,} randomly sampled Fit negatives used in diagnostic fitting and feature ranking. Uniform weights preserve balanced Fit prevalence; positive training multiplier {args.positive_weight:g}. Not calibrated probabilities.
- Weighted discretized MI (sampled Fit quantile bins, missing bucket), purged early-Fit fixed bin-risk direction checked in later Fit windows, and tree importance rank combined (35/25/40%). Temporal checks descriptive within Fit, not out-of-sample final score.
- Pearson correlation only on Fit sample with identical sampled observation masks; same-family pruning is one candidate trial, not irreversible deletion. Nominal IDs excluded from Pearson.
- {len(trials)} diagnostic trials on balanced 1:1 Validation ({len(yval):,} rows, {int(yval.sum()):,} defects). Backend {backend}; fallback ExtraTrees uses fixed missing sentinel and arbitrary numeric ordinal IDs, unlike native LightGBM nominal handling.
- Winner: {chosen}, {len(sel)} source candidates, {len(model_cols)} model columns, Validation AP {winner['validation_ap']:.8f}, ROC-AUC {winner['validation_roc_auc']:.6f}.
- Budget sweep: {', '.join(map(str,args.budgets))}% of Validation. Winner's provisional max-MCC budget {budget_best['requested_budget_pct']:g}%, precision {100*budget_best['precision']:.3f}%, recall {100*budget_best['recall']:.3f}%. Score ties use fixed seeded label-independent permutation.
- Selection uses Validation repeatedly, therefore selected Validation estimate is optimistic. No Holdout/Test feature shards loaded and their labels are not used for selection. The raw Train Id/Response scan includes all rows, but inactive rows are discarded; fallback raw Date scan retains only Fit bounds. Earlier EDA already explored full labeled Train; Holdout is internal, not pristine external evidence.
- No final model persisted; 07_selected_configuration.json and 06_selected_features.csv drive Model-ready Dataset. Final model/threshold tuning still required. Retrospective feature availability NOT verified.
""",encoding="utf-8")
        artifacts=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
                   for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",artifacts);summary["output_manifest_sha256"]=sha(stage/"09_output_manifest.csv")
        put_json(stage/"00_summary.json",summary);ce.assert_inputs(info)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup already exists");out.rename(backup)
        try:stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Prior results backed up: "+str(backup))
        log(f"DONE: {len(checks)}/{len(checks)} checks; {out}");print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    finally:
        for arr in (xf,xv):
            if arr is not None:arr._mmap.close()
        gc.collect()
        if stage.exists():shutil.rmtree(stage)


def fixed_scores(root, folder, h, threads=3):
    """Reapply V3 scoring to frozen Fit IDs, never sample or read evaluation labels."""
    from types import SimpleNamespace
    d = pd.read_parquet(folder/"inventory.parquet")
    x = pd.read_parquet(folder/"inventory_values.parquet").iloc[h]
    meta = pd.read_parquet(folder/"active.parquet").iloc[h]
    need(meta.split.eq("fit").all() and x.columns.tolist() == d.feature.tolist(), "Fit inventory mismatch")
    y = meta.Response.to_numpy()
    w = np.ones(len(y))
    args = SimpleNamespace(threads=threads, seed=42, num_trees=100, positive_weight=1.,
                           mi_bins=10, temporal_alpha=100.)
    nominal = d.loc[d.kind.eq("nominal"),"feature"]
    info = dict(inventory=d, cat_sizes={k:int(x[k].max())+1 for k in nominal})
    pre = pd.read_parquet(root/"results/modeling/kaggle_reproduction/population.parquet",
                          columns=["start"]).start.to_numpy()
    if len(h)<10182:
        pre = pre[pre <= meta.start.max()]
    cuts = np.quantile(pre,[.5, 2/3, 5/6],method="higher")
    windows = np.searchsorted(cuts,meta.start,side="right")
    early = meta.end.to_numpy() < cuts[0]
    windows[(windows==0)&~early] = -1
    scores = rank_univariate(x.to_numpy(), y, w, early, windows, info, args)
    eligible = d.index[d.eligible].tolist()
    ref, _ = train_trial(x.to_numpy(),y,w,eligible,"ordinal",info,args,"lightgbm")
    scores["gain"] = 0.
    scores.loc[eligible,"gain"] = ref.feature_importances_
    scores = scores.iloc[eligible].copy()
    scores["combined"] = (.35*scores.weighted_mi_nats.rank(pct=True) +
                          .40*scores.gain.rank(pct=True) +
                          .25*scores.temporal_median_lift.fillna(1.).rank(pct=True))
    scores.sort_values(["combined","gain","weighted_mi_nats","column_index"],
                       ascending=[False,False,False,True],inplace=True)
    return scores


def rank_competition_fixed(root, threads=3):
    """Fit-only ranking for retrospective competition candidates."""
    from types import SimpleNamespace
    from sklearn.metrics import roc_auc_score
    import v4_modeling as vm

    d = vm.fixed_inputs(root)
    folder = d.folder/"competition_fixed"

    data = pd.read_parquet(folder/"clean_candidates.parquet")
    need(np.array_equal(data.Id,d.meta.Id),"Candidate IDs")

    h = np.flatnonzero(d.meta.split.eq("fit").to_numpy())
    need(len(h)==10182,"Fit size")

    meta = d.meta.iloc[h].reset_index(drop=True)
    frame = data.iloc[h].drop(columns="Id").reset_index(drop=True)
    del data

    need(frame.shape==(10182,2315),"Candidate shape")

    y = meta.Response.to_numpy()
    w = np.ones(len(y))
    outside = meta.outside.to_numpy()

    need(np.bincount(y.astype(int)).tolist()==[5091,5091],
         "Fit balance")

    args = SimpleNamespace(
        threads=threads,
        seed=42,
        num_trees=100,
        positive_weight=1.,
        mi_bins=10,
        temporal_alpha=100.
    )

    columns = frame.columns.tolist()

    nominal = set(d.cats)&set(columns)

    # Route bitmasks and path identifiers are not ordinary magnitudes.
    nominal |= set(columns)&{
        "R1stations__StationPath",
        "R1stations__LinePath",
        "R5__start_station",
        "R5__end_station",
        "R5__min_time_station",
        "R5__max_time_station"
    }

    cat_sizes = {}

    # Learn categorical vocabularies on Fit only.
    for c in nominal:
        values = frame[c]
        codes,levels = pd.factorize(values,sort=False)
        frame[c] = codes.astype(np.int32)+1
        cat_sizes[c] = len(levels)+1

    inventory = pd.DataFrame({
        "feature":columns,
        "column_index":np.arange(len(columns)),
        "kind":["nominal" if c in nominal else "numeric"
                for c in columns],
        "eligible":True
    })

    info = dict(
        inventory=inventory,
        cat_sizes=cat_sizes
    )

    X = frame.to_numpy(dtype=np.float64)
    need(not np.isinf(X).any(),"Infinite candidates")

    start = meta.start.to_numpy()
    end = meta.end.to_numpy()

    cuts = np.quantile(
        start,[.5,2/3,5/6],method="higher"
    )

    windows = np.searchsorted(cuts,start,side="right")
    early = end<cuts[0]
    windows[(windows==0)&~early] = -1

    need(early.any(),"Empty reference window")
    need(len(np.unique(y[early]))==2,"Reference classes")

    print("STEP 1/4: MI and temporal stability",flush=True)

    scores = rank_univariate(
        X,y,w,early,windows,info,args
    )

    print("STEP 2/4: Temporal ROC-AUC",flush=True)

    def temporal_auc(x,kind,catsize,cohort):
        ref = early&cohort

        if len(np.unique(y[ref]))<2:
            return [],[]

        b,n = bin_feature(
            x,kind,ref,args.mi_bins,catsize
        )

        total,defects = tabulate(
            b[ref],y[ref],w[ref],n
        )

        prior = defects.sum()/total.sum()

        risk = (
            defects+args.temporal_alpha*prior
        )/(
            total+args.temporal_alpha
        )

        result = []
        counts = []

        for j in (1,2,3):
            take = (windows==j)&cohort

            if len(np.unique(y[take]))<2:
                continue

            auc = roc_auc_score(
                y[take],risk[b[take]]
            )

            result.append(float(auc))
            counts.append(int(take.sum()))

        return result,counts

    all_auc = []
    outside_auc = []
    outside_min = []

    for r in inventory.itertuples():
        x = X[:,r.column_index]
        size = cat_sizes.get(r.feature,0)

        aa,_ = temporal_auc(
            x,r.kind,size,np.ones(len(y),bool)
        )

        oa,_ = temporal_auc(
            x,r.kind,size,outside
        )

        all_auc.append(
            np.median(aa) if aa else np.nan
        )

        outside_auc.append(
            np.median(oa) if oa else np.nan
        )

        outside_min.append(
            min(oa) if oa else np.nan
        )

        if (r.column_index+1)%200==0:
            print("AUC:",r.column_index+1,
                  "/",len(columns),flush=True)

    scores["temporal_auc"] = all_auc
    scores["outside_temporal_auc"] = outside_auc
    scores["outside_min_auc"] = outside_min

    print("STEP 3/4: LightGBM Gain",flush=True)

    selected = list(range(len(columns)))

    model,_ = train_trial(
        X,y,w,selected,"ordinal",
        info,args,"lightgbm"
    )

    scores["gain"] = model.feature_importances_

    print("STEP 4/4: Combined ranking",flush=True)

    mi = scores.weighted_mi_nats.rank(pct=True)
    gain = scores.gain.rank(pct=True)

    lift = scores.temporal_median_lift.fillna(
        1.
    ).rank(pct=True)

    auc = scores.temporal_auc.fillna(
        .5
    ).rank(pct=True)

    oa = scores.outside_temporal_auc.fillna(
        .5
    ).rank(pct=True)

    scores["score_original"] = (
        .35*mi+.40*gain+.25*lift
    )

    scores["score_improved"] = (
        .20*mi+.30*gain+.20*lift+
        .10*auc+.20*oa
    )

    scores["group"] = [
        d.groups.get(c,c.split("__")[0])
        for c in scores.feature
    ]

    scores["fit_coverage"] = (
        scores.sample_observed/len(y)
    )

    scores.sort_values(
        ["score_improved","gain","column_index"],
        ascending=[False,False,True],
        inplace=True
    )

    scores.to_csv(
        folder/"competition_ranking.csv",
        index=False
    )

    original = scores.sort_values(
        ["score_original","gain","column_index"],
        ascending=[False,False,True]
    )

    original.to_csv(
        folder/"competition_ranking_original.csv",
        index=False
    )

    print("TOP 30 IMPROVED FEATURES",flush=True)

    print(scores[[
        "feature","group","weighted_mi_nats",
        "gain","temporal_auc",
        "outside_temporal_auc","outside_min_auc",
        "fit_coverage","score_improved"
    ]].head(30).to_string(index=False))

    print("RANKED FEATURES:",len(scores))
    print("VALIDATION LABELS USED: 0")
    print("RETROSPECTIVE RANKING COMPLETE",flush=True)


def archived_columns(path, expected):
    try:
        digest = sha(path)
    except (PermissionError,FileNotFoundError):
        return None
    need(digest==expected, "Unknown original feature list")
    items = js(path)["top_700_ordinal"]["features"]
    need(len(items)==700 and len(set(items))==700, "Broken original Top 700")
    return items


def rank_fixed_inventory(root, folder, threads=3):
    scores = fixed_scores(root,folder,np.arange(10182),threads)
    scores.to_csv(folder/"fit_ranking.csv",index=False)
    legacy = pd.read_parquet(folder/"top400.parquet").columns.tolist()
    ranked = scores.feature.tolist()
    reconstructed = list(dict.fromkeys(legacy+ranked))[:700]
    archive = root/"results/data_preparation/feature_selection/12_trial_feature_lists.json"
    inventory = js(root/"results/modeling/mv_20261228_01/inventory.json")
    expected = inventory[str(archive.relative_to(root)).replace("/",chr(92))][2]
    archived = archived_columns(archive,expected)
    cols = archived if archived is not None else reconstructed
    need(len(cols)==len(set(cols))==700 and set(cols)<=set(ranked), "Invalid 700 feature set")
    put_json(folder/"ranking.json", dict(top700=cols, archive_verified=bool(archived),
             expected_sha=expected, overlap_top400=len(set(ranked[:400])&set(legacy)),
             ranked700=ranked[:700], anchored700=reconstructed, eligible=len(ranked)))
    log(f"Ranked {len(ranked)} candidates, archived list verified: {bool(archived)}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    for name in ("raw-dir","split-dir","missing-dir","duplicate-dir","encoding-dir","engineering-dir","output-dir"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--backend",choices=["auto","lightgbm","extra_trees"],default="auto")
    p.add_argument("--max-fit-negatives",type=int,default=40000)
    p.add_argument("--num-trees",type=int,default=100)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--positive-weight",type=float,default=5.)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--mi-bins",type=int,default=10)
    p.add_argument("--temporal-alpha",type=float,default=100.)
    p.add_argument("--correlation-rows",type=int,default=4000)
    p.add_argument("--correlation-min-observed",type=int,default=100)
    p.add_argument("--correlation-threshold",type=float,default=.995)
    p.add_argument("--top-k",default="100,200,400,700")
    p.add_argument("--budgets",default=",".join(map(str,BUDGETS)))
    p.add_argument("--chunksize",type=int,default=4000)
    p.add_argument("--date-chunksize",type=int,default=2000)
    p.add_argument("--predict-rows",type=int,default=10000)
    p.add_argument("--log-chunks",type=int,default=20)
    p.add_argument("--skip-encoding-comparison",action="store_true")
    p.add_argument("--refresh-dates",action="store_true",help="Ignore Date cache; scan Train Date")
    p.add_argument("--tables-only",action="store_true",help="Skip charts, still run trials")
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    try:
        a.top_k=sorted(set(int(x) for x in a.top_k.split(",") if x.strip()))
        a.budgets=sorted(set(float(x) for x in a.budgets.split(",") if x.strip()))
        need(a.top_k and min(a.top_k)>0 and a.budgets and all(math.isfinite(x) and 0<x<=100 for x in a.budgets),
             "Invalid top-k / budget list")
        need(min(a.max_fit_negatives,a.num_trees,a.threads,a.correlation_rows,
                 a.correlation_min_observed,a.chunksize,a.date_chunksize,a.predict_rows,a.log_chunks)>0
             and 2<=a.mi_bins<=100 and a.seed>=0 and .9<=a.correlation_threshold<=1
             and math.isfinite(a.positive_weight) and a.positive_weight>0
             and math.isfinite(a.temporal_alpha) and a.temporal_alpha>0,"Invalid parameters")
        run(a)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
        log("FAILED: "+str(exc));raise SystemExit(2)


def review_windows(rows):
    """Same Fit quantiles as sample_fit, now on ALL rows. 5 = purged warm-up."""
    start, end = rows.start.to_numpy(), rows.end.to_numpy()
    fit = rows.part.to_numpy() == 0
    cuts = np.quantile(start[fit], [.5, 2/3, 5/6], method="higher")
    window = np.searchsorted(cuts, start, side="right").astype(np.int8)
    window[(window == 0) & (end >= cuts[0])] = 5
    window[~fit] = 4
    need(end[window == 0].max() < start[(window >= 1) & (window <= 4)].min(),
         "Warm-up overlaps evaluation")
    return window


def _observed_cells(index, code, state, outcome, width):
    t = np.zeros((12, width, 7), np.int64)
    for k in range(len(index)):
        i, j = index[k], code[k]
        group = state[i]
        t[group, j, 0] += 1
        t[group, j, 1] += outcome[i, 0]
        if group == 8 or group == 9:
            for h in range(1, 6):
                t[group, j, h+1] += outcome[i, h]
    return t


def early_bins(x, early):
    """Keep extreme bins and discrete atoms. Learn cut points only on W0."""
    ref = x[early]
    if len(ref):
        q = np.quantile(ref, [.01, .05, .1, .25, .5, .75, .9, .95, .99])
        cuts = np.unique(np.r_[q, np.nextafter(q.astype(float), np.inf)])
    else:
        cuts = np.array([])
    return np.searchsorted(cuts, x, "right").astype(np.int32)+1, cuts


class TemporalReview:
    """Aggregate counts, never produce a target-derived predictor or train a model.

    W0 fixes every bin's risk order and the single highest-risk state. Later
    Fit folds measure transfer. Validation columns are diagnostics only.
    """
    def __init__(self, rows, missed):
        from numba import njit
        self.window = review_windows(rows)
        self.fit = rows.part.to_numpy() == 0
        self.outside = rows.outside.to_numpy()
        self.state = 2*self.window + self.outside.astype(np.int8)
        self.outcome = np.ascontiguousarray(np.column_stack([rows.Response, missed]), np.int8)
        self.all_rows = np.arange(len(rows), dtype=np.int32)
        self.cells = njit(_observed_cells)
        self.total = self.cells(self.all_rows, np.zeros(len(rows), np.int32),
                                self.state, self.outcome, 1)
        self.records = []

    def table(self, index, code, width):
        if len(index):
            need(len(code) == len(index) and index.min() >= 0 and index.max() < len(self.state)
                 and code.min() >= 0 and code.max() < width, "Invalid sparse index/code")
        t = self.cells(index, code, self.state, self.outcome, width)
        t[:, 0] += self.total[:, 0] - t.sum(axis=1)
        need(t.min() >= 0, "Inconsistent support")
        return t.reshape(6, 2, width, 7)

    def evaluate(self, name, family, station, t, availability="UNVERIFIED", flag=None, **extra):
        for cohort, block in zip(("all", "outside", "observed"),
                                 (t.sum(axis=1), t[:, 1], t[:, 0])):
            # Only reference counts determine direction, including missing (code 0).
            n, p = block[0, :, :2].T
            base = p.sum()/n.sum()
            risk = (p + 50*base)/(n+50)
            if flag is None:
                chosen = int(np.argmax(risk))
                active = risk[chosen] > base + 1e-14
            else:
                chosen, active = flag, True
            fit = block[[0, 1, 2, 3, 5]].sum(axis=0)
            val = block[4]
            r = dict(signal=name, family=family, station=station, cohort=cohort,
                     availability=availability, state=chosen if active else -1,
                     fit_mi=mutual_info(*fit[:, :2].T), fit_support=int(fit[1:, 0].sum()),
                     val_support=int(val[1:, 0].sum()), **extra)
            for k, key in enumerate(("w0", "w1", "w2", "w3", "val")):
                b = block[k]
                ap, ratio = weighted_bin_ap(*b[:, :2].T, risk)
                r[key+"_ap"] = ap
                r[key+"_ap_ratio"] = ratio
                size, pos = b[:, :2].sum(axis=0)
                nn, pp = b[chosen, :2] if active else (0, 0)
                r[key+"_n"], r[key+"_bad"] = int(nn), int(pp)
                r[key+"_lift"] = pp*size/(pos*nn) if nn and pos else np.nan
            for key, part in (("oot", block[1:4].sum(axis=0)), ("val", val)):
                size, pos = part[:, :2].sum(axis=0)
                nn, pp = part[chosen, :2] if active else (0, 0)
                r[key+"_n"], r[key+"_bad"] = int(nn), int(pp)
                r[key+"_rate"] = pp/nn if nn else np.nan
                r[key+"_coverage"] = nn/size if size else np.nan
                r[key+"_base"] = pos/size if size else np.nan
                r[key+"_lift"] = pp*size/(nn*pos) if nn and pos else np.nan
                r[key+"_delta"] = pp/nn-(pos-pp)/(size-nn) if 0 < nn < size else np.nan
                r[key+"_rows"], r[key+"_defects"] = int(size), int(pos)
            for k, key in enumerate(("fn_v3", "fn_v4", "fn_v5", "fn_all", "overlap_v4")):
                r[key] = int(val[chosen, k+2]) if active else 0
            self.records.append(r)

    def signal(self, name, family, station, values, availability="UNVERIFIED",
               binary=False, **extra):
        index = np.flatnonzero(np.isfinite(values)).astype(np.int32)
        x = values[index]
        if binary:
            need(np.isin(x, [0, 1]).all(), "Invalid flag")
            code, width = x.astype(np.int32)+1, 3
        else:
            code, cuts = early_bins(x, self.window[index] == 0)
            width = len(cuts)+2
            extra["cuts"] = json.dumps(cuts.tolist())
        self.evaluate(name, family, station, self.table(index, code, width), availability,
                      flag=2 if binary else None, **extra)

    def save(self, path):
        data = pd.DataFrame(self.records)
        need(not data.duplicated(["signal", "cohort"]).any(), "Repeated signal")
        tmp = path.with_suffix(".partial.parquet")
        data.to_parquet(tmp, index=False)
        tmp.replace(path)
        self.records.clear()


def fit_shortlist(metrics):
    """The interface has no Validation inputs. Control discovery across all tests."""
    from scipy.stats import hypergeom
    from categorical_analysis import bh
    columns = ["signal", "station", "family", "cohort", "availability", "fit_mi", "fit_support",
               "oot_n", "oot_bad", "oot_rows", "oot_defects", "oot_coverage", "oot_lift",
               "redundancy_key"] + [f"w{k}_{v}" for k in (1, 2, 3) for v in ("ap_ratio", "lift")]
    a = metrics[columns].copy()
    a["q"] = bh(hypergeom.sf(a.oot_bad-1, a.oot_rows, a.oot_defects, a.oot_n))
    ratios = a[[f"w{k}_ap_ratio" for k in (1, 2, 3)]]
    a["min_ap_ratio"] = ratios.min(axis=1)
    a["median_ap_ratio"] = ratios.median(axis=1)
    a["stable"] = (a[[f"w{k}_lift" for k in (1, 2, 3)]] > 1).sum(axis=1)
    a["rank_station"] = a.groupby(["station", "cohort"]).median_ap_ratio.rank(ascending=False, method="min")
    a["replicated"] = ((a.stable >= 2) & (a.median_ap_ratio > 1)
                       & (a.oot_lift > 1) & (a.q <= .05) & (a.fit_mi > 0))
    a = a.sort_values(["replicated","min_ap_ratio","oot_lift","fit_mi","signal"],
                      ascending=[False,False,False,False,True])
    a["redundancy_key"] = a.redundancy_key.fillna(a.signal)
    a["representative"] = a.groupby(["cohort","availability","redundancy_key"]).signal.transform("first")
    a["candidate"] = a.replicated & a.signal.eq(a.representative) & a.availability.isin(["AS_OF","UNVERIFIED"])
    return a


def review_engineered():
    """Revisit even the rejected/constant engineered columns. Never train trials."""
    import data_understanding as du
    rows, train, review = du.review_context()
    info = load_inputs(du.DATA_DIR, *(du.PREP / name for name in (
        "data_splitting","missing_value_handling","duplicate_constant_handling",
        "categorical_encoding","feature_engineering")))
    idx = [pd.Index(rows.Id[rows.part == k]) for k in (0, 1)]
    engineered = info["inventory"][~info["inventory"].block.isin(["numeric_base","categorical_encoding"])]
    for name, group in engineered.groupby("block", sort=False):
        specs = group.assign(column_index=np.arange(len(group)))
        with tempfile.TemporaryDirectory() as temp:
            x, v, _ = load_matrices(dict(info, inventory=specs), Path(temp), *idx, None)
            try:
                # Copy a bounded stripe, allowing the OS to page out older stripes.
                for start in range(0, len(group), 16):
                    cols = slice(start, start+16)
                    stripe = np.concatenate([x[:, cols], v[:, cols]]).T.copy()
                    for key, values in zip(specs.feature.iloc[cols], stripe):
                        st = next((s for s in key.split("__") if s.startswith("L") and "_S" in s), "plant")
                        # V3 scales/vocabulary saw all Fit telemetry. Diagnostics only.
                        review.signal(key, "archived_"+name, st, values, "RETROSPECTIVE_ONLY")
                    del stripe
            finally:
                x._mmap.close()
                v._mmap.close()
        log("Reviewed "+name)
    review.save(du.EDA / "eda_final_conclusion/engineered_signals.parquet")


def review_inventory(persist=True):
    """Consolidate existing EDA tables. Validation never enters the decision function."""
    import data_understanding as du
    folder = du.EDA / "station_production_flow"
    out = du.EDA / "eda_final_conclusion"
    files = [du.EDA / f"{m}_analysis/temporal_signals.parquet" for m in du.WIDTH]
    files += [du.EDA / "cross_modality_analysis/joint_signals.parquet",
              out / "engineered_signals.parquet"]
    files += [folder / f"{k}_signals.parquet" for k in ("history", "flow", "similarity", "duplicate", "peer")]
    scores = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    need(not scores.duplicated(["signal","cohort"]).any(), "Duplicate reviews")
    decisions = fit_shortlist(scores)
    # Cohort- and station-specific priorities within the replicated candidates.
    pilot = decisions[decisions.candidate].groupby(["station","cohort","family"]).head(1)
    decisions["pilot"] = decisions.index.isin(pilot.index)
    if not persist:
        return scores, decisions
    decisions.to_parquet(out / "fit_candidates.parquet", index=False)
    raw = pd.concat([pd.read_parquet(du.EDA / f"{m}_analysis/active_profile.parquet")
                     for m in du.WIDTH], ignore_index=True)
    # Retain full-population coverage from the locked, label-free missingness scan.
    missing = pd.read_csv(du.PREP / "missing_value_handling/01_feature_missing_by_split.csv")
    complete = missing.pivot(index="feature", columns="split", values="observed")
    raw["train_n"] = raw.feature.map(complete.drop(columns="test").sum(axis=1))
    raw["test_n"] = raw.feature.map(complete.test)
    raw["candidate_outside"] = raw.feature.isin(decisions.loc[
        decisions.candidate & decisions.cohort.eq("outside"), "signal"])
    raw["candidate_any"] = raw.feature.isin(decisions.loc[decisions.candidate, "signal"])
    need(raw.feature.nunique() == len(raw) == 4264, "Incomplete raw universe")
    raw.to_parquet(out / "reviewed_fields.parquet", index=False)
    inventory = pd.read_csv(du.PREP / "feature_selection/01_structural_policy.csv")
    selected = pd.read_csv(du.PREP / "feature_selection/06_selected_features.csv")
    inventory["baseline"] = inventory.feature.isin(selected.feature)
    inventory["signal"] = inventory.feature.str.replace(r"^mask__[a-z]+__", "presence/", regex=True)
    mapping = inventory.merge(scores[["signal", "cohort", "val_ap", "val_lift", "fn_v4",
                                       "fit_mi", "oot_lift", "availability"]], on="signal", validate="1:m")
    need(len(mapping) == 3*len(inventory) and inventory.baseline.sum() == 400, "Missing V3 evaluations")
    mapping.to_parquet(out / "v3_reassessment.parquet", index=False)
    # Comparisons with main effects use identical cohorts, frozen W0 ordering and all folds.
    pairs = pd.read_parquet(du.EDA / "cross_modality_analysis/station_associations.parquet")
    cols = ["w1_ap", "w2_ap", "w3_ap", "val_ap"]
    gains = []
    for cohort, group in scores.groupby("cohort"):
        a = group.set_index("signal")
        b = pairs[["signal","left","right","station","family","joint_fit","bin_corr","shared_mi"]].copy()
        for col in cols:
            b[col+"_delta"] = b.signal.map(a[col])-np.maximum(b.left.map(a[col]), b.right.map(a[col]))
        b["cohort"] = cohort
        gains.append(b)
    pd.concat(gains).to_parquet(out / "interaction_deltas.parquet", index=False)
    log(f"Reviewed {len(scores)//3:,} signals, {decisions.candidate.sum()} candidate/cohort combinations")
    return scores, decisions



def forecast_indices(rows, window, fold):
    """Full natural expanding set. No row crossing the prediction boundary."""
    test = np.flatnonzero(window == fold)
    cut = int(rows.start.to_numpy()[test].min())
    train = np.flatnonzero((rows.part.to_numpy() == 0) & (rows.end.to_numpy() < cut))
    need(len(train) and rows.end.to_numpy()[train].max() < cut, "purge")
    return train, test, cut


def view_screen(rows, ids, out, probes=None):
    """One CSC pass, four *independent* training-only screens.

    Fit bins on an inner prefix. Learn bin risks before each inner validation
    block, and score only rows starting and finishing inside that block.
    Spanning rows contribute to later training once complete.
    """
    import data_understanding as du
    w = review_windows(rows)
    start, end = rows.start.to_numpy(), rows.end.to_numpy()
    cuts = [int(np.median(start[w == 0]))] + [forecast_indices(rows,w,j)[2] for j in range(1,5)]
    finish = np.searchsorted(cuts,end,side="right")
    enter = np.searchsorted(cuts,start,side="right")
    outside = rows.outside.to_numpy()
    ix = np.flatnonzero(finish < 5)
    need(not rows.part.to_numpy()[ix].any(), "Validation in screening")
    state = (finish*2 + (finish!=enter))*2 + outside
    yy = rows.Response.to_numpy()
    def hist(idx, c, width):
        key = state[idx]*width+c
        t = np.bincount(key,minlength=20*width)
        d = np.bincount(key[yy[idx]==1],minlength=20*width)
        return np.stack([t,d],axis=1).reshape(5,2,2,width,2)
    pop = hist(ix,0,1)
    result = []
    for kind in du.WIDTH:
        for f,pair in du.sparse_columns(kind,rows,ids).items():
            if probes is not None and f not in probes: continue
            ok = finish[pair[:,0]]<5
            i,v = pair[ok].T
            if kind=="date": v = v-start[i]
            if kind=="categorical":
                _,code = np.unique(v,return_inverse=True)
            else:
                prefix = v[finish[i]==0]
                edges = np.unique(np.quantile(prefix,np.arange(1,16)/16)) if len(prefix) else []
                code = np.searchsorted(edges,v)
            a = hist(i,code+1,int(code.max(initial=0))+2)
            a[:,:,:,0:1] = pop-a.sum(axis=3,keepdims=True)
            for cohort,h in (("outside",a[:,:,1]),("all",a.sum(axis=2))):
                for mask in (False,True):
                    bins = np.concatenate((h[:,:,:1],h[:,:,1:].sum(axis=2,keepdims=True)),axis=2) if mask else h
                    cumul = bins.sum(axis=1).cumsum(axis=0)
                    lifts = []
                    for j in range(1,5):
                        t,d = cumul[j-1].T
                        risk = (d+100*d.sum()/t.sum())/(t+100)
                        u,b = bins[j,0].T
                        ap,lift = weighted_bin_ap(u,b,risk)
                        lifts.append(lift)
                        total,bad = cumul[j].T
                        mi = mutual_info(total,bad)
                        observed = int(total[1:].sum())
                        varying = int(np.count_nonzero(total))
                        stable = float(min(lifts))
                        quality = np.log1p(mi*1e6)+2*np.log(max(.01,np.median(lifts)))+np.log(max(.01,stable))
                        result.append((j,cohort,"mask" if mask else kind,f,observed,varying,mi,ap,lift,stable,quality))
        print("screen",kind,len(result),flush=True)
    table = pd.DataFrame(result,columns=["fold","cohort","kind","feature","n_obs","levels","mi","inner_ap","lift","worst_lift","quality"])
    if probes is None:
        table.to_parquet(out/"screen.parquet",index=False)
    return table



def view_matrix(rows, ids, fold, out):
    """Compact column store for one fold. Zero is reserved for NaN.
    Pre-bins are learned from training only. Id is exclusively an alignment key.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from types import SimpleNamespace
    import data_understanding as du
    import cross_modality_analysis as cm
    target=out/f"W{fold}"
    target.mkdir(exist_ok=True)
    win=review_windows(rows)
    tr,te,cut=forecast_indices(rows,win,fold)
    use=np.r_[tr,te]
    train=np.zeros(len(rows),bool)
    train[tr]=True
    screen=pd.read_parquet(out/"screen.parquet",filters=[("fold","=",fold)])
    cols={k:du.sparse_columns(k,rows,ids) for k in du.WIDTH}
    raw={key:v for t in cols.values() for key,v in t.items()}
    def ranked(kind,cohort):
        sub=screen[(screen.cohort==cohort)&(screen.kind==kind)&(screen.levels>1)&(screen.n_obs>=50)]
        return sub.sort_values(["quality","feature"],ascending=[False,True]).feature.tolist()
    def distinct(seq,cap,mask=False):
        seen=set()
        result=[]
        for f in seq:
            p=raw[f]
            idx=p[train[p[:,0]]]
            fingerprint=hashlib.blake2b((idx[:,0] if mask else idx).tobytes(),digest_size=16).digest()
            if fingerprint in seen: continue
            seen.add(fingerprint)
            result.append(f)
            if len(result)>=cap:break
        return result
    base,other={},{}
    for kind,cap,cap_out in (("numeric",320,140),("date",142,72),("categorical",32,28),("mask",40,36)):
        base[kind]=distinct(ranked(kind,"all"),cap,kind=="mask")
        other[kind]=distinct(ranked(kind,"outside"),cap_out,kind=="mask")
    dedup=lambda seq:list(dict.fromkeys(seq))
    names={k:dedup(base[k]+other[k]) for k in base}
    recovered=dedup([f for k,b in (("numeric",251),("date",117),("categorical",5))
                     for f in [x for x in other[k] if x not in base[k][:b]][:12]])
    # The prior shortlist is a benchmark only at Fit -> Validation.
    prior=[]
    if fold==4:
        fields=pd.read_parquet(du.EDA/"eda_final_conclusion/reviewed_fields.parquet")
        prior=fields.loc[fields.candidate_outside&~fields.baseline,"feature"].tolist()
        need(len(prior)==38,"recovered field census")
        for k in cols: names[k]=dedup(names[k]+[f for f in prior if f in cols[k]])
    print("W",fold,"raw sizes",{k:len(v) for k,v in names.items()},flush=True)
    stream=(target/"data.zst").open("wb")
    book={}
    probe=np.random.default_rng(42).choice(len(tr),min(25000,len(tr)),replace=False)
    def write(name,a,direct=False,stored=False):
        if name in book: return
        v=np.asarray(a) if stored else np.asarray(a)[use]
        need(len(v)==len(use),"feature length")
        if direct:
            need(v.min()>=0 and v.max()<256,"code bounds")
            z=v.astype(np.uint8)
            edges=[]
        else:
            valid=np.isfinite(v)
            ref=v[probe]
            ref=ref[np.isfinite(ref)]
            if len(ref)<200: ref=v[:len(tr)][valid[:len(tr)]]
            unique=np.unique(ref)
            edges=unique[1:] if len(unique)<=64 else np.unique(np.quantile(ref,np.arange(1,64)/64))
            z=np.zeros(len(v),np.uint8)
            z[valid]=np.searchsorted(edges,v[valid],side="right")+1
            edges=np.asarray(edges,dtype=float).tolist()
        data=pa.compress(z,codec="zstd")
        book[name]=[stream.tell(),len(data),edges]
        stream.write(data)
    dense=np.full(len(rows),np.nan,np.float32)
    for kind in ("numeric","date"):
        for f in names[kind]:
            i,v=raw[f].T
            dense[i]=v/du.SCALE[kind] if kind=="numeric" else v-rows.start.to_numpy()[i]
            write(f,dense)
            dense[i]=np.nan
    for f in names["mask"]:
        flag=np.ones(len(rows),np.uint8)
        flag[raw[f][:,0]]=2
        write("observed_"+f,flag,True)
    blocks=list(ce.purged_blocks(rows,win))
    for f in names["categorical"]:
        v=ce.sensor_views(raw[f],rows,win,tr,blocks=blocks)
        for key,values in v.items():
            if key in ("rare","unknown","missing"): values=values.astype(np.uint8)+1
            write(key+"_"+f,values,key in ("rare","unknown","missing","native","ordinal"))
    del v,blocks
    for p in [out/"risks.parquet",out/"flow.parquet",out/"peers.parquet",*sorted(out.glob("station_*.parquet"))]:
        frame=pq.read_table(p,use_threads=False).to_pandas()
        need(np.array_equal(frame.Id,rows.Id),"view order")
        for k in frame.columns[1:]: write(k,frame[k])
        del frame
    for key in ("numeric","categorical","date"):
        with np.load(du.COLUMNS/("active_"+key+".npz")) as z:
            sig=z["signature"]
        size=np.zeros(len(rows),np.int32)
        for ii in (tr,te):
            _,code,n=np.unique(sig[ii],return_inverse=True,return_counts=True)
            size[ii]=n[code]
        write("retro_"+key+"_group",size)
        write("retro_"+key+"_pair",size==2)
    # Same local coding and mixed radix as the interaction audit, new parents at each origin.
    review=SimpleNamespace(window=win)
    for tag,source in (("all",base),("out",other)):
        for j in range(8):
            encoded=[]
            for kind,letter in (("numeric","N"),("categorical","C"),("date","D"),("numeric","N")):
                f=source[kind][j+(8 if len(encoded)==3 else 0)]
                i,c,width=cm._local_code(raw[f],letter,rows,review)
                x=np.zeros(len(rows),np.int32)
                x[i]=c
                encoded.append((x,width,f))
            f=source["mask"][j]
            m=np.zeros(len(rows),np.int32)
            m[raw[f][:,0]]=1
            encoded.append((m,2,f))
            for l,r,group in ((0,1,"cross"),(0,2,"cross"),(1,2,"cross"),(0,3,"numx"),
                              (4,0,"maskx"),(4,1,"catx"),(4,2,"maskx")):
                x,u,a=encoded[l]; y,v,b=encoded[r]
                joint,width=cm.combine([x,y],[u,v])
                write(f"{group}_{tag}_{a}_by_{b}",joint+1,True)
    stream.close()
    def group(*prefix): return [k for k in book if k.startswith(tuple(prefix))]
    def cats(xs,enc):return [enc+"_"+k for k in xs]
    num,cat,date,mask=(base[k] for k in ("numeric","categorical","date","mask"))
    on,oc,od,om=(other[k] for k in ("numeric","categorical","date","mask"))
    def raw_name(f):return "native_"+f if f in cols["categorical"] else f
    stat=group("num_")
    control=num[:251]+cats(cat[:5],"native")+date[:144-len(stat)]+stat
    need(len(control)==400,"control width")
    risk=group("risk_")+cats(cat[:16],"woe")
    missing=group("mask_")+cats(mask,"observed")+group("maskx_all","catx_all")
    past=group("peer_")
    flow=group("flow_")
    hist=group("hist_")
    cross=group("cross_all")
    extra=[raw_name(f) for f in recovered]
    all_features=dedup(num[:160]+date[:52]+stat+cats(cat[:16],"native")+risk+missing[:40]+flow+hist+cross+extra+past)
    outside=dedup(on[:100]+od[:45]+cats(oc[:20],"native")+cats(oc[:16],"woe")+cats(om,"observed")+
                  group("risk_","mask_","maskx_out","cross_out","catx_out","num_","flow_","hist_"))
    cohort=dedup(num[:95]+date[:35]+cats(cat[:10],"native")+outside)
    sets={"E00":control,"E08":all_features,"E09":cohort}
    increments=[risk,missing,past,flow,hist,cross,extra]
    for j,new in enumerate(increments,1): sets[f"E0{j}"]=dedup(control+new)
    sets["B_same"]=control+group("retro_reference12","retro_plant")
    sets["B_group"]=control+group("retro_numeric","retro_categorical","retro_date")
    sets["B_full"]=control+group("retro_")
    sets["Numeric"]=num[:160]+stat+group("numx_all")
    sets["Small"]=num[:48]+stat
    sets["Large"]=num+stat+group("numx_all")
    sets["Categorical"]=dedup(cats(cat,"native")+risk+cats(cat[:16],"frequency")+cats(cat[:16],"rare")+missing)
    sets["Temporal"]=date[:96]+flow+hist
    sets["Outside"]=outside
    # Global is held independent of the AS_OF neighbour hypothesis.
    sets["Global"]=[k for k in all_features if k not in past]
    for enc in ("native","ordinal","frequency","count","woe"):
        sets["Enc_"+enc]=cats(cat,enc)+cats(mask[:12],"observed")
    if fold==4:
        sets["Prior38"]=[raw_name(f) for f in prior]
    need(all(set(x)<=book.keys() and len(x)==len(set(x)) for x in sets.values()),"view spec")
    spec=dict(cut=cut,train=len(tr),forecast=len(te),columns=book,sets=sets,
              row_digest=hashlib.sha256(rows.Id.to_numpy()[use].tobytes()).hexdigest(),
              store_sha=sha(target/"data.zst"),increments=increments)
    (target/"matrix.json").write_text(json.dumps(spec),"utf8")
    print("matrix",fold,len(book),stream.name,flush=True)
    return spec



def view_evidence(out):
    """Post-selection correspondence only. These columns never drive OOF."""
    import data_understanding as du
    root=du.EDA/"eda_final_conclusion"
    fields=pd.read_parquet(root/"reviewed_fields.parquet")
    levels=pd.read_parquet(du.EDA/"categorical_analysis_extra/conditional_levels.parquet")
    candidates=pd.read_parquet(root/"fit_candidates.parquet")
    outside=candidates[candidates.candidate & candidates.cohort.eq("outside")]
    old=pd.read_csv(du.PREP/"feature_selection/01_structural_policy.csv")
    previous=old.loc[old.kind=="mask","feature"].str.split("__").str[-1]
    need(len(previous)==272 and previous.isin(fields.feature).all(),"previous masks")
    fields["old_mask"]=fields.feature.isin(previous)
    fields["duplicate_mask"]=fields.duplicated("mask_group",keep=False)
    fields["implicit_nan"]=fields.mask_group.isin(fields.loc[fields.baseline,"mask_group"])
    fields["station_proxy"]=fields.groupby(["station","mask_group"]).feature.transform("size")==fields.groupby("station").feature.transform("size")
    fields["qa_review"]=fields.station.isin(["L3_S32","L3_S35"]) | (fields.val_n<100)
    fields["new_mask_hypothesis"]=~(fields.implicit_nan|fields.station_proxy|fields.qa_review)&(fields.fit_n>0)
    fields["recovered"]=fields.candidate_outside&~fields.baseline
    screen=pd.read_parquet(out/"screen.parquet")
    use=screen[(screen.fold==4)&(screen.cohort=="outside")]
    for ismask,prefix in [(True,"mask_"),(False,"raw_")]:
        cols=["mi","inner_ap","lift","worst_lift","quality"]
        fields=fields.join(use[use.kind.eq("mask")==ismask].set_index("feature")[cols].add_prefix(prefix),on="feature")
    spec=js(out/"W4/matrix.json")["sets"]
    for k in ("E00","E02","E07","Global","Outside","Numeric","Categorical","Temporal"):
        fields["in_"+k]=fields.feature.isin([v.removeprefix("native_").removeprefix("observed_") for v in spec[k]])
    fields.to_parquet(out/"field_review.parquet",index=False)
    stats=dict(signals=candidates.signal.nunique(),candidate=candidates.loc[candidates.candidate,"signal"].nunique(),
               outside=len(outside),pilot=int(outside.pilot.sum()),recovered=int(fields.recovered.sum()),
               masks=int(fields.old_mask.sum()),literals=len(levels),rare=int(levels.rare.sum()),
               new_levels=int((levels.fit_count==0).sum()),new_cells=int(levels.loc[levels.fit_count==0,"val_all_n"].sum()))
    need(list(stats.values())==[19976,1812,935,172,38,272,3963,2760,579,8735],"prior study mismatch "+str(stats))
    put_json(out/"evidence.json",stats)
    return stats


def view_importance(rows,out,fold=3):
    """Permutation on the complete future fold. Training-sample correlations
    are diagnostics only. No choice is revised from this post-fit check.
    """
    import lightgbm as lgb
    import v5_modeling as v5
    import pyarrow as pa
    model=v5.ViewFold(rows,fold,out)
    result=[];redundancy=[]
    for key in v5.VIEW_BASE+["Outside","E02","E03","E01"]:
        cfg=js(model.dir/(key+".json"))
        names=cfg["configuration"]["columns"]
        test=np.arange(len(model.tr),len(model.use))
        train=np.arange(len(model.tr))
        if key=="Outside":
            test=test[rows.outside.to_numpy()[model.te]]
            train=train[rows.outside.to_numpy()[model.tr]]
        rng=np.random.default_rng(42)
        probe=rng.choice(train,5000,replace=False)
        sample=np.empty((len(probe),len(names)),np.float32)
        table={}
        for j,k in enumerate(names):
            x=model.column(k)
            sample[:,j]=x[probe]
            table[k]=x[test]
        with np.errstate(invalid="ignore",divide="ignore"):
            corr=np.nan_to_num(np.corrcoef(sample.T))
        np.fill_diagonal(corr,0)
        for j,k in enumerate(names):
            other=np.argmax(np.abs(corr[j]))
            redundancy.append(dict(model=key,feature=k,other=names[other],correlation=corr[j,other]))
        clf=lgb.Booster(model_file=str(model.dir/(key+".txt")))
        def score():
            return clf.predict(pa.table(table),num_threads=2)
        p=score()
        saved=pd.read_parquet(model.dir/(key+".parquet"))
        need(np.array_equal(saved.Id,rows.Id.to_numpy()[model.use[test]]) and np.allclose(p,saved.prediction),"replay")
        y=rows.Response.to_numpy()[model.use[test]]
        ap=average_precision_score(y,p)
        tp=int(y[v5.top_mask(p,1)].sum())
        idx=np.argsort(-np.asarray(cfg["gain"]))
        group={"E02":"observed_","E03":"peer_","E01":"risk_"}.get(key)
        extra=[j for j in idx if group and names[j].startswith(group)][:2]
        for j in dict.fromkeys([*idx[:5],*extra]):
            k=names[j]
            old=table[k]
            table[k]=rng.permutation(old)
            shuffled=score()
            table[k]=old
            result.append(dict(fold=fold,model=key,feature=k,gain=cfg["gain"][j],
                               delta_ap=ap-average_precision_score(y,shuffled),
                               delta_tp=tp-int(y[v5.top_mask(shuffled,1)].sum())))
        print("permuted",key,flush=True)
        table.clear()
        del sample
    pd.DataFrame(result).to_csv(out/"permutation.csv",index=False)
    pd.DataFrame(redundancy).to_parquet(out/"redundancy.parquet",index=False)


if __name__=="__main__":
    main()
