# -*- coding: utf-8 -*-
"""Bosch V4: supervised sparse encodings, cyclic Date, route clusters, exact past duplicates.
Requires unchanged V3 baseline_modeling.py and advanced_feature_engineering.py.
All supervised features use purged forward blocks; labels assumed available after last Date.
Only observed categorical tokens are hashed; missingness stays in V3.
"""
import argparse, gc, re, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import baseline_modeling as bm
import advanced_feature_engineering as af
try:
    from numba import njit
    JIT=True
except ImportError:
    JIT=False
    def njit(f): return f

need, log, sha = bm.need, bm.log, bm.sha
STATIONS=("L1_S24","L1_S25","L3_S29","L3_S30","L3_S32","L3_S33","L3_S38")
WINDOWS=(5,20,100,1000)
FEATURE_STAGE="v4_features"

def context(root):
    ready=root/"results/data_preparation/model_ready_dataset"
    split=root/"results/data_preparation/data_splitting"
    raw=root/"data/raw"
    info=bm.read_contract(ready)
    ss,_,targets,hashes=af.verify_split(info,split,raw/"train_date.csv")
    return ready,split,raw,info,ss,targets,hashes

def read_ids_labels(info, groups, ready):
    ids={}; labels={}
    for g in groups:
        p=info["active"].get(g)
        if p is None:
            m=bm.manifest(ready,info["summary"])
            p=bm.verified(ready,m,info["schema"]["partitions"][g])
        q=pd.read_parquet(p,columns=["Id","Response"] if g=="fit" else ["Id"])
        ids[g]=q.Id.to_numpy(np.int64)
        need(np.all(np.diff(ids[g])>0) and len(q)==info["schema"]["split_rows"][g],f"Invalid IDs {g}")
        if g=="fit":
            labels[g]=q.Response.to_numpy(np.int8)
            need(np.isin(labels[g],[0,1]).all() and labels[g].sum()==info["schema"]["split_defects"][g],"Fit label mismatch")
    need(len(np.unique(np.concatenate(list(ids.values()))))==sum(map(len,ids.values())),"Split ID overlap")
    return ids,labels["fit"]

def check_source(info,raw,name):
    p=raw/(name+".csv")
    need(af.fingerprint(p)==info["summary"]["configuration"]["source_fingerprints"][name],f"Raw source changed: {p}")
    return p

def group_no(c):
    return re.match(r"L(\d+)_S(\d+)_",c)

def date_scan(path, ids, chunk, expected):
    cols=list(pd.read_csv(path,nrows=0).columns);cols.remove("Id")
    need(all(af.DATE_RE.fullmatch(c) for c in cols),"Bad Date columns")
    stations=sorted({c.rsplit("_",1)[0] for c in cols},key=af.station_key)
    by=[[i for i,c in enumerate(cols) if c.rsplit("_",1)[0]==s] for s in stations]
    ix=pd.Index(ids);seen=np.zeros(len(ids),bool)
    start=np.full(len(ids),np.nan);end=start.copy()
    route=np.zeros((len(ids),len(stations)),np.float32)
    total=0
    for j,df in enumerate(pd.read_csv(path,dtype={"Id":"int64",**dict.fromkeys(cols,"float64")},chunksize=chunk,float_precision="round_trip")):
        total+=len(df); pos=ix.get_indexer(df.Id); use=pos>=0
        if use.any():
            k=pos[use];need(len(np.unique(k))==len(k) and not seen[k].any(),"Duplicate Date ID")
            x=df.loc[use,cols].to_numpy()
            need(not np.isinf(x).any(),"Infinite Date")
            mins=np.column_stack([np.min(x[:,b],axis=1,where=np.isfinite(x[:,b]),initial=np.inf) for b in by])
            maxs=np.column_stack([np.max(x[:,b],axis=1,where=np.isfinite(x[:,b]),initial=-np.inf) for b in by])
            start[k]=mins.min(1);end[k]=maxs.max(1)
            # Position within route; equal times get same rank (no invented order).
            for c in range(len(stations)):
                t=mins[:,c]; r=(mins<t[:,None]).sum(1)+1
                route[k,c]=np.where(np.isfinite(t),r/len(stations),0)
            seen[k]=True
        if j%40==0:log(f"Date: {seen.sum():,}/{len(ids):,}")
    need(total==expected and seen.all() and np.isfinite(start).all() and np.isfinite(end).all() and (end>=start).all(),"Date coverage/bounds")
    return start,end,route,stations

def temporal_blocks(start,end,nfit,folds,margin):
    times=np.sort(start[:nfit])
    cuts=np.unique(times[np.minimum(len(times)-1,np.arange(1,folds)*len(times)//folds)])
    cuts=cuts[cuts>times[0]]
    need(len(cuts)>=2,"Too few distinct temporal blocks")
    block=np.searchsorted(cuts,start[:nfit],side="right")
    result=[]
    for i in range(1,len(cuts)+1):
        q=np.flatnonzero(block==i); h=np.flatnonzero(end[:nfit]+margin<start[q].min())
        need(len(q)>0 and not np.intersect1d(q,h).size,"Invalid temporal block")
        result.append((h,q))
    warm=np.flatnonzero(block==0)
    need(len(warm)>0,"No warmup rows")
    return warm,result

def hash_tokens(path,ids,chunk,bits,expected):
    """Store observed category tokens, no dense one-hot. Hashes are column-qualified."""
    cols=list(pd.read_csv(path,nrows=0).columns);cols.remove("Id")
    need(all(group_no(c) for c in cols),"Bad category header")
    station_names=sorted({c.rsplit("_",1)[0] for c in cols},key=af.station_key)
    lines=sorted({c.split("_")[0] for c in cols})
    st=np.array([station_names.index(c.rsplit("_",1)[0]) for c in cols],np.int16)
    ln=np.array([lines.index(c.split("_")[0]) for c in cols],np.int16)
    ix=pd.Index(ids);seen=np.zeros(len(ids),bool);parts=[];cs=[];lengths=[];order=[];total=0
    mask=np.uint64((1<<bits)-1)
    for j,df in enumerate(pd.read_csv(path,dtype={"Id":"int64",**dict.fromkeys(cols,"str")},chunksize=chunk,low_memory=False,keep_default_na=False,na_values=[""])):
        total+=len(df);pos=ix.get_indexer(df.Id);use=pos>=0
        if use.any():
            k=pos[use];need(len(np.unique(k))==len(k) and not seen[k].any(),"Duplicate category ID")
            x=df.loc[use,cols].to_numpy(object)
            r,c=np.nonzero(pd.notna(x))
            h=pd.util.hash_pandas_object(pd.Series(x[r,c],dtype="object"),index=False).to_numpy(np.uint64)
            # Stable 64-bit avalanche after qualifying by source column.
            h ^= (c.astype(np.uint64)+1)*np.uint64(0x9e3779b97f4a7c15)
            h ^= h>>np.uint64(30); h*=np.uint64(0xbf58476d1ce4e5b9)
            h ^= h>>np.uint64(27); h*=np.uint64(0x94d049bb133111eb); h ^= h>>np.uint64(31)
            parts.append((h&mask).astype(np.int32));cs.append(c.astype(np.int16))
            lengths.append(np.bincount(r,minlength=len(k)).astype(np.int32));order.append(k);seen[k]=True
        if j%100==0:log(f"Categorical: {seen.sum():,}/{len(ids):,}")
    need(total==expected and seen.all(),"Category row coverage failed")
    tokens=np.concatenate(parts);col=np.concatenate(cs);roworder=np.concatenate(order)
    ptr=np.r_[0,np.cumsum(np.concatenate(lengths),dtype=np.int64)]
    lookup=np.empty(len(ids),np.int64);lookup[roworder]=np.arange(len(ids))
    del parts,cs,lengths,order;gc.collect()
    log(f"Hashed {len(tokens):,} observed tokens, {len(cols)} raw columns, dimension {1<<bits:,}")
    return tokens,col,ptr,lookup,st,ln,len(station_names),len(lines)

@njit
def ftrl_weight(z,n,alpha,beta,l1,l2):
    if abs(z)<=l1:return 0.
    return -(z-np.sign(z)*l1)/((beta+np.sqrt(n))/alpha+l2)

@njit
def ftrl(rows,labels,tokens,ptr,lookup,z,n,alpha,beta,l1,l2,epochs,train):
    out=np.empty(len(rows),np.float32)
    bias=len(z)-1
    for ep in range(epochs):
        for j in range(len(rows)):
            row=rows[j]; rr=lookup[row]; a=ptr[rr];b=ptr[rr+1]
            sign=ftrl_weight(z[bias],n[bias],alpha,beta,0.,l2)
            for k in range(a,b):
                t=tokens[k]; sign+=ftrl_weight(z[t],n[t],alpha,beta,l1,l2)
            p=1./(1.+np.exp(-min(35.,max(-35.,sign))))
            out[j]=p
            if train:
                g=p-labels[row]
                w=ftrl_weight(z[bias],n[bias],alpha,beta,0.,l2)
                z[bias]+=g-(np.sqrt(n[bias]+g*g)-np.sqrt(n[bias]))/alpha*w
                n[bias]+=g*g
                for k in range(a,b):
                    t=tokens[k];w=ftrl_weight(z[t],n[t],alpha,beta,l1,l2)
                    z[t]+=g-(np.sqrt(n[t]+g*g)-np.sqrt(n[t]))/alpha*w
                    n[t]+=g*g
    return out

@njit
def count_tokens(rows,y,tokens,ptr,lookup,total,positive):
    for row in rows:
        rr=lookup[row]
        for j in range(ptr[rr],ptr[rr+1]):
            t=tokens[j];total[t]+=1.;positive[t]+=y[row]

@njit
def fourstats(x):
    if len(x)==0:return np.array([0.,0.,0.,0.])
    m=np.mean(x)
    return np.array([np.min(x),np.max(x),m,np.sqrt(np.mean((x-m)**2))])

@njit
def risk_summaries(rows,tokens,cols,ptr,lookup,st,ln,nst,nln,total,positive,prior,alpha,extended=False):
    out=np.full((len(rows),24 if extended else 18),np.nan,np.float32)
    for i in range(len(rows)):
        rr=lookup[rows[i]];a=ptr[rr];b=ptr[rr+1]
        out[i,16]=b-a
        if b==a:continue
        w=np.empty(b-a,np.float64);p=np.empty(b-a,np.float64)
        sc=np.zeros(nst,np.float64);sn=np.zeros(nst,np.int64)
        lc=np.zeros(nln,np.float64);lcount=np.zeros(nln,np.int64)
        known=0
        for j in range(a,b):
            t=tokens[j];c=cols[j]
            smooth=alpha*2 if extended and total[t]<20 else alpha
            pp=(positive[t]+smooth*prior)/(total[t]+smooth)
            pp=min(1.-1e-8,max(1e-8,pp));p[j-a]=pp
            v=np.log(pp/(1.-pp))-np.log(prior/(1.-prior))
            w[j-a]=v;sc[st[c]]+=v;sn[st[c]]+=1;lc[ln[c]]+=v;lcount[ln[c]]+=1
            if total[t]>0:known+=1
        out[i,0:4]=fourstats(w)
        out[i,4:8]=fourstats(sc[sn>0]/sn[sn>0])
        out[i,8:12]=fourstats(lc[lcount>0]/lcount[lcount>0])
        out[i,12:16]=fourstats(p)
        out[i,17]=known/(b-a)
        if extended:
            v_sorted=np.sort(w)
            for j,q in enumerate((.1,.5,.9)):
                out[i,18+j]=v_sorted[int(q*(len(w)-1))]
            out[i,21]=np.sum(w>np.log(2.))
            out[i,22]=np.sum((total[tokens[a:b]]>0)&(total[tokens[a:b]]<20))
            out[i,23]=b-a-known
    return out

def supervised(tokens_data,y,start,end,blocks,nfit,config):
    tokens,cols,ptr,lookup,st,ln,nst,nln=tokens_data
    D=1<<config["hash_bits"]; alpha=config["risk_alpha"]
    out=np.full((len(start),19),np.nan,np.float32)
    full=np.arange(nfit); rest=np.arange(nfit,len(start))
    all_blocks=blocks+[(full,rest)]
    for idx,(h,q) in enumerate(all_blocks):
        if not len(q):continue
        if len(h)<100 or not 0<y[h].sum()<len(h):continue
        # Train in chronological order; no target from any forecast block.
        h=h[np.argsort(end[h],kind="stable")]
        prior=float(np.clip(y[h].mean(),1e-8,1-1e-8))
        n=np.zeros(D+1,np.float64);z=np.zeros_like(n)
        ftrl(h,y,tokens,ptr,lookup,z,n,.1,1.,1e-4,1.,config["ftrl_epochs"],True)
        out[q,0]=ftrl(q,y,tokens,ptr,lookup,z,n,.1,1.,1e-4,1.,1,False)
        total=np.zeros(D,np.float64);pos=np.zeros_like(total)
        count_tokens(h,y,tokens,ptr,lookup,total,pos)
        out[q,1:]=risk_summaries(q,tokens,cols,ptr,lookup,st,ln,nst,nln,total,pos,prior,alpha)
        log(f"FTRL/WoE forward block {idx+1}: {len(h):,} history -> {len(q):,} predictions")
    names=["v4_ftrl_score"]+[f"v4_woe_{group}_{stat}" for group in ("token","station","line") for stat in ("min","max","mean","std")]+[f"v4_te_{s}" for s in ("min","max","mean","std")]+["v4_cat_observed","v4_cat_known_share"]
    return out,names

def cyclic(start,end,warm):
    # Test hypotheses from Mangal & Kumar on early Fit alone.
    x=start[warm]; gran=.01
    bins=np.rint((x-x.min())/gran).astype(int)
    need(bins.max()<1_000_000,"Unexpected Date scale")
    counts=np.bincount(bins).astype(float);counts-=counts.mean()
    n=1<<(2*len(counts)-1).bit_length()
    f=np.fft.rfft(counts,n=n);acf=np.fft.irfft(f*f.conj(),n=n)[:len(counts)]
    acf=acf/max(acf[0],1e-12)
    features={};report=[]
    for name,lo,hi in (("daily_hypothesis",2.1,2.7),("weekly_hypothesis",15.,18.5)):
        a=int(lo/gran);b=min(int(hi/gran)+1,len(acf))
        if b<=a:continue
        k=a+int(np.argmax(acf[a:b]));p=k*gran
        report.append(dict(hypothesis=name,period_anonymous_units=p,autocorrelation=float(acf[k]),included=bool(acf[k]>.05)))
        if acf[k]<=.05:continue
        for label,t in (("start",start),("end",end)):
            phase=2*np.pi*np.remainder(t,p)/p
            features[f"v4_cyclic_{name}_{label}_sin"]=np.sin(phase)
            features[f"v4_cyclic_{name}_{label}_cos"]=np.cos(phase)
    return features,report

def route_features(route,start,end,warm,k,seed,threads):
    # Warmup-only fitting for forward OOF. Include presence and tied order ranks.
    def representation(x):return np.column_stack([(x>0).astype(np.float32),x])
    ref=representation(route[warm]);k=min(k,len(np.unique(ref,axis=0)),len(warm))
    need(k>=1,"Empty routes")
    with threadpool_limits(limits=threads):
        m=KMeans(n_clusters=k,n_init=10,random_state=seed).fit(ref)
        d=np.empty((len(route),k),np.float32)
        for lo in range(0,len(route),20000):d[lo:lo+20000]=m.transform(representation(route[lo:lo+20000]))
    labels=d.argmin(1);freq=np.bincount(labels[warm],minlength=k)/len(warm)
    span=end-start;center=np.array([np.median(span[warm][labels[warm]==j]) if (labels[warm]==j).any() else np.median(span[warm]) for j in range(k)])
    features={f"v4_route_distance_{j}":d[:,j] for j in range(k)}
    features.update({f"v4_route_cluster_{j}":(labels==j).astype(float) for j in range(k)})
    features["v4_route_cluster_freq"]=freq[labels];features["v4_route_span_residual"]=span-center[labels]
    features["v4_route_distance_min"]=d.min(1)
    return features,dict(clusters=k,warmup_rows=len(warm),cluster_counts=np.bincount(labels[warm],minlength=k).tolist())

def duplicate_history(t,h,valid,nfit):
    # Fit events only; strict earlier completion. Lower-window ties included.
    ref=np.flatnonzero(valid[:nfit]); out=np.full((len(t),2+len(WINDOWS)),np.nan,np.float32)
    if not len(ref):return out
    q=np.flatnonzero(valid)
    rs=np.sort(t[ref])
    dt=np.dtype([("hash","<u8"),("time","<f8")])
    keys=np.empty(len(ref),dt);keys["hash"]=h[ref];keys["time"]=t[ref];keys.sort(order=["hash","time"])
    query=np.empty(len(q),dt);query["hash"]=h[q];query["time"]=t[q]
    starts=query.copy();starts["time"]=-np.inf
    upper=np.searchsorted(keys,query,"left");lower=np.searchsorted(keys,starts,"left")
    count=upper-lower
    out[q,0]=np.log1p(count)
    seen=count>0;out[q[seen],1]=t[q[seen]]-keys["time"][upper[seen]-1]
    rank=np.searchsorted(rs,t[q],"left")
    for j,w in enumerate(WINDOWS):
        cut=query.copy();cut["time"]=rs[np.maximum(0,rank-w)]
        lo=np.searchsorted(keys,cut,"left")
        out[q,j+2]=np.log1p(np.maximum(0,upper-np.maximum(lower,lo)))
    return out

def sequential(path,ids,end,nfit,chunk,expected,cluster_features=None,warm=None):
    header=list(pd.read_csv(path,nrows=0).columns)
    cols=[c for c in header if c.rsplit("_",1)[0] in STATIONS and af.SENSOR_RE.fullmatch(c)]
    by={s:[c for c in cols if c.rsplit("_",1)[0]==s] for s in STATIONS}
    by={s:c for s,c in by.items() if c};ix=pd.Index(ids);seen=np.zeros(len(ids),bool);total=0
    hs={s:np.zeros(len(ids),np.uint64) for s in by};vs={s:np.zeros(len(ids),bool) for s in by}
    sensors={c:np.full(len(ids),np.nan,np.float64) for c in af.PREFERRED_SENSORS if c in cols} if cluster_features is not None else {}
    for j,d in enumerate(pd.read_csv(path,usecols=["Id",*cols],dtype={"Id":"int64",**dict.fromkeys(cols,"float64")},chunksize=chunk,float_precision="round_trip")):
        total+=len(d);pos=ix.get_indexer(d.Id);use=pos>=0
        if use.any():
            k=pos[use];need(len(np.unique(k))==len(k) and not seen[k].any(),"Duplicate numeric ID")
            for s,c in by.items():
                x=d.loc[use,c];need(not np.isinf(x.to_numpy()).any(),"Infinite numeric")
                hs[s][k]=pd.util.hash_pandas_object(x,index=False).to_numpy(np.uint64)
                vs[s][k]=x.notna().any(axis=1).to_numpy()
            for c in sensors:sensors[c][k]=d.loc[use,c].to_numpy(np.float64)
            seen[k]=True
        if j%40==0:log(f"Sequence: {seen.sum():,}/{len(ids):,}")
    need(total==expected and seen.all(),"Numeric row coverage failed")
    out={}
    for s in by:
        z=duplicate_history(end,hs[s],vs[s],nfit)
        for j,name in enumerate(["all_count_log","last_gap",*[f"previous_{w}_count_log" for w in WINDOWS]]):out[f"v4_seq_{s}_{name}"]=z[:,j]
    if cluster_features is not None:
        # Individual sensor deviation vs same cluster; early Fit estimates only.
        cluster=np.argmax(np.column_stack([v for k,v in cluster_features.items() if k.startswith("v4_route_cluster_") and k.rsplit("_",1)[1].isdigit()]),axis=1)
        for c,v in sensors.items():
            hv=v[warm];obs=hv[np.isfinite(hv)]
            if len(obs)<20:continue
            med=float(np.median(obs));scale=float(np.median(np.abs(obs-med))*1.4826)
            if scale<=1e-12:scale=float(np.std(obs))
            if scale<=1e-12:continue
            z=np.full(len(v),np.nan)
            for j in range(int(cluster.max())+1):
                q=cluster==j;ref=hv[(cluster[warm]==j)&np.isfinite(hv)]
                center=float(np.median(ref)) if len(ref)>=20 else med
                width=float(np.median(np.abs(ref-center))*1.4826) if len(ref)>=20 else scale
                if width<=1e-12:width=scale
                z[q]=np.clip((v[q]-center)/width,-30,30)
            out[f"v4_cluster_sensor_{c}_z"]=z
            out[f"v4_cluster_sensor_{c}_abs_z"]=np.abs(z)
    return out

def config_from_args(a):
    return dict(hash_bits=a.hash_bits,risk_alpha=a.risk_alpha,ftrl_epochs=a.ftrl_epochs,folds=a.folds,clusters=a.clusters,seed=a.seed,threads=a.threads,chunk=a.chunk)

def build(root,config,holdout=False):
    ready,split,raw,info,ss,targets,hashes=context(root)
    groups=["fit","validation"]+(["holdout"] if holdout else [])
    ids,y=read_ids_labels(info,groups,ready)
    for g in groups[:2]:need(np.array_equal(ids[g],targets[g]),f"Frozen split mismatch: {g}")
    if holdout:
        sm=pd.read_csv(split/"06_output_manifest.csv").set_index("relative_path")
        p=bm.verified(split,sm,"ids/holdout.csv")
        need(np.array_equal(ids["holdout"],np.sort(pd.read_csv(p).Id.to_numpy())),"Holdout ID mismatch")
    both=np.concatenate(list(ids.values()));nf=len(y)
    raw_date=check_source(info,raw,"train_date");raw_cat=check_source(info,raw,"train_categorical");raw_num=check_source(info,raw,"train_numeric")
    start,end,route,stations=date_scan(raw_date,both,config["chunk"],ss["train_rows"])
    off=0; margin=ss["purge_margin_date_units"]
    for g in groups:
        n=len(ids[g]);s=start[off:off+n];e=end[off:off+n]
        if g=="fit":need(e.max()+margin<ss["fit_validation_cutoff"],"Fit purge violation")
        elif g=="validation":need(s.min()>=ss["fit_validation_cutoff"] and e.max()+margin<ss["validation_holdout_cutoff"],"Validation boundary violation")
        else:need(s.min()>=ss["validation_holdout_cutoff"],"Holdout boundary violation")
        off+=n
    warm,blocks=temporal_blocks(start,end,nf,config["folds"],margin)
    td=hash_tokens(raw_cat,both,config["chunk"],config["hash_bits"],ss["train_rows"])
    x,names=supervised(td,y,start,end,blocks,nf,config)
    del td;gc.collect()
    data={n:x[:,j] for j,n in enumerate(names)}
    fam={n:("ftrl" if n.startswith("v4_ftrl") else "woe" if n.startswith("v4_woe") else "target_encoding" if n.startswith("v4_te") else "cat_coverage") for n in names}
    for family,(features,aux) in [("cyclic",cyclic(start,end,warm)),("route",route_features(route,start,end,warm,config["clusters"],config["seed"],config["threads"]))]:
        data.update(features);fam.update({n:family for n in features})
        if family=="cyclic":periods=aux
        else:route_report=aux;cluster_features=features
    seq=sequential(raw_num,both,end,nf,config["chunk"],ss["train_rows"],cluster_features,warm);data.update(seq);fam.update({n:("route" if n.startswith("v4_cluster_sensor") else "sequence") for n in seq})
    result={};spec=[]
    for n,v in data.items():
        v=np.asarray(v,np.float32);need(not np.isinf(v).any(),"Infinite feature "+n)
        q=v[:nf];good=q[np.isfinite(q)]
        if (len(good)>1 and np.min(good)!=np.max(good)) or (0<len(good)<nf):
            result[n]=v;spec.append(dict(feature=n,family=fam[n],fit_nonmissing=int(len(good))))
    need(result,"No usable V4 features")
    # Source checks also guard mid-run modification.
    for name in ("train_date","train_categorical","train_numeric"):check_source(info,raw,name)
    frame=pd.DataFrame(result);frame.insert(0,"end_date",end);frame.insert(0,"start_date",start);frame.insert(0,"Id",both)
    audit=dict(config=config,source_hashes={**info["hashes"],**hashes},features=spec,periods=periods,
               route=route_report,margin=margin,warmup_rows=len(warm),
               folds=[dict(history_rows=len(h),query_rows=len(q),history_max_end=float(end[h].max()) if len(h) else None,query_min_start=float(start[q].min())) for h,q in blocks],
               versions={"numpy":np.__version__,"pandas":pd.__version__},
               scope="retrospective end-of-record; historical label availability unverified",
               hash_collisions_possible=True,stats_fit_only=True,validation_labels_used=False)
    return frame,ids,audit

def write_features(root,a):
    out=root/"results/data_preparation"/FEATURE_STAGE
    need(not out.exists(),"Output exists; rename it before rebuilding (V3 untouched)")
    need(JIT,"Install numba: python -m pip install numba")
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=".v4_features_",dir=out.parent))
    try:
        frame,ids,audit=build(root,config_from_args(a))
        offset=0
        for g,v in ids.items():
            frame.iloc[offset:offset+len(v)].to_parquet(temp/f"{g}.parquet",index=False,compression="zstd");offset+=len(v)
        pd.DataFrame(audit["features"]).to_csv(temp/"feature_schema.csv",index=False)
        pd.DataFrame(audit["periods"]).to_csv(temp/"period_diagnostics.csv",index=False)
        audit["files"]={p.name:sha(p) for p in temp.iterdir() if p.is_file()}
        bm.put_json(temp/"00_summary.json",audit);temp.rename(out)
        log(f"DONE {len(audit['features'])} V4 candidates: {out}")
    finally:
        if temp.exists():shutil.rmtree(temp)

def self_test():
    t=np.array([1.,2.,2.,3.,4.,5.]);h=np.array([10,10,10,11,10,10],np.uint64);valid=np.ones(6,bool)
    z=duplicate_history(t,h,valid,5)
    assert np.allclose(z[:3,0],np.log1p([0,1,1])) and np.isclose(z[5,0],np.log1p(4))
    s=np.arange(100,dtype=float);warm,blocks=temporal_blocks(s,s+.1,80,4,.1)
    assert len(warm)==20 and all((s[a]+.2<s[b].min()).all() for a,b in blocks)
    tok=np.array([1,2,1,2],np.int32);ptr=np.arange(5,dtype=np.int64);lookup=np.arange(4,dtype=np.int64)
    y=np.array([1,0,1,0],np.int8);zz=np.zeros(9);nn=zz.copy()
    ftrl(np.arange(4),y,tok,ptr,lookup,zz,nn,.1,1.,0.,1.,5,True)
    a=ftrl(np.arange(4),y,tok,ptr,lookup,zz,nn,.1,1.,0.,1.,1,False)
    assert a[0]>a[1] and a[0]==a[2]
    tot=np.zeros(8);pos=tot.copy();count_tokens(np.arange(4),y,tok,ptr,lookup,tot,pos)
    assert tot[1]==2 and pos[1]==2 and pos[2]==0
    rr=risk_summaries(np.arange(4),tok,np.zeros(4,np.int16),ptr,lookup,np.array([0],np.int16),np.array([0],np.int16),1,1,tot,pos,.5,1.)
    assert rr[0,2]>0 and rr[1,2]<0
    print("Feature self-tests PASS (ties, forward purge, FTRL, WoE/TE, sign)")

# The existing balanced Parquet exports are the sole source of membership.
REVIEW = "v4_history_1_1"


def fixed_manifest(root, out):
    folder = root/"results/data_preparation/balanced_1_1"
    summary = pd.read_csv(folder/"balance_summary.csv").set_index("split")
    frames, parts, fingerprints = [], [], {}
    for part, size in (("fit", 5091), ("validation", 712), ("holdout", 964)):
        file = folder/"datasets"/(part+".parquet")
        if part == "holdout":
            frame = pd.read_parquet(file, columns=["Id"])
        else:
            frame = pd.read_parquet(file)
            need(frame.Response.value_counts().to_dict() == {0: size, 1: size}, "Class counts")
            frames.append(frame)
            fingerprints[part] = sha(file)
        need(len(frame) == size*2 and frame.Id.is_unique and
             tuple(summary.loc[part, ["good","defect"]]) == (size, size), "Manifest mismatch")
        parts.append(frame[["Id"]].assign(split=part))
    manifest = pd.concat(parts, ignore_index=True)
    need(manifest.Id.is_unique, "Repeated Id across partitions")
    path = out/"membership.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(path), manifest)
    else:
        manifest.to_parquet(path, index=False)
    fingerprints["membership"] = sha(path)
    need(frames[0].columns.equals(frames[1].columns) and frames[0].shape[1] == 402, "Top400")
    return pd.concat(frames, ignore_index=True), fingerprints


def active_telemetry(root):
    base = root/"results/modeling"
    fields = ["Id", "start", "end", "outside"]
    # Only unlabelled telemetry is used outside the fixed training/validation IDs.
    rows = pd.concat([pd.read_parquet(base/path, columns=fields) for path in
                      ("kaggle_reproduction/population.parquet", "mv_20261228_01/validation.parquet")],
                     ignore_index=True)
    need(rows.Id.is_unique and len(rows) == 924335 and (rows.start <= rows.end).all() and
         rows.end.iloc[:690157].max() < rows.start.iloc[690157:].min(), "Telemetry boundary")
    return rows


def active_store(root, rows, kind, verify=True):
    import json
    folder = root/"results/data_understanding/cross_modality_analysis/cache"
    file = folder/("active_"+kind+".npy")
    raw = root/"data/raw"/("train_"+kind+".csv")
    with np.load(file.with_suffix(".npz")) as meta:
        offsets, names = meta["offsets"], meta["names"].tolist()
        need(np.array_equal(rows.Id, meta["ids"]) and json.loads(meta["source"].item()) ==
             af.fingerprint(raw) and names == [x for x in pd.read_csv(raw, nrows=0)
                                                if x not in ("Id", "Response")], "Cache lineage")
        if verify:
            need(sha(file) == meta["data_sha"].item(), "Damaged sparse store")
    values = np.load(file, mmap_mode="r")
    need(offsets[0] == 0 and (np.diff(offsets) >= 0).all() and
         values.shape == (offsets[-1], 2), "Invalid sparse offsets")
    return {c:values[i:j] for c,i,j in zip(names, offsets, offsets[1:])}


def project_store(store, position, n, scale):
    # Sparse positions are in raw CSV order, not necessarily sorted by split.
    take = np.full(n, -1, np.int32)
    take[position] = np.arange(len(position))
    matrix = np.full((len(position), len(store)), np.nan, dtype=np.float64, order="F")
    for j, pairs in enumerate(store.values()):
        ix = take[pairs[:, 0]]
        keep = ix >= 0
        matrix[ix[keep], j] = pairs[keep, 1].astype(float)/scale
    return pd.DataFrame(matrix, columns=list(store))


def prepare_fixed(root, out):
    import feature_engineering as fe
    import acceptance
    out.mkdir(exist_ok=True, parents=True)
    base, fingerprints = fixed_manifest(root, out)
    rows = active_telemetry(root)
    pos = pd.Index(rows.Id).get_indexer(base.Id)
    need((pos >= 0).all() and (pos[:10182] < 690157).all() and
         (pos[10182:] >= 690157).all(), "Frozen split mismatch")
    meta = rows.iloc[pos].reset_index(drop=True)
    meta["Response"] = base.Response
    meta["split"] = np.where(pos < 690157, "fit", "validation")
    meta.to_parquet(out/"active.parquet", index=False)
    used = root/"results/acceptance"
    state = bm.read_json(used/"training.json")
    old = base.drop(columns=["Id", "Response"])
    legacy = bm.read_json(root/"results/modeling/mv_20261228_01/legacy/Legacy_E00.json")
    need(legacy["configuration"]["columns"] == list(old), "Legacy 400 order mismatch")
    old.to_parquet(out/"top400.parquet", index=False)
    for kind, scale in (("numeric", 1000000), ("categorical", 1), ("date", 100)):
        log("Checking and projecting "+kind)
        store = active_store(root, rows, kind)
        frame = project_store(store, pos, len(rows), scale)
        frame.to_parquet(out/(kind+".parquet"), index=False)
        del store, frame
    num = pd.read_parquet(out/"numeric.parquet")
    cat = pd.read_parquet(out/"categorical.parquet")
    need(np.array_equal(num.L3_S32_F3850.isna(), meta.outside), "S32 mismatch")
    raw_names = [c for c in old if c in num]
    need(np.allclose(old[raw_names], num[raw_names], equal_nan=True), "Numeric alignment")
    dates = pd.read_parquet(out/"date.parquet")
    stations = sorted({fe.station(c) for c in dates}, key=fe.st_key)
    info = dict(stations=stations, lines=["L0","L1","L2","L3"], date=list(dates),
                date_groups={s:[j for j,c in enumerate(dates) if fe.station(c)==s] for s in stations})
    pieces, previous = [], []
    for i in range(0, len(meta), 750):
        d = dates.iloc[i:i+750].reset_index(drop=True)
        g = meta.iloc[i:i+750]
        keys, values, _, _, _, _ = fe.date_block(d.to_numpy(), info)
        pieces.append(pd.DataFrame(values, columns=keys))
        prev = acceptance.date_features(d, g.start.to_numpy()/100., g.end.to_numpy()/100.)
        previous.append(prev[[c for c in state["cols"] if c in prev]])
    generated = pd.concat(pieces, ignore_index=True)
    generated.to_parquet(out/"date_route.parquet", index=False)
    prev = pd.concat(previous, ignore_index=True)
    v = {k:pd.Index(vals).get_indexer(cat[k])+2 for k, vals in state["vocab"].items()}
    for k in v:
        v[k][cat[k].isna()] = 0
    data = pd.concat([num, prev, pd.DataFrame(v)], axis=1)[state["cols"]].astype("float32")
    fit = pd.read_parquet(used/"fit_features.parquet", columns=["Id"]+[c for c in data if c not in v])
    need(np.array_equal(fit.Id, meta.Id[:10182]) and
         np.allclose(fit.iloc[:,1:], data.loc[:10181,fit.columns[1:]], equal_nan=True), "160 mismatch")
    data.to_parquet(out/"prior160.parquet", index=False)
    bm.put_json(out/"source.json", dict(hashes=fingerprints, prior_cat=list(v),
                legacy_cat=[k for k in old if k in cat], prior_cols=state["cols"]))
    log("Fixed 400 and 160 verified")


def fixed_history(root, out):
    """Reference all earlier telemetry, emit only manifest rows, never pass labels."""
    from types import SimpleNamespace
    import pyarrow.parquet as pq
    rows = active_telemetry(root)
    meta = pd.read_parquet(out/"active.parquet", columns=["Id", "split"])
    position = pd.Index(rows.Id).get_indexer(meta.Id)
    need((position >= 0).all(), "History IDs")
    old = pd.read_parquet(out/"top400.parquet")
    categorical = bm.read_json(out/"source.json")["legacy_cat"]
    config = {"spec":[dict(model_column=c, family="numeric_raw", dtype="float32")
                      for c in old if c not in categorical],
              "schema":{"categorical_columns":categorical}}
    sensors, cats = af.feature_plan(config, 24)
    need(len(sensors) == 24 and len(cats) == 1, "Unexpected sensor coverage")
    del old
    n = len(rows)
    stream = pq.ParquetFile(root/"results/data_understanding/station_analysis/cache/station_timestamps.parquet")
    cols = sorted([k for k in stream.schema.names if k.endswith("_first")], key=af.station_key)
    need([af.station_key(c)[1] for c in cols] == list(range(52)), "Station order")
    route = np.empty((n,52), np.uint8)
    starts = {s:np.full(n,np.nan) for s in af.FOCUS}
    seen = np.zeros(n, bool)
    lookup = pd.Index(rows.Id)
    for batch in stream.iter_batches(batch_size=12000, columns=["Id"]+cols):
        frame = batch.to_pandas()
        ids = lookup.get_indexer(frame.pop("Id"))
        valid = ids >= 0
        ix = ids[valid]
        need(not seen[ix].any() and pd.Index(ix).is_unique, "Duplicate station ID")
        seen[ix] = True
        first = np.rint(frame.to_numpy()[valid]*100)
        need(np.array_equal(np.nanmin(first,axis=1), rows.start.to_numpy()[ix]), "Station alignment")
        for s in starts:
            starts[s][ix] = first[:,cols.index(s+"_first")]
        order = np.argsort(first, axis=1, kind="stable")
        tick = np.take_along_axis(first,order,axis=1)
        tied = np.zeros_like(tick, bool)
        tied[:,1:] = tick[:,1:] == tick[:,:-1]
        route[ix] = np.where(np.isfinite(tick), order+1+128*tied, 0)
    need(seen.all(), "Missing station records")
    _, codes = np.unique(route.view("V52").ravel(), return_inverse=True)
    del route
    date = dict(start=rows.start.to_numpy(), end=rows.end.to_numpy(),
                route=codes.ravel(), st_start=starts, focus=list(starts))
    # Integer ticks avoid losing events exactly on the left boundary.
    stores = {k:active_store(root, rows, k, verify=False) for k in ("numeric","categorical")}
    def source(c):
        nominal = c in cats
        pairs = stores["categorical" if nominal else "numeric"][c]
        idx, values = pairs.T
        result = np.full(n, np.nan)
        if nominal:
            levels = pd.Index(np.unique(values[idx < 690157]))
            result[idx] = levels.get_indexer(values)+2
        else:
            result[idx] = values/1000000.
        return result

    class Projection(af.History):
        def add(self, name, family, a, description):
            super().add(name, family, a[position], description)

    quality = []
    for mode in ("fit-only", "online"):
        args = SimpleNamespace(history_mode=mode, windows=[10,100,500],
                               sensor_windows=[100,500], min_history=5)
        with tempfile.TemporaryDirectory(dir=out) as work:
            writer = Projection(Path(work)/"history.bin", len(meta), 10182, 318)
            try:
                af.generate_history(writer, date, sensors, cats, source, 690157, args)
                need(len(writer.names) == 318, "History width")
                # Restore public Date units and standard suffixes in feature names.
                rename = {}
                for j, name in enumerate(writer.names):
                    if name.endswith("__gap"):
                        writer.data[j] /= 100.
                    rename[name] = re.sub(r"_w(10|100|500)$",
                        lambda m:"_w"+af.win_name(int(m[1])/100), name)
                data = pd.DataFrame(writer.data.T, columns=[rename[k] for k in writer.names], copy=False)
                need(data.columns.is_unique, "History names")
                data.to_parquet(out/("history_"+mode+".parquet"),index=False)
                for spec in writer.specs:
                    key = rename[spec["feature"]]
                    a = data[key].to_numpy()
                    quality.append(dict(feature=key, family=spec["family"], mode=mode,
                                        fit=int(np.isfinite(a[:10182]).sum()),
                                        validation=int(np.isfinite(a[10182:]).sum()),
                                        outside_validation=int(np.isfinite(a[10182:][rows.outside.to_numpy()[position[10182:]]]).sum())))
                del data
            finally:
                writer.close()
    q = pd.DataFrame(quality)
    q.to_csv(out/"history_quality.csv", index=False)
    log(str(q.groupby(["mode","family"]).validation.agg(["size", lambda x:(x==0).sum()])))
    fit = pd.read_parquet(out/"history_fit-only.parquet")
    online = pd.read_parquet(out/"history_online.parquet")
    need(fit.columns.equals(online.columns) and
         np.allclose(fit.iloc[:10182],online.iloc[:10182],equal_nan=True), "Future append changed Fit")
    bm.put_json(out/"history.json", dict(sensors=sensors, categorical=cats, windows=[.1,1,5],
                sensor_windows=[1,5], min_history=5, reference_rows=n, fit_invariant=True,
                availability="recorded event time only, physical availability unverified"))


def review_inventory(root, out):
    """Recover the V3 feature space without using archived Validation statistics."""
    import feature_engineering as fe
    folder = root/"results/data_understanding/eda_final_conclusion"
    policy = pd.read_parquet(folder/"v3_reassessment.parquet",
                             columns=["feature","column_index","kind","block","family",
                                      "eligible","cohort","baseline"])
    policy = policy[policy.cohort.eq("all")].sort_values("column_index").reset_index(drop=True)
    need(policy.feature.is_unique and np.array_equal(policy.column_index, np.arange(len(policy))), "V3 policy")
    old = pd.read_parquet(out/"top400.parquet")
    need(set(old) == set(policy.feature[policy.baseline]), "V3 baseline membership")
    raw = pd.read_parquet(out/"numeric.parquet")
    cat = pd.read_parquet(out/"categorical.parquet")
    date = pd.read_parquet(out/"date_route.parquet")
    profiles = pd.read_parquet(folder/"reviewed_fields.parquet",
                               columns=["feature","fit_n","fit_mean","fit_std"]).set_index("feature")
    stations = sorted({c.split("__")[2] for c in date if c.endswith("__distinct_times")}, key=fe.st_key)
    data = {k:old[k].to_numpy() for k in old}
    present = {}
    for kind, frame in (("numeric",raw), ("categorical",cat)):
        valid = [k for k in frame if profiles.at[k,"fit_n"] > 0]
        groups = [[k for k in valid if fe.station(k)==st] for st in stations]
        counts = np.column_stack([frame[g].notna().sum(axis=1) for g in groups])
        present[kind] = counts>0
        prefix = "fe__coverage__"+kind+"__"
        for j,st in enumerate(stations):
            data.setdefault(prefix+st+"__observed", counts[:,j])
        data.setdefault(prefix+"total_observed", counts.sum(axis=1))
        data.setdefault(prefix+"observed_fraction", counts.sum(axis=1)/len(valid))
        data.setdefault(prefix+"stations_present", (counts>0).sum(axis=1))
        for line in ("L0","L1","L2","L3"):
            values = counts[:,[s.startswith(line+"_") for s in stations]]
            data.setdefault(prefix+line+"__observed", values.sum(axis=1))
            data.setdefault(prefix+line+"__stations_present", (values>0).sum(axis=1))
    for k in date:
        data.setdefault(k, date[k].to_numpy())
    data["fe__route__unseen_on_fit"] = (old.fe__route__fit_frequency == 0).to_numpy()
    sensors = policy.feature[policy.family.eq("numeric_raw")].tolist()
    for key in ["all","L0","L1","L2","L3",*fe.FOCUS]:
        fields = [k for k in sensors if key=="all" or k.startswith(key+"_")]
        means = profiles.loc[fields,"fit_mean"].to_numpy()
        std = profiles.loc[fields,"fit_std"].to_numpy()
        z = np.clip((raw[fields].to_numpy()-means)/np.where(std>0,std,np.nan),-10,10)
        for typ, v in zip(("observed","mean","std","mean_abs","max_abs","share_abs_gt3"),fe.stat_group(z)):
            data.setdefault("fe__numz__"+key+"__"+typ, v)
        del z
    present["date"] = np.column_stack([date["fe__date__"+s+"__observed_cells"].to_numpy()>0 for s in stations])
    flags = {m:np.packbits(v,axis=1,bitorder="little") for m,v in present.items()}
    compact = {"gap__"+k:date["fe__date__"+k+"__max_event_gap"].to_numpy() for k in fe.FOCUS}
    compact.update(L3_S32_F3850=raw.L3_S32_F3850.to_numpy(),
                   L3_S32_D3852=date["fe__date__L3_S32_D3852_since_product_first"].to_numpy())
    codes = {}
    for k, tokens in fe.FOCUS_CAT.items():
        compact["cat__"+k] = cat[k].to_numpy()
        for t in tokens:
            codes[k,t] = int(t[1:])
    class Capture:
        def add(self, block, names, ids, parts, values):
            for i,k in enumerate(names):
                data.setdefault(k, values[:,i])
    from types import SimpleNamespace
    fe.cross_features(dict(indices={"train":(old.index,np.zeros(len(old)))}, stations=stations,
                           focus_codes=codes),"train",flags,compact,SimpleNamespace(shard_rows=len(old)),Capture())
    for r in policy.itertuples():
        k = r.feature
        if k in data:
            continue
        if r.kind == "mask":
            name = k.split("__")[-1]
            data[k] = (raw if name in raw else cat)[name].isna().to_numpy()
        elif r.kind == "nominal":
            vocab = pd.Index(pd.unique(cat[k].iloc[:10182].dropna()))
            data[k] = np.where(cat[k].isna(), 0, vocab.get_indexer(cat[k])+2)
        elif k in raw:
            data[k] = raw[k].to_numpy()
    missing = set(policy.feature)-set(data)
    need(not missing, "Unresolved V3 fields: "+str(missing))
    frame = pd.DataFrame({k:data[k] for k in policy.feature}, dtype=np.float32)
    need(not np.isinf(frame.to_numpy()).any(), "Infinite V3 values")
    policy.to_parquet(out/"inventory.parquet",index=False)
    frame.to_parquet(out/"inventory_values.parquet",index=False)
    log(f"V3 inventory {len(policy)} columns, {int(policy.eligible.sum())} eligible")


def fixed_mining(out):
    """Fit path supports and robust baselines on completed warm-up products only."""
    from collections import Counter
    meta = pd.read_parquet(out/"active.parquet", columns=["start","end","outside"])
    _, blocks = temporal_blocks(meta.start.to_numpy(),meta.end.to_numpy(),10182,4,0)
    h = blocks[0][0]
    ref = h[meta.outside.to_numpy()[h]]
    num = pd.read_parquet(out/"numeric.parquet")
    cat = pd.read_parquet(out/"categorical.parquet")
    route = pd.read_parquet(out/"date_route.parquet")
    times = {int(m[1]):route[c].to_numpy() for c in route
             if (m:=re.fullmatch(r"fe__date__L\d+_S(\d+)__start_since_product_first",c))}
    need(sorted(times)==list(range(52)), "Station time coverage")
    t = np.column_stack([times[i] for i in range(52)])
    seen = np.isfinite(t)
    ticks = np.where(seen,np.rint(t*100),-1).astype(np.int64)
    paths = [af.observed_patterns(row) for row in ticks]
    counts = Counter(p for i in ref for p in paths[i])
    def label(path):
        return ">".join("+".join("S"+str(i) for i in range(52) if mask & (1<<i)) for mask in path)
    edges = pd.DataFrame([(label(p),n) for p,n in counts.items() if len(p)==2],
                         columns=["edge","reference"])
    central = af.station_betweenness(edges)
    data = {}
    data["graph__central_mean"] = seen@central / seen.sum(axis=1)
    data["graph__central_max"] = (seen*central).max(axis=1)
    dictionary = {}
    for size in (2,3,4):
        group = "graph" if size==2 else "sequence"
        prefix = group+"__"+str(size-1)+"edges_"
        values = [[counts[p] for p in row if len(p)==size] for row in paths]
        data[prefix+"unseen"] = [sum(x==0 for x in row) for row in values]
        data[prefix+"support"] = [np.log1p(row).mean() if row else np.nan for row in values]
        data[prefix+"min"] = [min(row,default=np.nan) for row in values]
        common = sorted((p for p in counts if len(p)==size), key=lambda p:(-counts[p],p))
        for j,p in enumerate(common[:12]):
            key = prefix+str(j)
            data[key] = [int(p in row) for row in paths]
            dictionary[key] = dict(path=label(p), support=counts[p])
    data["route__parallel"] = [sum(row>=0)-len(set(row[row>=0])) for row in ticks]
    data["route__ends33"] = ticks[:,33]==ticks.max(axis=1)
    data["route__late_count"] = seen[:,29:].sum(axis=1)
    for a,b in ((24,25),(24,29),(29,30),(30,33),(33,38),(29,33)):
        data[f"station__delay_{a}_{b}"] = t[:,b]-t[:,a]
        data[f"station__pair_{a}_{b}"] = 2*seen[:,a]+seen[:,b]
    stations = [24,25,29,30,33,38]
    for i in stations:
        a = num.filter(like=f"_S{i}_")
        b = cat.filter(like=f"_S{i}_")
        data[f"missing__num_{i}"] = a.isna().sum(axis=1)
        data[f"missing__cat_{i}"] = b.isna().sum(axis=1)
        data[f"cross__density_{i}"] = a.count(axis=1)/(1+b.count(axis=1))
        data[f"cross__delay_{i}"] = b.count(axis=1)*t[:,i]
        for key in b.iloc[ref].count().nlargest(3).index:
            freq = b[key].iloc[ref].value_counts(normalize=True)
            data["categorical__freq_"+key] = b[key].map(freq).fillna(0)
    key = seen[:,24].astype(int)+2*seen[:,25]+4*seen[:,33]+8*seen[:,38]
    z = {}
    for c in bm.read_json(out/"history.json")["sensors"][1:]:
        values = num[c].to_numpy()
        def robust(rows):
            v = values[rows]
            v = v[np.isfinite(v)]
            if len(v)<20:
                return None
            center = np.median(v)
            scale = np.median(np.abs(v-center))*1.4826 or np.std(v)
            return (center,scale) if scale>0 else None
        base = robust(ref)
        if base is None:
            continue
        z[c] = (values-base[0])/base[1]
        residual = z[c].copy()
        for k in np.unique(key[ref]):
            center,scale = robust(ref[key[ref]==k]) or base
            residual[key==k] = (values[key==k]-center)/scale
        data["anomaly__"+c] = np.abs(residual)
    frame = pd.DataFrame(z)
    data["numeric__max_abs"] = frame.abs().max(axis=1)
    data["numeric__mean_abs"] = frame.abs().mean(axis=1)
    data["numeric__extreme"] = (frame.abs()>3).sum(axis=1)
    for a,b in zip(frame.columns,frame.columns[1:]):
        data[f"sensor__{a}_x_{b}"] = z[a]*z[b]
        data[f"sensor__{a}_diff_{b}"] = z[a]-z[b]
    x = pd.DataFrame(data,dtype="float32")
    need(not np.isinf(x.to_numpy()).any(), "Invalid mining values")
    x.to_parquet(out/"mining.parquet",index=False)
    bm.put_json(out/"mining.json",dict(warmup=len(ref),edges=len(edges),dictionary=dictionary,
                groups={k:[c for c in x if c.startswith(k+"__")] for k in sorted({c.split("__")[0] for c in x})}))
    log(f"Mining: {len(ref)} early outside rows, {len(edges)} graph edges, {x.shape[1]} columns")


def fixed_features(root, threads):
    import feature_selection as fs
    out = root/"results/data_preparation"/REVIEW
    out.mkdir(exist_ok=True,parents=True)
    if (out/"00_summary.json").exists():
        saved = bm.read_json(out/"00_summary.json")["files"]
        need(all(sha(out/name)==digest for name,digest in saved.items()), "Changed feature cache")
    if not (out/"source.json").exists():
        prepare_fixed(root,out)
    else:
        _, hashes = fixed_manifest(root,out)
        need(hashes==bm.read_json(out/"source.json")["hashes"], "Manifest changed")
    if not (out/"inventory.parquet").exists():
        review_inventory(root,out)
    if not (out/"history.json").exists():
        fixed_history(root,out)
    if not (out/"ranking.json").exists():
        fs.rank_fixed_inventory(root,out,threads)
    else:
        ranking = bm.read_json(out/"ranking.json")
        if not ranking["archive_verified"]:
            path = root/"results/data_preparation/feature_selection/12_trial_feature_lists.json"
            restored = fs.archived_columns(path,ranking["expected_sha"])
            if restored is not None:
                eligible = pd.read_csv(out/"fit_ranking.csv").feature
                need(set(restored)<=set(eligible), "Archive contains invalid fields")
                ranking.update(archive_verified=True,top700=restored)
                bm.put_json(out/"ranking.json",ranking)
    if not (out/"mining.json").exists():
        fixed_mining(out)
    files = [p for p in out.iterdir() if p.suffix in (".csv",".parquet",".json") and p.name!="00_summary.json"]
    current = {p.name:sha(p) for p in sorted(files)}
    if not (out/"00_summary.json").exists() or current!=saved:
        bm.put_json(out/"00_summary.json",dict(files=current))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--hash-bits",type=int,default=20);p.add_argument("--risk-alpha",type=float,default=100.)
    p.add_argument("--ftrl-epochs",type=int,default=2);p.add_argument("--folds",type=int,default=5)
    p.add_argument("--clusters",type=int,default=12);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--chunk",type=int,default=1500)
    p.add_argument("--fixed-history",action="store_true")
    p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.fixed_history:
        return fixed_features(a.root.resolve(),a.threads)
    if a.self_test:self_test();return
    need(12<=a.hash_bits<=23 and 3<=a.folds<=10 and a.risk_alpha>0 and min(a.chunk,a.threads,a.clusters,a.ftrl_epochs)>0,"Invalid config")
    write_features(a.root.resolve(),a)
if __name__=="__main__":main()
