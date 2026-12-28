# -*- coding: utf-8 -*-
"""Bosch Date EDA: relative timestamps, within-station event gaps, drift.
No Parquet, no model training, and no automatic feature removal.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = argparse.ArgumentParser()
P.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
P.add_argument("--chunksize", type=int, default=8000)
P.add_argument("--time-bins", type=int, default=10)
P.add_argument("--min-support", type=int, default=100)
P.add_argument("--min-defects", type=int, default=10)
P.add_argument("--train-only", action="store_true")
P.add_argument("--refresh-cache", action="store_true")
A = P.parse_args()
if min(A.chunksize,A.time_bins,A.min_support,A.min_defects)<1:
    P.error("All numeric arguments must be positive")
RAW = A.root/"data/raw"
BASE = A.root/"results/data_understanding"
OUT = BASE/"date_analysis"
CACHE = OUT/"cache"
OLD = BASE/"categorical_analysis_extra/cache"
CACHE.mkdir(parents=True,exist_ok=True)
NUM = RAW/"train_numeric.csv"
TRAIN = RAW/"train_date.csv"
TEST = RAW/"test_date.csv"
RE = re.compile(r"^(L\d+_S\d+)_D\d+$")
VERSION = 1
# Fixed bins, in original anonymous Date units. Zero is separate.
EDGES = np.array([0,.01,.05,.1,.5,1,5,10,50,100,500],dtype=float)
BIN_NAMES = ["0"]+[f"({a:g}, {b:g}]" for a,b in zip(EDGES[:-1],EDGES[1:])]+[f">{EDGES[-1]:g}"]
B = len(BIN_NAMES)
MODES = ["since_product_first","since_station_first"]
PLOTS = []
TABLES = []

def log(msg):
    print(time.strftime("[%H:%M:%S]"),msg,flush=True)

def fp(path):
    s=path.stat()
    return [str(path.resolve()),s.st_size,s.st_mtime_ns]

def save(rows,name):
    path=OUT/(name+".csv")
    tmp=path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).to_csv(tmp,index=False,encoding="utf-8-sig")
    tmp.replace(path)
    TABLES.append(path.name)

def summary_write(obj):
    path=OUT/"00_summary.json"
    tmp=path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def load_npz(path,sig,external=False):
    if path.exists() and (not A.refresh_cache or external):
        try:
            with np.load(path,allow_pickle=False) as z:
                if json.loads(str(z["signature"].item()))==sig:
                    log("Reusing "+str(path))
                    return {k:z[k] for k in z.files if k!="signature"}
        except (OSError,ValueError,KeyError) as exc:
            log(f"Cache unreadable, rebuilding: {path.name}: {exc}")
    return None

def save_npz(path,sig,**arrays):
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,signature=json.dumps(sig,sort_keys=True),**arrays)
    tmp.replace(path)

def schema(path):
    h=list(pd.read_csv(path,nrows=0).columns)
    F=[f for f in h if RE.fullmatch(f)]
    if "Id" not in h or not F or len(h)!=len(F)+1:
        raise ValueError("Unexpected Date schema: "+str(path))
    return F

def chunks(path,F):
    # pandas returns CSV column order, not necessarily usecols order.
    return pd.read_csv(path,usecols=["Id",*F],
                       dtype={"Id":"int64",**dict.fromkeys(F,"float64")},
                       chunksize=A.chunksize)

def bounds(x):
    first=np.where(np.isfinite(x),x,np.inf).min(axis=1)
    last=np.where(np.isfinite(x),x,-np.inf).max(axis=1)
    first[~np.isfinite(first)]=np.nan
    last[~np.isfinite(last)]=np.nan
    return first,last

def label_cache():
    sig={"version":1,"numeric":fp(NUM)}
    for path in (OLD/"labels.npz",CACHE/"labels.npz"):
        z=load_npz(path,sig,external=(path.parent==OLD))
        if z is not None:
            ids,y=z["ids"],z["y"]
            if len(ids)==len(y) and pd.Index(ids).is_unique and np.isin(y,[0,1]).all():
                return ids,y.astype(np.int8)
            raise ValueError("Invalid label cache")
    log("Reading Id and Response from train_numeric.csv")
    ids,ys=[],[]
    for i,ch in enumerate(pd.read_csv(NUM,usecols=["Id","Response"],
                dtype={"Id":"int64","Response":"int8"},chunksize=A.chunksize),1):
        if not ch.Response.isin([0,1]).all():
            raise ValueError("Invalid Response")
        ids.append(ch.Id.to_numpy(copy=True))
        ys.append(ch.Response.to_numpy(copy=True))
        if i==1 or i%25==0: log(f"Numeric labels: chunk {i}")
    ids,y=np.concatenate(ids),np.concatenate(ys)
    if fp(NUM)!=sig["numeric"] or not pd.Index(ids).is_unique:
        raise ValueError("Changed numeric source or duplicate Id")
    save_npz(CACHE/"labels.npz",sig,ids=ids,y=y)
    return ids,y

def first_cache(F,lab_ids):
    sig={"version":1,"date":fp(TRAIN)}
    for path in (OLD/"train_first_date.npz",CACHE/"train_first_date.npz"):
        z=load_npz(path,sig,external=(path.parent==OLD))
        if z is not None:
            ids,starts=z["ids"],z["start"]
            ix=pd.Index(ids)
            if (len(ids)!=len(lab_ids) or len(ids)!=len(starts)
                or not ix.is_unique or not pd.Index(lab_ids).isin(ix).all()):
                raise ValueError("First Date cache Id mismatch")
            return ids,starts
    log("First Date cache absent: one preliminary Train scan to define time bins")
    ids,starts=[],[]
    for i,ch in enumerate(chunks(TRAIN,F),1):
        x=ch[F].to_numpy(copy=False)
        first,_=bounds(x)
        ids.append(ch.Id.to_numpy(copy=True)); starts.append(first)
        if i==1 or i%10==0: log(f"First Date: chunk {i}")
    ids,starts=np.concatenate(ids),np.concatenate(starts)
    if fp(TRAIN)!=sig["date"] or len(ids)!=len(lab_ids) or not pd.Index(ids).is_unique or not pd.Index(ids).isin(lab_ids).all():
        raise ValueError("First Date source changed or Id mismatch")
    save_npz(CACHE/"train_first_date.npz",sig,ids=ids,start=starts)
    return ids,starts

def delay_bin(x):
    # Protect exact decimal boundaries against floating-point subtraction noise.
    x=np.round(x,8)
    if np.any(x<0):
        raise ValueError("Unexpected negative relative time")
    return np.searchsorted(EDGES,x,side="left").astype(np.int32)

def counts(code,y,n):
    return np.bincount(code*2+y,minlength=n*2).reshape(n,2)

def scan(split,F,stations,groups,cuts,lab_ids,lab_y,first_ids,first_values):
    train=split=="train"
    path=TRAIN if train else TEST
    T=len(cuts)+1; K=len(F); S=len(stations)
    sig={"version":VERSION,"date":fp(path),"features":F,"delay_edges":EDGES.tolist(),
         "time_cuts":cuts.tolist(),"labels":fp(NUM) if train else None}
    cp=CACHE/(split+"_date_aggregates.npz")
    z=load_npz(cp,sig)
    if z is not None:
        return z
    # [relative definition, feature, delay bin, class]
    hist=np.zeros((2,K,B,2),np.int64)
    th=np.zeros((2,K,T,B,2),np.int64)
    moments=np.zeros((2,K,2,2),float) # sum and sum of squares
    station_hist=np.zeros((S,B,2),np.int64)
    # station presence, >=2 recorded events, any tie, any positive gap.
    st=np.zeros((S,4,2),np.int64)
    station_sums=np.zeros((S,2),float)
    product_hist=np.zeros((B,2),np.int64)
    time_total=np.zeros((T,2),np.int64)
    totals=np.zeros(2,np.int64)
    bad_numeric=np.zeros(K,np.int64)
    negative_date=np.zeros(K,np.int64)
    ids_all=[]; product_first=[]; product_last=[]; product_gap=[]; product_count=[]
    lab_index=pd.Index(lab_ids)
    fi=pd.Index(first_ids)
    rows=0
    log("Scanning "+split+" Date columns")
    for ci,ch in enumerate(chunks(path,F),1):
        ids=ch.Id.to_numpy(copy=True)
        if train:
            ix=lab_index.get_indexer(ids)
            if (ix<0).any(): raise ValueError("Date Id not present in labels")
            y=lab_y[ix]
        else:
            y=np.zeros(len(ids),np.int8) # Test observations, not class 0 labels
        x=ch[F].to_numpy(copy=False)
        finite=np.isfinite(x)
        bad_numeric+=np.isinf(x).sum(axis=0)
        negative_date+=(finite & (x<0)).sum(axis=0)
        first,last=bounds(x)
        known=np.isfinite(first)
        if train:
            ix=fi.get_indexer(ids)
            if (ix<0).any() or not np.array_equal(first,first_values[ix],equal_nan=True):
                raise ValueError("First Date cache disagrees with raw Date")
        tb=np.full(len(ids),-1,np.int32)
        tb[known]=np.searchsorted(cuts,first[known],side="right")
        time_total+=counts(tb[known],y[known],T)
        totals+=np.bincount(y,minlength=2)
        # Maximum gap between successive recorded events within any station.
        pmax=np.full(len(ids),np.nan)
        for s,ixs in enumerate(groups):
            vals=x[:,ixs]
            avail=finite[:,ixs]
            c=avail.sum(axis=1)
            observed=c>0
            multi=c>=2
            st[s,0]+=np.bincount(y[observed],minlength=2)
            st[s,1]+=np.bincount(y[multi],minlength=2)
            sfirst=np.where(avail,vals,np.inf).min(axis=1)
            if len(ixs)>=2 and multi.any():
                # Sort only observed timestamps; no assumed order of D-columns.
                sv=np.sort(np.where(avail,vals,np.inf),axis=1)
                good=np.arange(len(ixs)-1)[None,:]<(c-1)[:,None]
                gap=np.zeros_like(sv[:,:-1])
                np.subtract(sv[:,1:],sv[:,:-1],out=gap,where=good)
                gmax=gap.max(axis=1)
                tie=(good & (gap==0)).any(axis=1)
                pos=(good & (gap>0)).any(axis=1)
                st[s,2]+=np.bincount(y[tie],minlength=2)
                st[s,3]+=np.bincount(y[pos],minlength=2)
                g,yv=gmax[multi],y[multi]
                station_hist[s]+=counts(delay_bin(g),yv,B)
                station_sums[s]+=np.bincount(yv,weights=g,minlength=2)
                pmax[multi]=np.fmax(pmax[multi],g)
            for local,j in enumerate(ixs):
                ok=avail[:,local]
                if not ok.any(): continue
                t=x[ok,j]; yv=y[ok]; tv=tb[ok]
                for m,ref in enumerate((first[ok],sfirst[ok])):
                    delta=t-ref
                    code=delay_bin(delta)
                    # Single joint histogram gives both exact counts and time slices.
                    h=counts(tv*B+code,yv,T*B).reshape(T,B,2)
                    th[m,j]+=h; hist[m,j]+=h.sum(axis=0)
                    moments[m,j,0]+=np.bincount(yv,weights=delta,minlength=2)
                    moments[m,j,1]+=np.bincount(yv,weights=delta*delta,minlength=2)
        ok=np.isfinite(pmax)
        product_hist+=counts(delay_bin(pmax[ok]),y[ok],B)
        ids_all.append(ids); product_first.append(first); product_last.append(last)
        product_gap.append(pmax); product_count.append(finite.sum(1).astype(np.int16))
        rows+=len(ids)
        if ci==1 or ci%5==0:
            log(f"{split}: {rows:,} products, chunk {ci}")
    ids=np.concatenate(ids_all)
    if not pd.Index(ids).is_unique or fp(path)!=sig["date"]:
        raise ValueError("Duplicate Id or changed Date source")
    if train and (len(ids)!=len(lab_ids) or totals[1]!=int(lab_y.sum()) or fp(NUM)!=sig["labels"]):
        raise ValueError("Train Date/Response mismatch")
    if not np.array_equal(th.sum(axis=2),hist):
        raise ValueError("Timing histogram mismatch")
    if not np.array_equal(station_hist.sum(1),st[:,1]):
        raise ValueError("Station gap counts mismatch")
    z=dict(hist=hist,time_hist=th,moments=moments,station_hist=station_hist,
           station_stats=st,station_sums=station_sums,product_hist=product_hist,
           time_total=time_total,totals=totals,bad_numeric=bad_numeric,negative_date=negative_date,
           ids=ids,first=np.concatenate(product_first),last=np.concatenate(product_last),
           max_intra_station_gap=np.concatenate(product_gap),observed_count=np.concatenate(product_count))
    save_npz(cp,sig,**z)
    return z

def ratio(k,n):
    return float(k/n) if n else np.nan

def pct(k,n):
    return 100*ratio(k,n)

def wilson(k,n):
    if not n: return np.nan,np.nan
    p=k/n; z=1.95996398454; d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*max(0,c-h),100*min(1,c+h)

def mi(t):
    t=np.asarray(t,float)
    if t.sum()==0: return np.nan
    p=t/t.sum(); e=p.sum(1)[:,None]*p.sum(0)[None,:]
    ok=p>0
    return float(np.sum(p[ok]*np.log(p[ok]/e[ok])))

def js(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if not a.sum() or not b.sum(): return np.nan
    a,b=a/a.sum(),b/b.sum(); m=(a+b)/2
    return float(sum(np.sum(p[p>0]*np.log(p[p>0]/m[p>0])) for p in (a,b))/2)

def auc_hist(t):
    # ROC-AUC of ordered delay-bin scores (ties within bins).
    a,b=t[:,0].astype(float),t[:,1].astype(float)
    if a.sum()==0 or b.sum()==0: return np.nan
    return float(np.sum(b*(a.cumsum()-a/2))/(a.sum()*b.sum()))

def riskrow(t,nt,base,obsbase):
    good,bad=map(int,t); n=good+bad
    lo,hi=wilson(bad,n)
    return dict(train_count=n,defects=bad,test_count=int(nt) if np.isfinite(nt) else np.nan,
                rate_pct=pct(bad,n),ci_low=lo,ci_high=hi,
                lift_global=ratio(ratio(bad,n),base) if base else np.nan,
                lift_observed=ratio(ratio(bad,n),obsbase) if obsbase else np.nan,
                supported=n>=A.min_support,
                supported_for_high_risk=n>=A.min_support and bad>=A.min_defects)

def feature_tables(F,station_lookup,tr,te):
    total=tr["totals"]; n=int(total.sum()); base=total[1]/n
    nt=int(te["totals"].sum()) if te is not None else 0
    stats,risks,temporal=[],[],[]
    T=len(tr["time_total"])
    for m,mode in enumerate(MODES):
        for j,f in enumerate(F):
            t=tr["hist"][m,j]; obs=t.sum(0); missing=total-obs
            test=te["hist"][m,j].sum(1) if te is not None else np.full(B,np.nan)
            observed=int(obs.sum()); station=RE.fullmatch(f)[1]
            v=tr["station_stats"][station_lookup[station],0]
            within_missing=v-obs
            if (within_missing<0).any(): raise ValueError("Station coverage mismatch")
            allmi=mi(np.vstack([missing,t]))
            missingmi=mi(np.vstack([missing,obs]))
            omi=mi(t); weight=observed/n*omi if observed else 0.
            if not np.isclose(allmi,missingmi+weight,atol=1e-12):
                raise ValueError("MI identity mismatch: "+f)
            au=auc_hist(t)
            direction=1 if np.isfinite(au) and au>=.5 else -1 if np.isfinite(au) else 0
            vals=[]
            for q in range(T):
                tq=tr["time_hist"][m,j,q]; o=tq.sum(0)
                support=int(o.sum())>=A.min_support and min(o)>=A.min_defects
                a=auc_hist(tq) if support and direction else np.nan
                a=1-a if direction==-1 else a
                if np.isfinite(a): vals.append(a)
                temporal.append(dict(feature=f,mode=mode,time_bin=q+1,observed=int(o.sum()),
                    observed_defects=int(o[1]),coverage_pct=pct(int(o.sum()),int(tr["time_total"][q].sum())),
                    test_coverage_pct=pct(int(te["time_hist"][m,j,q].sum()),int(te["time_total"][q].sum())) if te is not None else np.nan,
                    supported_auc=bool(support and direction),fixed_direction_binned_auc=a))
            mean0=ratio(tr["moments"][m,j,0,0],obs[0])
            mean1=ratio(tr["moments"][m,j,0,1],obs[1])
            std0=np.sqrt(max(0.,ratio(tr["moments"][m,j,1,0],obs[0])-mean0**2)) if obs[0] else np.nan
            std1=np.sqrt(max(0.,ratio(tr["moments"][m,j,1,1],obs[1])-mean1**2)) if obs[1] else np.nan
            testobs=int(test.sum()) if te is not None else 0
            stats.append(dict(feature=f,station=station,mode=mode,observed_train=observed,
                observed_defects=int(obs[1]),observed_pct=pct(observed,n),
                station_train_normal=int(v[0]),station_train_defects=int(v[1]),
                supported_station_missing=bool(v.sum()>=A.min_support and min(v)>=A.min_defects),
                missing_given_station_normal_pct=pct(within_missing[0],v[0]),
                missing_given_station_defect_pct=pct(within_missing[1],v[1]),
                missing_given_station_difference_pp=pct(within_missing[1],v[1])-pct(within_missing[0],v[0]),
                zero_elapsed_pct=pct(int(t[0].sum()),observed),
                mean_normal=mean0,mean_defect=mean1,mean_difference=mean1-mean0,std_normal=std0,std_defect=std1,
                all_mi=allmi,missing_mi=missingmi,observed_mi=omi,weighted_value_mi=weight,
                direction="higher_delay" if direction==1 else "lower_delay" if direction==-1 else "undefined",
                train_binned_auc=max(au,1-au) if np.isfinite(au) else np.nan,
                valid_time_bins=len(vals),min_time_binned_auc=min(vals) if vals else np.nan,
                mean_time_binned_auc=float(np.mean(vals)) if vals else np.nan,
                observed_test=testobs if te is not None else np.nan,
                observed_test_pct=pct(testobs,nt) if te is not None else np.nan,
                js_observed=js(t.sum(1),test) if te is not None else np.nan,
                js_including_missing=js(np.r_[int(missing.sum()),t.sum(1)],np.r_[nt-testobs,test]) if te is not None else np.nan,
                supported_drift=bool(te is not None and min(observed,testobs)>=A.min_support)))
            for b in range(B):
                risks.append(dict(feature=f,station=station,mode=mode,delay_bin_id=b,delay_bin=BIN_NAMES[b],
                    **riskrow(t[b],test[b],base,ratio(obs[1],observed))))
    return pd.DataFrame(stats),pd.DataFrame(risks),pd.DataFrame(temporal)

def station_tables(stations,tr,te):
    base=tr["totals"][1]/tr["totals"].sum()
    rows,risks=[],[]
    for i,s in enumerate(stations):
        st=tr["station_stats"][i]; h=tr["station_hist"][i]
        t=te["station_hist"][i].sum(1) if te is not None else np.full(B,np.nan)
        rows.append(dict(station=s,observed_train=int(st[0].sum()),multi_event_train=int(st[1].sum()),
             multi_event_defects=int(st[1,1]),any_tie_pct=pct(int(st[2].sum()),int(st[1].sum())),
             any_positive_gap_pct=pct(int(st[3].sum()),int(st[1].sum())),
             mean_max_gap_normal=ratio(tr["station_sums"][i,0],st[1,0]),
             mean_max_gap_defect=ratio(tr["station_sums"][i,1],st[1,1]),
             multi_event_test=int(t.sum()) if te is not None else np.nan,
             js_max_gap_observed=js(h.sum(1),t) if te is not None else np.nan,
             supported_drift=bool(te is not None and min(h.sum(),t.sum())>=A.min_support)))
        for b in range(B):
            risks.append(dict(station=s,delay_bin_id=b,delay_bin=BIN_NAMES[b],
                         **riskrow(h[b],t[b],base,ratio(st[1,1],int(st[1].sum())))))
    h=tr["product_hist"]
    t=te["product_hist"].sum(1) if te is not None else np.full(B,np.nan)
    prod=[dict(delay_bin_id=b,delay_bin=BIN_NAMES[b],
          **riskrow(h[b],t[b],base,ratio(h[:,1].sum(),h.sum()))) for b in range(B)]
    return pd.DataFrame(rows),pd.DataFrame(risks),pd.DataFrame(prod)

def finish(name):
    path=OUT/(name+".png")
    plt.tight_layout()
    plt.savefig(path,dpi=150,bbox_inches="tight")
    plt.close()
    PLOTS.append(path.name)

def bar(df,label,col,name,title,absolute=False):
    t=df.dropna(subset=[col]).copy()
    if t.empty: return
    t["_rank"]=t[col].abs() if absolute else t[col]
    t=t.nlargest(20,"_rank").iloc[::-1]
    plt.figure(figsize=(11,max(4,.34*len(t)+1.4)))
    plt.barh(t[label].astype(str),t[col],color="#2878a9")
    plt.xlabel(col); plt.title(title); plt.grid(axis="x",alpha=.2)
    finish(name)

def risk_plot(df,label,name,title,base):
    t=df[df.supported_for_high_risk].nlargest(20,"rate_pct").iloc[::-1]
    if t.empty:return
    v=t.rate_pct.to_numpy()
    err=np.maximum(np.vstack([v-t.ci_low.to_numpy(),t.ci_high.to_numpy()-v]),0)
    plt.figure(figsize=(12,max(4,.38*len(t)+1.5)))
    plt.barh(t[label].astype(str),v,xerr=err,capsize=3,color="#2878a9")
    plt.axvline(base*100,color="red",ls="--",label="Global Train baseline")
    plt.xlabel("Defect rate (%)"); plt.title(title); plt.legend()
    finish(name)

def report(F,r,k,t,s,g,p,tr,te,cuts):
    log("Writing tables and plots")
    r["label"]=r.feature+" / "+r["mode"]
    k["label"]=k.feature+" / "+k["mode"]+" / "+k.delay_bin
    g["label"]=g.station+" / "+g.delay_bin
    save(pd.DataFrame({"feature":F,"station":[RE.fullmatch(f)[1] for f in F],
          "infinite_train":tr["bad_numeric"],"negative_timestamp_train":tr["negative_date"],
          "infinite_test":te["bad_numeric"] if te is not None else np.full(len(F),np.nan),
          "negative_timestamp_test":te["negative_date"] if te is not None else np.full(len(F),np.nan)}),"01_date_quality")
    save(r.sort_values("weighted_value_mi",ascending=False),"02_relative_date_statistics")
    save(k,"03_relative_date_risk_bins")
    save(t,"04_temporal_auc")
    save(s,"05_intra_station_gap_statistics")
    save(g,"06_intra_station_gap_risk")
    save(p,"07_product_max_intra_station_gap_risk")
    save(r.sort_values("js_observed",ascending=False),"08_relative_date_drift")
    # Time boundaries use Train earliest timestamps; Test uses identical cuts.
    time_rows=[]
    T=len(cuts)+1
    for q in range(T):
        n0,n1=map(int,tr["time_total"][q]); nn=n0+n1
        time_rows.append(dict(time_bin=q+1,lower=float(cuts[q-1]) if q else np.nan,
             upper=float(cuts[q]) if q<len(cuts) else np.nan,train_rows=nn,train_defects=n1,
             train_rate_pct=pct(n1,nn),test_rows=int(te["time_total"][q].sum()) if te is not None else np.nan))
    save(time_rows,"09_time_bin_reference")
    base=tr["totals"][1]/tr["totals"].sum()
    eligible=r[(r.observed_train>=A.min_support)&(r.observed_defects>=A.min_defects)]
    for mode,nm in zip(MODES,("01_product_relative_mi","02_station_relative_mi")):
        bar(eligible[eligible["mode"]==mode],"feature","weighted_value_mi",nm,mode+" : weighted value MI (nats)")
    bar(r[(r["mode"]==MODES[0])&r.supported_station_missing],"feature","missing_given_station_difference_pp","03_missing_given_station","Date missing difference given station (pp)",True)
    bar(r[r.supported_drift],"label","js_observed","04_observed_drift","Relative delay: observed-only JS")
    risk_plot(k,"label","05_relative_date_risk","Relative timestamp risk (Wilson 95% CI)",base)
    bar(s[s.multi_event_train>=A.min_support],"station","any_positive_gap_pct","06_station_positive_gap","Products with positive intra-station gap (%)")
    risk_plot(g,"label","07_station_gap_risk","Maximum intra-station gap risk (Wilson 95% CI)",base)
    risk_plot(p,"delay_bin","08_product_max_gap_risk","Product maximum intra-station gap risk",base)
    bar(s[s.supported_drift],"station","js_max_gap_observed","09_station_gap_drift","Intra-station max gap: observed-only JS")
    top=eligible[eligible.valid_time_bins>=2].nlargest(20,"weighted_value_mi")
    if not top.empty:
        pivot=t.pivot(index=["feature","mode"],columns="time_bin",values="fixed_direction_binned_auc")
        ix=pd.MultiIndex.from_frame(top[["feature","mode"]])
        mat=pivot.reindex(ix).reindex(columns=range(1,T+1)).to_numpy()
        cmap=plt.get_cmap("coolwarm").copy(); cmap.set_bad("grey")
        plt.figure(figsize=(12,max(5,.38*len(top)+1.6)))
        plt.imshow(mat,vmin=0,vmax=1,cmap=cmap,aspect="auto")
        plt.xticks(range(T),range(1,T+1)); plt.yticks(range(len(top)),top.label,fontsize=8)
        for y,x in zip(*np.where(np.isfinite(mat))):
            plt.text(x,y,f"{mat[y,x]:.2f}",ha="center",va="center",fontsize=7)
        plt.colorbar(label="Binned ROC-AUC"); plt.title("Fixed-direction relative delay AUC over time")
        finish("10_temporal_auc")
    # Follow the strongest supported bins in each chronological period.
    focus=k[k.supported_for_high_risk].nlargest(8,"rate_pct")
    detail=[]
    index={f:i for i,f in enumerate(F)}
    for row in focus.itertuples():
        m=MODES.index(row.mode); j=index[row.feature]; b=row.delay_bin_id
        for q in range(T):
            v=tr["time_hist"][m,j,q,b]; n=int(v.sum()); d=int(v[1])
            detail.append(dict(feature=row.feature,mode=row.mode,delay_bin=row.delay_bin,
                time_bin=q+1,count=n,defects=d,rate_pct=pct(d,n),supported=n>=A.min_support))
    detail=pd.DataFrame(detail,columns=["feature","mode","delay_bin","time_bin","count","defects","rate_pct","supported"])
    save(detail,"10_high_risk_temporal_review")
    if not detail.empty:
        plt.figure(figsize=(12,6))
        for key,d in detail.groupby(["feature","mode","delay_bin"],sort=False):
            plt.plot(d.time_bin,d.rate_pct.where(d.supported),marker="o",label=" / ".join(key))
        plt.plot([q["time_bin"] for q in time_rows],[q["train_rate_pct"] for q in time_rows],"k--",label="Period baseline")
        plt.xlabel("Chronological bin"); plt.ylabel("Defect rate (%)")
        plt.title("High-risk delay bins over time (supported by count)")
        plt.legend(fontsize=7); finish("11_high_risk_temporal")

def main():
    started=time.perf_counter()
    summary_write({"status":"RUNNING_OR_INCOMPLETE"})
    log("BOSCH DATE ANALYSIS")
    F=schema(TRAIN)
    if not A.train_only and set(schema(TEST))!=set(F): raise ValueError("Train/Test Date schema mismatch")
    stations=sorted({RE.fullmatch(f)[1] for f in F},key=lambda s:tuple(map(int,re.findall(r"\d+",s))))
    lookup={s:i for i,s in enumerate(stations)}
    groups=[[i for i,f in enumerate(F) if RE.fullmatch(f)[1]==s] for s in stations]
    lab_ids,lab_y=label_cache()
    if not 0<int(lab_y.sum())<len(lab_y): raise ValueError("Train requires both classes")
    first_ids,first_values=first_cache(F,lab_ids)
    known=first_values[np.isfinite(first_values)]
    if not len(known): raise ValueError("No valid Date timestamps")
    cuts=np.unique(np.quantile(known,np.linspace(0,1,A.time_bins+1)[1:-1]))
    cuts=cuts[(cuts>known.min())&(cuts<=known.max())]
    tr=scan("train",F,stations,groups,cuts,lab_ids,lab_y,first_ids,first_values)
    te=None if A.train_only else scan("test",F,stations,groups,cuts,lab_ids,lab_y,first_ids,first_values)
    if te is not None and pd.Index(tr["ids"]).isin(te["ids"]).any():
        raise ValueError("Train/Test Id overlap")
    # Validate cache totals against source dimensions and class labels.
    if len(tr["ids"])!=len(lab_ids) or int(tr["totals"][1])!=int(lab_y.sum()):
        raise ValueError("Cached Train counts mismatch")
    r,k,t=feature_tables(F,lookup,tr,te)
    s,g,p=station_tables(stations,tr,te)
    report(F,r,k,t,s,g,p,tr,te,cuts)
    test_first=te["first"][np.isfinite(te["first"])] if te is not None else np.array([])
    existing_refs=[str(q.relative_to(BASE)) for q in [
        BASE/"station_analysis/04_station_duration_statistics.csv",
        BASE/"station_analysis/flow_extra/14_transition_gap_statistics.csv",
        BASE/"station_production_flow/17_transition_gap_summary.csv",
        BASE/"line_analysis/extra_total_duration_statistics.csv"] if q.exists()]
    summary={"status":"DONE","train_rows":int(tr["totals"].sum()),"train_defects":int(tr["totals"][1]),
        "test_rows":int(te["totals"].sum()) if te is not None else None,
        "train_only":A.train_only,"date_features":len(F),"date_stations":len(stations),
        "actual_time_bins":len(cuts)+1,"min_support":A.min_support,"min_defects":A.min_defects,
        "train_no_finite_date":int((~np.isfinite(tr["first"])).sum()),
        "test_no_finite_date":int((~np.isfinite(te["first"])).sum()) if te is not None else None,
        "test_first_before_train_min":int((test_first<known.min()).sum()) if te is not None else None,
        "test_first_after_train_max":int((test_first>known.max()).sum()) if te is not None else None,
        "feature_mode_rows":len(r),"supported_high_risk_bins":int(k.supported_for_high_risk.sum()),
        "csv_count":len(TABLES),"plot_count":len(PLOTS),"tables":TABLES,"plots":PLOTS,
        "existing_flow_tables_not_recomputed":existing_refs,
        "seconds":round(time.perf_counter()-started,2),
        "notes":["Exact chunked counts after rounding delay-bin boundaries to eight decimal places; histogram AUC is binned, not continuous-value AUC.",
                 "Delay thresholds use anonymous Date units, not assumed seconds/hours.",
                 "Missing is separate from zero. Infinite values treated as unavailable.",
                 "Within-station gaps are successive recorded event differences, not proven waiting times.",
                 "Train chronological quantile cuts reused on Test; duplicate cuts may reduce bin count.",
                 "Fixed AUC direction chosen on all Train: descriptive, not out-of-time validation.",
                 "Grey in heatmaps means unsupported or unavailable. Wilson CI descriptive.",
                 "Test has no labels; no model fit or feature selection based on Test.",
                 "Full-route features require a prediction-time availability and leakage audit."]}
    summary_write(summary)
    print(json.dumps(summary,indent=2),flush=True)
    log("DONE: "+str(OUT))

if __name__=="__main__":
    main()
