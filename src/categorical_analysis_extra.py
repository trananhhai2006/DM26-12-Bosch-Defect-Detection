# -*- coding: utf-8 -*-
"""Bosch categorical EDA review. CSV/NPZ only; no Parquet required."""
import argparse
import json
import time
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = argparse.ArgumentParser()
P.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
P.add_argument("--chunksize", type=int, default=8000)
P.add_argument("--max-features", type=int, default=36)
P.add_argument("--min-support", type=int, default=100)
P.add_argument("--min-defects", type=int, default=10)
P.add_argument("--time-bins", type=int, default=10)
P.add_argument("--tables-only", action="store_true")
P.add_argument("--skip-time", action="store_true")
P.add_argument("--refresh-cache", action="store_true")
A = P.parse_args() if __name__ == "__main__" else P.parse_args([])
if min(A.chunksize, A.min_support, A.min_defects, A.time_bins) < 1 or A.max_features < 2:
    P.error("Invalid arguments")
ROOT = A.root.resolve()
RAW = ROOT / "data/raw"
BASE = ROOT / "results/data_understanding"
PRE = BASE / "categorical_analysis/cache"
OUT = BASE / "categorical_analysis_extra"
CACHE = OUT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
NUM, DATE = RAW / "train_numeric.csv", RAW / "train_date.csv"
FOCUS = ["L3_S32_F3854", "L3_S32_F3851"]

def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)

def fp(p):
    s = p.stat()
    return [str(p.resolve()), s.st_size, s.st_mtime_ns]

def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig")

def rate(k, n):
    return 100 * k / n if n else np.nan

def wilson(k, n):
    if not n:
        return np.nan, np.nan
    p, z = k/n, 1.95996398454
    c = (p + z*z/(2*n))/(1+z*z/n)
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return 100*max(0,c-h), 100*min(1,c+h)

def mi(t):
    t = np.asarray(t, float)
    if not t.sum():
        return np.nan
    p = t/t.sum()
    e = p.sum(1)[:,None]*p.sum(0)[None,:]
    ok = p > 0
    return float(np.sum(p[ok]*np.log(p[ok]/e[ok])))

def v(t):
    t = t[t.sum(1)>0][:,t.sum(0)>0]
    if min(t.shape)<2:
        return np.nan
    e = np.outer(t.sum(1),t.sum(0))/float(t.sum())
    return float(np.sqrt(np.sum((t-e)**2/e)/(t.sum()*min(t.shape[0]-1,t.shape[1]-1))))

def js(a,b):
    if not a.sum() or not b.sum():
        return np.nan
    a,b = a/a.sum(),b/b.sum()
    m = (a+b)/2
    return float(sum(np.sum(p[p>0]*np.log(p[p>0]/m[p>0])) for p in (a,b))/2)

def ap(t):
    t = t[t.sum(1)>0]
    if not len(t) or not t[:,1].sum() or not t[:,0].sum():
        return np.nan
    r = t[:,1]/t.sum(1)
    order = np.argsort(-r,kind="stable")
    t,r = t[order],r[order]
    end = np.r_[np.flatnonzero(r[:-1]!=r[1:]),len(r)-1]
    tp,n = t[:,1].cumsum()[end], t.sum(1).cumsum()[end]
    return float(np.sum(np.diff(np.r_[0,tp])/tp[-1]*tp/n))

def finish_plot(name):
    plt.tight_layout()
    plt.savefig(OUT/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close()

def bar(df, label, col, name, title):
    t = df.dropna(subset=[col]).nlargest(20,col).iloc[::-1]
    if t.empty:
        return
    plt.figure(figsize=(10,max(4,.33*len(t)+1)))
    plt.barh(t[label],t[col],color="#2878a9")
    plt.xlabel(col); plt.title(title); plt.grid(axis="x",alpha=.2)
    finish_plot(name)

def read_counts(split):
    path = RAW / (split+"_categorical.csv")
    cp,mp = PRE/(split+"_category_counts.csv"), PRE/(split+"_metadata.json")
    if not cp.exists() or not mp.exists():
        raise FileNotFoundError("Run categorical_analysis.py with CSV cache first: "+str(cp))
    m = json.loads(mp.read_text(encoding="utf-8"))
    sig = m["signature"]
    if sig["source"] != fp(path) or (split=="train" and sig["labels"]!=fp(NUM)):
        raise RuntimeError("Stale categorical cache: "+split)
    t = pd.read_csv(cp, dtype={"feature":str,"category":str,"count0":"int64","count1":"int64"},
                    keep_default_na=False)
    if (t[["count0","count1"]]<0).any().any() or t.duplicated(["feature","category"]).any():
        raise ValueError("Invalid cache counts")
    if (not set(t.feature)<=set(sig["features"]) or (t.category=="").any()
        or (t[["count0","count1"]].sum(axis=1)==0).any()
        or (split=="test" and (t.count1!=0).any())):
        raise ValueError("Invalid cache categories")
    return t,m

def load_npz(path, sig):
    if path.exists() and not A.refresh_cache:
        with np.load(path,allow_pickle=False) as z:
            if json.loads(str(z["signature"].item())) == sig:
                log("Reusing "+path.name)
                return {k:z[k] for k in z.files if k!="signature"}
    return None

def save_npz(path,sig,**arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,signature=json.dumps(sig,sort_keys=True),**arrays)
    tmp.replace(path)

def tables(tr,te,mt,ms):
    F = mt["signature"]["features"]
    if set(F)!=set(ms["signature"]["features"]):
        raise ValueError("Train/Test feature mismatch")
    n,d,nt = mt["rows"],mt["defects"],ms["rows"]
    tg = {f:g.set_index("category") for f,g in tr.groupby("feature")}
    sg = {f:g.set_index("category") for f,g in te.groupby("feature")}
    empty = pd.DataFrame(columns=["count0","count1"],dtype="int64")
    stats,risks,groups,vocab,margins = [],[],defaultdict(list),{},{}
    for f in F:
        a,b = tg.get(f,empty),sg.get(f,empty)
        keys = sorted(set(a.index)|set(b.index))
        vocab[f] = keys
        t = a[["count0","count1"]].reindex(keys,fill_value=0).to_numpy(dtype="int64")
        s = b.count0.reindex(keys,fill_value=0).to_numpy(dtype="int64")
        missing = np.array([n-d,d])-t.sum(0)
        mtst = nt-int(s.sum())
        if min(*missing,mtst)<0:
            raise ValueError("Invalid totals: "+f)
        full = np.vstack([missing,t])
        test = np.r_[mtst,s]
        margins[f] = (full,test)
        o,od,ot = int(t.sum()),int(t[:,1].sum()),int(s.sum())
        mv = np.vstack([missing,t.sum(0)])
        allmi,missmi,obsmi = mi(full),mi(mv),mi(t)
        value = o/n*obsmi if o else 0.
        if not np.isclose(allmi,missmi+value,atol=1e-12):
            raise RuntimeError("MI decomposition mismatch: "+f)
        unseen = int(s[t.sum(1)==0].sum())
        stats.append(dict(feature=f,observed_train=o,observed_test=ot,observed_defects=od,
                          all_mi=allmi,missing_mi=missmi,observed_mi=obsmi,
                          weighted_value_mi=value,ap_gain=ap(full)-ap(mv),
                          js_observed=js(t.sum(1),s),js_all=js(full.sum(1),test),
                          unseen_test_count=unseen,unseen_observed_pct=rate(unseen,ot),
                          unseen_all_pct=rate(unseen,nt)))
        if 0<o<n or np.count_nonzero(t.sum(1))>1:
            # Same marginal class counts are necessary, not sufficient, for a bijection.
            signature = (tuple(missing),tuple(sorted(map(tuple,t[t.sum(1)>0]))))
            groups[signature].append(f)
        for j,k in enumerate(["[MISSING]"]+keys):
            good,bad = map(int,full[j]); size=good+bad
            lo,hi = wilson(bad,size)
            risks.append(dict(feature=f,category=k,is_missing=(j==0),
                              train_count=size,defects=bad,test_count=int(test[j]),
                              defect_rate_pct=rate(bad,size),
                              lift_global=(bad/size)/(d/n) if size else np.nan,
                              ci_low=lo,ci_high=hi,
                              supported=size>=A.min_support and bad>=A.min_defects))
    r,c = pd.DataFrame(stats),pd.DataFrame(risks)
    save(r,"01_conditional_drift_and_mi")
    save(c[c.feature.isin(FOCUS)],"02_S32_category_risk")
    save(r.sort_values("unseen_test_count",ascending=False),"03_unseen_absolute_support")
    candidates = [g for g in groups.values() if len(g)>1]
    save([dict(group=i+1,feature=f,group_size=len(g)) for i,g in enumerate(candidates) for f in g],
         "04_marginal_duplicate_candidates")
    eligible = r[(r.observed_train>=A.min_support)&(r.observed_defects>=A.min_defects)]
    drift = r[(r.observed_train>=A.min_support)&(r.observed_test>=A.min_support)]
    selected = []
    def add(names):
        for f in names:
            if f in vocab and f not in selected and len(selected)<A.max_features:
                selected.append(f)
    add(FOCUS)
    for key,k in [("all_mi",8),("ap_gain",8),("observed_mi",6)]:
        add(eligible.nlargest(k,key).feature)
    add(drift.nlargest(4,"js_observed").feature)
    # Include partners of high-signal candidates before filling remaining slots.
    for f in selected.copy():
        for g in candidates:
            if f in g:
                add(g[:4])
    add(eligible.sort_values("all_mi",ascending=False).feature)
    save(pd.DataFrame({"feature":selected}),"05_selected_features")
    bar(drift,"feature","js_observed","01_conditional_js","Observed-only JS (supported columns)")
    bar(r,"feature","unseen_test_count","02_unseen_count","Unseen Test values: absolute count")
    bar(r,"feature","weighted_value_mi","03_value_mi","MI contributed by observed values")
    focus = c[c.feature.isin(FOCUS)&~c.is_missing&c.supported].copy()
    focus["label"] = focus.feature+" / "+focus.category
    bar(focus,"label","defect_rate_pct","04_S32_risk","S32 supported category risk (%)")
    return r,c,selected,vocab,margins,candidates

def encode(split,F,vocab,margins,meta):
    path = RAW/(split+"_categorical.csv")
    sig = {"version":1,"source":fp(path),"features":F,"vocab":[vocab[f] for f in F]}
    cp = CACHE/(split+"_selected.npz")
    z = load_npz(cp,sig)
    if z is None:
        n = meta["rows"]
        ids = np.empty(n,np.int64)
        x = np.empty((len(F),n),np.int16)
        if any(len(vocab[f])>=32767 for f in F):
            raise ValueError("Too many category codes")
        pos=0
        log("Scanning selected "+split+" categorical columns")
        for i,ch in enumerate(pd.read_csv(path,usecols=["Id",*F],
                dtype={"Id":"int64",**dict.fromkeys(F,str)},keep_default_na=False,
                na_values=[""],chunksize=A.chunksize),1):
            end=pos+len(ch)
            ids[pos:end]=ch.Id
            for j,f in enumerate(F):
                code=pd.Categorical(ch[f],categories=vocab[f]).codes
                if np.any((code<0)&ch[f].notna().to_numpy()):
                    raise ValueError("Unknown cache category: "+f)
                x[j,pos:end]=code.astype(np.int16)+1 # 0 = missing
            pos=end
            if i==1 or i%10==0: log(f"{split}: {pos:,}/{n:,}")
        if pos!=n or fp(path)!=sig["source"]:
            raise RuntimeError("Source or row count changed")
        z={"ids":ids,"x":x}
        save_npz(cp,sig,**z)
    ids,x=z["ids"],z["x"]
    if len(ids)!=meta["rows"] or x.shape!=(len(F),len(ids)) or not pd.Index(ids).is_unique:
        raise ValueError("Invalid encoded cache")
    for j,f in enumerate(F):
        expected=margins[f][0].sum(1) if split=="train" else margins[f][1]
        if not np.array_equal(np.bincount(x[j],minlength=len(expected)),expected):
            raise ValueError("Encoded counts mismatch: "+f)
    return ids,x

def align(ids, source_ids, values):
    index = pd.Index(source_ids)
    ix = index.get_indexer(ids)
    if not index.is_unique or len(index)!=len(ids) or (ix<0).any():
        raise ValueError("Id mismatch")
    return values[ix]

def labels(ids):
    sig={"version":1,"numeric":fp(NUM)}
    p=CACHE/"labels.npz"; z=load_npz(p,sig)
    if z is None:
        log("Reading Id and Response")
        chunks=[]
        for i,ch in enumerate(pd.read_csv(NUM,usecols=["Id","Response"],
                dtype={"Id":"int64","Response":"int8"},chunksize=A.chunksize),1):
            if not ch.Response.isin([0,1]).all(): raise ValueError("Invalid Response")
            chunks.append(ch[["Id","Response"]])
            if i==1 or i%25==0: log(f"Numeric labels: chunk {i}")
        d=pd.concat(chunks,ignore_index=True)
        if fp(NUM)!=sig["numeric"]: raise RuntimeError("Numeric source changed")
        z={"ids":d.Id.to_numpy(),"y":d.Response.to_numpy()}
        save_npz(p,sig,**z)
    return align(ids,z["ids"],z["y"])

def contingency(a,b,ka,kb):
    return np.bincount(a.astype(np.int32)*kb+b,minlength=ka*kb).reshape(ka,kb)

def pair_review(F,vocab,x,xt,y,baseline):
    rows,inter=[],[]
    names=[["[MISSING]"]+vocab[f] for f in F]
    for i,j in combinations(range(len(F)),2):
        a,b=F[i],F[j]; ka,kb=len(names[i]),len(names[j])
        t=contingency(x[i],x[j],ka,kb)
        u=contingency(xt[i],xt[j],ka,kb)
        same_mask=(t[0,1:].sum()+t[1:,0].sum()==0)
        both=t[1:,1:]; joint=t+u
        bijective=lambda m: bool(m.sum()>0 and (m>0).sum(0).max()<=1 and (m>0).sum(1).max()<=1)
        literal=lambda m: all((p==0 and q==0) or (p>0 and q>0 and names[i][p]==names[j][q]) for p,q in zip(*np.where(m>0)))
        test_mask=(u[0,1:].sum()+u[1:,0].sum()==0)
        mask=np.array([[t[0,0],t[0,1:].sum()],[t[1:,0].sum(),both.sum()]])
        rows.append(dict(feature_a=a,feature_b=b,coobserved_train=int(both.sum()),
                         coobserved_test=int(u[1:,1:].sum()),missing_v=v(mask),
                         all_v=v(t),observed_v=v(both),
                         same_missing_train=bool(same_mask),same_missing_test=bool(test_mask),
                         exact_literal_train=literal(t),exact_literal_train_test=literal(joint),
                         bijection_train=bool(same_mask and bijective(both)),
                         bijection_train_test=bool(same_mask and test_mask and bijective(joint[1:,1:]))))
        # Supported joint groups for first 12 selected columns, including missing.
        if j<12:
            bad=contingency(x[i,y==1],x[j,y==1],ka,kb)
            for p,q in zip(*np.where((t>=A.min_support)&(bad>=A.min_defects))):
                size,k=int(t[p,q]),int(bad[p,q])
                if p==q==0: continue
                ra=rate(int(bad[p,:].sum()),int(t[p,:].sum()))
                rb=rate(int(bad[:,q].sum()),int(t[:,q].sum()))
                lo,hi=wilson(k,size)
                inter.append(dict(feature_a=a,category_a=names[i][p],a_missing=p==0,
                    feature_b=b,category_b=names[j][q],b_missing=q==0,
                    train_count=size,defects=k,test_count=int(u[p,q]),rate_pct=rate(k,size),
                    ci_low=lo,ci_high=hi,lift_global=(k/size)/baseline,
                    marginal_a_pct=ra,marginal_b_pct=rb,excess_over_max_marginal_pp=rate(k,size)-max(ra,rb)))
        if j==len(F)-1: log(f"Pair review: {i+1}/{len(F)-1}")
    df=pd.DataFrame(rows,columns=["feature_a","feature_b","coobserved_train","coobserved_test",
        "missing_v","all_v","observed_v","same_missing_train","same_missing_test",
        "exact_literal_train","exact_literal_train_test","bijection_train","bijection_train_test"])
    save(df,"06_pairwise_association")
    if not df.empty:
        save(df[df.exact_literal_train|df.bijection_train|df.same_missing_train],"07_confirmed_equivalence")
        for col,title,nm in [("missing_v","Missing-pattern association","05_missing_v"),
                             ("observed_v","Observed-only Cramer's V","06_observed_v")]:
            mat=pd.DataFrame(np.nan,index=F,columns=F)
            for row in df.itertuples():
                mat.loc[row.feature_a,row.feature_b]=mat.loc[row.feature_b,row.feature_a]=getattr(row,col)
            cmap=plt.get_cmap("viridis").copy(); cmap.set_bad("grey")
            plt.figure(figsize=(12,10)); plt.imshow(mat,vmin=0,vmax=1,cmap=cmap)
            plt.xticks(range(len(F)),F,rotation=90,fontsize=6)
            plt.yticks(range(len(F)),F,fontsize=6); plt.colorbar(); plt.title(title)
            finish_plot(nm)
    ir=pd.DataFrame(inter,columns=["feature_a","category_a","a_missing","feature_b","category_b","b_missing",
                    "train_count","defects","test_count","rate_pct","ci_low","ci_high","lift_global",
                    "marginal_a_pct","marginal_b_pct","excess_over_max_marginal_pp"])
    save(ir.sort_values("rate_pct",ascending=False),"08_category_interactions")
    ir["label"]=ir.feature_a+"/"+ir.category_a+" & "+ir.feature_b+"/"+ir.category_b
    bar(ir,"label","rate_pct","07_joint_risk","Supported joint risk (descriptive)")
    return df,ir

def first_date(ids):
    sig={"version":1,"date":fp(DATE)}
    p=CACHE/"train_first_date.npz"; z=load_npz(p,sig)
    if z is None:
        cols=[c for c in pd.read_csv(DATE,nrows=0).columns if c.startswith("L") and "_D" in c]
        if not cols: raise ValueError("No Date attributes")
        all_ids,starts=[],[]
        log("Scanning Train Date once to find earliest recorded timestamp")
        for i,ch in enumerate(pd.read_csv(DATE,usecols=["Id",*cols],chunksize=A.chunksize,
                dtype={"Id":"int64",**dict.fromkeys(cols,"float64")}),1):
            all_ids.append(ch.Id.to_numpy(copy=True))
            starts.append(ch[cols].min(axis=1,skipna=True).to_numpy())
            if i==1 or i%10==0: log(f"Date: chunk {i}")
        if fp(DATE)!=sig["date"]: raise RuntimeError("Date source changed")
        z={"ids":np.concatenate(all_ids),"start":np.concatenate(starts)}
        save_npz(p,sig,**z)
    return align(ids,z["ids"],z["start"])

def temporal(F,vocab,x,y,start):
    ok=np.isfinite(start)
    if not ok.any():
        log("No finite Date values; temporal review unavailable")
        return 0
    cuts=np.unique(np.quantile(start[ok],np.linspace(0,1,A.time_bins+1)[1:-1]))
    cuts=cuts[(cuts>start[ok].min())&(cuts<=start[ok].max())]
    bins=np.full(len(y),-1,np.int16)
    bins[ok]=np.searchsorted(cuts,start[ok],side="right")
    rows,base=[],[]
    for b in np.unique(bins[ok]):
        mask=bins==b; n=int(mask.sum()); d=int(y[mask].sum())
        base.append(dict(time_bin=int(b)+1,rows=n,defects=d,rate_pct=rate(d,n),
                         first_min=float(start[mask].min()),first_max=float(start[mask].max())))
        for j,f in enumerate(F):
            k=len(vocab[f])+1
            counts=np.bincount(x[j,mask],minlength=k)
            bad=np.bincount(x[j,mask&(y==1)],minlength=k)
            for c,cat in enumerate(["[MISSING]"]+vocab[f]):
                size,defects=int(counts[c]),int(bad[c])
                lo,hi=wilson(defects,size)
                supported=size>=A.min_support and defects>=A.min_defects
                rows.append(dict(feature=f,category=cat,is_missing=c==0,time_bin=int(b)+1,
                    count=size,defects=defects,rate_pct=rate(defects,size),coverage_pct=rate(size,n),
                    lift_time=(defects/size)/(d/n) if size and d else np.nan,
                    ci_low=lo,ci_high=hi,supported=supported))
    data=pd.DataFrame(rows); save(data,"09_temporal_category_risk"); save(base,"10_time_baseline")
    save([dict(rows=int((~ok).sum()),defects=int(y[~ok].sum()))],"11_missing_time")
    for f in FOCUS:
        t=data[(data.feature==f)&~data.is_missing&data.supported]
        if t.empty: continue
        plt.figure(figsize=(10,5))
        for cat in t.category.unique():
            g=data[(data.feature==f)&~data.is_missing&(data.category==cat)].copy()
            plt.plot(g.time_bin,g.rate_pct.where(g.supported),marker="o",label=cat)
        plt.plot([b["time_bin"] for b in base],[b["rate_pct"] for b in base],
                 "k--",label="Time-bin baseline")
        plt.xlabel("Chronological bin"); plt.ylabel("Defect rate (%)")
        plt.title(f+" : supported category risks"); plt.legend()
        finish_plot("08_time_"+f)
    return len(base)

def main():
    start=time.perf_counter()
    log("BOSCH CATEGORICAL EXTRA")
    (OUT/"00_summary.json").write_text(json.dumps({"status":"RUNNING_OR_INCOMPLETE"}),encoding="utf-8")
    tr,mt=read_counts("train"); te,ms=read_counts("test")
    r,c,F,vocab,margins,groups=tables(tr,te,mt,ms)
    summary={"train_rows":mt["rows"],"train_defects":mt["defects"],
             "test_rows":ms["rows"],"features_total":len(r),"selected_features":F,
             "marginal_candidate_groups":len(groups),"tables_only":A.tables_only,
             "min_support":A.min_support,"min_defects":A.min_defects,
             "pair_review_completed":False,"temporal_review_completed":False}
    if not A.tables_only and F:
        ids,x=encode("train",F,vocab,margins,mt)
        _,xt=encode("test",F,vocab,margins,ms)
        y=labels(ids)
        if int(y.sum())!=mt["defects"]: raise ValueError("Defect totals mismatch")
        for j,f in enumerate(F):
            if not np.array_equal(np.bincount(x[j,y==1],minlength=len(vocab[f])+1),margins[f][0][:,1]):
                raise ValueError("Label/category mismatch: "+f)
        p,ir=pair_review(F,vocab,x,xt,y,mt["defects"]/mt["rows"])
        summary.update(pair_review_completed=True,pairs=len(p),supported_joint_groups=len(ir))
        if len(p):
            summary["literal_pairs_train_test"]=int(p.exact_literal_train_test.sum())
            summary["bijection_pairs_train_test"]=int(p.bijection_train_test.sum())
        if not A.skip_time:
            nb=temporal(F,vocab,x,y,first_date(ids))
            summary.update(temporal_review_completed=bool(nb),actual_time_bins=nb)
    summary["status"]="DONE"
    summary["seconds"]=round(time.perf_counter()-start,2)
    summary["notes"]=["Descriptive EDA, not model validation or causal evidence.",
        "Pair review is limited to selected columns; marginal groups alone are not duplicates.",
        "Conditional JS excludes missing; use observed support and absolute counts.",
        "Temporal bins use earliest recorded Date; no actual calendar conversion.",
        "Wilson intervals are descriptive; support thresholds and selection are exploratory.",
        "Test has no labels. No automatic feature removal."]
    (OUT/"00_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    log("DONE: "+str(OUT))

def conditional_levels(name, literals, table):
    """Cohort-specific literal support, deviations, drift and rare-level risk."""
    fit = table[[0, 1, 2, 3, 5]].sum(axis=0)
    val = table[4]
    for j, token in enumerate(literals, 1):
        total = int(fit[:, j, 0].sum())
        row = dict(feature=name, literal="T"+str(int(token)), fit_count=total,
                   rare=0 < total < 100, exclusive=total > 0 and fit[:, j, 0].min() == 0,
                   outside_only=total > 0 and fit[0, j, 0] == 0)
        for s, subset in (("fit", fit), ("val", val)):
            for g, cells in (("all", subset.sum(axis=0)), ("outside", subset[1]), ("observed", subset[0])):
                n, p = cells[j, :2]
                key = s+"_"+g
                row[key+"_n"], row[key+"_bad"] = n, p
                row[key+"_rate"] = p/n if n else np.nan
                row[key+"_share"] = n/cells[:, 0].sum()
            row[s+"_outside_fn_v4"] = subset[1, j, 3]
        for w in range(4):
            n, p = table[w, :, j, :2].sum(axis=0)
            row[f"w{w}_n"], row[f"w{w}_bad"] = n, p
        row["val_outside_low"], row["val_outside_high"] = wilson(row["val_outside_bad"], row["val_outside_n"])
        yield row


def route_literals():
    """Observed literal by line combination, without forming a dense product matrix."""
    import data_understanding as du
    rows, train, review = du.review_context()
    paths = pd.read_parquet(du.EDA / "station_production_flow/active_routes.parquet",
                            columns=["Id","lines"])
    if not np.array_equal(paths.Id, rows.Id):
        raise ValueError("Invalid line keys")
    lines = paths.lines.to_numpy().astype(np.int32)
    result = []
    for col, pairs in du.sparse_columns("categorical", rows, train).items():
        idx = pairs[:, 0]
        if not len(idx):
            continue
        literals, code = np.unique(pairs[:, 1], return_inverse=True)
        tick = lines[idx]+16*code
        t = review.table(idx, tick.astype(np.int32)+1, 16*len(literals)+1)[:, :, 1:]
        early = t[[0, 1, 2, 3, 5]].sum(axis=0)
        later = t[4]
        for key in np.flatnonzero(t[:, :, :, 0].sum(axis=(0,1))):
            f, v = early[:, key], later[:, key]
            result.append(dict(feature=col, literal="T"+str(literals[key//16]), lines=int(key%16),
                               fit_n=f[:, 0].sum(), fit_bad=f[:, 1].sum(),
                               val_n=v[:, 0].sum(), val_bad=v[:, 1].sum(),
                               val_outside_n=v[1, 0], val_outside_bad=v[1, 1], fn_v4=v[1, 3]))
    df = pd.DataFrame(result)
    df.to_parquet(OUT / "route_literals.parquet", index=False)
    print(len(df), "literal/line combinations")


if __name__=="__main__":
    main()
