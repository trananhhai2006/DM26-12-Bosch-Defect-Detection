# -*- coding: utf-8 -*-
"""Bosch focused data-leakage audit (CSV/NPZ, no Parquet).

Run after cross_modality_analysis.py, which must be beside this script.
The audit detects suspicious proxies, temporal overlap and encoding mistakes.
Anonymized column names cannot establish when the label was actually known.
The 17 focus features were chosen in previous full-Train EDA: all comparisons
are exploratory, not an independent final test or a production acceptance test.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

try:
    import cross_modality_analysis as cm
except ImportError as e:
    raise SystemExit("Place cross_modality_analysis.py in the same src folder first.") from e

S32 = "L3_S32"
F3854 = "L3_S32_F3854"
HORIZONS = [0, .01, .05, .1, .5, 1, 5, 10, 50, 100, 500]


def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)


def csv(out, name, rows):
    df = pd.DataFrame(rows)
    path = out / (name + ".csv")
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)
    return df


def valid_partition(y, mask, label):
    if np.unique(y[mask]).size != 2:
        raise ValueError(f"{label} must contain both Response classes.")


def finite_pct(x):
    return 100 * np.isfinite(x).mean()


def pct(k, n):
    return 100 * k/n if n else np.nan


def load_inputs(args):
    root = args.root
    raw = root / "data/raw"
    base = root / "results/data_understanding"
    cache = base / "cross_modality_analysis/cache"
    summary = base / "cross_modality_analysis/00_summary.json"
    if not summary.exists():
        raise FileNotFoundError("Run python -u src/cross_modality_analysis.py first.")
    s = json.loads(summary.read_text(encoding="utf-8"))
    if s.get("status") != "DONE":
        raise RuntimeError("Cross-Modality must finish before this audit.")
    nf, cf = s["numeric_features"], s["categorical_features"]
    if not nf or not cf or F3854 not in cf or cm.REL32 not in s["date_features"]:
        raise ValueError("Expected S32 focus features absent in prior summary.")
    paths = {f"{split}_{kind}": raw/f"{split}_{kind}.csv"
             for split in ["train", "test"] for kind in ["numeric", "categorical", "date"]}
    # These helpers verify source fingerprints and reuse caches if valid.
    # A missing/stale selected cache is rebuilt from the selected CSV columns only.
    n = cm.read_numeric(paths["train_numeric"], nf, True, cache/"train_numeric.npz", args)
    test = cm.read_numeric(paths["test_numeric"], nf, False, cache/"test_numeric.npz", args)
    ci, c, vocab = cm.read_cat(paths["train_categorical"],cf,
        base/"categorical_analysis_extra/cache/train_selected.npz",
        cache/"train_categorical.npz",args)
    agg = base/"date_analysis/cache/train_date_aggregates.npz"
    d, station_cols = cm.read_date(paths["train_date"],agg,paths["train_numeric"],
                                  True,cache/"train_date.npz",args)
    ids, y = n["ids"], n["y"].astype(np.int8)
    first_ids, first = cm.load_first(paths["train_date"],agg,paths["train_numeric"],True)
    with np.load(agg, allow_pickle=False) as z:
        last = cm.align(ids, z["ids"], z["last"])
        if "observed_count" in z:
            event_count = cm.align(ids,z["ids"],z["observed_count"])
        else:
            event_count = None
    first=cm.align(ids,first_ids,first)
    if len(ids)!=len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid numeric labels.")
    if np.any(np.isfinite(first)!=np.isfinite(last)) or np.any(last<first):
        raise ValueError("Date bounds inconsistent.")
    if pd.Index(ids).isin(test["ids"]).any():
        raise ValueError("Train/Test Id overlap detected. Stop and inspect datasets.")
    if s["train_rows"]!=len(ids) or s["train_defects"]!=int(y.sum()) or s["test_rows"]!=len(test["ids"]):
        raise RuntimeError("Cross-Modality summary and current data disagree. Rerun it.")
    obj = dict(ids=ids,y=y,first=first,last=last,n=n["x"],
               c=cm.align(ids,ci,c),vocab=vocab,d=cm.align(ids,d["ids"],d["x"]),
               presence=cm.align(ids,d["ids"],d["presence"]),event_count=event_count,
               nf=nf,cf=cf,df=cm.DATES,station_cols=station_cols,test_ids=test["ids"])
    if not np.array_equal(np.isfinite(obj["d"][:,0]),obj["presence"][:,1]) and station_cols[S32]==1:
        raise ValueError("S32 Date presence and D3852 relative timestamp disagree.")
    return obj


def describe_split(name, tr, va, x, cutoff=None, removed=None):
    y, first,last=x["y"],x["first"],x["last"]
    removed=np.zeros(len(y),bool) if removed is None else removed
    # This boundary-crossing diagnostic is specific to temporal splits.
    crossing=tr & (last>=cutoff) if cutoff is not None else np.zeros(len(y),bool)
    return dict(protocol=name,train_rows=int(tr.sum()),validation_rows=int(va.sum()),
        train_defects=int(y[tr].sum()),validation_defects=int(y[va].sum()),
        train_rate_pct=100*float(y[tr].mean()),validation_rate_pct=100*float(y[va].mean()),
        cutoff=cutoff,train_first_max=float(first[tr].max()),
        train_last_max=float(last[tr].max()),validation_first_min=float(first[va].min()),
        train_crossing_cutoff=int(crossing.sum()),train_removed_crossing=int(removed.sum()),
        train_removed_defects=int(y[removed].sum()),
        train_validation_id_overlap=int((tr&va).sum()))


def split_data(x,args):
    first,last,y=x["first"],x["last"],x["y"]
    eligible=np.isfinite(first)&np.isfinite(last)
    cutoff=float(np.quantile(first[eligible],args.early_fraction))
    early=eligible&(first<cutoff)
    late=eligible&(first>=cutoff)
    cross=early&(last>=cutoff)
    purged=early&~cross
    for m,n in [(early,"Early"),(late,"Late"),(purged,"Purged Early")]:
        valid_partition(y,m,n)
    # Same dated population and same validation size, but not the same validation rows.
    rr,rv=train_test_split(np.flatnonzero(eligible),test_size=int(late.sum()),
                            random_state=args.seed,stratify=y[eligible])
    rtrain=np.zeros(len(y),bool); rvalid=rtrain.copy()
    rtrain[rr]=True;rvalid[rv]=True
    valid_partition(y,rtrain,"Random train");valid_partition(y,rvalid,"Random validation")
    splits=[("random",rtrain,rvalid),("temporal",early,late),("temporal_purged",purged,late)]
    rows=[describe_split("random",rtrain,rvalid,x),
          describe_split("temporal",early,late,x,cutoff),
          describe_split("temporal_purged",purged,late,x,cutoff,cross)]
    return splits,rows,cutoff,eligible,cross


def features(x):
    values={}; kinds={}
    for typ,key,cols in [("numeric","n",x["nf"]),("categorical","c",x["cf"]),
                          ("date","d",x["df"])]:
        for j,f in enumerate(cols):
            values[f]=x[key][:,j]
            kinds[f]=typ
    return values,kinds


def metrics(y,s,ids,budget):
    if np.unique(y).size!=2:
        raise ValueError("Metrics require both response classes")
    k=max(1,int(np.ceil(budget*len(y))))
    # Deterministic tie-break by Id; only used for the inspection-budget metric.
    top=np.lexsort((ids,-s))[:k]
    tp=int(y[top].sum())
    ap=float(average_precision_score(y,s))
    baseline=float(y.mean())
    return dict(ap=ap,roc_auc=float(roc_auc_score(y,s)),baseline=baseline,
        ap_lift=ap/baseline,inspection_rows=k,detected_defects=tp,
        precision_at_budget=tp/k,recall_at_budget=tp/int(y.sum()),
        f1_at_budget=2*tp/(k+int(y.sum())))


def group_metrics(code,k,y,tr,va,alpha):
    d=cm.cont(code[tr],y[tr],k); v=cm.cont(code[va],y[va],k)
    prior=float(y[tr].mean())
    score=(d[:,1]+alpha*prior)/(d.sum(1)+alpha)
    ea,eu=cm.grouped_scores(d,score); la,lu=cm.grouped_scores(v,score)
    return d,v,score,ea,eu,la,lu


def encode_feature(f,a,kind,x,tr,args):
    if kind=="categorical":
        v=x["vocab"][x["cf"].index(f)]
        code,_,names,cuts=cm.cat_encoding(a,a,v,v,tr,args.min_cat_count,args.max_cat_levels)
    else:
        code,_,names,cuts=cm.num_encoding(a,a,tr,kind=="date",args.num_bins)
    return code,names


def feature_audit(x,tr,va,args):
    y=x["y"]; vals,kinds=features(x)
    vals.update({"Id":x["ids"],"product_first":x["first"],
                 "product_last":x["last"],"product_total_span":x["last"]-x["first"]})
    kinds.update({f:"control" for f in ["Id","product_first","product_last","product_total_span"]})
    rows,groups=[],[]
    for f,a in vals.items():
        typ=kinds[f]
        obs=a>0 if typ=="categorical" else np.isfinite(a)
        code,names=encode_feature(f,a,typ,x,tr,args)
        d,v,s,ea,eu,la,lu=group_metrics(code,len(names),y,tr,va,args.alpha)
        _,_,_,_,_,ma,mu=group_metrics(obs.astype(np.int32),2,y,tr,va,args.alpha)
        rows.append(dict(feature=f,modality=typ,early_ap=ea,late_ap=la,early_auc=eu,late_auc=lu,
                         late_missing_only_ap=ma,late_missing_only_auc=mu,late_ap_gain_over_missing=la-ma,
                         late_ap_lift=la/float(y[va].mean()),early_observed=int((obs&tr).sum()),
                         late_observed=int((obs&va).sum()),early_observed_defects=int(y[obs&tr].sum()),
                         late_observed_defects=int(y[obs&va].sum()),
                         early_missing_rate_pct=pct(y[tr&~obs].sum(),(tr&~obs).sum()),
                         late_missing_rate_pct=pct(y[va&~obs].sum(),(va&~obs).sum()),
                         early_observed_rate_pct=pct(y[tr&obs].sum(),(tr&obs).sum()),
                         late_observed_rate_pct=pct(y[va&obs].sum(),(va&obs).sum()),
                         interpretation="Exploratory target association, not confirmed leakage"))
        for j,(n,k) in enumerate(zip(d.sum(1),d[:,1])):
            if n<args.min_support or k<args.min_defects:
                continue
            nv,dv=int(v[j].sum()),int(v[j,1]); n,k=int(n),int(k)
            lo,hi=cm.wilson(k,n); lv,hv=cm.wilson(dv,nv)
            groups.append(dict(feature=f,modality=typ,group=names[j],early_count=n,early_defects=k,
                early_rate_pct=pct(k,n),early_ci_low=lo,early_ci_high=hi,
                late_count=nv,late_defects=dv,late_rate_pct=pct(dv,nv),late_ci_low=lv,late_ci_high=hv,
                late_supported=nv>=args.min_support,early_smoothed_score_pct=100*s[j],
                review_flag="HIGH_RISK_PROXY_REVIEW" if k/n>=.5 else "DESCRIPTIVE",
                note="No claim of causal or post-label semantics"))
    fd=pd.DataFrame(rows).sort_values("late_ap",ascending=False)
    gd=pd.DataFrame(groups)
    if not gd.empty:
        gd=gd.sort_values(["early_smoothed_score_pct","early_count"],ascending=False)
    return fd,gd


def te_audit(x,tr,va,args):
    """Audit target encoding on raw categorical IDs: no validation-label fitting."""
    y=x["y"]; ix=np.flatnonzero(tr); jx=np.flatnonzero(va)
    et,lt=y[ix],y[jx]
    folds=min(args.folds,int(np.bincount(et,minlength=2).min()))
    if folds<2:
        raise ValueError("Need >=2 examples of each class for OOF audit")
    skf=StratifiedKFold(n_splits=folds,shuffle=True,random_state=args.seed)
    fold_indices=list(skf.split(np.zeros(len(et),np.int8),et))
    rows=[]
    for j,f in enumerate(x["cf"]):
        a=x["c"][ix,j].astype(np.int32)
        b=x["c"][jx,j].astype(np.int32)
        n=len(x["vocab"][j])+1
        def fit(c,t):
            count=np.bincount(c,minlength=n)
            bad=np.bincount(c,weights=t,minlength=n)
            return (bad+args.alpha*t.mean())/(count+args.alpha)
        fit_all=fit(a,et)
        self_scores=fit_all[a]; late_scores=fit_all[b]
        oof=np.empty(len(et),float)
        for fi,vi in fold_indices:
            oof[vi]=fit(a[fi],et[fi])[a[vi]]
        rows.append(dict(feature=f,in_sample_early_ap=float(average_precision_score(et,self_scores)),
            oof_early_ap=float(average_precision_score(et,oof)),
            late_train_only_ap=float(average_precision_score(lt,late_scores)),
            early_baseline=float(et.mean()),late_baseline=float(lt.mean()),
            early_self_minus_oof_ap=float(average_precision_score(et,self_scores)-average_precision_score(et,oof)),
            oof_protocol="stratified random folds within Early; diagnostic only",
            # OOF cannot self-encode its row, but does not enforce chronology within Early.
            late_unseen_raw_count=int((np.bincount(a,minlength=n)[b]==0).sum()),
            note="Vocabulary IDs only; counts/labels from fitting partition"))
    # Negative control: Id is unique; self-included TE directly encodes each own label.
    # OOF scores use the per-fold prior; late uses the entire early prior.
    prior=float(et.mean())
    self_id=(et+args.alpha*prior)/(1+args.alpha)
    oof_id=np.empty(len(et),float)
    for fi,vi in fold_indices:
        oof_id[vi]=et[fi].mean()
    rows.append(dict(feature="Id (unique-key negative control)",
        in_sample_early_ap=float(average_precision_score(et,self_id)),
        oof_early_ap=float(average_precision_score(et,oof_id)),
        late_train_only_ap=float(lt.mean()),early_baseline=prior,late_baseline=float(lt.mean()),
        early_self_minus_oof_ap=float(average_precision_score(et,self_id)-average_precision_score(et,oof_id)),
        oof_protocol="stratified random folds within Early; diagnostic only",
        late_unseen_raw_count=len(jx),
        note="Self-included unique-key encoding is invalid; no late labels used"))
    return pd.DataFrame(rows)


def horizon_audit(x,args):
    # D3852 is an actual recorded timestamp (relative to first observed Date).
    # Numeric/Categorical values have no confirmed feature-to-event mapping.
    y=x["y"]; first=x["first"]; last=x["last"]; delay=x["d"][:,0]
    dated=np.isfinite(first); observed=np.isfinite(delay)&dated
    span=last-first
    f=x["c"][:,x["cf"].index(F3854)]>0
    n=x["n"][:,x["nf"].index("L3_S32_F3850")] if "L3_S32_F3850" in x["nf"] else np.full(len(y),np.nan)
    rows=[]
    for h in HORIZONS:
        arrived=observed&(delay<=h)
        future=observed&(delay>h)
        finished=dated&(span<=h)
        rows.append(dict(horizon_date_units=h,dated_rows=int(dated.sum()),
            s32_d3852_observed_total=int(observed.sum()),s32_event_observed_by_horizon=int(arrived.sum()),
            s32_event_recorded_after_horizon=int(future.sum()),
            s32_future_share_observed_pct=pct(future.sum(),observed.sum()),
            s32_event_by_horizon_defects=int(y[arrived].sum()),
            s32_event_by_horizon_rate_pct=pct(y[arrived].sum(),arrived.sum()),
            f3854_observed_total=int(f.sum()),
            f3854_observed_with_s32_event_after_horizon=int((f&future).sum()),
            f3854_observed_without_d3852=int((f&~observed).sum()),
            f3850_observed_with_s32_event_after_horizon=int((np.isfinite(n)&future).sum()),
            last_recorded_date_by_horizon_count=int(finished.sum()),
            last_recorded_date_by_horizon_pct=pct(finished.sum(),dated.sum()),
            note="Date units anonymous. N/C counts are proxy warnings only; no verified feature availability. Last observed event is not confirmed completion."))
    return pd.DataFrame(rows)


def matrix_for_split(x,tr,args):
    vals,kinds=features(x)
    names=list(vals)
    X=np.empty((len(x["y"]),len(names)),dtype=np.float32)
    M=np.empty_like(X,dtype=np.uint8)
    cats=[]
    for j,f in enumerate(names):
        a=vals[f]; typ=kinds[f]; cat=typ=="categorical";cats.append(cat)
        if cat:
            c,_=encode_feature(f,a,typ,x,tr,args)
            X[:,j]=c
            M[:,j]=a==0
        else:
            X[:,j]=a
            M[:,j]=~np.isfinite(a)
    return X,M,names,np.array(cats,dtype=bool)


def model_audit(x,splits,args,out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    y,ids=x["y"],x["ids"]
    results=[]
    for protocol,tr,va in splits:
        X,M,names,cats=matrix_for_split(x,tr,args)
        s32=np.array([f.startswith(S32+"_") for f in names])
        dates=np.array([f in x["df"] for f in names])
        scenarios=[
            ("full_focus",X,cats),
            ("without_S32",X[:,~s32],cats[~s32]),
            ("S32_only",X[:,s32],cats[s32]),
            ("missing_only",M,np.zeros(len(names),bool)),
            ("missing_without_S32",M[:,~s32],np.zeros((~s32).sum(),bool)),
            ("without_Date",X[:,~dates],cats[~dates]),
            ("Id_only",ids[:,None].astype(np.float64),np.zeros(1,bool)),
            ("first_Date_only",x["first"][:,None],np.zeros(1,bool)),
        ]
        for scenario,arr,cat in scenarios:
            # Fixed capacity and settings. No tuning, no random internal validation.
            model=HistGradientBoostingClassifier(max_iter=args.max_iter,learning_rate=.08,
                max_leaf_nodes=args.max_leaf_nodes,min_samples_leaf=args.min_samples_leaf,
                categorical_features=cat,early_stopping=False,random_state=args.seed)
            log(f"Fit {protocol} / {scenario} ({arr.shape[1]} features)")
            begin=time.time()
            model.fit(arr[tr],y[tr])
            pred=model.predict_proba(arr[va])[:,1]
            result=metrics(y[va],pred,ids[va],args.budget)
            results.append(dict(protocol=protocol,scenario=scenario,features=int(arr.shape[1]),
                train_rows=int(tr.sum()),validation_rows=int(va.sum()),validation_defects=int(y[va].sum()),
                **result,seconds=round(time.time()-begin,2)))
            del model,pred
        del scenarios,X,M
        # Progress checkpoint; final summary written only after all fits finish.
        csv(out,"05_model_split_ablation",results)
    df=pd.DataFrame(results)
    reference=df[df.scenario=="full_focus"].set_index("protocol")
    df["ap_delta_vs_full"]=df.ap-df.protocol.map(reference.ap)
    df["recall_delta_vs_full"]=df.recall_at_budget-df.protocol.map(reference.recall_at_budget)
    return df


def availability_inventory(x):
    rows=[]
    vals,kinds=features(x)
    for f,kind in kinds.items():
        if kind in ["numeric","categorical"]:
            status="UNVERIFIED_EVENT_MAPPING"
            note="Anonymous feature; station prefix is not a proof of timing. Missing-at-end may reveal later routing or inspection."
        elif f==cm.REL32:
            status="D3852_EVENT_TIME_PROXY"
            note="Relative to earliest observed product Date. Use only if the event is recorded by the prediction cutoff; absence must be as-of, not final missingness."
        elif f==cm.REL24:
            status="REQUIRES_STATION_EVENT_TIMING"
            note="Depends on D1674 and station first recorded event; cannot verify availability at horizon from the relative delay alone."
        else:
            status="FULL_STATION_AGGREGATE"
            note="Computed using all station Date events; not available as-is for earlier prediction."
        rows.append(dict(feature=f,modality=kind,availability_status=status,s32_priority=f.startswith(S32+"_"),
                         action="VERIFY_WITH_PROCESS_METADATA",notes=note))
    rows.extend([dict(feature=f,modality="control",availability_status=status,s32_priority=False,
       action="DO_NOT_AUTO_DEPLOY",notes=note) for f,status,note in [
       ("Id","IDENTIFIER_PROXY","Use as join key; predictive dependency requires investigation."),
       ("product_first","EARLIEST_RECORDED_TIMESTAMP","No physical-production start confirmation. Check as-of availability."),
       ("product_last","FUTURE_FULL_ROUTE_AGGREGATE","Not available before last recorded event."),
       ("product_total_span","FUTURE_FULL_ROUTE_AGGREGATE","Uses last and first recorded events; not available as-is before route completion."),
       ("target_encoding","LABEL_DEPENDENT_TRANSFORM","Fit only on training folds; chronological folds for temporal prediction; validation/test labels never used.")]])
    return rows


def plot_bars(out,name,df,col,title,label,top=16):
    if df.empty or col not in df: return
    d=df.dropna(subset=[col]).nlargest(top,col).iloc[::-1]
    if d.empty:return
    fig,ax=plt.subplots(figsize=(12,max(4,.37*len(d)+1)))
    ax.barh(d[label],d[col],color="#2878a9")
    ax.set_title(title);ax.set_xlabel(col);ax.grid(axis="x",alpha=.2)
    fig.tight_layout();fig.savefig(out/(name+".png"),dpi=150,bbox_inches="tight");plt.close(fig)


def plots(out,split,features_df,te,horizon,models,groups):
    fig,ax=plt.subplots(figsize=(10,5))
    t=np.arange(len(split))
    ax.bar(t-.18,split.train_rate_pct,.36,label="Fit",color="#2878a9")
    ax.bar(t+.18,split.validation_rate_pct,.36,label="Validation",color="#e28a36")
    ax.set_xticks(t,split.protocol);ax.set_ylabel("Defect rate (%)");ax.set_title("Different split protocols; different prevalence")
    ax.legend();fig.tight_layout();fig.savefig(out/"P01_split_prevalence.png",dpi=150);plt.close(fig)
    plot_bars(out,"P02_single_proxy_AP",features_df,"late_ap","Focused features and controls: late AP","feature")
    plot_bars(out,"P03_missing_proxy_AP",features_df,"late_missing_only_ap","Missing flag only: late AP","feature")
    fig,ax=plt.subplots(figsize=(13,5))
    t=np.arange(len(te));w=.24
    for offset,col,label,color in [(-w,"in_sample_early_ap","Early self-included (not valid evaluation)","#c44e52"),
                                  (0,"oof_early_ap","Early random OOF","#2878a9"),
                                  (w,"late_train_only_ap","Late, fit Early only","#e28a36")]:
        ax.bar(t+offset,te[col],w,label=label,color=color)
    ax.set_yscale("log");ax.set_ylabel("AP (log scale)")
    ax.set_xticks(t,te.feature,rotation=25,ha="right")
    ax.set_title("Target encoding audit; unique Id negative control");ax.legend()
    fig.tight_layout();fig.savefig(out/"P04_target_encoding.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    t=np.arange(len(horizon))
    ax.plot(t,horizon.s32_future_share_observed_pct,marker="o",label="Observed S32 D3852 still in future")
    ax.plot(t,horizon.last_recorded_date_by_horizon_pct,marker="s",label="Last recorded Date already reached")
    ax.set_xticks(t,[f"{v:g}" for v in horizon.horizon_date_units]);ax.set_xlabel("Anonymous relative Date units")
    ax.set_ylabel("Share (%)");ax.set_title("Prediction horizon audit (retrospective coverage, not confirmed availability)")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"P05_prediction_horizon.png",dpi=150);plt.close(fig)
    if not models.empty:
        for col,title,name in [("ap","Focused diagnostic models: AP","P06_split_ablation_AP"),
            ("ap_lift","AP / validation baseline","P07_split_ablation_AP_lift"),
            ("recall_at_budget","Defects captured at fixed inspection budget","P08_ablation_recall_at_budget")]:
            tab=models.pivot(index="scenario",columns="protocol",values=col)
            ax=tab.plot.bar(figsize=(12,6),color=["#2878a9","#e28a36","#3a9a71"])
            ax.set_ylabel(col);ax.set_title(title);ax.tick_params(axis="x",rotation=25)
            ax.grid(axis="y",alpha=.2);ax.figure.tight_layout()
            ax.figure.savefig(out/(name+".png"),dpi=150);plt.close(ax.figure)
    if not groups.empty:
        top=groups.head(15).copy()
        top["name"]=top.feature+" / "+top.group
        plot_bars(out,"P09_high_risk_proxy_groups",top,"early_rate_pct","High-risk groups selected on Early Train (descriptive)","name",15)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--chunksize",type=int,default=8000)
    p.add_argument("--early-fraction",type=float,default=.8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--alpha",type=float,default=50.)
    p.add_argument("--num-bins",type=int,default=5)
    p.add_argument("--min-cat-count",type=int,default=20)
    p.add_argument("--max-cat-levels",type=int,default=30)
    p.add_argument("--min-support",type=int,default=100)
    p.add_argument("--min-defects",type=int,default=10)
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--budget",type=float,default=.01)
    p.add_argument("--max-iter",type=int,default=40)
    p.add_argument("--max-leaf-nodes",type=int,default=15)
    p.add_argument("--min-samples-leaf",type=int,default=100)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--refresh-cache",action="store_true")
    p.add_argument("--skip-models",action="store_true",help="Run structural and encoding audits only")
    p.add_argument("--tables-only",action="store_true")
    args=p.parse_args()
    if not 0<args.early_fraction<1 or not 0<args.budget<=1 or args.alpha<=0 or args.folds<2:
        p.error("Invalid fraction, budget, smoothing or folds")
    if min(args.chunksize,args.num_bins,args.min_cat_count,args.max_cat_levels,args.min_support,
           args.min_defects,args.max_iter,args.max_leaf_nodes,args.min_samples_leaf,args.threads)<1:
        p.error("All count arguments must be positive")
    if args.max_cat_levels>30 or args.num_bins>20:
        p.error("Use at most 30 retained categories and 20 numeric bins")
    start=time.time()
    out=args.root/"results/data_understanding/data_leakage_analysis"
    out.mkdir(parents=True,exist_ok=True)
    # Prevent old DONE status or stale PNG/tables misleading a rerun.
    for name in ["00_summary.json","05_model_split_ablation.csv","P06_split_ablation_AP.png",
                 "P07_split_ablation_AP_lift.png","P08_ablation_recall_at_budget.png"]:
        (out/name).unlink(missing_ok=True)
    if args.tables_only:
        for name in ["P01_split_prevalence.png","P02_single_proxy_AP.png","P03_missing_proxy_AP.png",
                     "P04_target_encoding.png","P05_prediction_horizon.png","P09_high_risk_proxy_groups.png"]:
            (out/name).unlink(missing_ok=True)
    x=load_inputs(args)
    y=x["y"]
    splits,rows,cutoff,eligible,cross=split_data(x,args)
    split_df=csv(out,"01_split_audit",rows)
    _,early,late=splits[1]
    log("Inspecting response proxies and early-to-late risk")
    fa,ga=feature_audit(x,early,late,args)
    csv(out,"02_feature_proxy_audit",fa)
    csv(out,"03_supported_risk_groups",ga)
    te=te_audit(x,early,late,args)
    csv(out,"04_target_encoding_audit",te)
    hz=horizon_audit(x,args)
    csv(out,"06_prediction_horizon",hz)
    csv(out,"07_availability_inventory",availability_inventory(x))
    dated=eligible
    # ID trend and timing association are descriptive; IDs need not encode time.
    rank_id=pd.Series(x["ids"][dated]).rank().to_numpy()
    rank_first=pd.Series(x["first"][dated]).rank().to_numpy()
    spearman=float(np.corrcoef(rank_id,rank_first)[0,1])
    ids_unique=pd.Index(x["ids"]).is_unique and pd.Index(x["test_ids"]).is_unique
    csv(out,"08_id_integrity",[dict(train_ids=len(y),test_ids=len(x["test_ids"]),
        train_test_overlap=0,both_splits_unique=ids_unique,
        train_id_min=int(x["ids"].min()),train_id_max=int(x["ids"].max()),
        test_id_min=int(x["test_ids"].min()),test_id_max=int(x["test_ids"].max()),
        spearman_id_first_date=spearman,undated_rows=int((~eligible).sum()),
        undated_defects=int(y[~eligible].sum()),note="Correlation is not proof of leakage")])
    model_df=pd.DataFrame()
    if not args.skip_models:
        with threadpool_limits(limits=args.threads):
            model_df=model_audit(x,splits,args,out)
        csv(out,"05_model_split_ablation",model_df)
    if not args.tables_only:
        plots(out,split_df,fa,te,hz,model_df,ga)
    subset_summary=[]
    if not model_df.empty:
        shortlist=model_df[model_df.scenario.isin(["full_focus","without_S32","S32_only","missing_only"])]
        for r in shortlist.itertuples():
            subset_summary.append(dict(protocol=r.protocol,scenario=r.scenario,ap=r.ap,ap_lift=r.ap_lift,
                recall_at_budget=r.recall_at_budget,precision_at_budget=r.precision_at_budget,
                detected_defects=r.detected_defects,inspection_rows=r.inspection_rows))
    summary=dict(status="DONE",train_rows=len(y),train_defects=int(y.sum()),test_rows=len(x["test_ids"]),
        focus_features=len(x["nf"])+len(x["cf"])+len(x["df"]),
        undated_rows=int((~eligible).sum()),undated_defects=int(y[~eligible].sum()),
        cutoff=cutoff,early_rows=int(early.sum()),late_rows=int(late.sum()),
        late_defects=int(y[late].sum()),late_baseline_pct=100*float(y[late].mean()),
        early_products_crossing_cutoff=int(cross.sum()),crossing_defects=int(y[cross].sum()),
        purged_early_rows=int(splits[2][1].sum()),train_test_id_overlap=0,
        id_first_date_spearman=spearman if np.isfinite(spearman) else None,
        supported_proxy_groups=len(ga),model_runs=len(model_df),inspection_budget=args.budget,
        models_skipped=args.skip_models,tables_only=args.tables_only,
        model_parameters=dict(max_iter=args.max_iter,max_leaf_nodes=args.max_leaf_nodes,min_samples_leaf=args.min_samples_leaf,learning_rate=.08,early_stopping=False,seed=args.seed),
        model_comparison=subset_summary,seconds=round(time.time()-start,2),
        confirmed_leakage_from_bosch_semantics="NOT_DETERMINED",
        notes=[
            "Focused 17-feature audit, not exhaustive review of all raw columns or existing model code.",
            "Focus selected using prior full-Train EDA; late result is exploratory and not independent final validation.",
            "Random and temporal validation cohorts differ; AP comparisons account for prevalence using AP lift, but cannot prove leakage.",
            "Purging uses last recorded Date < cutoff as a proxy; actual label availability is unknown.",
            "All model encodings fit their training partition; no official Test labels used. Model fits are fixed diagnostic baselines, not tuned models.",
            "Target encoding self-included score is intentionally invalid diagnostic; random OOF is not a causal/chronological encoder.",
            "Horizon tables use observed D3852 timing only; Numeric/Categorical availability and final missing flags need process metadata.",
            "High target association or ablation loss is not proof of target leakage. No features removed automatically.",
            "Prediction time must be declared before production feature construction. Inspection budget uses ceil and Id tie-break.",
        ])
    tmp=out/"00_summary.tmp.json"
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(out/"00_summary.json")
    log(f"DONE: {out} ({summary['seconds']} s)")

def saved_misses(rows, output=None):
    """Validation only. Reconstruct the historical global budget before subsetting."""
    import data_understanding as du
    import categorical_encoding as ce
    v = rows[rows.part == 1]
    source = du.ROOT / "results/modeling"
    models = [("v3", "baseline_lightgbm/04", "lightgbm_w5"),
              ("v4", "v4_modeling/05", "stacking"),
              ("v5_catboost", "v5_modeling/07", "catboost"),
              ("v5_gated", "v5_modeling/07", "stacking_gated_v4"),
              ("v5_frozen", "v5_modeling/07", ce.js(source / "v5_modeling/08_frozen_model.json")["winner"])]
    summary, missed = [], []
    tie = np.random.default_rng(42).permutation(len(v))
    bad = v.Response.to_numpy() == 1
    for name, prefix, col in models:
        p = pd.read_parquet(source / (prefix+"_validation_predictions.parquet"),
                            columns=["Id", "Response", col])
        ce.need(p.Id.is_unique and np.array_equal(v.Id, p.Id) and np.array_equal(v.Response, p.Response)
                and np.isfinite(p[col]).all(), "Prediction mismatch " + name)
        score = p[col].to_numpy()
        if name == "v4":
            reference = score.copy()
        if name == "v5_frozen":
            ce.need(np.array_equal(score, reference), "V5 winner no longer repeats V4")
        order = np.lexsort((tie, -score))
        for pct in (.2, 1.):
            top = np.zeros(len(v), bool)
            top[order[:int(np.ceil(len(v)*pct/100))]] = True
            if pct == .2:
                missed.append(~top & bad)
                if name == "v4":
                    inspected = top
            for group, mask in [("all", np.ones(len(v), bool)), ("outside", v.outside.to_numpy()),
                                ("observed", ~v.outside.to_numpy())]:
                summary.append(dict(model=name, score=col, budget=pct, cohort=group, rows=mask.sum(),
                                    defects=bad[mask].sum(), inspected=top[mask].sum(),
                                    tp=(top & bad & mask).sum(), fn=(~top & bad & mask).sum(),
                                    ap=average_precision_score(bad[mask], score[mask]),
                                    median_fn=np.median(score[~top & bad & mask])))
    result = np.zeros((len(rows), 5), np.int8)
    result[rows.part == 1] = np.column_stack([*missed[:3], np.logical_and.reduce(missed[:3]), inspected])
    if output is not None:
        pd.DataFrame(summary).to_parquet(output / "cohort_predictions.parquet", index=False)
        diag = v[["Id", "outside", "start", "end"]].copy()
        diag[["fn_v3", "fn_v4", "fn_v5", "fn_all", "inspected_v4"]] = result[rows.part == 1]
        diag["fn_v5_frozen"] = missed[4]
        diag["fn_v5_gated"] = missed[3]
        diag[bad].to_parquet(output / "missed_profiles.parquet", index=False)
    return result


def review_checks():
    """Self-tests for the non-model review. Called explicitly, never via model_audit."""
    from numba import njit
    import advanced_feature_engineering as af
    import categorical_encoding as ce
    import data_understanding as du
    import feature_selection as fs
    passed = af.numeric_self_tests()
    def check(name, ok):
        ce.need(bool(ok), "Review check failed: "+name)
        passed.append(name)

    times = np.array([1, 2, 2, 3, 4, 5, 6, 6, 9], np.int32)
    sensor = np.array([0, 2, 1, 2, 4, 4, 5, 15, 20.], float)
    history = njit(af._local_history)
    delta = njit(af._sensor_delta)
    nearest = njit(af._nearest)
    x = np.column_stack([sensor, sensor+2, sensor-1]).astype(np.float32)
    def compute(n):
        t = times[:n]
        ix = np.argsort(t)
        b = af.neighbour_bounds(t, True, 10, 3)
        return (history(sensor[:n], ix, t, 5), delta(sensor[:n], ix, t),
                nearest(x[:n], *b, 2, ix, False), af.strict_frequency(np.ones(n, int), t))
    whole, partial = compute(9), compute(8)
    check("dynamic_future_append", all(np.allclose(a[:8], b, equal_nan=True) for a,b in zip(whole,partial)))
    check("history_tie_exclusion", whole[0][6, 0] == whole[0][7, 0] == 1)
    check("past_exact_counts", np.array_equal(whole[3], [0,1,1,3,4,5,6,6,8]))
    check("nearest_excludes_ties", whole[2][1, 0] == 2 and whole[2][2, 0] == 1)
    check("previous_tick_distance", whole[1][3] == 0 and np.isnan(whole[1][0]))
    sparse = np.array([[1,np.nan,np.nan], [1,2,3], [np.nan,2,3]], np.float32)
    res = nearest(sparse, *af.neighbour_bounds(np.ones(3,int), False), 2, np.arange(3), False)
    check("no_false_similarity_on_missing", np.isnan(res[0]).all() and res[1, 1] == 2 and res[1, 0] == 0)
    order, lo, hi = af.earlier_same_start(np.array([1,1,1,0]), np.array([4,4,2,1]))
    check("same_start_no_same_end", all(list(order[lo[k]:hi[k]]) == [2] for k in [0,1]))
    ties = np.array([0, 1, 1, 2, 2, 2])
    label = np.array([0, 0, 1, 1, 0, 0])
    risk = np.array([.2, .8, .8])
    ap = fs.weighted_bin_ap(np.bincount(ties), np.bincount(ties[label == 1]), risk)[0]
    check("ap_matches_sklearn_ties", np.isclose(ap, average_precision_score(label, risk[ties])))
    enc = ce.encoding_retention(np.array([-1,1,2,4]), np.array([5,5,0,0]), np.ones(4, int), None)
    check("category_frequency_and_unseen_loss", enc["val_unseen"] == 2 and
          enc["frequency_loss"] > enc["ordinal_loss"] > 0)
    block = np.frombuffer(b"1,T-2147482816,,T0\n", np.uint8)
    pairs = np.zeros((2,2), np.int32)
    njit(du._sparse_block)(block,0,np.array([1]),np.array([0],np.int32),np.array([0],np.int8),1,1,
        np.array([0,1,1,2]),np.array([0,1,1]),pairs,np.zeros(1,np.uint64),np.zeros(1,np.uint64),np.zeros(1,np.int16))
    check("literal_zero_and_negative", pairs[:,1].tolist() == [-2147482816,0])
    rows, train, rev = du.review_context()
    check("split_cohort", rev.fit.sum() == 690157 and rows.Response[rev.fit].sum() == 5091
          and (~rev.fit).sum() == 234178 and rows.Response[~rev.fit].sum() == 712
          and rows.Response[~rev.fit & rev.outside].sum() == 561)
    check("budget_reconciliation", rev.outcome[:, 1:6].sum(axis=0).tolist() == [582,583,585,579,469])
    check("warmup_purge", rows.end[rev.window==0].max() < rows.start[rev.window==1].min())
    idx = np.array([0, 1, 2, 5, 100, 1000], np.int32)
    code = np.array([2,1,2,1,2,1], np.int32)
    anchor = cm._anchor(rev, (idx[1:], code[1:], 3))
    actual = cm._sparse_pair(rev, (idx, code, 3), anchor)
    dense = np.zeros(len(rows), np.int32)
    dense[idx] = code
    expected = rev.table(rev.all_rows, dense*3+anchor[0], 9)
    check("joint_sparse_equals_dense_single_pair", np.array_equal(actual, expected))
    for kind in du.WIDTH:
        cols = du.sparse_columns(kind, rows, train)
        sample = pd.read_csv(du.DATA_DIR / f"train_{kind}.csv", nrows=96, usecols=lambda c:c!="Response")
        selected = sample[sample.Id.isin(rows.Id)].set_index("Id")
        sample_ids = pd.Index(rows.Id).get_indexer(selected.index)
        # Check field ordering, sign, scale and missing separately from the fast reader.
        ok = True
        for name, pair in cols.items():
            v = selected[name].dropna()
            pos = sample_ids[selected[name].notna().to_numpy()]
            val = (v.str.slice(1).astype("int64").to_numpy() if kind == "categorical" and len(v)
                   else np.rint(v.to_numpy(dtype=float)*du.SCALE[kind]).astype("int64"))
            actual = pair[:len(pos)]
            ok &= np.array_equal(pos, actual[:, 0]) and np.array_equal(val, actual[:, 1])
            if len(pair) > len(pos):
                ok &= pair[len(pos), 0] not in sample_ids
        check("csv_reference_"+kind, ok)
        del cols, pair
    log(f"Review checks: {len(passed)} PASS")
    return passed


def extended_audit(regression_only=False):
    """Actual split/feature checks and horizon classification for the full review."""
    from scipy.stats import spearmanr
    import advanced_feature_engineering as af
    import categorical_encoding as ce
    import data_understanding as du
    import feature_selection as fs
    checks = review_checks()
    rows, train, rev = du.review_context(save=not regression_only)
    out = du.EDA / "data_leakage_analysis"
    frozen = pd.read_parquet(out / "missed_profiles.parquet")
    ce.need(np.array_equal(frozen.fn_v4, frozen.fn_v5_frozen), "Different frozen false negatives")
    checks.append("frozen_v5_reconciled")
    metrics, shortlist = fs.review_inventory(persist=not regression_only)
    poisoned = metrics.drop(columns=[c for c in metrics if c.startswith(("val_", "fn_", "overlap_"))])
    pd.testing.assert_frame_equal(fs.fit_shortlist(poisoned), shortlist.drop(columns="pilot"))
    checks.append("decisions_without_validation")
    ce.need(not shortlist.loc[shortlist.candidate, "availability"].isin(["RETROSPECTIVE_ONLY","FORBIDDEN"]).any(),
            "Retrospective release")
    checks.append("no_retrospective_candidates")
    ce.need(not shortlist.signal.str.contains(r"Response|^Id$|^v4_(?:te|woe|ftrl)").any(), "Forbidden predictor")
    checks.append("label_and_id_exclusion")
    cols = pd.read_parquet(du.EDA / "eda_final_conclusion/reviewed_fields.parquet")
    ce.need(cols.loc[cols.in_encoder.eq(True), "val_unseen"].sum() == 113, "Encoding drift")
    checks.append("vocabulary_unseen_reconciled")
    duplicate = pd.read_parquet(af.RESEARCH_DIR / "duplicate_audit.parquet")
    conflicts = duplicate[(duplicate.kind == "numeric") & (duplicate.split == "validation")].iloc[0]
    ce.need(conflicts.shared_fit == 0 and conflicts.conflict_pairs == conflicts.smaller_id_bad == 119,
            "Unexpected numeric overlap or Id ordering")
    checks.append("duplicate_and_id_audit")
    if regression_only:
        return checks
    routes = pd.read_parquet(af.RESEARCH_DIR / "active_routes.parquet")
    seen = ((routes.stations.to_numpy() >> 32) & 1).astype(bool)
    cross = pd.DataFrame(dict(validation=~rev.fit, outside=rev.outside, s32_date=seen,
                              defects=rows.Response.astype(int), fn_v4=rev.outcome[:, 2]))
    cross.groupby(["validation","outside","s32_date"]).agg(
        rows=("defects","size"), defects=("defects","sum"), fn_v4=("fn_v4","sum")
    ).reset_index().to_parquet(out / "f3850_station.parquet", index=False)
    rho = spearmanr(rows.Id, rows.start).statistic
    risks = [
        ("Id", "FORBIDDEN", f"rho(Id,start)={rho:.6f}, 119/119 smaller Id in discordant pairs"),
        ("absolute timestamp", "UNVERIFIED", "Calendar drift and unknown label release"),
        ("future or tied completions", "RETROSPECTIVE_ONLY", "Only isolated peer comparisons and group sizes"),
        ("duplicate", "RETROSPECTIVE_ONLY", "No exact numeric overlap from Fit to Validation"),
        ("target", "FORBIDDEN", "Own or peer Response, conflict flags, lead and lag labels"),
        ("encoding", "AS_OF", "Frozen Fit vocabulary for later partitions, unseen and missing distinct"),
        ("selection", "AS_OF", "W0 purged, W1-W3 Fit, identical decisions with Validation columns removed"),
        ("cross-product", "AS_OF", "Prior unlabeled completions only, end strictly before query"),
        ("current sensors", "UNVERIFIED", "No production horizon or QA metadata"),
        ("complete route", "RETROSPECTIVE_ONLY", "Suffix and rework may follow QA decisions")]
    pd.DataFrame(risks, columns=["risk","availability","evidence"]).to_parquet(out / "availability.parquet", index=False)
    pd.DataFrame(dict(check=checks, passed=True)).to_parquet(out / "review_checks.parquet", index=False)
    log(f"{len(checks)} checks PASS")


def cohort_review():
    """Product profiles for diagnosis only. Keep FN masks out of every feature."""
    import data_understanding as du
    import advanced_feature_engineering as af
    import categorical_encoding as ce
    from categorical_analysis import wilson
    rows, train, rev = du.review_context()
    folder = du.EDA / "data_leakage_analysis"
    paths = pd.read_parquet(af.RESEARCH_DIR / "active_routes.parquet")
    dist = pd.read_parquet(af.RESEARCH_DIR / "peer_distances.parquet")
    ce.need(np.array_equal(rows.Id, paths.Id) and np.array_equal(rows.Id, dist.Id), "Misaligned profiles")
    peer = ((dist["plant/same_start/distance"] == 0) |
            (dist["reference12/same_start/distance"] <= .0861)).to_numpy()
    data = {"duration":(rows.end-rows.start).to_numpy()/100, "edges":paths.edges.to_numpy(),
            "stations":np.array([int(v).bit_count() for v in paths.stations], np.int8),
            "new_route":(~paths.route.isin(paths.route[rev.fit])).to_numpy()}
    for kind in du.WIDTH:
        with np.load(du.COLUMNS / f"active_{kind}.npz") as z:
            data[kind] = z["observed"]
    pop = (~rev.fit) & rev.outside
    y = rev.outcome[:, 0].astype(bool)
    groups = {"outside":pop, "outside_good":pop & ~y, "outside_bad":pop & y,
              "fn_v3":pop & rev.outcome[:, 1].astype(bool), "fn_v4":pop & rev.outcome[:, 2].astype(bool),
              "fn_v5":pop & rev.outcome[:, 3].astype(bool), "fn_all":pop & rev.outcome[:, 4].astype(bool),
              "inside_bad":~rev.fit & ~rev.outside & y, "peer":pop & peer, "residual":pop & ~peer}
    context = []
    for label, mask in groups.items():
        rec = dict(group=label, n=mask.sum(), defects=y[mask].sum(), in_peer=peer[mask].sum(),
                   fn_all=rev.outcome[mask, 4].sum(), fn_v4=rev.outcome[mask, 2].sum())
        for key, v in data.items():
            rec[key] = v[mask].mean()
            rec[key+"_median"] = np.median(v[mask])
        context.append(rec)
    pd.DataFrame(context).to_parquet(folder / "outside_profiles.parquet", index=False)
    by_group = []
    def detail(key, present, level):
        for name, cohort in (("fit", rev.fit), ("validation", ~rev.fit), ("outside_fit", rev.fit & rev.outside),
                             ("outside_val", pop), ("residual", pop & ~peer)):
            mask = present & cohort
            n, p = int(mask.sum()), int(y[mask].sum())
            lo, hi = wilson(p, n)
            by_group.append(dict(group=key, level=level, cohort=name, n=n, defects=p,
                                 rate=p/n if n else np.nan, ci_low_pct=lo, ci_high_pct=hi,
                                 fn_v4=rev.outcome[mask, 2].sum() if name not in ("fit","outside_fit") else None,
                                 fn_all=rev.outcome[mask, 4].sum() if name not in ("fit","outside_fit") else None))
    for st in sorted(pd.read_csv(du.PREP / "duplicate_constant_handling/01_feature_policy.csv").station.unique(),
                     key=af.station_key):
        detail(st, (paths.stations.to_numpy() & (1 << af.station_key(st)[1])) != 0, "station")
    for line in range(4):
        detail("L"+str(line), (paths.lines.to_numpy() & (1 << line)) != 0, "line")
    for code in np.unique(paths.lines):
        detail("+".join(f"L{j}" for j in range(4) if code & (1 << j)), paths.lines.to_numpy()==code, "line_set")
    pd.DataFrame(by_group).to_parquet(folder / "cohort_routes.parquet", index=False)



def view_audit(rows,ids,out,final=False):
    """Read-only regression against prior stages and destructive-label probes in RAM."""
    import data_understanding as du
    import feature_selection as fs
    import categorical_encoding as ce
    import v5_modeling as v5
    import hashlib
    import sklearn.metrics as sk
    checks=ce.js(out/("regression.json" if not final else "forward_tests.json"))
    def check(name,status):
        ce.need(bool(status),name)
        checks.append(name)
    win=fs.review_windows(rows)
    oof=pd.read_parquet(out/"fit_oof.parquet")
    if not final:
        check("no_warmup_imputation",oof.Id.is_unique and set(oof.Id)==set(rows.Id[np.isin(win,[1,2,3])]))
        check("label_alignment",np.array_equal(oof.Response,rows.set_index("Id").loc[oof.Id,"Response"]))
        check("specialist_gating",np.array_equal(oof.Outside.notna(),oof.outside) and
              np.array_equal(oof.OutsideGate,np.where(oof.outside,oof.Outside,oof.Numeric)))
        check("meta_warmup",np.array_equal(oof.Stack.notna(),oof.fold>=2) and
              np.array_equal(oof.CalGated.notna(),oof.fold>=3))
        wo=pd.read_csv(out/"woe_windows.csv")
        check("woe_purge",(wo.max_end<wo.min_start).all() and wo.query("cohort=='all'").iloc[-1].unseen_cells==8735)
        for j in range(1,5):
            tr,te,cut=fs.forecast_indices(rows,win,j)
            spec=ce.js(out/f"W{j}/matrix.json")
            check("purge_"+str(j),spec["cut"]==cut and rows.end.iloc[tr].max()<cut and
                  len(np.intersect1d(tr,te))==0 and rows.part.iloc[tr].eq(0).all())
            check("matrix_"+str(j),spec["row_digest"]==hashlib.sha256(rows.Id.to_numpy()[np.r_[tr,te]].tobytes()).hexdigest())
            check("as_of_isolation_"+str(j),all(not k.startswith("retro_") and "same_start" not in k
                  for name,names in spec["sets"].items() if not name.startswith("B_") for k in names))
            check("id_label_timestamp_exclusion_"+str(j),not any(
                k.lower() in ("id","response","start","end","suffix","route") or "response" in k.lower() for k in spec["columns"]))
            if j in (2,3):
                state=ce.js(out/f"meta_{j}.json")
                allowed=(oof.fold<j)&(oof.end<cut)
                check("meta_purge_"+str(j),state["max_end"]<cut and state["n"]==allowed.sum())
        tr,te,cut=fs.forecast_indices(rows,win,1)
        poison=rows.copy()
        poison.loc[rows.end>=cut,"Response"]=1-poison.loc[rows.end>=cut,"Response"]
        keys=["L3_S32_F3850","L3_S32_F3854","L3_S32_D3852"]
        recalculated=fs.view_screen(poison,ids,out,probes=keys)
        expected=pd.read_parquet(out/"screen.parquet")
        std=expected[(expected.fold==1)&expected.feature.isin(keys)].reset_index(drop=True)
        pd.testing.assert_frame_equal(std,recalculated[recalculated.fold==1].reset_index(drop=True))
        check("selection_future_label_perturbation",len(std)==12)
        p=du.sparse_columns("categorical",rows,ids)[keys[1]]
        v=ce.sensor_views(p,rows,win,tr)
        v2=ce.sensor_views(p,poison,win,tr)
        check("woe_future_label_perturbation",all(np.allclose(v[k][te],v2[k][te],equal_nan=True) for k in v))
        # Empty history => no spurious target. Unseen test literal => neutral WoE.
        synthetic=np.array([[tr[0],11],[te[0],777]],np.int32)
        probe=ce.sensor_views(synthetic,rows,win,tr)
        check("unknown_zero_evidence",probe["unknown"][te[0]] and probe["woe"][te[0]]==0 and
              probe["missing"][te[1]] and probe["count"][te[0]]==0)
        check("woe_warmup_missing",np.isnan(v["woe"][rows.start.idxmin()]))
        earlier=oof[oof.fold<3].copy()
        later=oof[oof.fold==3].copy()
        cut=int(later.start.min())
        earlier.loc[earlier.end>=cut,"Response"]=1-earlier.loc[earlier.end>=cut,"Response"]
        later["Response"]=1-later.Response
        pred,_=v5.forecast_stack(earlier,later,cut)
        check("meta_and_calibration_perturbation",all(np.allclose(v,later[k],rtol=1e-7) for k,v in pred.items()))
        check("forecast_append_invariance",all(np.allclose(v,later[k].to_numpy()[:2500]) for k,v in
              v5.forecast_stack(earlier,later.iloc[:2500],cut)[0].items()))
        check("field_census",len(expected)==68224 and expected.query("kind=='mask'").feature.nunique()==4264)
        check("no_holdout_matrices",np.all(rows.part.isin([0,1])) and len(rows)==924335)
        ce.put_json(out/"forward_tests.json",checks)
        return checks
    valid=pd.read_parquet(out/"validation.parquet")
    v5.aligned(valid,rows.Id[win==4].to_numpy(),rows.Response[win==4].to_numpy())
    check("validation_global_denominator",len(valid)==234178 and valid.Response.sum()==712 and valid.Response[valid.outside].sum()==561)
    state=ce.js(out/"meta_4.json")
    check("meta_validation_boundary",state["max_end"]<valid.start.min() and state["n"]==len(oof))
    check("calibration_validation_purge",state["ensembles"]["CalGated_B"]["oof_rows"]==int((oof.outside&(oof.fold>=2)).sum()))
    lock=ce.js(out/"selection.json")
    check("no_validation_selection",lock==v5.choose_views([g.dropna(axis=1,how="all") for _,g in oof.groupby("fold")])[0])
    table=pd.read_parquet(out/"budgets_validation.parquet")
    all_top=table[(table.requested_budget_pct==1)&(table.cohort=="all")].set_index("model")
    check("same_global_budget",all_top.inspected.eq(2342).all() and all_top.n.eq(len(valid)).all())
    check("ordered_confusions",(table.tp+table.fp==table.inspected).all() and (table.tp+table.fn==table.bad).all()
          and (table.tp+table.fp+table.fn+table.tn==table.n).all())
    check("cohort_accounting",np.array_equal(all_top.tp,table[(table.requested_budget_pct==1)&
          table.cohort.isin(["outside","present"])].groupby("model").tp.sum().reindex(all_top.index)))
    check("f1_identity",np.allclose(table.f1,2*table.precision*table.recall/(table.precision+table.recall).replace(0,1)))
    # Frozen V3/V4/V5 scores must reproduce exactly; the B_V6 retrospective diagnostic
    # uses a different label-independent tie permutation, so a +-1 boundary tie is allowed.
    frozen_tp=all_top.loc[["V4","V3","V5_Cat"],"tp"].tolist()
    check("locked_reproduction",frozen_tp==[142,145,156] and abs(int(all_top.loc["B_V6","tp"])-190)<=1)
    thresholds=pd.read_parquet(out/"thresholds_validation.parquet")
    maximum=thresholds.query("rule=='max_mcc'").set_index("model")
    check("locked_mcc",np.allclose(maximum.loc[["V4","V5_Cat","V5_Gated"],"mcc"],[.227541,.235590,.237202],atol=1.e-6))
    prior=pd.read_parquet(out/"thresholds_oof.parquet").query("split=='W23'")
    fixed=pd.read_csv(out/"fixed_validation.csv")
    joined=fixed.merge(prior,on=["model","rule"],validate="1:1",suffixes=("_a","_b"))
    check("frozen_thresholds",len(joined)==len(fixed)==len(prior) and np.allclose(joined.score_threshold_a,joined.score_threshold_b,equal_nan=True))
    y=valid.Response.to_numpy()
    for name in [lock["winner"],"Global","Stack","Gated","OutsideGate","B_full"]:
        flags=v5.top_mask(valid[name].to_numpy(),1)
        row=all_top.loc[name]
        comparison=[sk.precision_score(y,flags),sk.recall_score(y,flags),sk.f1_score(y,flags),
                    sk.fbeta_score(y,flags,beta=2),sk.matthews_corrcoef(y,flags)]
        check("sklearn_"+name,np.allclose(comparison,row[["precision","recall","f1","f2","mcc"]].to_numpy(float)))
    check("temporal_resource_records",len(pd.read_csv(out/"resources.csv"))>=116)
    check("availability_classification",set(pd.read_csv(out/"availability.csv").status)==
          {"FORBIDDEN","RETROSPECTIVE_ONLY","AS_OF","UNVERIFIED"})
    ce.put_json(out/"audit.json",dict(passed=checks,count=len(checks),prediction_horizon_verified=False,
                qa_label_time_verified=False,holdout_labels_read=False,production_approved=False))
    return checks


if __name__=="__main__":
    main()
