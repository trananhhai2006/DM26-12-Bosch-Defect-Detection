# -*- coding: utf-8 -*-
"""Bosch V5: complementary models + S32-absent specialist + chronological OOF.
Requires the existing completed V3/V4 project. Does not overwrite V4.
"""
import argparse
import gc
import json
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn import __version__ as sklearn_version
import joblib

import baseline_modeling as bm
import v4_features as vf
import v4_modeling as vm

need, log, sha = bm.need, bm.log, bm.sha
STAGE = "v5_modeling"
S32 = "v4_cluster_sensor_L3_S32_F3850_z"
NEW = ("catboost", "randomforest", "extratrees", "specialist")
BUDGETS = vm.BUDGETS
REFERENCE_BUDGET = .2


def top_mask(p, pct, seed=42):
    k = min(len(p), max(1, math.ceil(len(p)*pct/100)))
    order = np.lexsort((np.random.default_rng(seed).permutation(len(p)), -p))
    f = np.zeros(len(p), bool)
    f[order[:k]] = True
    return f


def aligned(frame, ids, y=None):
    need(frame.Id.is_unique and np.array_equal(frame.Id.to_numpy(), ids), "Id alignment failed")
    if y is not None:
        need(np.array_equal(frame.Response.to_numpy(), y), "Response alignment failed")


def reference(root):
    md = root/"results/modeling"/vm.MODEL_STAGE
    fd = root/"results/data_preparation"/vf.FEATURE_STAGE
    ms, fs = vm.artifacts(md), vm.artifacts(fd)
    locked = bm.read_json(md/"08_frozen_model.json")
    need(ms["status"] == "DONE" and not locked["holdout_evaluated"], "V4 not in expected state")
    need(locked["feature_summary_sha256"] == sha(fd/"00_summary.json")
         and locked["source_hashes"] == fs["source_hashes"], "V4 lineage mismatch")
    need("stacking" in locked["ensembles"], "V4 stacking and its OOF artifact are required")
    members = locked["ensembles"]["stacking"]["members"]
    need(len(members) == 2 and {locked["models"][k]["backend"] for k in members}
         == {"lightgbm", "xgboost"}, "Expected V4 LightGBM + XGBoost stacking")
    pred = pd.read_parquet(md/"05_validation_predictions.parquet")
    oof = pd.read_parquet(md/"fit_oof.parquet")
    need(oof.Id.is_unique and pred.Id.is_unique, "Duplicate IDs")
    for frame, cols in [(pred, members+["stacking"]), (oof, members)]:
        need(np.isin(frame.Response, [0, 1]).all() and
             np.isfinite(frame[cols]).all().all() and
             ((frame[cols]>=0)&(frame[cols]<=1)).all().all(), "Invalid V4 scores")
    recomputed = vm.compose("stacking", locked["models"],
                            {k: pred[k].to_numpy() for k in members}, locked["ensembles"])
    need(np.allclose(recomputed, pred.stacking, atol=1e-8, rtol=1e-6), "V4 stacking score mismatch")
    return md, fd, locked, fs, pred, oof, members


def observed_s32(data):
    need(S32 in data, "Missing V4 S32 observation proxy")
    return np.isfinite(data[S32].to_numpy())


def cohort_masks(data):
    n = len(data)
    s32 = observed_s32(data)
    masks = {"all": np.ones(n,bool), "S32_F3850_observed_proxy": s32,
             "S32_F3850_not_observed_proxy": ~s32}
    for c in data:
        if c.startswith("v4_route_cluster_") and c.rsplit("_",1)[-1].isdigit():
            masks[c] = data[c].to_numpy()==1
        if c.startswith("v4_cluster_sensor_") and c.endswith("_z") and not c.endswith("_abs_z"):
            masks[c+"_observed"] = np.isfinite(data[c].to_numpy())
    return masks


def diagnostics(data, y, scores, seed, pct=REFERENCE_BUDGET):
    masks = cohort_masks(data)
    rows, complement = [], []
    flags = {k:top_mask(p,pct,seed) for k,p in scores.items()}
    base = flags["v4_stacking"]
    for name,p in scores.items():
        f = flags[name]
        for group,m in masks.items():
            yp = y[m]
            tp, fp = int(y[m&f].sum()), int((m&f).sum()-y[m&f].sum())
            pos, n = int(yp.sum()), int(m.sum())
            rows.append(dict(model=name,cohort=group,global_budget_pct=pct,rows=n,
                defects=pos,prevalence=pos/n if n else None,inspected=tp+fp,
                tp=tp,fp=fp,fn=pos-tp,recall=tp/pos if pos else None,
                precision=tp/(tp+fp) if tp+fp else None,
                ap_within_cohort=float(average_precision_score(yp,p[m])) if 0<pos<n else None))
        complement.append(dict(model=name,budget_pct=pct,
            detected=int(y[f].sum()),new_vs_v4=int(y[f&~base].sum()),
            lost_vs_v4=int(y[base&~f].sum()),common=int(y[f&base].sum()),
            union_oracle_diagnostic=int(y[f|base].sum())))
    return pd.DataFrame(rows), pd.DataFrame(complement)


def diagnose_only(root, a):
    md, fd, locked, fs, pred, oof, members = reference(root)
    data = pd.read_parquet(fd/"validation.parquet")
    data=data.set_index("Id",verify_integrity=True).loc[pred.Id].reset_index()
    aligned(pred,data.Id.to_numpy())
    y = pred.Response.to_numpy()
    out = root/"results/modeling/v5_diagnostics"
    need(not out.exists(), "v5_diagnostics already exists; rename it to rerun")
    out.mkdir(parents=True)
    scores = {"v4_stacking":pred.stacking.to_numpy(), **{k:pred[k].to_numpy() for k in members}}
    c, d = diagnostics(data,y,scores,a.seed)
    c.to_csv(out/"01_cohorts.csv",index=False)
    d.to_csv(out/"02_complementarity.csv",index=False)
    f = top_mask(scores["v4_stacking"],REFERENCE_BUDGET,a.seed)
    pd.DataFrame(dict(Id=pred.Id,Response=y,score=scores["v4_stacking"],
        S32_F3850_observed_proxy=observed_s32(data),selected=f)).query("Response==1 and not selected").to_csv(
        out/"03_missed_defects.csv",index=False)
    log(c[(c.model=="v4_stacking")&c.cohort.str.contains("S32_F3850_")].to_string(index=False))
    log("DONE: "+str(out))


def sample_indices(y, eligible, cap, seed):
    """Random Undersampling 1:1."""

    h = np.asarray(eligible, dtype=np.int64)

    pos = h[y[h] == 1]
    neg = h[y[h] == 0]

    need(
        len(pos) > 0 and len(neg) >= len(pos),
        "Invalid training class distribution"
    )

    rng = np.random.default_rng(seed)

    sampled = rng.choice(
        neg,
        size=len(pos),
        replace=False
    )

    ix = np.sort(np.r_[pos, sampled])

    # Hai lớp có trọng số bằng nhau
    weights = np.ones(len(ix), dtype=np.float32)

    log(f"Before: Good={len(neg):,}, Defect={len(pos):,}")
    log(f"After: Good={len(sampled):,}, Defect={len(pos):,}")
    log(f"Balanced training rows: {len(ix):,}")

    return ix, weights


def fit_tree_input(x,cats):
    # Missing sentinel comes only from training data. Categoricals use explicit
    # one-hot, including an other bucket; no numeric ordering of category IDs.
    catset=set(cats)
    nums=[j for j in range(x.shape[1]) if j not in catset]
    fill=[]
    for j in nums:
        v=x[:,j]; good=v[np.isfinite(v)]
        lo=float(good.min()) if len(good) else 0.
        fill.append(float(np.float32(max(-3e38,lo-max(1.,abs(lo)*.01)))))
    levels=[]
    for j in cats:
        v=x[:,j]; levels.append(np.unique(v[np.isfinite(v)]).tolist())
    return dict(nums=nums,cats=list(cats),fill=fill,levels=levels)


def transform_tree(x,t):
    width=len(t["nums"])+sum(len(v)+1 for v in t["levels"])
    z=np.empty((len(x),width),np.float32)
    c=0
    for j,m in zip(t["nums"],t["fill"]):
        v=x[:,j];z[:,c]=np.where(np.isfinite(v),v,m);c+=1
    for j,levels in zip(t["cats"],t["levels"]):
        v=x[:,j];used=np.zeros(len(x),bool)
        for level in levels:
            a=v==level;z[:,c]=a;used|=a;c+=1
        z[:,c]=~used;c+=1
    return z


def cat_frame(x,cols,cats):
    f=pd.DataFrame(np.asarray(x),columns=cols)
    for j in cats:
        v=np.asarray(x[:,j])
        need(np.isfinite(v).all() and np.all(v==np.floor(v)),"Invalid native category codes")
        f[cols[j]]=v.astype(np.int32).astype(str)
    return f


def predict_new(reg, path, x):
    backend=reg["backend"]
    if backend=="catboost":
        from catboost import CatBoostClassifier
        model=CatBoostClassifier();model.load_model(str(path))
        return bm.predict_chunks(x,lambda a:model.predict_proba(cat_frame(a,reg["columns"],reg["cats"]))[:,1],10000)
    if backend=="specialist":
        import lightgbm as lgb
        model=lgb.Booster(model_file=str(path))
        need(model.feature_name()==reg["columns"],"Specialist column mismatch")
        return bm.predict_chunks(x,lambda a:model.predict(a,num_threads=reg["threads"]),10000)
    pack=joblib.load(path)
    need(pack["sklearn_version"]==sklearn_version,"Use the same scikit-learn version")
    return bm.predict_chunks(x,lambda a:pack["model"].predict_proba(transform_tree(a,pack["transform"]))[:,1],10000)


def train_new(name,x,y,eligible,v,cols,cats,a,seed,path=None,*,fixed=False):
    cap=a.cat_negatives if name=="catboost" else a.specialist_negatives if name=="specialist" else a.forest_negatives
    if fixed:
        idx = np.asarray(eligible,dtype=int)
        need(len(idx)==len(np.unique(idx)) and idx.min()>=0 and idx.max()<len(y), "Bad fixed rows")
        w = np.ones(len(idx),dtype=np.float32)
        cap = None
    else:
        idx,w=sample_indices(y,eligible,cap,seed)
    tr=np.asarray(x[idx],dtype=np.float32)
    yy=y[idx]
    log(f"{name}: training {len(idx):,} rows; positives {int(yy.sum()):,}; eligible {len(eligible):,}")
    reg=dict(backend=name,columns=cols,cats=cats,threads=a.threads,
             train_rows=len(idx),train_defects=int(yy.sum()),eligible_rows=len(eligible),
             negative_cap=cap,positive_weight=1.,seed=seed)
    if name=="catboost":
        from catboost import CatBoostClassifier
        params=dict(iterations=a.cat_iterations,depth=6,learning_rate=.06,l2_leaf_reg=8,
            loss_function="Logloss",task_type=a.cat_device.upper(),random_seed=seed,
            thread_count=a.threads,verbose=False,allow_writing_files=False)
        if a.cat_device=="cpu":params["used_ram_limit"]="3gb"
        else:params["gpu_ram_part"]=.60
        model=CatBoostClassifier(**params)
        model.fit(cat_frame(tr,cols,cats),yy,cat_features=cats,sample_weight=w)
        p=bm.predict_chunks(v,lambda z:model.predict_proba(cat_frame(z,cols,cats))[:,1],10000)
        reg["params"]=params
        if path is not None:model.save_model(str(path))
    elif name=="specialist":
        import lightgbm as lgb
        params=dict(objective="binary",verbosity=-1,learning_rate=.045,max_depth=5,num_leaves=23,
            min_data_in_leaf=80,lambda_l2=8.,feature_fraction=.8,bagging_fraction=.9,
            bagging_freq=1,max_bin=127,num_threads=a.threads,seed=seed,force_col_wise=True,
            histogram_pool_size=256)
        if fixed:
            params.update(bagging_freq=0,bagging_fraction=1.)
        d=lgb.Dataset(tr,label=yy,weight=w,feature_name=cols,categorical_feature=cats)
        model=lgb.train(params,d,num_boost_round=a.specialist_iterations)
        p=bm.predict_chunks(v,lambda z:model.predict(z,num_threads=a.threads),10000)
        reg["params"]=params;reg["iterations"]=a.specialist_iterations
        if path is not None:model.save_model(str(path))
    else:
        t=fit_tree_input(tr,cats); z=transform_tree(tr,t);del tr;gc.collect()
        from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
        cls=RandomForestClassifier if name=="randomforest" else ExtraTreesClassifier
        params=dict(n_estimators=a.trees,max_depth=a.forest_depth,min_samples_leaf=12,
            max_features="sqrt",n_jobs=a.threads,random_state=seed,bootstrap=name=="randomforest")
        model=cls(**params).fit(z,yy,sample_weight=w);del z;gc.collect()
        p=bm.predict_chunks(v,lambda zz:model.predict_proba(transform_tree(zz,t))[:,1],10000)
        reg["params"]=params
        if path is not None:
            joblib.dump(dict(model=model,transform=t,sklearn_version=sklearn_version),path,compress=3)
    need(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Bad new predictions")
    model = None
    if name != "randomforest" and name != "extratrees":
        del tr
    if name == "specialist":
        del d
    gc.collect()
    if path is not None:
        n=min(1000,len(v));probe=predict_new(reg,path,v[:n])
        need(np.allclose(p[:n],probe,rtol=5e-5,atol=1e-7),"Saved model replay mismatch")
    return p,reg


def stack_fit(oof,y,members,mask,C=1.):
    P=np.column_stack([oof[k] for k in members])
    m=mask&np.isfinite(P).all(axis=1)
    need(m.sum()>100 and 0<int(y[m].sum())<m.sum(),"Insufficient OOF data")
    clf=LogisticRegression(max_iter=1000,C=C).fit(vm.logit(P[m]),y[m])
    return dict(type="stack",members=members,coef=clf.coef_[0].tolist(),
                intercept=float(clf.intercept_[0]),oof_rows=int(m.sum()),oof_defects=int(y[m].sum()))


def compose(name,pred,ens,s32):
    if name in pred:return pred[name]
    e=ens[name]
    if e["type"]=="gate":
        return np.where(s32,compose(e["present"],pred,ens,s32),compose(e["absent"],pred,ens,s32))
    matrix=np.column_stack([compose(k,pred,ens,s32) for k in e["members"]])
    if e["type"]=="blend":return matrix@np.asarray(e["weights"])
    z=vm.logit(matrix)@np.asarray(e["coef"])+e["intercept"]
    return 1/(1+np.exp(-np.clip(z,-35,35)))


def train(root,a):
    md,fd,locked,fs,previous,old_oof,members=reference(root)
    out=root/"results/modeling"/STAGE
    need(not (root/"results/modeling/v4_final_holdout").exists() and not (root/"results/modeling/v5_final_holdout").exists(),
         "A final Holdout result already exists: do not continue tuning on that Holdout.")
    need(not out.exists(),"V5 output exists. Rename it before rerun.")
    for name in a.models:
        if name=="catboost":
            try:__import__("catboost")
            except ImportError as e:raise ValueError("Install catboost, or exclude it explicitly with --models") from e
        if name=="specialist":__import__("lightgbm")
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=".v5_",dir=out.parent));work=temp/"_work";work.mkdir()
    (temp/"models").mkdir();X={};selected={}
    try:
        info,X,y,ids,data,audit=vm.load_data(root,work)
        aligned(previous,ids["validation"],y["validation"])
        i=pd.Index(ids["fit"]).get_indexer(old_oof.Id)
        need((i>=0).all() and np.array_equal(y["fit"][i],old_oof.Response),"OOF label/ID mismatch")
        original=pd.read_parquet(fd/"fit.parquet",columns=["start_date","end_date"])
        blocks=vm.forecast_blocks(original,data["fit"],audit["config"]["folds"],audit["margin"])
        del original
        expected=np.concatenate([q for h,q in blocks if 0<y["fit"][h].sum()<len(h)])
        need(np.array_equal(np.sort(i),np.sort(expected)),"V4 OOF fold coverage mismatch")
        cols=locked["models"][members[0]]["columns"]
        need(all(locked["models"][k]["columns"]==cols for k in members),"V4 members use different columns")
        cats=vm.cat_positions(cols,info)
        for g in bm.ACTIVE:
            selected[g]=vm.assemble(X[g],data[g],info,cols,work/f"selected_{g}.bin")
        for x in X.values():vm.close_mm(x)
        X={}
        for g in bm.ACTIVE:(work/f"{g}.bin").unlink(missing_ok=True)
        yf,yv=y["fit"],y["validation"];nf=len(yf)
        s32f,s32v=observed_s32(data["fit"]),observed_s32(data["validation"])
        oof={}
        pred={k:previous[k].to_numpy() for k in members}
        for k in members:
            p=np.full(nf,np.nan);p[i]=old_oof[k].to_numpy();oof[k]=p
        ens={"v4_stacking":locked["ensembles"]["stacking"]}
        pred["v4_stacking"]=compose("v4_stacking",pred,ens,s32v)
        reg={}
        for model in a.models:
            name="lgbm_no_s32" if model=="specialist" else model
            suffix={"catboost":".cbm","specialist":".txt"}.get(model,".joblib")
            path=temp/"models"/(name+suffix)
            elig=np.flatnonzero(~s32f) if model=="specialist" else np.arange(nf)
            pred[name],reg[name]=train_new(model,selected["fit"],yf,elig,
                selected["validation"],cols,cats,a,a.seed,path)
            reg[name]["path"]=path.relative_to(temp).as_posix()
            # The exact V4 chronological, purged blocks. No forecast labels
            # are passed to training or hyperparameter selection.
            p=np.full(nf,np.nan)
            for fold,(h,q) in enumerate(blocks):
                if not 0<yf[h].sum()<len(h):continue
                eligible=h[~s32f[h]] if model=="specialist" else h
                if not 0<yf[eligible].sum()<len(eligible):
                    log(f"{name}: fold {fold+1} lacks both classes; OOF left missing");continue
                log(f"OOF {name} fold {fold+1}: {len(eligible):,} past -> {len(q):,} forecast")
                p[q],_=train_new(model,selected["fit"],yf,eligible,selected["fit"][q],
                                      cols,cats,a,a.seed+fold)
                gc.collect()
            oof[name]=p
            log(f"{name} Validation AP={average_precision_score(yv,pred[name]):.6f}")
        regular=[k for k in reg if k!="lgbm_no_s32"]
        allm=members+regular
        ens["stacking_diverse"]=stack_fit(oof,yf,allm,np.ones(nf,bool))
        if "lgbm_no_s32" in reg:
            # Learn a separate score scale for the hard subgroup, not from
            # Validation labels. Do not apply specialist alone outside cohort.
            ens["stacking_absent"]=stack_fit(oof,yf,allm+["lgbm_no_s32"],~s32f)
            ens["stacking_present"]=stack_fit(oof,yf,allm,s32f)
            ens["stacking_gated"]=dict(type="gate",present="stacking_present",absent="stacking_absent")
            ens["stacking_gated_v4"]=dict(type="gate",present="v4_stacking",absent="stacking_absent")
        for k in ("stacking_diverse","stacking_gated","stacking_gated_v4"):
            if k in ens:pred[k]=compose(k,pred,ens,s32v)
        # Standalone specialist AP on all rows is diagnostic only; never a
        # globally deployable candidate because its training cohort is restricted.
        rows=[];budgets=[];thresholds=[]
        tie=np.random.default_rng(a.seed).permutation(len(yv))
        for name,p in pred.items():
            r,b,t=bm.score_diagnostics(yv,p,name,SimpleNamespace(budgets=BUDGETS),tie)
            r["eligible_for_global_selection"]=name!="lgbm_no_s32"
            rows.append(r);budgets.extend(b);thresholds.extend(t)
        comparison=pd.DataFrame(rows).sort_values(["validation_ap","max_validation_mcc"],ascending=False)
        criterion={"ap":"validation_ap","mcc":"max_validation_mcc","recall_1pct":"recall_at_1pct"}[a.select]
        b=pd.DataFrame(budgets)
        comparison["recall_at_1pct"]=comparison.trial.map(b[b.requested_budget_pct==1].set_index("trial").recall)
        chosen=comparison[comparison.eligible_for_global_selection].sort_values(
            list(dict.fromkeys([criterion,"validation_ap","max_validation_mcc"])),ascending=False).iloc[0]
        winner=str(chosen.trial);threshold=float(chosen.mcc_threshold)
        comparison.to_csv(temp/"01_model_comparison.csv",index=False)
        b.to_csv(temp/"02_budget_metrics.csv",index=False)
        pd.DataFrame(thresholds).to_csv(temp/"03_threshold_metrics.csv",index=False)
        c,d=diagnostics(data["validation"],yv,pred,a.seed)
        c.to_csv(temp/"04_cohorts.csv",index=False);d.to_csv(temp/"05_complementarity.csv",index=False)
        baseflag=top_mask(pred["v4_stacking"],REFERENCE_BUDGET,a.seed)
        newflag=top_mask(pred[winner],REFERENCE_BUDGET,a.seed)
        pd.DataFrame(dict(Id=ids["validation"],Response=yv,S32_F3850_observed_proxy=s32v,
            v4_score=pred["v4_stacking"],v5_score=pred[winner],v4_selected=baseflag,
            v5_selected=newflag)).query("Response==1").to_csv(temp/"06_defect_analysis.csv",index=False)
        pd.DataFrame(dict(Id=ids["validation"],Response=yv,**pred)).to_parquet(temp/"07_validation_predictions.parquet",index=False)
        pd.DataFrame(dict(Id=ids["fit"],Response=yf,**oof)).to_parquet(temp/"fit_oof.parquet",index=False)
        vm.make_plots(temp,comparison,b,winner,yv,pred[winner])
        # Freeze winner, threshold, and all inference components. Old V4 models
        # are referenced by the verified V4 manifest, never modified.
        frozen=dict(winner=winner,threshold=threshold,selection=a.select,seed=a.seed,
            models=reg,v4_members=members,ensembles=ens,columns=cols,cats=cats,
            v4_summary_sha256=sha(md/"00_summary.json"),feature_summary_sha256=sha(fd/"00_summary.json"),
            sklearn_version=sklearn_version,holdout_evaluated=False,validation_reused=True,
            prediction_scope="retrospective_end_of_record",specialist_gate=S32,
            note="S32 proxy and V4 representation selected after examining Validation. Development results only; not independent.")
        bm.put_json(temp/"08_frozen_model.json",frozen)
        for x in selected.values():vm.close_mm(x)
        selected={};shutil.rmtree(work)
        summary=dict(status="DONE",winner=winner,selection=a.select,
            validation_ap=float(chosen.validation_ap),validation_mcc=float(chosen.max_validation_mcc),
            validation_precision=float(chosen.mcc_precision),validation_recall=float(chosen.mcc_recall),
            validation_f1=float(chosen.mcc_f1),validation_roc_auc=float(chosen.validation_roc_auc),
            validation_recall_at_1pct=float(chosen.recall_at_1pct),new_models=len(reg),
            holdout_evaluated=False,validation_reused=True,
            files={p.relative_to(temp).as_posix():sha(p) for p in temp.rglob("*") if p.is_file()})
        bm.put_json(temp/"00_summary.json",summary);temp.rename(out)
        log(comparison[["trial","validation_ap","max_validation_mcc","recall_at_1pct"]].to_string(index=False))
        log("DONE: "+str(out))
    finally:
        for x in list(X.values())+list(selected.values()):vm.close_mm(x)
        if temp.exists():shutil.rmtree(temp)


def evaluate(root,a):
    """Evaluate the prelocked V5 winner once; no comparisons or threshold tuning."""
    need(a.confirm_holdout,"Use --confirm-holdout only when model development is finished")
    md,fd,v4,fs,_,_,_=reference(root)
    stage=root/"results/modeling"/STAGE
    vm.artifacts(stage);f=bm.read_json(stage/"08_frozen_model.json")
    out=root/"results/modeling/v5_final_holdout"
    need(not out.exists() and not (root/"results/modeling/v4_final_holdout").exists(),
         "A final Holdout output already exists. Do not reuse Holdout for selection.")
    need(f["v4_summary_sha256"]==sha(md/"00_summary.json") and
         f["feature_summary_sha256"]==sha(fd/"00_summary.json"),"Frozen artifacts changed")
    need(f["sklearn_version"]==sklearn_version,"scikit-learn version changed")
    frame,_,audit=vf.build(root,fs["config"],holdout=True)
    need(audit["features"]==fs["features"] and audit["source_hashes"]==fs["source_hashes"]
         and audit["versions"]==fs["versions"],"V4 feature replay changed")
    off=0
    for g in bm.ACTIVE:
        q=pd.read_parquet(fd/f"{g}.parquet");v=frame.iloc[off:off+len(q)];off+=len(q)
        need(list(q.columns)==list(v.columns) and np.array_equal(q.Id,v.Id),"Replay Id/schema mismatch")
        for c in q.columns[1:]:need(np.allclose(q[c],v[c],equal_nan=True,rtol=2e-6,atol=1e-7),"Replay drift "+c)
        del q,v
    hold=frame.iloc[off:].reset_index(drop=True);del frame;gc.collect()
    ready,split,raw,info,ss,targets,hashes=vf.context(root)
    path=bm.verified(ready,bm.manifest(ready,info["summary"]),info["schema"]["partitions"]["holdout"])
    import pyarrow.parquet as pq
    work=Path(tempfile.mkdtemp(prefix=".v5_holdout_",dir=out.parent));base=x=None
    try:
        n=len(hold);base=np.memmap(work/"base.bin",mode="w+",dtype=np.float32,shape=(n,len(info["cols"])))
        y=np.empty(n,np.int8);ids=np.empty(n,np.int64);off=0
        pqf=pq.ParquetFile(path)
        for z in pqf.iter_batches(batch_size=10000,columns=["Id","Response",*info["cols"]]):
            hi=off+len(z);ids[off:hi]=z.column(0).to_numpy();lab=z.column(1).to_numpy()
            need(np.isin(lab,[0,1]).all(),"Bad Holdout labels");y[off:hi]=lab
            for j in range(len(info["cols"])):base[off:hi,j]=z.column(j+2).to_numpy(zero_copy_only=False)
            off=hi
        pqf.close()
        need(off==n and np.array_equal(ids,hold.Id) and y.sum()==info["schema"]["split_defects"]["holdout"],"Holdout alignment failed")
        x=vm.assemble(base,hold,info,f["columns"],work/"selected.bin")
        vm.close_mm(base);base=None;(work/"base.bin").unlink()
        required=set()
        def collect(k):
            if k in f["models"] or k in f["v4_members"]:required.add(k);return
            e=f["ensembles"][k]
            for m in ([e["present"],e["absent"]] if e["type"]=="gate" else e["members"]):collect(m)
        collect(f["winner"]);pred={}
        for k in sorted(required):
            if k in f["models"]:
                r=f["models"][k];pred[k]=predict_new(r,stage/r["path"],x)
            else:
                r=v4["models"][k];need(r["columns"]==f["columns"],"Frozen schema mismatch")
                pred[k]=vm.predict_model(r["backend"],md/r["path"],x,r["columns"],r["cats"],r["params"])
        p=compose(f["winner"],pred,f["ensembles"],observed_s32(hold))
        # Evaluate a 1:1 validation threshold on the corresponding 1:1 cohort.
        idx=vm.holdout_indices(info,y)
        y,ids,p=y[idx],ids[idx],p[idx]
        n=len(y)
        flag=p>=f["threshold"];tp=int(y[flag].sum());fp=int(flag.sum())-tp
        fn=int(y.sum())-tp;tn=n-tp-fp-fn
        summary=dict(status="DONE",sampling="1:1",holdout_rows=n,winner=f["winner"],fixed_validation_threshold=f["threshold"],
            holdout_ap=float(average_precision_score(y,p)),holdout_roc_auc=float(roc_auc_score(y,p)),
            tp=tp,fp=fp,fn=fn,tn=tn,**bm.scalar_metrics(tp,fp,fn,tn),
            note="Internal Holdout; prior full-train EDA means it is not pristine external data. No model or threshold refit.")
        budgets=[]
        for b in BUDGETS:
            k=top_mask(p,b,f["seed"]);t=int(y[k].sum());ff=int(k.sum())-t;miss=int(y.sum())-t
            budgets.append(dict(budget_pct=b,inspected=int(k.sum()),tp=t,fp=ff,fn=miss,
                **bm.scalar_metrics(t,ff,miss,n-t-ff-miss)))
        pd.DataFrame(budgets).to_csv(work/"budget_metrics.csv",index=False)
        pd.DataFrame(dict(Id=ids,Response=y,score=p,predicted_defect=flag)).to_parquet(work/"predictions.parquet",index=False)
        bm.put_json(work/"00_summary.json",summary)
        vm.close_mm(x);x=None;(work/"selected.bin").unlink()
        work.rename(out);log(json.dumps(summary,indent=2))
    finally:
        if base is not None:vm.close_mm(base)
        if x is not None:vm.close_mm(x)
        if work.exists():shutil.rmtree(work)


def self_test():
    rng=np.random.default_rng(42);n=600
    x=rng.normal(size=(n,6)).astype(np.float32);x[:,5]=rng.integers(0,4,n)
    x[::9,0]=np.nan;y=(rng.random(n)<.12).astype(np.int8)
    idx,w=sample_indices(y,np.arange(n),100,42)
    assert y[idx].sum() == y.sum()  

    assert (y[idx] == 0).sum() == (y[idx] == 1).sum()

    assert np.all(w == 1.0)                 
    pre=fit_tree_input( x[:400],[5]);z=transform_tree(x[400:],pre)
    assert np.isfinite(z).all() and (z[:,-5:].sum(axis=1)==1).all()
    p={"a":rng.uniform(.01,.99,n),"b":rng.uniform(.01,.99,n)}
    e={"stack":stack_fit(p,y,["a","b"],np.ones(n,bool)),
       "gate":{"type":"gate","present":"a","absent":"b"}}
    gate=y.astype(bool)
    assert np.allclose(compose("gate",p,e,gate),np.where(gate,p["a"],p["b"]))
    assert np.isfinite(compose("stack",p,e,gate)).all()
    assert top_mask(p["a"],1).sum()==6
    a=SimpleNamespace(cat_negatives=100,specialist_negatives=100,forest_negatives=100,
                      trees=5,forest_depth=4,threads=1)
    with tempfile.TemporaryDirectory() as td:
        for model in ["randomforest","extratrees"]:
            path=Path(td)/(model+".joblib")
            score,reg=train_new(model,x,y,np.arange(400),x[400:],
                [f"f{j}" for j in range(6)],[5],a,42,path)
            assert np.allclose(score,predict_new(reg,path,x[400:]))
    print("Self-test PASS: sample weights, missing/nominal transform, stack, gate, budget, RF and ExtraTrees persistence")


def fixed_stacking(root,a):
    """Out-of-time base predictions, then one refit on the exact Fit membership."""
    d = vm.fixed_inputs(root)
    v4 = root/"results/modeling"/vf.REVIEW
    summary = vm.artifacts(v4)
    need(summary["feature_hash"]==d.params_hash and summary["seed"]==a.seed,
         "Run the corresponding V4 ablation first")
    sets = bm.read_json(v4/"sets.json")
    study = pd.read_csv(v4/"metrics.csv")
    need(set(study.model)==set(sets) and len(study)==8*len(sets) and
         all("drop_"+g in sets for g in set(d.groups.values())), "Incomplete ablation")
    folder = root/"results/modeling/v5_history_1_1"
    folder.mkdir(exist_ok=True,parents=True)
    n = 10182
    y = d.meta.Response.to_numpy()[:n]
    outside = d.meta.outside.to_numpy()
    start,end = d.meta.start.to_numpy(),d.meta.end.to_numpy()
    warm,blocks = vf.temporal_blocks(start,end,n,4,0)
    keys = ["global_lgb","global_et","specialist_lgb","specialist_et"]
    oof = {k:np.full(n,np.nan) for k in keys}
    folds = np.zeros(n,dtype=int)
    audit = []
    def bases(h,q,cols,save):
        need(end[h].max()<start[q].min() and len(np.unique(h))==len(h), "OOF overlap")
        frame = d.frame[cols]
        x = frame.to_numpy(dtype=np.float32)
        cats = [i for i,c in enumerate(cols) if c in d.cats]
        scores,reg = {},{}
        if save:
            scores["global_lgb"] = vm.predict_model("lightgbm",v4/"screened.txt",x[q],
                                                   cols,cats,dict(num_threads=a.threads))
        else:
            scores["global_lgb"],_ = vm.fixed_lgb(frame,y,h,q,d.cats,a)
        for key in keys[1:]:
            train = h[outside[h]] if key.startswith("specialist") else h
            backend = "extratrees" if key.endswith("et") else "specialist"
            path = folder/(key+(".joblib" if backend=="extratrees" else ".txt")) if save else None
            scores[key],reg[key] = train_new(backend,x,y,train,x[q],cols,cats,a,a.seed,path,fixed=True)
            need(reg[key]["train_rows"]==len(train), "Membership changed")
        audit.append(dict(train=len(h),outside=int(outside[h].sum()),max_end=int(end[h].max()),
                          min_start=int(start[q].min()),predicted=len(q),selected=cols))
        return scores,reg

    for i,(h,q) in enumerate(blocks,1):
        need(not folds[q].any(),"Repeated OOF ids")
        cols = vm.fixed_screen(d,h,a)
        log(f"OOF {i}: {len(h)} -> {len(q)}, selected {len(cols)}")
        scores,_ = bases(h,q,cols,False)
        for k in keys:
            oof[k][q] = scores[k]
        folds[q] = i
    mask = folds>0
    need(np.array_equal(np.flatnonzero(~mask),warm) and
         all(np.array_equal(np.isfinite(v),mask) for v in oof.values()),"OOF coverage")
    ens = dict(global_stack=stack_fit(oof,y,keys[:2],mask),
               outside_stack=stack_fit(oof,y,keys,mask & outside[:n]),
               gated_stack=dict(type="gate",present="global_stack",absent="outside_stack"),
               blend=dict(type="blend",members=keys[:2],weights=[.5,.5]),
               blend_history=dict(type="blend",members=["top700_history","gated_stack"],weights=[.5,.5]))
    d.meta.iloc[:n].assign(fold=folds,**oof).to_parquet(folder/"oof.parquet",index=False)
    cols = sets["screened"]
    q = np.arange(n,len(d.meta))
    preds,models = bases(np.arange(n),q,cols,True)
    valid = d.meta.iloc[q].reset_index(drop=True)
    prior = pd.read_parquet(v4/"validation.parquet")
    need(valid.Id.equals(prior.Id) and np.allclose(preds["global_lgb"],prior.screened), "V4 replay")
    hist = sets["top700_history"]
    preds["top700_history"] = vm.predict_model("lightgbm",v4/"top700_history.txt",
        d.frame[hist].to_numpy(dtype=np.float32)[q],hist,[j for j,k in enumerate(hist) if k in d.cats],
        dict(num_threads=a.threads))
    need(np.allclose(preds["top700_history"],prior.top700_history), "History replay")
    for k in ens:
        preds[k] = compose(k,preds,ens,~outside[q])
    dims = {k:len(cols) for k in preds}
    dims.update(top700_history=len(hist),blend_history=len(set(hist+cols)))
    vm.fixed_metrics(valid,preds,dims).to_csv(folder/"metrics.csv",index=False)
    valid.assign(**preds).to_parquet(folder/"validation.parquet",index=False)
    bm.put_json(folder/"stack.json",dict(ensembles=ens,models=models,folds=audit,warm=len(warm),
                threshold=.5,v4_sha=sha(v4/"00_summary.json")))
    bm.put_json(folder/"00_summary.json",dict(files={p.name:sha(p) for p in folder.iterdir()
                                              if p.is_file() and p.name!="00_summary.json"}))


def fixed_outside_comparison(root, a):
    d = vm.fixed_inputs(root)
    v4 = root/"results/modeling"/vf.REVIEW
    folder = root/"results/modeling/v5_outside_comparison"
    folder.mkdir(exist_ok=True, parents=True)

    sets = bm.read_json(v4/"sets.json")
    y = d.meta.Response.to_numpy()
    outside = d.meta.outside.to_numpy()

    h = np.arange(10182)
    q = np.arange(10182, len(d.meta))

    train = h[outside[h]]
    good = train[y[train] == 0]
    bad = train[y[train] == 1]

    rng = np.random.default_rng(a.seed)
    count = min(len(good), len(bad))

    balanced = np.sort(np.concatenate([
        rng.choice(good, count, replace=False),
        rng.choice(bad, count, replace=False)
    ]))

    log(f"Outside original: good={len(good)}, bad={len(bad)}")
    log(f"Outside balanced: good={count}, bad={count}")

    predictions = {}
    dimensions = {}
    audit = []

    for feature_set in ("top400", "top400_history", "drop_history"):
        cols = sets[feature_set]
        x = d.frame[cols].to_numpy(dtype=np.float32)
        cats = [i for i,c in enumerate(cols) if c in d.cats]

        for mode, idx in (
            ("original", train),
            ("balanced", balanced)
        ):
            for backend in ("specialist", "extratrees"):
                name = f"{feature_set}_{mode}_{backend}"

                suffix = ".txt" if backend == "specialist" else ".joblib"
                path = folder/(name + suffix)

                log(f"Training {name}: {len(cols)} features")

                score, reg = train_new(
                    backend,
                    x,
                    y[:10182],
                    idx,
                    x[q],
                    cols,
                    cats,
                    a,
                    a.seed,
                    path,
                    fixed=True
                )

                need(reg["train_rows"] == len(idx),
                     "Unexpected training membership")

                predictions[name] = score
                dimensions[name] = len(cols)

                audit.append(dict(
                    model=name,
                    features=len(cols),
                    normal=int((y[idx] == 0).sum()),
                    defect=int((y[idx] == 1).sum()),
                    columns=cols,
                    registry=reg
                ))

    valid = d.meta.iloc[q].reset_index(drop=True)

    metrics = vm.fixed_metrics(
        valid, predictions, dimensions
    )

    metrics.to_csv(folder/"metrics.csv", index=False)

    valid.assign(**predictions).to_parquet(
        folder/"validation.parquet", index=False
    )

    bm.put_json(folder/"audit.json", audit)

    log("OUTSIDE COMPARISON COMPLETE")


def fixed_history_stack(root,a):
    """Extend the screened OOF results with the 700+318 representation."""
    import feature_selection as fs
    d = vm.fixed_inputs(root)
    v4 = root/"results/modeling"/vf.REVIEW
    dest = root/"results/modeling/v5_history_1_1"
    vm.artifacts(dest)
    need(vm.artifacts(v4)["feature_hash"]==d.params_hash, "V4 lineage")
    state = bm.read_json(dest/"stack.json")
    need(state["v4_sha"]==sha(v4/"00_summary.json"), "Review V4 signature")
    fit = pd.read_parquet(dest/"oof.parquet")
    val = pd.read_parquet(dest/"validation.parquet")
    n = len(fit)
    need(np.array_equal(np.r_[fit.Id,val.Id],d.meta.Id), "V5 manifest")
    y = fit.Response.to_numpy()
    outside = fit.outside.to_numpy()
    warm,blocks = vf.temporal_blocks(fit.start.to_numpy(),fit.end.to_numpy(),n,4,0)
    extra = ["rank_history_lgb","rank_history_specialist"]
    forecast = {k:np.full(n,np.nan) for k in extra}
    def train_pair(h,q,ranked,save=False):
        cols = ranked + d.history
        need(len(set(cols))==1018,"History width")
        x = d.frame[cols]
        path = dest/"rank_history_lgb.txt" if save else None
        p,_ = vm.fixed_lgb(x,y,h,q,d.cats,a,path)
        cat = [i for i,c in enumerate(cols) if c in d.cats]
        array = x.to_numpy(dtype=np.float32)
        path = dest/"rank_history_specialist.txt" if save else None
        special,reg = train_new("specialist",array,y,h[outside[h]],array[q],cols,cat,a,a.seed,path,fixed=True)
        return p,special,reg
    for j,(h,q) in enumerate(blocks):
        need(np.array_equal(q,np.flatnonzero(fit.fold==j+1)), "Wrong OOF fold")
        ranked = fs.fixed_scores(root,d.folder,h,a.threads).feature.tolist()[:700]
        state["folds"][j]["ranked700"] = ranked
        forecast[extra[0]][q],forecast[extra[1]][q],_ = train_pair(h,q,ranked)
    mask = fit.fold.to_numpy()>0
    need((~mask).sum()==len(warm) and all(np.array_equal(mask,np.isfinite(x))
                                         for x in forecast.values()),"OOF coverage")
    fit = fit.assign(**forecast)
    ens = state["ensembles"]
    ens["history_global"] = stack_fit(fit,y,["global_lgb","global_et",extra[0]],mask)
    ens["history_outside"] = stack_fit(fit,y,["global_lgb","global_et","specialist_lgb",
                                               "specialist_et"]+extra,mask & outside)
    ens["history_gate"] = dict(type="gate",present="history_global",absent="history_outside")
    # Estimate an operating threshold with meta-models fitted strictly on preceding folds.
    calibration = np.full(n,np.nan)
    for j,(h,q) in enumerate(blocks[1:],2):
        train = (fit.fold.to_numpy()>0)&(fit.fold.to_numpy()<j)&(fit.end.to_numpy()<fit.start.iloc[q].min())
        prev = {"history_gate":ens["history_gate"]}
        for name,ix in [("history_global",train),("history_outside",train & outside)]:
            prev[name] = stack_fit(fit,y,ens[name]["members"],ix)
        calibration[q] = compose("history_gate",{k:fit[k].to_numpy()[q] for k in
                        ens["history_outside"]["members"]},prev,~outside[q])
    used = np.isfinite(calibration)
    cut = operating_points(scan_thresholds(y[used],calibration[used]))["balanced"]["threshold"]
    state["oof_cut"] = dict(value=float(cut),n=int(used.sum()))
    fit["meta_forward"] = calibration
    q = np.arange(n,len(d.meta))
    val[extra[0]],val[extra[1]],state["models"][extra[1]] = train_pair(
        np.arange(n),q,d.ranks["ranked700"],True)
    for name in ("history_global","history_outside","history_gate"):
        val[name] = compose(name,val,ens,~val.outside.to_numpy())
    metrics = pd.read_csv(dest/"metrics.csv")
    dimensions = {k:1018 for k in extra}
    for k in ("history_global","history_outside","history_gate"):
        dimensions[k] = len(set(state["folds"][-1]["selected"]+d.ranks["ranked700"]+d.history))
    scores = {k:val[k].to_numpy() for k in dimensions}
    extended = vm.fixed_metrics(val,scores,dimensions)
    calibrated = vm.fixed_metrics(val,{"history_gate_oof":scores["history_gate"]},
                                  {"history_gate_oof":dimensions["history_gate"]},threshold=cut)
    old = metrics[~metrics.model.isin([*dimensions,"history_gate_oof"])].copy()
    old["threshold"] = .5
    pd.concat([old,extended,calibrated],ignore_index=True).to_csv(dest/"metrics.csv",index=False)
    fit.to_parquet(dest/"oof.parquet",index=False)
    val.to_parquet(dest/"validation.parquet",index=False)
    bm.put_json(dest/"stack.json",state)
    bm.put_json(dest/"00_summary.json",dict(files={p.name:sha(p) for p in dest.iterdir()
                                              if p.is_file() and p.name!="00_summary.json"}))


def fixed_completion_check(root,a):
    """Sensitivity to delayed record publication, using only prior completions."""
    d = vm.fixed_inputs(root)
    dest = root/"results/modeling/v5_history_1_1"
    vm.artifacts(dest)
    state = bm.read_json(dest/"stack.json")
    val = pd.read_parquet(dest/"validation.parquet")
    allowed = [k for k in d.history if "__product_started__" not in k and "__start__" not in k]
    need(len(allowed)==286,"Start-event exclusion")
    cols = d.ranks["top700"]+allowed
    h,q = np.arange(10182),np.arange(10182,11606)
    score,gain = vm.fixed_lgb(d.frame[cols],d.meta.Response.to_numpy(),h,q,d.cats,a,
                             dest/"completed_only.txt")
    state["completed_only"] = dict(columns=cols,used=int((gain>0).sum()))
    metrics = pd.read_csv(dest/"metrics.csv",float_precision="round_trip")
    rows = vm.fixed_metrics(val,dict(completed_only=score),dict(completed_only=len(cols)))
    pd.concat([metrics[metrics.model!="completed_only"],rows],ignore_index=True).to_csv(
        dest/"metrics.csv",index=False)
    val.assign(completed_only=score).to_parquet(dest/"validation.parquet",index=False)
    bm.put_json(dest/"stack.json",state)
    bm.put_json(dest/"00_summary.json",dict(files={p.name:sha(p) for p in dest.iterdir()
                                              if p.is_file() and p.name!="00_summary.json"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--models",default=",".join(NEW))
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--cat-device",choices=["cpu","cuda","gpu"],default="cpu")
    p.add_argument("--cat-negatives",type=int,default=180000)
    p.add_argument("--forest-negatives",type=int,default=100000)
    p.add_argument("--specialist-negatives",type=int,default=250000)
    p.add_argument("--cat-iterations",type=int,default=200)
    p.add_argument("--specialist-iterations",type=int,default=160)
    p.add_argument("--trees",type=int,default=160)
    p.add_argument("--forest-depth",type=int,default=18)
    p.add_argument("--select",choices=["ap","mcc","recall_1pct"],default="ap")
    p.add_argument("--diagnose-only",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--final",action="store_true")
    p.add_argument("--confirm-holdout",action="store_true")
    p.add_argument("--width",action="store_true",help="Exploratory width study using existing fold stores")
    p.add_argument("--view-base",type=Path)
    p.add_argument("--width-out",type=Path)
    p.add_argument("--thresholds",action="store_true",help="Audit saved W1-W3 predictions and evaluate thresholds")
    p.add_argument("--reproduce",help="Comma-separated reference experiments or report")
    p.add_argument("--reference-splits",default="W3")
    p.add_argument("--threshold-plots",action="store_true")
    p.add_argument("--verify-specialists",action="store_true")
    p.add_argument("--inventory-only",action="store_true",help="Verify W1-W3 inputs without scanning thresholds")
    p.add_argument("--fixed-history",action="store_true")
    p.add_argument("--outside-comparison", action="store_true")
    a=p.parse_args()
    if a.outside_comparison:
        return fixed_outside_comparison(a.root.resolve(), a)
    if a.fixed_history:
        need(not a.final and not a.confirm_holdout, "Validation only")
        fixed_stacking(a.root.resolve(),a)
        fixed_history_stack(a.root.resolve(),a)
        return fixed_completion_check(a.root.resolve(),a)
    if a.reproduce:
        competition_run(a)
        return
    if a.threshold_plots:
        threshold_figures(a.root.resolve()/"results/modeling/threshold_optimization")
        return
    if a.verify_specialists:
        replay_specialists(a.root.resolve()/"results/modeling")
        return
    if a.thresholds or a.inventory_only:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            threshold_evaluation(a.root.resolve(), a.inventory_only)
        return
    if a.width:
        run_width_existing(a);return
    if a.self_test:self_test();return
    a.root=a.root.resolve();a.models=list(dict.fromkeys(a.models.split(",")))
    if a.cat_device=="cuda":a.cat_device="gpu"
    need(a.models and set(a.models)<=set(NEW) and min(a.threads,a.trees,a.forest_depth,a.cat_iterations,a.specialist_iterations)>0
         and min(a.cat_negatives,a.forest_negatives,a.specialist_negatives)>=0,"Invalid arguments")
    if a.final:evaluate(a.root,a)
    elif a.diagnose_only:diagnose_only(a.root,a)
    else:train(a.root,a)



VIEW_ID="mv_20261228_01"
VIEW_BASE=["Numeric","Categorical","Temporal","Global"]
VIEW_BUDGETS=[.1,.2,.5,1.,2.,3.,5.,10.]


class ViewFold:
    """One compressed fold, one model resident at a time. No validation labels."""
    def __init__(self,rows,fold,out,threads=4,store=None):
        import feature_selection as fs
        import hashlib
        self.rows,self.fold=rows,fold
        self.dir=out/f"W{fold}"
        self.dir.mkdir(parents=True,exist_ok=True)
        self.store=out if store is None else Path(store)
        self.spec=bm.read_json(self.store/f"W{fold}"/"matrix.json")
        self.tr,self.te,cut=fs.forecast_indices(rows,fs.review_windows(rows),fold)
        self.use=np.r_[self.tr,self.te]
        need(cut==self.spec["cut"] and len(self.tr)==self.spec["train"] and
             hashlib.sha256(rows.Id.to_numpy()[self.use].tobytes()).hexdigest()==self.spec["row_digest"],"stale matrix")
        need(sha(self.store/f"W{fold}"/"data.zst")==self.spec["store_sha"],"damaged feature store")
        self.buf=(self.store/f"W{fold}"/"data.zst").read_bytes()
        ex=(self.dir/"extra.json")
        if ex.is_file():
            self.extra=bm.read_json(ex);self.exbuf=(self.dir/"extra.zst").read_bytes()
        else:self.extra=None;self.exbuf=None
        self.params=vm.defaults("lightgbm",SimpleNamespace(threads=threads,seed=42))
        self.params.update(zero_as_missing=True,histogram_pool_size=64,bin_construct_sample_cnt=40000)
        self.sets=self.spec["sets"]

    def column(self,name):
        import pyarrow as pa
        if name in self.spec["columns"]:
            off,size,_=self.spec["columns"][name]
            return np.frombuffer(pa.decompress(memoryview(self.buf)[off:off+size],len(self.use),codec="zstd"),np.uint8)
        if getattr(self,"extra",None) is not None and name in self.extra["columns"]:
            off,size,n=self.extra["columns"][name]
            return np.frombuffer(pa.decompress(memoryview(self.exbuf)[off:off+size],n*4,codec="zstd"),np.float32)
        raise KeyError(name)

    def run(self,name,feature_set=None,scheme="class",rounds=24,rate=1.,tune=None,cohort="all",early=0):
        import pyarrow as pa
        import psutil,time
        tic=time.perf_counter()
        fs=feature_set or name
        names=self.sets[fs]
        params=self.params.copy()
        if tune: params.update(tune)
        model=self.dir/(name+".txt")
        pred=self.dir/(name+".parquet")
        meta=self.dir/(name+".json")
        spec=dict(model=name,features=fs,columns=names,params=params,scheme=scheme,rounds=rounds,
                  fraction=rate,store_sha=self.spec["store_sha"],fold=self.fold)
        if cohort!="all": spec["cohort"]=cohort
        if early: spec["early"]=early
        if meta.exists():
            saved=bm.read_json(meta)
            need(saved["configuration"]==spec and saved["model_sha"]==sha(model) and saved["pred_sha"]==sha(pred),"checkpoint changed")
            return saved
        train=np.arange(len(self.tr))
        test=np.arange(len(self.tr),len(self.use))
        outside=self.rows.outside.to_numpy()[self.use]
        if fs=="Outside" or cohort=="outside":
            train=train[outside[train]]
            test=test[outside[test]]
        elif cohort=="present":
            train=train[~outside[train]]
            test=test[~outside[test]]
        y=self.rows.Response.to_numpy()[self.use[train]]
        if rate<1:
            keep=(y==1)|(np.random.default_rng(42).random(len(y))<rate)
            train=train[keep]
            y=y[keep]
        weights=np.where(y==1,1.,1./rate).astype(np.float32)
        if scheme=="scale":params["scale_pos_weight"]=5.
        elif scheme=="class":weights[y==1]*=5
        elif scheme=="cost":weights[y==1]*=12
        elif scheme=="sample":weights[y==1]*=np.where(outside[train][y==1],8.,3.)
        else:need(scheme=="natural" and rate==1.,"natural rows")
        # Do not serialize scale_pos_weight twice in the checkpoint contract.
        if scheme=="scale": spec["params"]={k:v for k,v in params.items() if k!="scale_pos_weight"}
        full=len(train)==len(self.tr) and len(test)==len(self.te)
        if full:
            table=pa.table({k:self.column(k) for k in names})
            x,v=table[:len(train)],table[len(train):]
        else:
            tt={};vv={}
            for k in names:
                c=self.column(k)
                tt[k],vv[k]=c[train],c[test]
            x,v=pa.table(tt),pa.table(vv)
        cats=[j for j,k in enumerate(names) if k.startswith(("native_","cross_","maskx_","catx_","numx_"))]
        stats=dict(configuration=spec,train_n=len(y),train_bad=int(y.sum()),test_n=len(test),
                   max_train_end=int(self.rows.end.to_numpy()[self.use[train]].max()),
                   min_test_start=int(self.rows.start.to_numpy()[self.use[test]].min()),load_seconds=time.perf_counter()-tic)
        if early:
            # Purged inner temporal split of the training window only; never forecast-fold labels.
            ends=self.rows.end.to_numpy()[self.use[train]]
            cut_inner=np.quantile(ends,.85,method="higher")
            inner=ends<cut_inner
            need(inner.any() and (~inner).any() and ends[inner].max()<=ends[~inner].min(),"inner purge")
            wi=weights.copy()
            wi[~inner]=1.
            ti=pa.array(np.flatnonzero(inner),type=pa.int64())
            to=pa.array(np.flatnonzero(~inner),type=pa.int64())
            p_in,gain,it=vm.train_model("lightgbm",x.take(ti),y[inner],x.take(to),y[~inner],names,cats,
                                       params,wi[inner],rounds,early,model,stats,balance=False)
            p=vm.predict_model("lightgbm",model,v,names,cats,params)
        else:
            p,gain,it=vm.train_model("lightgbm",x,y,v,None,names,cats,params,weights,rounds,0,model,stats,balance=False)
        result=pd.DataFrame({"Id":self.rows.Id.to_numpy()[self.use[test]],"prediction":p})
        result.to_parquet(pred,index=False)
        stats.update(model_sha=sha(model),pred_sha=sha(pred),iterations=it,gain=gain.tolist(),
                     peak_mib=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,seconds=time.perf_counter()-tic)
        bm.put_json(meta.with_suffix(".tmp"),stats)
        meta.with_suffix(".tmp").replace(meta)
        print(self.fold,name,len(y),len(names),round(stats["seconds"],2),int(stats["peak_mib"]),flush=True)
        return stats



def train_views(rows,out,folds=(1,2,3,4)):
    """Fixed design. Scores are persisted before any Validation assessment."""
    for f in folds:
        if not (out/f"W{f}"/"matrix.json").is_file():
            raise RuntimeError("Build fold matrix before training")
        model=ViewFold(rows,f,out)
        for name in [f"E0{j}" for j in range(10)]+["B_same","B_group","B_full",
                     "Enc_native","Enc_ordinal","Enc_count","Enc_frequency","Enc_woe",
                     "Small","Large",*VIEW_BASE,"Outside"]:
            model.run(name)
        for scheme in ("natural","scale","cost","sample"):
            model.run("Weight_"+scheme,"Numeric",scheme)
        del model
        gc.collect()



def view_predictions(rows,out,fold):
    """Reload actual held-forward scores and verify every checkpoint."""
    import feature_selection as fs
    w=fs.review_windows(rows)
    idx=np.flatnonzero(w==fold)
    test=rows.iloc[idx].reset_index(drop=True)
    d=out/f"W{fold}"
    pred={}
    for p in sorted(d.glob("*.json")):
        if p.stem=="matrix":continue
        info=bm.read_json(p)
        k=p.stem
        need(sha(p.with_suffix(".parquet"))==info["pred_sha"] and
             sha(p.with_suffix(".txt"))==info["model_sha"],"bad checkpoint "+k)
        data=pd.read_parquet(p.with_suffix(".parquet"))
        valid=test.outside.to_numpy() if k=="Outside" else np.ones(len(test),bool)
        aligned(data,test.Id.to_numpy()[valid])
        x=np.full(len(valid),np.nan)
        x[valid]=data.prediction
        need(np.isfinite(x[valid]).all(),"nonfinite")
        pred[k]=x
    need(set(VIEW_BASE+["Outside","Weight_sample"])<=pred.keys(),"unfinished fold")
    pred["OutsideGate"]=np.where(test.outside,pred["Outside"],pred["Numeric"])
    return test,pred


def forecast_stack(history,current,cut):
    """Fit on purged OOF only. Raw specialist scores are undefined when present."""
    import time,psutil
    start=time.perf_counter()
    y=history.Response.to_numpy()
    ok=history.end.to_numpy()<cut
    outside=history.outside.to_numpy()
    members=VIEW_BASE[:3]
    order=members+["Global","OutsideGate"]
    def merit(m):
        selected=top_mask(history[m].to_numpy()[ok],1)
        return int(y[ok][selected].sum()),int(y[ok][selected&outside[ok]].sum()),float(average_precision_score(y[ok],history[m].to_numpy()[ok]))
    best=max(VIEW_BASE,key=merit)
    pred={k:current[k].to_numpy() for k in order+["Outside"]}
    scores={k:history[k].to_numpy() for k in pred}
    weights=np.asarray([merit(k)[0] for k in members],float)
    ens={"Soft":dict(type="blend",members=members,weights=[1/3]*3),
         "Weighted":dict(type="blend",members=members,weights=(weights/weights.sum()).tolist()),
         "Stack":stack_fit(scores,y,members,ok),
         "StackPlusGlobal":stack_fit(scores,y,VIEW_BASE,ok),
         "StackCommonGate":stack_fit(scores,y,members+["OutsideGate"],ok)}
    def gate(name,inputs,absent):
        ens[name+"_A"]=stack_fit(scores,y,inputs,ok&~outside)
        ens[name+"_B"]=stack_fit(scores,y,absent,ok&outside)
        ens[name]=dict(type="gate",present=name+"_A",absent=name+"_B")
    gate("Gated",members,members+["Outside"])
    for m in members+["Outside"]:
        keep=[k for k in members if k!=m]
        gate("Drop_"+m,keep,keep+([] if m=="Outside" else ["Outside"]))
    scores["Soft"]=np.mean([scores[m] for m in members],axis=0)
    gate("CalSoft",["Soft"],["Soft"])
    # A second calibration layer may only learn from earlier OUT-OF-TIME meta predictions.
    if "Gated" in history and history.Gated.notna().any():
        scores["Gated"]=history.Gated.to_numpy()
        gate("CalGated",["Gated"],["Gated"])
    fitted=time.perf_counter()
    def past_rank(k):
        ref=np.sort(scores[k][ok])
        return (np.searchsorted(ref,pred[k],"left")+np.searchsorted(ref,pred[k],"right"))/(2*len(ref))
    result={"BestSingle":pred[best],"Rank":np.mean([past_rank(k) for k in members],axis=0)}
    for k in ens:
        if not k.endswith(("_A","_B")):
            result[k]=compose(k,pred,ens,~current.outside.to_numpy())
    need(all(np.isfinite(v).all() for v in result.values()),"meta score")
    state=dict(best_single=best,ensembles=ens,cut=int(cut),max_end=int(history.end[ok].max()),n=int(ok.sum()),
               train_seconds=fitted-start,inference_seconds=time.perf_counter()-fitted,
               peak_mib=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20)
    return result,state


def choose_views(frames):
    """Predeclared paired W2/W3 objective and stability gate, never Validation."""
    eligible=VIEW_BASE+["OutsideGate","BestSingle","Soft","Weighted","Rank","Stack","Gated","CalSoft",
                        "StackCommonGate","StackPlusGlobal"]
    metrics=[]
    for j,frame in enumerate(frames,1):
        y=frame.Response.to_numpy()
        ext=frame.outside.to_numpy()
        for k in frame.columns:
            if k in ("Id","Response","part","start","end","outside","fold","Outside") or frame[k].isna().any():continue
            p=frame[k].to_numpy()
            top=top_mask(p,1)
            metrics.append(dict(fold=j,model=k,tp=int(y[top].sum()),outside_tp=int(y[top&ext].sum()),
                                ap=average_precision_score(y,p),slots=int(top.sum())))
    table=pd.DataFrame(metrics)
    paired=table.query("fold>=2 and model in @eligible").groupby("model").agg(
        tp=("tp","sum"),outside_tp=("outside_tp","sum"),ap=("ap","mean")).sort_values(
        ["tp","outside_tp","ap"],ascending=False,kind="stable")
    a=table.pivot(index="model",columns="fold",values="tp")[[2,3]]
    def beats(key,ref):
        return bool((a.loc[key]>a.loc[ref]).all())
    fe=[k for k in a.index if k.startswith("E0") and k not in ("E00","E03","E08") and beats(k,"E00")]
    stack=[k for k in ("Stack","Gated","StackCommonGate","StackPlusGlobal")
           if beats(k,"Global") or beats(k,"BestSingle")]
    return dict(primary="sum TP at global ceil 1% in W2 and W3, then outside TP, then mean AP",
                eligible=eligible,winner=paired.index[0],ranking=paired.reset_index().to_dict("records"),
                fe_both=fe,stack_both=stack,peer_both=beats("E03","E00"),
                tuning_performance_gate=bool(fe and stack)),table


def temporal_views(rows,out,validation=False):
    """Generate W1 -> W2, W1:2 -> W3, W1:3 -> V meta predictions in sequence."""
    frames=[]
    for f in range(1,4+int(validation)):
        part,pred=view_predictions(rows,out,f)
        frame=pd.concat([part,pd.DataFrame(pred)],axis=1)
        frame["fold"]=f
        if frames:
            scores,model=forecast_stack(pd.concat(frames,ignore_index=True),frame,int(frame.start.min()))
            frame=pd.concat([frame,pd.DataFrame(scores)],axis=1)
            bm.put_json(out/f"meta_{f}.json",model)
        frames.append(frame)
        if f==3:
            lock,paired=choose_views(frames)
            if (out/"selection.json").exists():
                need(bm.read_json(out/"selection.json")==lock,"selection changed")
            paired.to_csv(out/"paired.csv",index=False)
            bm.put_json(out/"selection.json",lock)
            print(lock["winner"],lock["fe_both"],lock["stack_both"],flush=True)
            oof=pd.concat(frames,ignore_index=True)
            need(oof.Id.is_unique and set(oof.fold)=={1,2,3},"invalid OOF")
            oof.to_parquet(out/"fit_oof.parquet",index=False)
        if f==4:
            frame.to_parquet(out/"validation.parquet",index=False)
    return frames



def diversity_views(oof,out):
    """At one common inspection quota per fold. Oracle unions cost more."""
    import itertools
    from scipy.stats import rankdata
    pairs=[];uniques=[]
    for f,x in [*oof.groupby("fold"),("pooled",oof)]:
        bad=x.Response.to_numpy()==1
        outside=x.outside.to_numpy()
        names=VIEW_BASE+["OutsideGate"]
        p=x[names].to_numpy()
        flags=np.zeros_like(p,dtype=bool)
        for fold in x.fold.unique():
            ix=x.fold.to_numpy()==fold
            for j in range(len(names)):flags[ix,j]=top_mask(p[ix,j],1.)
        for cohort,group in [("all",np.ones(len(x),bool)),("outside",outside),("present",~outside)]:
            pearson=np.corrcoef(p[group].T)
            spearman=np.corrcoef(rankdata(p[group],axis=0).T)
            for i,j in itertools.combinations(range(len(names)),2):
                a,b=flags[:,i],flags[:,j]
                pairs.append(dict(fold=str(f),cohort=cohort,first=names[i],second=names[j],
                     pearson=pearson[i,j],spearman=spearman[i,j],disagreement=np.mean(a[group]!=b[group]),
                     both_error=np.sum(group&(a!=bad)&(b!=bad)),both_fp=np.sum(group&a&b&~bad),
                     both_fn=np.sum(group&~a&~b&bad),both_tp=np.sum(group&a&b&bad),
                     first_only=np.sum(group&a&~b&bad),second_only=np.sum(group&~a&b&bad)))
            for i,name in enumerate(names+["Oracle"]):
                a=flags[:,i] if i<len(names) else flags.any(axis=1)
                tp=int(np.sum(a&bad&group));n=int(np.sum(bad&group))
                uniques.append(dict(fold=str(f),cohort=cohort,model=name,slots=np.sum(group&a),tp=tp,
                               defects=n,recall=tp/n,unique_tp=np.sum(group&bad&a&(flags.sum(axis=1)==1)),
                               extra_vs_global=np.sum(group&bad&a&~flags[:,3])))
    pd.DataFrame(pairs).to_csv(out/"diversity.csv",index=False)
    pd.DataFrame(uniques).to_csv(out/"oracle.csv",index=False)


def frozen_scores(frame,out):
    """Validation only. Recompute the V6 heuristic strictly on the B side."""
    import advanced_feature_engineering as af
    scores={}
    for stage,filename,models in [
        ("baseline_lightgbm","04",{"V3":"lightgbm_w5"}),
        ("v4_modeling","05",{"V4":"stacking","V4_XGB":"xgboost__tuned","V4_WoE":"lightgbm__plus_woe"}),
        ("v5_modeling","07",{"V5_Cat":"catboost","V5_Gated":"stacking_gated","V5_Hybrid":"stacking_gated_v4"})]:
        dat=pd.read_parquet(out.parent/stage/(filename+"_validation_predictions.parquet"))
        aligned(dat,frame.Id.to_numpy(),frame.Response.to_numpy())
        scores.update({k:dat[v].to_numpy() for k,v in models.items()})
    groups=pd.read_parquet(af.RESEARCH_DIR/"retrospective_groups.parquet",columns=["Id","numeric_size"])
    data=groups.set_index("Id").loc[frame.Id]
    p=scores["V4"]
    scores["B_V6"]=(p-p.mean())/p.std()+2*(data.numeric_size.to_numpy()==2)
    return scores


def budget_masks(frame,stations=None):
    masks={"all":np.ones(len(frame),bool),"outside":frame.outside.to_numpy(),"present":~frame.outside.to_numpy()}
    if stations is not None:
        bits=stations.loc[frame.Id]
        for j in range(52): masks[f"S{j}"]=(bits.stations.to_numpy()&(1<<j))!=0
        for j in range(4): masks[f"L{j}"]=(bits.lines.to_numpy()&(1<<j))!=0
        cuts=np.quantile(frame.start,[.25,.5,.75],method="higher")
        for j in range(4):masks[f"time_{j+1}"]=np.searchsorted(cuts,frame.start,"right")==j
    return masks


def evaluate_views(out,validation=False):
    import advanced_feature_engineering as af
    data=pd.read_parquet(out/("validation.parquet" if validation else "fit_oof.parquet"))
    routes=pd.read_parquet(af.RESEARCH_DIR/"active_routes.parquet",columns=["Id","stations","lines"]).set_index("Id")
    if validation:
        for name,p in frozen_scores(data,out).items(): data[name]=p
        for file in sorted((out/"legacy").glob("*.parquet")):
            extra=pd.read_parquet(file)
            aligned(extra,data.Id.to_numpy())
            data[file.stem]=extra.prediction.to_numpy()
        prior=pd.read_parquet(out/"thresholds_oof.parquet")
        prior=prior[prior.split=="W23"]
        parts=[("Validation",data)]
    else:
        diversity_views(data,out)
        parts=[("W"+str(f),x) for f,x in data.groupby("fold")]+[("W23",data[data.fold>=2])]
    slices=[];thresholds=[];frozen=[]
    for split,frame in parts:
        y=frame.Response.to_numpy()
        tie=np.random.default_rng(42).permutation(len(y))
        groups=budget_masks(frame,routes if validation else None)
        for model in frame.columns:
            if model in ("Id","Response","start","end","outside","part","fold","Outside"): continue
            score=frame[model].to_numpy()
            if not np.isfinite(score).all(): continue
            rows=bm.slice_budgets(y,score,groups,VIEW_BUDGETS,tie)
            for r in rows:r.update(model=model,split=split)
            slices.extend(rows)
            if split in ("Validation","W23","W3"):
                stats,bb,tt=bm.score_diagnostics(y,score,model,SimpleNamespace(budgets=VIEW_BUDGETS),tie,True)
                bm.validate_metric_rows(y,score,bb,tt)
                need(all(r["tp"]==b["tp"] and np.isclose(r["ap"],stats["validation_ap"])
                         and np.isclose(r["roc_auc"],stats["validation_roc_auc"]) for r,b in zip(rows,bb)),"metric check")
                for t in tt:t.update(split=split,model=model)
                thresholds.extend(tt)
                if validation:
                    earlier=prior[prior.model==model]
                    for r in bm.frozen_thresholds(y,score,earlier.to_dict("records")):
                        r.update(model=model,split=split,origin="W23")
                        frozen.append(r)
        print("evaluated",split,len(slices),flush=True)
    suffix="validation" if validation else "oof"
    pd.DataFrame(slices).to_parquet(out/f"budgets_{suffix}.parquet",index=False)
    pd.DataFrame(thresholds).to_parquet(out/f"thresholds_{suffix}.parquet",index=False)
    if validation: pd.DataFrame(frozen).to_csv(out/"fixed_validation.csv",index=False)



def legacy_views(rows,out):
    """Retrospective, paired refits of the actual 400, never a source of OOF."""
    import data_understanding as du
    import pyarrow as pa,pyarrow.parquet as pq
    import time,psutil
    d=out/"legacy"
    d.mkdir(exist_ok=True)
    fold=ViewFold(rows,4,out)
    cols=pd.read_csv(du.PREP/"feature_selection/06_selected_features.csv")
    old=cols.feature.tolist()
    cats=np.flatnonzero(cols.kind=="nominal").tolist()
    need(len(old)==400 and len(cats)==5,"V3 baseline schema")
    params=fold.params.copy()
    params["zero_as_missing"]=False
    increments=fold.spec["increments"]
    ranking=pd.read_parquet(out/"screen.parquet").query("fold==4 and cohort=='outside' and kind!='mask'")
    shortlist=set(ranking.query("n_obs>=50 and levels>1 and worst_lift>=0.95").feature)
    increments[-1]=[k for k in fold.sets["Prior38"] if k.removeprefix("native_") in shortlist]
    plans={"Legacy_E00":[]}
    for j,g in enumerate(increments,1):plans[f"Legacy_E0{j}"]=g
    plans["Legacy_E08"]=list(dict.fromkeys(k for g in increments for k in g))
    plans["Legacy_E09"]=[k for k in fold.sets["E09"] if k.removeprefix("native_") not in old]
    plans["Legacy_B"]=[k for k in fold.sets["B_full"] if k.startswith("retro_")]
    if all((d/f"{k}.json").exists() for k in plans): return
    def read(g,ix):
        p=du.PREP/f"model_ready_dataset/datasets/{g}.parquet"
        need(np.array_equal(pq.read_table(p,columns=["Id"]).column(0).to_numpy(),rows.Id.to_numpy()[ix]),"V3 order")
        return pq.read_table(p,columns=old,use_threads=False,pre_buffer=False)
    x=read("fit",fold.tr)
    v=read("validation",fold.te)
    for name,more in plans.items():
        path=d/f"{name}.json"
        if path.exists():
            prev=bm.read_json(path)
            need(prev["pred_sha"]==sha(path.with_suffix(".parquet")) and prev["model_sha"]==sha(path.with_suffix(".txt")),"legacy checkpoint")
            continue
        tic=time.perf_counter()
        columns=old+more
        train=x;test=v
        categorical=cats.copy()
        for j,key in enumerate(more,400):
            col=fold.column(key)
            if key.startswith(("native_","cross_","maskx_","catx_","numx_")):categorical.append(j)
            values=pa.array(col,mask=col==0)
            train=train.append_column(key,values[:len(fold.tr)])
            test=test.append_column(key,values[len(fold.tr):])
        stats=dict(configuration=dict(model=name,columns=columns,features=name,params=params,rounds=24,
                   scheme="class",fold=4),train_n=len(fold.tr),test_n=len(fold.te),
                   train_bad=int(rows.Response.to_numpy()[fold.tr].sum()))
        pred,gain,it=vm.train_model("lightgbm",train,rows.Response.to_numpy()[fold.tr],test,None,columns,
                                   categorical,params,5.,24,0,path.with_suffix(".txt"),stats,balance=False)
        pd.DataFrame({"Id":rows.Id.to_numpy()[fold.te],"prediction":pred}).to_parquet(path.with_suffix(".parquet"),index=False)
        stats.update(pred_sha=sha(path.with_suffix(".parquet")),model_sha=sha(path.with_suffix(".txt")),
                     iterations=it,gain=gain.tolist(),peak_mib=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,
                     seconds=time.perf_counter()-tic)
        bm.put_json(path,stats)
        print(name,len(columns),round(stats["seconds"],2),int(stats["peak_mib"]),flush=True)
        del train,test
        gc.collect()


WIDTH_EXTRA=["retro_plant_same_start_common","retro_route_same_start_common",
             "retro_reference12_same_start_common","retro_start_b50_rank","retro_start_size","retro_start_rank",
             "graph_past_dist","graph_tie_component","anom_iso","batch_inferred_loo_prior"]



def width_store(rows, base, ext, out):
    """
    Build per-fold extra feature store.

    - Reuse existing mined features.
    - Fit clustering on training data.
    - Match cluster IDs to fold-1 reference.
    - Calculate distances in batches to reduce RAM.
    - Calculate cluster sizes using training rows only.

    Existing mined features require a separate leakage audit.
    """

    import gc
    import pyarrow as pa
    from sklearn.cluster import MiniBatchKMeans
    from scipy.optimize import linear_sum_assignment

    base = Path(base)
    ext = Path(ext)
    out = Path(out)

    out.mkdir(parents=True, exist_ok=True)

    BATCH_SIZE = 8192

    # ==================================================
    # 1. LOAD EXISTING MINED FEATURES
    # ==================================================

    mined = {}

    sources = [
        (
            "retro_extended.parquet",
            WIDTH_EXTRA[:6]
        ),
        (
            "graph_features.parquet",
            [
                "graph_past_dist",
                "graph_tie_component"
            ]
        ),
        (
            "anomaly_scores.parquet",
            ["anom_iso"]
        ),
        (
            "batch_features.parquet",
            ["batch_inferred_loo_prior"]
        )
    ]

    for filename, keys in sources:

        path = ext / filename

        need(
            path.is_file(),
            f"Missing feature file: {path}"
        )

        d = pd.read_parquet(
            path,
            columns=["Id"] + list(keys)
        )

        need(
            np.array_equal(
                d.Id.to_numpy(),
                rows.Id.to_numpy()
            ),
            f"Width mined alignment: {filename}"
        )

        for k in keys:
            mined[k] = d[k].to_numpy(
                dtype=np.float32
            )

        del d
        gc.collect()

    print(
        "[WIDTH] Loaded mined features:",
        len(mined),
        flush=True
    )

    # ==================================================
    # 2. LOAD ASSOCIATION RULES
    # ==================================================

    ar = pd.read_parquet(
        ext / "association_rules.parquet"
    )

    ar = ar[
        (ar.q < 0.05) &
        (ar.oot_lift > 1.3)
    ].sort_values(
        "oot_lift",
        ascending=False
    ).head(8).reset_index(drop=True)

    def item_mask(spec, st, mat, q0, names):

        out_m = np.ones(
            len(st),
            dtype=bool
        )

        for item in str(spec).split("|"):

            p = item.strip()

            if p.startswith("S") and p[1:].isdigit():

                station = int(p[1:])

                if not 0 <= station < 64:
                    raise ValueError(
                        f"Invalid station: {station}"
                    )

                out_m &= (
                    (
                        st >> np.uint64(station)
                    ) & np.uint64(1)
                ) > 0

            elif p.startswith("hi_"):

                j = names.index(p[3:])

                if j >= len(q0):
                    raise ValueError(
                        f"No threshold for {p}"
                    )

                out_m &= mat[:, j] >= q0[j]

            else:

                j = names.index(p)

                out_m &= mat[:, j] > 0

        return out_m

    # ==================================================
    # 3. LOAD PRODUCTION ROUTES
    # ==================================================

    import data_understanding as du

    routes = pd.read_parquet(
        du.EDA /
        "station_production_flow/active_routes.parquet",
        columns=[
            "Id",
            "stations",
            "route_prior"
        ]
    )

    need(
        np.array_equal(
            routes.Id.to_numpy(),
            rows.Id.to_numpy()
        ),
        "Width route alignment"
    )

    st = np.asarray(
        routes.stations.to_numpy(),
        dtype=np.uint64
    )

    route_prior = routes.route_prior.to_numpy(
        dtype=np.float32
    )

    del routes
    gc.collect()

    # ==================================================
    # 4. SELECT COMMON FEATURE REPRESENTATION
    # ==================================================

    specs = {
        f: bm.read_json(
            base / f"W{f}" / "matrix.json"
        )
        for f in (1, 2, 3, 4)
    }

    common = set.intersection(
        *[
            set(specs[f]["columns"])
            for f in (1, 2, 3, 4)
        ]
    )

    sensor_candidates = (
        "L1_S24_F1844",
        "L1_S24_F1723",
        "L1_S24_F1604",
        "L1_S24_F1695",
        "L1_S24_F1846",
        "L3_S29_F3407",
        "L3_S30_F3704",
        "L3_S33_F3859",
        "L3_S33_F3865",
        "L3_S34_F3876",
        "L3_S30_F3829",
        "L1_S24_F1700"
    )

    sens = [
        k for k in sensor_candidates
        if k in common
    ]

    aux = [
        k for k in specs[4]["columns"]
        if k in common
        and k.startswith(
            (
                "mask_line",
                "mask_station",
                "mask_numeric_",
                "mask_categorical_",
                "observed_"
            )
        )
    ][:16]

    aux += [
        k for k in specs[4]["columns"]
        if k in common
        and k.startswith("maskx_")
    ][:12]

    mnames = list(
        dict.fromkeys(sens + aux)
    )

    need(
        len(sens) > 0,
        "No common sensor features"
    )

    need(
        len(mnames) > 0,
        "Empty clustering representation"
    )

    print(
        "[WIDTH] Sensors:", len(sens),
        "| Auxiliary:", len(aux),
        "| Total:", len(mnames),
        flush=True
    )

    reference = {}
    diag = []

    outside = rows.outside.to_numpy()

    # ==================================================
    # 5. BUILD FEATURE STORE FOR EACH FOLD
    # ==================================================

    for f in (1, 2, 3, 4):

        print(
            f"\n[WIDTH] Building W{f}",
            flush=True
        )

        fold = ViewFold(
            rows,
            f,
            out,
            store=base
        )

        tr = fold.tr
        te = fold.te

        use = np.r_[tr, te]

        ntr = len(tr)

        need(
            ntr > 0,
            f"Empty training fold W{f}"
        )

        # ----------------------------------------------
        # 5.1. Build compact feature matrix
        # ----------------------------------------------

        mat = np.empty(
            (len(use), len(mnames)),
            dtype=np.float32
        )

        for j, name in enumerate(mnames):

            mat[:, j] = fold.column(name)

        # Quantile thresholds: training only

        q0 = np.nanquantile(
            mat[:ntr],
            0.75,
            axis=0
        )

        # Robust scaling: training only

        med = np.nanmedian(
            mat[:ntr],
            axis=0
        )

        med = np.where(
            np.isfinite(med),
            med,
            0.0
        )

        mad = np.nanmedian(
            np.abs(mat[:ntr] - med),
            axis=0
        ) * 1.4826

        mad = np.where(
            np.isfinite(mad) & (mad > 1e-8),
            mad,
            1.0
        )

        Z = np.empty_like(
            mat,
            dtype=np.float32
        )

        # Batch scaling to reduce temporary RAM

        for lo in range(
            0,
            len(mat),
            BATCH_SIZE
        ):

            hi = min(
                lo + BATCH_SIZE,
                len(mat)
            )

            z = (
                mat[lo:hi] - med
            ) / mad

            z = np.clip(
                z,
                -10,
                10
            )

            z[~np.isfinite(z)] = 0.0

            Z[lo:hi] = z

            del z

        # Preserve original clustering cohort

        fit_ix = np.arange(ntr)[
            ~outside[tr]
        ]

        need(
            len(fit_ix) >= 32,
            f"Insufficient clustering rows W{f}"
        )

        cols = {
            k: v[use]
            for k, v in mined.items()
        }

        # ----------------------------------------------
        # 5.2. Association features
        # ----------------------------------------------

        stations_fold = st[use]

        assoc_count = 0

        for i, rule in enumerate(ar.itertuples()):

            try:

                antecedent = item_mask(
                    rule.antecedent,
                    stations_fold,
                    mat,
                    q0,
                    mnames
                )

                consequent = item_mask(
                    rule.consequent,
                    stations_fold,
                    mat,
                    q0,
                    mnames
                )

                flag = antecedent & consequent

            except ValueError as exc:

                print(
                    "[WIDTH] Skip association:",
                    i,
                    str(exc),
                    flush=True
                )

                continue

            cols[f"assoc_{i:02d}"] = flag.astype(
                np.float32
            )

            assoc_count += 1

        print(
            f"[W{f}] Association features:",
            assoc_count,
            flush=True
        )

        # ----------------------------------------------
        # 5.3. MiniBatchKMeans
        # ----------------------------------------------

        for k in (16, 32):

            print(
                f"[W{f}] Fitting KMeans K={k}",
                flush=True
            )

            km = MiniBatchKMeans(
                n_clusters=k,
                batch_size=4096,
                n_init=3,
                random_state=42
            )

            km.fit(Z[fit_ix])

            C = km.cluster_centers_

            # ------------------------------------------
            # Match cluster IDs to reference fold
            # ------------------------------------------

            if k not in reference:

                match = np.arange(k)

                reference[k] = C.copy()

            else:

                ref = reference[k]

                cost = np.linalg.norm(
                    C[:, None, :] -
                    ref[None, :, :],
                    axis=2
                )

                r, c = linear_sum_assignment(
                    cost
                )

                match = np.empty(
                    k,
                    dtype=np.int32
                )

                match[r] = c

                del cost

            # ------------------------------------------
            # Predict cluster labels in batches
            # ------------------------------------------

            pred = np.empty(
                len(Z),
                dtype=np.int32
            )

            d1 = np.empty(
                len(Z),
                dtype=np.float32
            )

            d2 = np.empty(
                len(Z),
                dtype=np.float32
            )

            for lo in range(
                0,
                len(Z),
                BATCH_SIZE
            ):

                hi = min(
                    lo + BATCH_SIZE,
                    len(Z)
                )

                batch = Z[lo:hi]

                batch_pred = km.predict(batch)

                pred[lo:hi] = batch_pred

                # Only allocate distances for one batch

                distances = km.transform(batch)

                d1[lo:hi] = distances[
                    np.arange(len(batch)),
                    batch_pred
                ]

                nearest_two = np.partition(
                    distances,
                    kth=1,
                    axis=1
                )[:, :2]

                d2[lo:hi] = np.max(
                    nearest_two,
                    axis=1
                )

                del (
                    batch,
                    batch_pred,
                    distances,
                    nearest_two
                )

            lab = match[pred]

            # ------------------------------------------
            # Cluster size: training rows only
            # ------------------------------------------

            cnt = np.bincount(
                lab[fit_ix],
                minlength=k
            ).astype(np.float32)

            # ------------------------------------------
            # 5.4. Generate clustering features
            # ------------------------------------------

            cols[f"clus_k{k}_label"] = (
                lab.astype(np.float32)
            )

            cols[f"clus_k{k}_dist1"] = d1

            cols[f"clus_k{k}_dist2"] = d2

            cols[f"clus_k{k}_rel_dist"] = (
                d1 / (d2 + 1e-6)
            ).astype(np.float32)

            cols[f"clus_k{k}_size"] = (
                cnt[lab]
            )

            cols[f"clus_k{k}_density"] = (
                1.0 / (1.0 + d1)
            ).astype(np.float32)

            cols[f"clus_k{k}_route"] = (
                lab * route_prior[use]
            ).astype(np.float32)

            # Use actual auxiliary feature positions

            aux_start = len(sens)

            aux_end = min(
                aux_start + 16,
                Z.shape[1]
            )

            if aux_end > aux_start:

                miss_stat = Z[
                    :,
                    aux_start:aux_end
                ].mean(axis=1)

            else:

                miss_stat = np.zeros(
                    len(Z),
                    dtype=np.float32
                )

            cols[f"clus_k{k}_miss"] = (
                lab * miss_stat
            ).astype(np.float32)

            diag.append(
                dict(
                    fold=f,
                    k=k,
                    matched_to_reference=k,
                    n_train=int(len(fit_ix)),
                    n_features=len(mnames),
                    batch_size=BATCH_SIZE,
                    cluster_size_source="train_only"
                )
            )

            print(
                f"[W{f}] K={k} completed",
                flush=True
            )

            del (
                km,
                C,
                pred,
                lab,
                d1,
                d2,
                cnt,
                miss_stat
            )

            gc.collect()

        # ==================================================
        # 6. COMPRESS AND SAVE EXTRA FEATURE STORE
        # ==================================================

        target = out / f"W{f}"

        target.mkdir(
            parents=True,
            exist_ok=True
        )

        book = {}

        data_path = target / "extra.zst"
        temp_path = target / "extra.zst.tmp"

        # Write columns directly to disk.
        # Avoid keeping the compressed store in RAM.

        with temp_path.open("wb") as fp:

            for name, values in cols.items():

                v = np.ascontiguousarray(
                    values,
                    dtype=np.float32
                )

                need(
                    len(v) == len(use),
                    f"Invalid feature length: {name}"
                )

                raw = v.tobytes()

                comp = pa.compress(
                    pa.py_buffer(raw),
                    codec="zstd"
                ).to_pybytes()

                offset = fp.tell()

                fp.write(comp)

                book[name] = [
                    offset,
                    len(comp),
                    len(v)
                ]

                del v, raw, comp

        temp_path.replace(data_path)

        bm.put_json(
            target / "extra.json",
            dict(
                columns=book,
                store_sha=sha(data_path),
                rows=len(use),
                fold=f,
                train_rows=ntr,
                batch_size=BATCH_SIZE,
                scope="EXPLORATORY_RETROSPECTIVE"
            )
        )

        print(
            f"[W{f}] Saved {len(book)} features",
            flush=True
        )

        del (
            cols,
            mat,
            Z,
            fold,
            stations_fold,
            fit_ix
        )

        gc.collect()

    # ==================================================
    # 7. SAVE CLUSTER DIAGNOSTICS
    # ==================================================

    bm.put_json(
        out / "cluster_correspondence.json",
        diag
    )

    print(
        "\n[WIDTH] Extra feature store completed.",
        flush=True
    )

    return len(book)



def width_sets(rows,base,out,ext=None):
    """Nested width and feature-group sets, all selected from Fit W1-W3 only."""
    import data_understanding as du
    spec=bm.read_json(Path(base)/"W4"/"matrix.json")
    universe=list(spec["columns"])
    extra=list(bm.read_json(Path(out)/"W1"/"extra.json")["columns"])
    cand=bm.read_json((Path(ext) if ext else Path(out))/"candidate_features.json")
    A0=list(spec["sets"]["B_full"]);A1=A0+[c["feature"] for c in cand["new_candidates"]]
    O0=list(spec["sets"]["Outside"])
    screen=pd.read_parquet(du.EDA/"eda_final_conclusion"/"fit_candidates.parquet")
    ranked=screen[(screen.cohort=="outside")&screen.candidate].sort_values(
        ["min_ap_ratio","pilot","fit_mi"],ascending=False).signal.tolist()
    mapped=[]
    for f in ranked:
        for pre in ("native_","observed_","mask_","woe_","risk_","flow_","hist_","peer_","cross_",
                    "maskx_out_","catx_out_","numx_"):
            if pre+f in universe: mapped.append(pre+f);break
        if f in universe:mapped.append(f)
    mapped=list(dict.fromkeys([m for m in mapped if m not in O0]))
    O1=O0+mapped[:max(0,min(320,len(mapped)))]
    O2=list(dict.fromkeys(O1+[m for m in universe if m not in O1]+extra))
    def only(prefix):return [c for c in extra if c.startswith(prefix)]
    rel=[c for c in WIDTH_EXTRA if c in extra]
    clu=only("clus_");graph=only("graph_");assoc=only("assoc_")
    miss=[c for c in spec["sets"]["E02"] if c not in A0]
    groups={"G0":A0,"G1":A1,"G2":A0+rel,"G3":A0+clu,"G4":A0+graph,
            "G5":A0+assoc,"G6":A0+miss,"G7":list(dict.fromkeys(A0+rel+clu+graph+assoc+miss))}
    sets={"A0":A0,"A1":A1,"O0":O0,"O1":O1,"O2":O2,**groups}
    bm.put_json(Path(out)/"feature_sets.json",{k:dict(columns=v,count=len(v)) for k,v in sets.items()})
    return sets


def width_views(rows,base,out,sets,folds=(1,2,3,4)):
    """Controlled width + group ablation with identical LightGBM config, seed, weight and tie rules."""
    actual={}
    for f in folds:
        fold=ViewFold(rows,f,out,store=base)
        avail=set(fold.spec["columns"])|(set(fold.extra["columns"]) if fold.extra else set())
        fold.sets.update({k:[c for c in v if c in avail] for k,v in sets.items()})
        actual[f]={k:len(v) for k,v in fold.sets.items() if k in sets}
        for name in sets:
            fold.run(name,name,"class",24,1.,cohort="outside" if name.startswith("O") else "all")
        del fold
        gc.collect()
    bm.put_json(out/"width_actual_columns.json",actual)
    frames=[]
    for f in range(1,5):
        w=ViewFold(rows,f,out,store=base)
        part=rows.iloc[w.te][["Id","Response","start","end","outside"]].reset_index(drop=True)
        ix=pd.Index(part.Id);pred={}
        for name in sets:
            d=pd.read_parquet(w.dir/(name+".parquet"))
            need(d.Id.is_unique and np.isin(d.Id,part.Id).all(),"width Id")
            x=np.full(len(part),np.nan,np.float32);x[ix.get_indexer(d.Id)]=d.prediction.to_numpy()
            pred[name]=x
        fr=pd.concat([part,pd.DataFrame(pred)],axis=1);fr["fold"]=f
        frames.append(fr);del w
    oof=pd.concat(frames[:3],ignore_index=True);oof.to_parquet(out/"width_oof.parquet",index=False)
    val=frames[3];val.to_parquet(out/"width_validation.parquet",index=False)
    rec=[]
    for tag,frame in [("W1",frames[0]),("W2",frames[1]),("W3",frames[2]),("W23",oof[oof.fold>=2]),("Val",val)]:
        y=frame.Response.to_numpy();ext=frame.outside.to_numpy()
        for name in sets:
            s=frame[name].to_numpy();ok=np.isfinite(s)
            flags=top_mask(np.where(ok,s,-np.inf),1)
            tp=int(y[flags].sum());fp=int(flags.sum())-tp;fn=int(y.sum())-tp;tn=len(y)-tp-fp-fn
            prec=tp/(tp+fp);rc=tp/(tp+fn);f1=2*prec*rc/(prec+rc) if prec+rc else 0.
            mcc=(tp*tn-fp*fn)/np.sqrt(float(tp+fp)*float(tp+fn)*float(tn+fp)*float(tn+fn))
            ap=float(average_precision_score(y[ok],s[ok])) if 0<y[ok].sum()<ok.sum() else np.nan
            rec.append(dict(split=tag,model=name,columns=len(sets[name]),inspected=int(flags.sum()),
                            tp=tp,outside_tp=int((flags&ext&(y==1)).sum()),fp=fp,fn=fn,tn=tn,
                            precision=prec,recall=rc,f1=f1,mcc=mcc,ap=ap))
    tab=pd.DataFrame(rec);tab.to_csv(out/"width_scores.csv",index=False)
    return tab


FOCUS_CONFIGS=[("F02_r24","F02",24,"all",0),
               ("F02_r40","F02",40,"all",0),
               ("F02_r64","F02",64,"all",0),
               ("F02_early","F02",100,"all",20),
               ("Pres_r24","F02",24,"present",0),
               ("Pres_r40","F02",40,"present",0)]
FOCUS_ALPHA=[-.15,-.10,-.05,0.,.05,.10,.15,.20]


def focused_views(rows,base,out):
    """Focused 3-lever experiment: present-cohort specialist, maskx/numx extension,
    boosting rounds & purged inner early stopping. Selection strictly on W1..W3 FOLD
    OOF; Validation is opened only if the predeclared temporal gate passes.
    """
    import time,psutil
    tic=time.perf_counter()
    base,out=Path(base),Path(out)
    spec=bm.read_json(base/"W4"/"matrix.json")
    print("FOCUS reference W4 E02",len(spec["sets"]["E02"]),flush=True)
    def load_focus(fold):
        part=rows.iloc[fold.te][["Id","Response","start","end","outside"]].reset_index(drop=True)
        pred={}
        ix=pd.Index(part.Id)
        for name,*_ in FOCUS_CONFIGS:
            d=pd.read_parquet(fold.dir/(name+".parquet"))
            need(d.Id.is_unique and np.isin(d.Id,part.Id).all(),"focus Id alignment")
            x=np.full(len(part),np.nan,np.float32)
            x[ix.get_indexer(d.Id)]=d.prediction.to_numpy()
            pred[name]=x
        return part,pred
    frames=[]
    for f in (1,2,3):
        fold=ViewFold(rows,f,out,store=base)
        e02=set(fold.sets["E02"])
        extra=[c for c in fold.spec["columns"] if c not in e02 and c.startswith(("maskx_out_","numx_","observed_"))]
        focus_set=list(dict.fromkeys(list(fold.sets["E02"])+extra))
        fold.sets["F02"]=focus_set
        for name,fs,rounds,cohort,early in FOCUS_CONFIGS:
            fold.run(name,fs,"class",rounds,1.,None,cohort,early)
        part,pred=load_focus(fold)
        ref_part,ref=view_predictions(rows,base,f)
        aligned(ref_part,part.Id.to_numpy(),part.Response.to_numpy())
        frame=pd.concat([part,pd.DataFrame(pred),
                         pd.DataFrame({k:ref[k] for k in ("E00","E02")})],axis=1)
        frame["fold"]=f
        frames.append(frame)
        del fold
        gc.collect()
    oof=pd.concat(frames,ignore_index=True)
    oof.to_parquet(out/"focus_oof.parquet",index=False)
    # Predeclared Fit-internal gate: E02 reference on W2+W3, all at common ceil 1% per fold.
    def score_frame(fr,col):
        y=fr.Response.to_numpy();s=fr[col].to_numpy();ok=np.isfinite(s)
        flags=top_mask(np.where(ok,s,-np.inf),1)
        ext=fr.outside.to_numpy()
        return dict(tp=int(y[flags].sum()),outside_tp=int((flags&ext&(y==1)).sum()),
                    present_tp=int((flags&~ext&(y==1)).sum()),slots=int(flags.sum()),
                    ap=float(average_precision_score(y[ok],s[ok])) if 0<y[ok].sum()<ok.sum() else float("nan"))
    table=[]
    for col in ["E00","E02"]+[c[0] for c in FOCUS_CONFIGS]:
        for f in (1,2,3):
            row=dict(model=col,fold=f,**score_frame(oof[oof.fold==f],col));table.append(row)
        row=dict(model=col,fold="W23",**score_frame(oof[oof.fold>=2],col));table.append(row)
    scores=pd.DataFrame(table)
    scores.to_csv(out/"focus_oof_scores.csv",index=False)
    # Cohort-quota alpha: rank each branch against purged earlier OOF history only.
    def past_rank(ref,nxt):
        ref=np.sort(ref);return (np.searchsorted(ref,nxt,"left")+np.searchsorted(ref,nxt,"right"))/(2*max(1,len(ref)))
    def cohort_scores(history,current,present_col,outside_col,alpha):
        outside=current.outside.to_numpy()
        hp=history[~history.outside];ho=history[history.outside]
        sp=past_rank(hp[present_col].to_numpy(),current[present_col].to_numpy())
        so=past_rank(ho[outside_col].to_numpy(),current[outside_col].to_numpy())
        return np.where(outside,so,sp+alpha)
    alpha_rows=[]
    for alpha in FOCUS_ALPHA:
        res={}
        for f in (2,3):
            hist=oof[(oof.fold<f)&(oof.end<oof[oof.fold==f].start.min())]
            cur=oof[oof.fold==f]
            s=cohort_scores(hist,cur,"Pres_r24","F02_r24",alpha)
            flags=top_mask(s,1);y=cur.Response.to_numpy();ext=cur.outside.to_numpy()
            res[f]=dict(tp=int(y[flags].sum()),outside_tp=int((flags&ext&(y==1)).sum()),
                        present_tp=int((flags&~ext&(y==1)).sum()),slots=int(flags.sum()))
        alpha_rows.append(dict(alpha=alpha,W2_tp=res[2]["tp"],W3_tp=res[3]["tp"],
                               total_tp=res[2]["tp"]+res[3]["tp"],
                               outside_tp=res[2]["outside_tp"]+res[3]["outside_tp"]))
    alpha_table=pd.DataFrame(alpha_rows).sort_values(["total_tp","outside_tp"],ascending=False,kind="stable")
    alpha_table.to_csv(out/"focus_alpha.csv",index=False)
    best_alpha=float(alpha_table.iloc[0].alpha)
    direct=scores[(scores.fold=="W23")].set_index("model")
    e02_w=scores[scores.model=="E02"].set_index("fold")["tp"]
    beats=[m for m in [c[0] for c in FOCUS_CONFIGS]
           if all(scores[(scores.model==m)&(scores.fold==f)].tp.iloc[0]>e02_w[f] for f in (2,3))]
    alpha_both=bool(alpha_table.iloc[0].total_tp>int(e02_w[2]+e02_w[3]) and
                    alpha_table.iloc[0].W2_tp>=int(e02_w[2]) and alpha_table.iloc[0].W3_tp>=int(e02_w[3]))
    gate=bool(beats or alpha_both)
    verdict="CONTINUE_VALIDATION" if gate else "LOCK_E02"
    lock=dict(features=len(focus_set),extra=extra,gate=gate,verdict=verdict,
              beats_both_folds=beats,best_alpha=best_alpha,alpha_both=alpha_both,
              e02_W2=int(e02_w[2]),e02_W3=int(e02_w[3]),
              ranking=direct[["tp","outside_tp","present_tp","ap"]].sort_values("tp",ascending=False).to_dict("index"),
              seconds=round(time.perf_counter()-tic,1),peak_mib=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20)
    bm.put_json(out/"selection_focus.json",lock)
    print("FOCUS GATE",verdict,"beats",beats,"alpha",best_alpha,flush=True)
    if not gate:
        return lock
    fold=ViewFold(rows,4,out,store=base)
    e02=set(fold.sets["E02"])
    extra=[c for c in fold.spec["columns"] if c not in e02 and c.startswith(("maskx_out_","numx_","observed_"))]
    focus_set=list(dict.fromkeys(list(fold.sets["E02"])+extra))
    fold.sets["F02"]=focus_set
    for name,fs,rounds,cohort,early in FOCUS_CONFIGS:
        fold.run(name,fs,"class",rounds,1.,None,cohort,early)
    part,pred=load_focus(fold)
    ref_part,ref=view_predictions(rows,base,4)
    aligned(ref_part,part.Id.to_numpy(),part.Response.to_numpy())
    valid=pd.concat([part,pd.DataFrame(pred),
                     pd.DataFrame({k:ref[k] for k in ("E00","E02")})],axis=1)
    hist=oof.copy();hist["fold"]=hist.fold.astype(int)
    valid["FocusAlpha"]=cohort_scores(hist,valid,"Pres_r24","F02_r24",best_alpha)
    valid.to_parquet(out/"focus_validation.parquet",index=False)
    y=valid.Response.to_numpy();ext=valid.outside.to_numpy()
    vrows=[]
    for col in ["E00","E02"]+[c[0] for c in FOCUS_CONFIGS]+["FocusAlpha"]:
        s=valid[col].to_numpy();ok=np.isfinite(s);flags=top_mask(np.where(ok,s,-np.inf),1)
        tp=int(y[flags].sum());fp=int(flags.sum())-tp;fn=int(y.sum())-tp;tn=len(y)-tp-fp-fn
        prec=tp/(tp+fp);rec=tp/(tp+fn);f1=2*prec*rec/(prec+rec) if prec+rec else 0.
        mcc=(tp*tn-fp*fn)/np.sqrt(float(tp+fp)*float(tp+fn)*float(tn+fp)*float(tn+fn))
        vrows.append(dict(model=col,inspected=int(flags.sum()),tp=tp,fp=fp,fn=fn,tn=tn,
                          precision=prec,recall=rec,f1=f1,mcc=mcc,
                          ap=float(average_precision_score(y[ok],s[ok])),
                          present_tp=int((y[flags]&~ext).sum()),outside_tp=int((y[flags]&ext).sum())))
    validation=pd.DataFrame(vrows)
    validation.to_csv(out/"focus_validation_scores.csv",index=False)
    lock["validation"]=validation.set_index("model").to_dict("index")
    lock["seconds"]=round(time.perf_counter()-tic,1)
    lock["peak_mib"]=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20
    bm.put_json(out/"selection_focus.json",lock)
    print(validation[["model","tp","precision","recall","mcc","ap","outside_tp"]].round(5).to_string(index=False),flush=True)
    return lock


def mandatory_models(rows,base,out,feature_set="A1"):
    """All models required by the outline on one locked feature set, plus sampling/budget
    diagnostics and 20 typical cases. Sequential execution, sampled rows for dense learners.
    """
    import time,psutil,gc
    import pyarrow as pa
    from sklearn.ensemble import IsolationForest, RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
    from sklearn.neighbors import LocalOutlierFactor
    from catboost import CatBoostClassifier
    base,out=Path(base),Path(out)
    fold=ViewFold(rows,4,out,store=base)
    if feature_set not in fold.sets:
        fold.sets.update({k: v["columns"] for k, v in bm.read_json(out/"feature_sets.json").items()})
    names=fold.sets[feature_set]
    nf=len(fold.tr);nv=len(fold.te)
    yf=rows.Response.to_numpy()[fold.tr];yv=rows.Response.to_numpy()[fold.te]
    X=pa.table({k:fold.column(k) for k in names})
    xf,xv=X[:nf],X[nf:]
    cats=[j for j,k in enumerate(names) if k.startswith(("native_","cross_","maskx_","catx_","numx_"))]
    params=fold.params
    budget=bm.slice_budgets
    tie=np.random.default_rng(42).permutation(nv)
    scores={"LightGBM":None,"XGBoost":None,"CatBoost":None,"RandomForest":None,
            "GradientBoosting":None,"HistGradientBoosting":None,"IsolationForest":None,"LOF":None}
    ledger=[]
    def record(model,p,seconds,ram,n_train):
        flags=top_mask(p,1);tp=int(yv[flags].sum());fp=int(flags.sum())-tp
        fn=int(yv.sum())-tp;tn=nv-tp-fp-fn
        prec=tp/(tp+fp);rc=tp/(tp+fn);f1=2*prec*rc/(prec+rc) if prec+rc else 0.
        mcc=(tp*tn-fp*fn)/np.sqrt(float(tp+fp)*float(tp+fn)*float(tn+fp)*float(tn+fn))
        scores[model]=p
        ledger.append(dict(model=model,features=len(names),n_train=n_train,seconds=round(seconds,2),
                           peak_mib=round(ram,1),ap=float(average_precision_score(yv,p)),
                           tp=tp,fp=fp,fn=fn,tn=tn,precision=prec,recall=rc,f1=f1,mcc=mcc,
                           outside_tp=int((flags&rows.outside.to_numpy()[fold.te]&(yv==1)).sum())))
        print(model,"TP",tp,"AP",round(ledger[-1]["ap"],5),flush=True)
    tic=time.perf_counter()
    p,gain,it=vm.train_model("lightgbm",xf,yf,xv,None,names,cats,params,5.,24,0,out/"m_LightGBM.txt",balance=False)
    record("LightGBM",p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,len(yf))
    pd.DataFrame({"feature":names,"gain":gain.tolist()}).to_csv(out/"m_lightgbm_gain.csv",index=False)
    del p,gain;gc.collect()
    # XGBoost, CatBoost
    xp=vm.defaults("xgboost",SimpleNamespace(threads=4,seed=42,xgb_device="cpu"))
    tic=time.perf_counter()
    p,_,it=vm.train_model("xgboost",xf,yf,xv,None,names,cats,xp,5.,24,0,out/"m_XGBoost.ubj",balance=False)
    record("XGBoost",p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,len(yf))
    del p;gc.collect()
    neg=np.flatnonzero(yf==0);pos=np.flatnonzero(yf==1)
    rng=np.random.default_rng(42)
    def sampled(nneg):
        ix=np.r_[pos,rng.choice(neg,min(nneg,len(neg)),replace=False)]
        arr=X.take(pa.array(ix)).to_pandas().to_numpy(dtype=np.float32)
        return arr,yf[ix]
    tic=time.perf_counter()
    Xc,yc=sampled(180000)
    cb=CatBoostClassifier(iterations=200,depth=6,learning_rate=0.06,l2_leaf_reg=8,
                          loss_function="Logloss",random_seed=42,thread_count=4,verbose=False,
                          class_weights=[1.,5.],allow_writing_files=False)
    cb.fit(Xc,yc)
    xv_np=xv.to_pandas().to_numpy(dtype=np.float32)
    p=cb.predict_proba(xv_np)[:,1]
    record("CatBoost",p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,len(yc))
    del Xc,yc,xv_np,p,cb;gc.collect()
    # RandomForest + GradientBoosting on 100k/60k negatives + all positives
    for model,nneg,params_d in [("RandomForest",100000,dict(n_estimators=120,max_depth=16,min_samples_leaf=10,max_features="sqrt")),
                                ("GradientBoosting",60000,dict(n_estimators=80,max_depth=3,learning_rate=0.08,subsample=0.8))]:
        tic=time.perf_counter();Xc,yc=sampled(nneg)
        clf=(RandomForestClassifier(**params_d,class_weight={0:1.,1:5.},random_state=42,n_jobs=2)
             if model=="RandomForest" else GradientBoostingClassifier(**params_d,random_state=42))
        clf.fit(Xc,yc)
        p=np.zeros(nv,np.float32)
        for lo in range(0,nv,25000):
            z=xv[lo:lo+25000].to_pandas().to_numpy(dtype=np.float32)
            p[lo:lo+len(z)]=clf.predict_proba(z)[:,1]
        record(model,p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,len(yc))
        del Xc,yc,p,clf;gc.collect()
    # HistGradientBoosting on full natural Fit with class weight
    tic=time.perf_counter()
    Xh=xf.to_pandas().to_numpy(dtype=np.float32)
    hgb=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=31,learning_rate=0.08,
                                       l2_regularization=5.,class_weight={0:1.,1:5.},random_state=42,early_stopping=False)
    hgb.fit(Xh,yf)
    p=np.zeros(nv,np.float32)
    for lo in range(0,nv,25000):
        p[lo:lo+25000]=hgb.predict_proba(xv[lo:lo+25000].to_pandas().to_numpy(dtype=np.float32))[:,1]
    record("HistGradientBoosting",p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,len(yf))
    del Xh,p,hgb;gc.collect()
    # IsolationForest & LOF on NORMAL products only, compact 40-dim representation
    compact=[k for k in ("L1_S24_F1844","L1_S24_F1723","L1_S24_F1604","L1_S24_F1695",
             "L1_S24_F1846","L3_S29_F3407","L3_S30_F3704","L3_S33_F3859","L3_S33_F3865",
             "L3_S34_F3876","L3_S30_F3829","L1_S24_F1700") if k in names]
    compact+=[k for k in names if k.startswith(("mask_line","mask_station","mask_numeric_","observed_"))][:20]
    Z=np.column_stack([fold.column(k).astype(np.float32) for k in compact])
    zf=Z[:nf][yf==0]
    med=np.nanmedian(zf,axis=0);mad=np.nanmedian(np.abs(zf-med),axis=0)*1.4826
    mad=np.where(np.isfinite(mad)&(mad>1e-8),mad,1.)
    Zn=np.clip((Z-med)/mad,-10,10);Zn[~np.isfinite(Zn)]=0.
    zval=Zn[nf:]
    tic=time.perf_counter()
    iso=IsolationForest(n_estimators=100,max_samples=4096,contamination="auto",random_state=42,n_jobs=2).fit(Zn[:nf][yf==0])
    p=-iso.score_samples(zval).astype(np.float32)
    record("IsolationForest",p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,int((yf==0).sum()))
    del iso,p;gc.collect()
    tic=time.perf_counter()
    nsub=rng.choice(np.flatnonzero(yf==0),min(50000,len(zf)),replace=False)
    lof=LocalOutlierFactor(n_neighbors=20,novelty=True,n_jobs=2).fit(Zn[:nf][nsub])
    p=-lof.score_samples(zval).astype(np.float32)
    record("LOF",p,time.perf_counter()-tic,getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,len(nsub))
    del lof,p,Z,Zn,zf,zval;gc.collect()
    # Label-count / sampling ablation on LightGBM (fixed config, only weight/rate varies)
    sampling=[]
    for pw in (1.,5.,10.,20.):
        for rate in (1.,.5,.25,.1):
            keep=(yf==1)|(rng.random(len(yf))<rate)
            w=np.where(yf[keep]==1,pw,1./rate).astype(np.float32)
            mpath=out/f"m_samp_w{int(pw)}_r{str(rate).replace('.','p')}.txt"
            tic=time.perf_counter()
            p,gain,it=vm.train_model("lightgbm",xf.take(pa.array(np.flatnonzero(keep))),yf[keep],xv,None,names,cats,params,w,24,0,mpath,balance=False)
            fl=top_mask(p,1);tp=int(yv[fl].sum())
            sampling.append(dict(pos_weight=pw,neg_rate=rate,train_n=int(keep.sum()),
                                 train_bad=int(yf[keep].sum()),ap=float(average_precision_score(yv,p)),
                                 tp=tp,precision=tp/int(fl.sum()),recall=tp/int(yv.sum()),
                                 seconds=round(time.perf_counter()-tic,1)))
            del p,gain;gc.collect()
    pd.DataFrame(sampling).to_csv(out/"m_sampling.csv",index=False)
    # Budget curves for all models
    groups={"all":np.ones(nv,bool),"outside":rows.outside.to_numpy()[fold.te],
            "present":~rows.outside.to_numpy()[fold.te]}
    brows=[]
    for model,p in scores.items():
        brows.extend(dict(model=model,**r) for r in budget(yv,p,groups,[.1,.2,.5,1.,2.,3.,5.,10.],tie))
    pd.DataFrame(brows).to_parquet(out/"m_budgets.parquet",index=False)
    pd.DataFrame(ledger).to_csv(out/"m_summary.csv",index=False)
    # 20 typical cases: 10 TP + 10 FN of best model by AP
    best=max(scores,key=lambda k:ledger[[r["model"] for r in ledger].index(k)]["ap"])
    p=scores[best];fl=top_mask(p,1)
    tp_ids=np.flatnonzero(fl&(yv==1))[:10];fn_ids=np.flatnonzero(~fl&(yv==1))[:10]
    case=rows.iloc[fold.te].iloc[np.r_[tp_ids,fn_ids]][["Id","Response","start","end","outside"]].copy()
    case["outcome"]=["TP"]*len(tp_ids)+["FN"]*len(fn_ids);case["model"]=best;case["score"]=p[np.r_[tp_ids,fn_ids]]
    for k in ["L3_S32_F3850","L1_S24_F1844","L3_S29_F3407","L3_S33_F3859"]:
        if k in names:case[k]=fold.column(k)[nf:][np.r_[tp_ids,fn_ids]].astype(np.float32)
    for k in ["retro_plant_same_start_common","clus_k32_label"]:
        if k in names:case[k]=fold.column(k)[nf:][np.r_[tp_ids,fn_ids]]
    case.to_parquet(out/"m_typical_cases.parquet",index=False)
    bm.put_json(out/"m_models.json",dict(feature_set=feature_set,features=len(names),best_ap=best,
        models=ledger,sampling=sampling,seconds=round(time.perf_counter()-tic,1)))
    return ledger


def view_artifacts(out):
    """Resource ledger, availability classification and standard plots for locked view runs.

    Reads checkpoints and validation scores only; never retrains or revises a model choice.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    records=[]
    for j in range(1,5):
        d=out/f"W{j}"
        for meta in sorted(d.glob("*.json")):
            if meta.stem=="matrix":continue
            s=bm.read_json(meta)
            cfg=s["configuration"]
            records.append(dict(fold=j,model=meta.stem,feature_set=cfg["features"],
                                columns=len(cfg["columns"]),scheme=cfg["scheme"],
                                rounds=cfg["rounds"],train_n=s["train_n"],train_bad=s["train_bad"],
                                test_n=s["test_n"],iterations=s["iterations"],seconds=s["seconds"],
                                peak_mib=s["peak_mib"],max_train_end=s["max_train_end"],
                                min_test_start=s["min_test_start"]))
    if not (out/"fit_oof.parquet").is_file():
        raise RuntimeError("Temporal OOF not yet generated")
    meta=bm.read_json(out/"meta_4.json")
    for name in ("train_seconds","inference_seconds","peak_mib"):
        records.append(dict(fold=4,model="MetaStack",feature_set=name,columns=len(VIEW_BASE),
                            scheme="temporal_oof",rounds=1,train_n=meta["n"],train_bad=0,test_n=234178,
                            iterations=1,seconds=meta[name],peak_mib=meta["peak_mib"],
                            max_train_end=meta["max_end"],min_test_start=99142))
    pd.DataFrame(records).to_csv(out/"resources.csv",index=False)
    cols=list(bm.read_json(out/"W4/matrix.json")["columns"])
    rows=[]
    for c in cols:
        if c.startswith("retro_") or "same_start" in c: status="RETROSPECTIVE_ONLY"
        elif c.startswith(("hist_","flow_","peer_","risk_","num_","cross_")): status="AS_OF"
        else: status="UNVERIFIED"
        rows.append(dict(feature=c,status=status))
    for c,note in [("Id","Identifier used only as alignment key"),("Response","Target"),
                   ("id_order","Forbidden Id-order proxy"),("neighbor_response","Forbidden neighbour label"),
                   ("conflict_pair_flag","Forbidden conflicting-label pair flag"),
                   ("lead_lag_response","Forbidden target lead/lag")]:
        rows.append(dict(feature=c,status="FORBIDDEN"))
    pd.DataFrame(rows).to_csv(out/"availability.csv",index=False)
    valid=pd.read_parquet(out/"validation.parquet")
    y=valid.Response.to_numpy()
    lock=bm.read_json(out/"selection.json")
    names=VIEW_BASE+["Stack","Gated","Global","BestSingle","B_full","OutsideGate","V4","V3","V5_Cat","B_V6"]
    names=[k for k in dict.fromkeys(names) if k in valid]
    fig,ax=plt.subplots(figsize=(8.5,5.5))
    for k in names:
        p=valid[k].to_numpy()
        if not np.isfinite(p).all():continue
        pr,rc,_=precision_recall_curve(y,p)
        ax.plot(rc,pr,label=k,lw=1.6 if k in (lock["winner"],"V4","V5_Cat") else .9,alpha=.9)
    ax.axhline(y.mean(),ls="--",c="k",lw=.8,label=f"Prevalence {y.mean():.4%}")
    ax.set(xlabel="Recall",ylabel="Precision",title="Validation precision-recall: multi-view vs frozen V3-V5")
    ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/"P01_precision_recall.png",dpi=150);plt.close(fig)
    thr=pd.read_parquet(out/"thresholds_validation.parquet")
    win=lock["winner"]
    row=thr[(thr.model==win)&(thr.rule=="max_mcc")].iloc[0]
    cm=np.array([[int(row.tn),int(row.fp)],[int(row.fn),int(row.tp)]],int)
    fig,ax=plt.subplots(figsize=(5.4,4.4))
    ax.imshow(np.log1p(cm),cmap="Blues")
    for i in range(2):
        for j in range(2):ax.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",
                                  color="white" if cm[i,j]==cm.max() else "black")
    ax.set_xticks([0,1],["Predicted good","Predicted defect"])
    ax.set_yticks([0,1],["Actual good","Actual defect"])
    ax.set_title(f"Validation confusion: {win} @ max MCC {row.mcc:.4f}")
    fig.tight_layout();fig.savefig(out/"P02_confusion_matrix.png",dpi=150);plt.close(fig)
    gain=[]
    for k in VIEW_BASE+["Outside"]:
        cfg=bm.read_json(out/f"W4/{k}.json")
        for f,g in zip(cfg["configuration"]["columns"],cfg["gain"]):gain.append((k,f,g))
    g=pd.DataFrame(gain,columns=["model","feature","gain"]).groupby("feature").gain.sum().nlargest(20).sort_values()
    fig,ax=plt.subplots(figsize=(9.5,max(4.5,len(g)*.3+1)))
    ax.barh(g.index,g.to_numpy(),color="#2874A0")
    ax.set(xlabel="Total LightGBM gain across W4 experts",title="Feature importance (W4)")
    fig.tight_layout();fig.savefig(out/"P03_feature_importance.png",dpi=150);plt.close(fig)
    d=pd.read_csv(out/"diversity.csv").query("fold=='pooled' and cohort=='all'")
    mat=d.pivot(index="first",columns="second",values="spearman")
    view_names=list(VIEW_BASE)+["OutsideGate"]
    full=pd.DataFrame(np.eye(len(view_names)),index=view_names,columns=view_names)
    full=full.combine_first(mat).fillna(0)
    fig,ax=plt.subplots(figsize=(6.5,5.5))
    im=ax.imshow(full.to_numpy(),cmap="coolwarm",vmin=0,vmax=1)
    ax.set_xticks(range(len(full)),full.columns,rotation=45,ha="right",fontsize=8)
    ax.set_yticks(range(len(full)),full.index,fontsize=8)
    ax.set_title("Model diversity: Spearman correlation of scores")
    fig.colorbar(im,ax=ax,shrink=.8);fig.tight_layout()
    fig.savefig(out/"P04_model_diversity.png",dpi=150);plt.close(fig)
    o=pd.read_csv(out/"oracle.csv").query("fold=='pooled' and cohort=='outside'").set_index("model")
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    q=o[["tp","extra_vs_global"]].sort_values("tp")
    q.plot(kind="barh",ax=ax,color=["#2874A0","#C0603B"])
    ax.set(xlabel="Defects detected at common 1% quota",title="Outside F3850: TP and complement vs Global")
    ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/"P05_error_overlap.png",dpi=150);plt.close(fig)
    return dict(resources=len(records),availability=len(rows),plots=5,
                winner=win,threshold=float(row.score_threshold),mcc=float(row.mcc))




def run_width_existing(a):
    """Group feature ablation on existing fold-local stores."""
    import data_understanding as du
    from sklearn.metrics import (
        precision_recall_curve,
        matthews_corrcoef
    )

    root = a.root.resolve()

    need(
        root == du.ROOT.resolve(),
        "Run from original project root"
    )

    base = (
        a.view_base or root / "results/modeling" / VIEW_ID
    ).resolve()

    out = (
        a.width_out or
        root / "results/modeling/group_ablation"
    ).resolve()

    need(
        out != base and not out.is_relative_to(base),
        "Use separate output directory"
    )

    out.mkdir(parents=True, exist_ok=True)

    rows, _ = du.active_rows()

    records = []
    feature_records = []

    forbidden = {
        "Id", "Response", "id_order",
        "neighbor_response",
        "conflict_pair_flag",
        "lead_lag_response"
    }

    # Only W1-W3 for exploratory group selection.
    for f in (1, 2, 3):

        fold = ViewFold(
            rows, f, out,
            threads=a.threads,
            store=base
        )

        need(
            fold.extra is None,
            "Unexpected extra feature cache"
        )

        universe = [
            k for k in fold.spec["columns"]
            if k not in forbidden
        ]

        anchor = list(fold.sets["Outside"])

        need(
            set(anchor) <= set(universe),
            "Missing or forbidden anchor"
        )

        candidates = [
            k for k in universe
            if k not in anchor
        ]

        groups = {
            "E1_same_start": [
                k for k in candidates
                if "same_start" in k.lower()
            ],

            "E2_numeric_interaction": [
                k for k in candidates
                if k.startswith("numx_")
            ],

            "E3_cross_modality": [
                k for k in candidates
                if k.startswith(
                    ("cross_", "maskx_", "catx_")
                )
            ],

            "E4_peer_history": [
                k for k in candidates
                if k.startswith("peer_")
            ],

            "E5_woe": [
                k for k in candidates
                if k.startswith("woe_")
            ],

            "E6_cluster_graph": [
                k for k in candidates
                if k.startswith(
                    ("cluster_", "graph_")
                )
            ],

            "E7_other_retro": [
                k for k in candidates
                if k.startswith("retro_")
                and "same_start" not in k.lower()
            ],

            "E8_association": [
                k for k in candidates
                if k.startswith("assoc_")
            ],

            "E9_missing": [
                k for k in candidates
                if k.startswith(
                    ("missing_", "mask_")
                )
            ]
        }

        experiments = {
            "E0_baseline": anchor
        }

        for name, extra in groups.items():

            print(
                f"W{f} {name}: "
                f"{len(extra)} additional features",
                flush=True
            )

            if not extra:
                print("SKIPPED: no available columns")
                continue

            experiments[name] = list(
                dict.fromkeys(anchor + extra)
            )

        experiments["E10_combined"] = list(
            dict.fromkeys(
                anchor + [
                    k
                    for group in groups.values()
                    for k in group
                ]
            )
        )

        for name, cols in experiments.items():

            fold.sets[name] = cols

            print(
                f"\nW{f} | {name} | "
                f"{len(cols)} features",
                flush=True
            )

            fold.run(
                name,
                name,
                "class",
                24,
                1.,
                cohort="outside"
            )

            pred = pd.read_parquet(
                fold.dir / (name + ".parquet")
            )

            part = rows.iloc[fold.te].set_index("Id")
            part = part[part.outside]

            need(
                pred.Id.is_unique
                and set(pred.Id) == set(part.index),
                "Prediction cohort mismatch"
            )

            y = part.loc[
                pred.Id, "Response"
            ].to_numpy()

            p = pred.prediction.to_numpy()

            need(
                0 < y.sum() < len(y),
                "Both classes required"
            )

            pr, rc, thr = precision_recall_curve(y, p)

            f1 = np.divide(
                2 * pr * rc,
                pr + rc,
                out=np.zeros_like(pr),
                where=pr + rc > 0
            )

            j = int(np.argmax(f1[:-1]))

            result = dict(
                fold=f,
                model=name,
                columns=len(cols),
                added=len(cols) - len(anchor),
                rows=len(y),
                defects=int(y.sum()),
                ap=float(
                    average_precision_score(y, p)
                ),
                max_f1=float(f1[j]),
                precision_at_max_f1=float(pr[j]),
                recall_at_max_f1=float(rc[j]),
                mcc_at_max_f1=float(
                    matthews_corrcoef(y, p >= thr[j])
                ),
                scope="EXPLORATORY_RETROSPECTIVE",
                threshold_selected_on_scored_fold=True
            )

            for budget in (
                0.1, 0.2, 0.5, 1, 2, 3, 5, 10
            ):

                flags = top_mask(p, budget)

                tp = int(y[flags].sum())
                inspected = int(flags.sum())

                precision = tp / max(inspected, 1)
                recall = tp / int(y.sum())

                score = (
                    2 * precision * recall /
                    max(precision + recall, 1e-12)
                )

                suffix = str(budget).replace(".", "p")

                result[f"tp_{suffix}pct"] = tp
                result[f"precision_{suffix}pct"] = precision
                result[f"recall_{suffix}pct"] = recall
                result[f"f1_{suffix}pct"] = score

            records.append(result)

            for col in cols:
                feature_records.append({
                    "fold": f,
                    "model": name,
                    "feature": col,
                    "is_added": col not in anchor
                })

            pd.DataFrame(records).to_csv(
                out / "group_scores.csv",
                index=False
            )

            pd.DataFrame(feature_records).to_csv(
                out / "group_features.csv",
                index=False
            )

            print(
                f"AP={result['ap']:.6f} | "
                f"Max F1={result['max_f1']:.4f} | "
                f"TP@1%={result['tp_1pct']}",
                flush=True
            )

        del fold
        gc.collect()

    df = pd.DataFrame(records)

    summary = df.groupby("model").agg(
        folds=("fold", "nunique"),
        mean_columns=("columns", "mean"),
        mean_added=("added", "mean"),
        mean_ap=("ap", "mean"),
        std_ap=("ap", "std"),
        mean_max_f1=("max_f1", "mean"),
        mean_mcc=("mcc_at_max_f1", "mean"),
        mean_precision_1pct=("precision_1pct", "mean"),
        mean_recall_1pct=("recall_1pct", "mean"),
        total_tp_1pct=("tp_1pct", "sum")
    ).reset_index()

    summary = summary.sort_values(
        ["folds", "mean_ap"],
        ascending=[False, False]
    )

    summary.to_csv(
        out / "group_summary.csv",
        index=False
    )

    print("\nGROUP ABLATION SUMMARY")
    print(summary.to_string(index=False))
    print("\nResults:", out, flush=True)



THRESHOLD_BUDGETS = (.05, .1, .2, .3, .5, .75, 1., 1.5, 2., 3., 5., 10., 15., 20.)
SPECIALISTS = {"RF_Global": ".joblib", "XGB_Numeric": ".json",
               "CAT_Categorical": ".cbm", "HIST_Temporal": ".joblib"}
GATES = ("S2_Original", "S9_No_Association", "S14_Compact", "S16_Weak_Reg")
EXPERTS = {"E1": ("group_ablation", "E1_same_start"),
           "E14B": ("anomaly_ablation", "E14B_graph_anomaly"),
           "E12": ("graph_ablation", "E12_graph"),
           "E13": ("association_ablation", "E13_assoc")}


def checked_scores(path, ref):
    frame = pd.read_parquet(path, columns=["Id", "prediction"])
    need(frame.Id.is_unique and len(frame) == len(ref) and ref.Id.is_unique, str(path))
    frame = frame.set_index("Id").loc[ref.Id].reset_index()
    aligned(frame, ref.Id.to_numpy())
    p = frame.prediction.to_numpy(dtype=float)
    need(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid score " + str(path))
    return p


def threshold_inputs(base, out):
    """Only the original Fit OOF file supplies labels. Never call active_rows here."""
    from scipy.special import expit
    cols = ["Id", "fold", "outside", "Response"]
    source = base / VIEW_ID
    x = pd.read_parquet(source / "fit_oof.parquet", columns=cols+["start","end","part","B_full"])
    need(x.Id.is_unique and not x.isna().any().any() and (x.part == 0).all()
         and x.Response.isin([0,1]).all() and set(x.fold)=={1,2,3}
         and x.outside.dtype == bool and (x.start <= x.end).all(), "Unexpected OOF reference")
    stack = base / "stacking_refinement"
    for p in (base/"multiview_stacking/aligned_oof.parquet", stack/"extended_oof.parquet"):
        z = pd.read_parquet(p)
        need(len(z)==len(x) and z.Id.is_unique, "OOF keys")
        z = z.set_index("Id").loc[x.Id].reset_index()
        for k in cols:
            need(np.array_equal(z[k], x[k]), "OOF mismatch " + k)
        for k in z.columns.difference(cols):
            if k in x:
                need(np.array_equal(x[k], z[k], equal_nan=True), k)
            x[k] = z[k]
    need(np.array_equal(x.B_full, x.LGB_B_full), "B_full alias")
    best = bm.read_json(base/"optuna_b_full/best_params.json")
    trials = pd.read_csv(base/"optuna_b_full/optuna_trials.csv")
    need(best["trial"]==trials.loc[trials.value.idxmax(),"number"]==18 and
         (trials.state=="COMPLETE").sum()==30, "Trial selection")
    coef = pd.read_csv(stack/"stacking_coefficients.csv")
    replay = out/"specialist_replay.csv"
    verified = pd.read_csv(replay) if replay.exists() else pd.DataFrame()
    ledger, audit = [], []
    names = [*SPECIALISTS, "B_full","A1_Retro","A4_Extended","Trial18","E1","E14B"]
    for f in (1,2,3):
        w = f"W{f}"
        test = x.fold==f
        ref = x[test]
        cut = int(ref.start.min())
        matrix = bm.read_json(source/w/"matrix.json")
        need(matrix["cut"]==cut and matrix["forecast"]==len(ref) and
             (x.loc[x.fold<f,"start"] < cut).all(), "Fold boundary")
        registry = {k:("multiview_specialists",k) for k in SPECIALISTS}
        registry.update(B_full=(VIEW_ID,"B_full"), A1_Retro=("b_full_extended_ablation","A1_Retro"),
                        A4_Extended=("b_full_extended_ablation","A4_Extended"),
                        Trial18=("optuna_b_full","Optuna_T018" if f<3 else "Optuna_Best_W3"), **EXPERTS)
        for model,(directory,stem) in registry.items():
            group = "Outside" if model in EXPERTS else "Global"
            rows = ref[ref.outside] if group=="Outside" else ref
            path = base/directory/w/(stem+".parquet")
            pred = checked_scores(path, rows)
            if model in x and model not in ("A1_Retro","A4_Extended","Trial18"):
                need(np.array_equal(rows[model],pred), "OOF mismatch " + model)
            x.loc[rows.index,model] = pred
            aliases = []
            if model in SPECIALISTS:
                meta = bm.read_json(path.with_name(stem+"_features.json"))
                ck = path.with_suffix(SPECIALISTS[model])
                features = meta["feature_set"]
                fields = meta["columns"]
                need(meta["model"]==model and meta["fold"]==f and fields==matrix["sets"][features]
                     and meta["train_defects"]==bm.read_json(source/w/"B_full.json")["train_bad"]
                     and meta["train_rows"]<=matrix["train"] and ck.stat().st_size>0, "Specialist metadata")
                if f>1:
                    aliases = [base/d/w/path.name for d in ("multiview_stacking","stacking_refinement")]
                status = "OOF_METADATA"
                if len(verified):
                    proof = verified[(verified.model==model)&(verified.fold==f)]
                    if len(proof):
                        rec = proof.iloc[0]
                        need(rec.model_sha==sha(ck) and rec.pred_sha==sha(path)
                             and rec.rows==len(rows) and rec.max_error<1e-6, "Stale replay")
                        status = "OOF_REPLAY"
            else:
                meta = bm.read_json(path.with_suffix(".json"))
                ck = path.with_suffix(".txt")
                cfg = meta["configuration"]
                fields, features = cfg["columns"], cfg["features"]
                need(cfg["model"]==stem and cfg["fold"]==f and meta["test_n"]==len(rows)
                     and cfg["store_sha"]==matrix["store_sha"] and meta["pred_sha"]==sha(path)
                     and meta["model_sha"]==sha(ck) and meta["max_train_end"]<cut
                     and meta["min_test_start"]==rows.start.min()
                     and cfg.get("cohort","all")==("outside" if model in EXPERTS else "all"), stem)
                status = "OOF_SHA"
                if model=="Trial18":
                    need(features==best["feature_set"] and cfg["rounds"]==best["rounds"]
                         and all(cfg["params"][k]==v for k,v in best["params"].items())
                         and fields==bm.read_json(base/"b_full_extended_ablation"/w/"A1_Retro.json")["configuration"]["columns"], stem)
                    if f<3:
                        status = "SELECTION_W12"
                if model=="B_full":
                    aliases = [base/"width_existing"/w/"A_427.parquet",
                               base/"b_full_extended_ablation"/w/"A0_B_full.parquet"]
                    if f>1:
                        aliases.append(stack/w/"LGB_B_full.parquet")
            need(not set(fields) & {"Id","Response","id_order","neighbor_response","lead_lag_response","conflict_pair_flag"}
                 and len(fields)=={"B_full":427,"A1_Retro":428,"A4_Extended":438,"Trial18":428}.get(model,len(fields)),stem)
            for other in aliases:
                need(np.array_equal(pred,checked_scores(other, rows)), str(other))
            ledger.append(dict(model=model,fold=f,scope=group,status=status,n=len(rows),defects=int(rows.Response.sum()),
                               path=path.relative_to(base),checkpoint=ck.relative_to(base),feature_set=features,
                               columns=len(fields),sha256=sha(path),model_sha=sha(ck),cut=cut,
                               aliases="|".join(str(p.relative_to(base)) for p in aliases)))
        for model in GATES:
            if f==1:
                ledger.append(dict(model=model,fold=f,scope="Global",status="MISSING_W1"))
                continue
            path = stack/w/(model+".parquet")
            saved = checked_scores(path, ref)
            if model=="S2_Original":
                need(np.array_equal(saved,checked_scores(base/"multiview_stacking"/w/"S2_Gated_Logistic.parquet",ref)),model)
            x.loc[test,model] = saved
            for scope, outside in (("Outside",True),("Present",False)):
                a = coef[(coef.fold==f)&(coef.model==model)&(coef.scope==scope)]
                members = a.member.tolist()
                take = (x.outside==outside).to_numpy()
                past = take & (x.fold.to_numpy()<f)
                valid = past & (x.end.to_numpy()<cut)
                now = take & test.to_numpy()
                data = x[members].to_numpy(float)
                need(np.isfinite(data[past|now]).all() and a.member.is_unique and a.C.nunique()==1, model)
                logits = vm.logit(data[now])
                old = expit(logits @ a.coefficient.to_numpy()+a.intercept.iloc[0])
                need(np.allclose(old,x.loc[now,model],rtol=0,atol=1e-10), "Stack replay")
                # Check the archived weights against earlier folds, then repair only the meta layer.
                args = (x, x.Response.to_numpy(), members)
                raw = stack_fit(*args, past, C=a.C.iloc[0])
                fixed = stack_fit(*args, valid, C=a.C.iloc[0])
                delta = np.max(abs(np.r_[raw["coef"],raw["intercept"]]-np.r_[a.coefficient,a.intercept.iloc[0]]))
                need(delta < 1e-6, "Unexplained archived coefficients")
                x.loc[now,model+"_purged"] = expit(logits @ fixed["coef"]+fixed["intercept"])
                audit.append(dict(model=model, fold=f, scope=scope, cut=cut, max_end=x.loc[valid,"end"].max(),
                                  removed=int((past&~valid).sum()), C=a.C.iloc[0], original_error=delta, **fixed))
            for suffix,status in [("","ARCHIVE_UNPURGED"),("_purged","PURGED_META")]:
                ledger.append(dict(model=model+suffix,fold=f,scope="Global",status=status,n=len(ref),
                                   defects=int(ref.Response.sum()),cut=cut,
                                   path="stacking_refinement/extended_oof.parquet" if suffix else path.relative_to(base),
                                   checkpoint="threshold_optimization/meta_audit.csv" if suffix else "stacking_refinement/stacking_coefficients.csv",
                                   sha256=sha(stack/"extended_oof.parquet" if suffix else path)))
        print(w, "verified", len(ref), flush=True)
    pd.DataFrame(ledger).to_csv(out/"model_inventory.csv",index=False)
    pd.DataFrame(audit).to_csv(out/"meta_audit.csv",index=False)
    return x, names + list(GATES) + [m+"_purged" for m in GATES]



def threshold_counts(tp, k, n, positives):
    fp, fn = k-tp, positives-tp
    tn = n-positives-fp
    m = bm.metric_counts(tp, fp, fn, tn, True)
    return dict(inspected=k, inspection_pct=100.*k/n, tp=tp, fp=fp, tn=tn, fn=fn,
                f05=5.*tp/np.maximum(5.*tp+4.*fp+fn,1), **m)


def scan_thresholds(y, score):
    """One row per achievable inclusive cut, plus the empty decision."""
    y, score = np.asarray(y), np.asarray(score, float)
    n, positives = len(y), int(y.sum())
    need(y.shape == score.shape == (n,) and np.isin(y,[0,1]).all()
         and 0<positives<n and np.isfinite(score).all(), "Invalid threshold sample")
    order = np.argsort(-score, kind="stable")
    z = score[order]
    k = np.r_[0,np.flatnonzero(z[:-1]!=z[1:])+1,n]
    tp = np.r_[0,np.cumsum(y[order],dtype=np.int64)[k[1:]-1]]
    table = pd.DataFrame(threshold_counts(tp,k,n,positives))
    table["threshold"] = np.r_[np.nextafter(z[0],np.inf),z[k[1:]-1]]
    table["ap"] = average_precision_score(y,score)
    table["roc_auc"] = roc_auc_score(y,score)
    return table


def operating_points(t):
    p, r = t.precision.to_numpy(), t.recall.to_numpy()
    choices = {}
    def pick(name, primary, secondary, ok):
        ix = np.flatnonzero(ok)
        if not len(ix):
            choices[name] = dict(status="NOT_REACHABLE")
            return
        ix = ix[primary[ix]==primary[ix].max()]
        i = ix[secondary[ix].argmax()]
        choices[name] = dict(status="OK", **t.iloc[[i]].to_dict("records")[0])
    for key in ("f1","mcc","f05","f2","precision","recall"):
        pick(key,t[key].to_numpy(),r if key=="precision" else p,t.inspected.to_numpy()>0)
    pick("balanced",np.minimum(p,r),-abs(p-r),r>0)
    pick("closest", -abs(p-r), np.minimum(p,r), r>0)
    for i in range(20,91,10):
        pick(f"P{i}",r,p,p>=i/100)
    for i in range(10,91,10):
        pick(f"R{i}",p,r,r>=i/100)
    return choices


def threshold_budgets(y, score):
    order = np.lexsort((np.random.default_rng(42).permutation(len(y)), -score))
    cum = np.cumsum(y[order],dtype=np.int64)
    prev_n = prev_tp = 0
    for pct in THRESHOLD_BUDGETS:
        k = math.ceil(len(y)*pct/100)
        tp = int(cum[k-1])
        yield dict(budget_pct=pct, boundary=score[order[k-1]],
                   split_tie=k<len(y) and score[order[k-1]]==score[order[k]],
                   added_checks=k-prev_n, added_tp=tp-prev_tp,
                   marginal_checks=(k-prev_n)/(tp-prev_tp) if tp>prev_tp else np.nan,
                   **threshold_counts(tp,k,len(y),int(y.sum())))
        prev_n, prev_tp = k,tp


def pr_frontier(t):
    # For a given TP only the least expensive cut can survive dominance.
    z = t[t.tp>0].drop_duplicates("tp").iloc[::-1]
    return z[z.precision > z.precision.cummax().shift(fill_value=-1)].iloc[::-1]


def combined_frontier(data):
    # Keep every model sharing a winning point.
    z = data.sort_values(["tp","inspected"],ascending=[False,True])
    z = z[z.inspected==z.groupby("tp").inspected.transform("min")]
    high = z.drop_duplicates("tp").set_index("tp").precision
    return z[z.precision>z.tp.map(high.cummax().shift(fill_value=-1))]


def forward_history(x, model, fold):
    cut = x.loc[x.fold==fold, "start"].min()
    prior = (x.fold<fold) & (x.end<cut)
    if model.startswith("S"):
        prior &= x.fold>=2
    if model in EXPERTS:
        prior &= x.outside
    return x[prior]


def forward_points(hist, current, model, meta):
    groups = {}
    for scope, mask in budget_masks(current).items():
        if model in EXPERTS and scope!="outside":
            continue
        h = hist[budget_masks(hist)[scope]]
        status = "OK"
        if not len(h):
            status = "NO_HISTORY"
        elif model in GATES:
            status = "ARCHIVE_UNPURGED"
        fields = dict(meta,scope="Global" if scope=="all" else scope.title(),
                      history_n=len(h), history_end=h.end.max(),
                      history="+".join(f"W{j}" for j in sorted(h.fold.unique())))
        if status!="OK":
            yield dict(fields,status=status)
            continue
        points = operating_points(scan_thresholds(h.Response.to_numpy(),h[model].to_numpy()))
        y, score = current.Response.to_numpy()[mask], current[model].to_numpy()[mask]
        groups[scope] = points
        for key, point in points.items():
            row = dict(fields,criterion=key,status=point["status"])
            if point["status"]=="OK":
                flag = score>=point["threshold"]
                row.update(threshold=point["threshold"],history_f1=point["f1"],
                           **threshold_counts(int(y[flag].sum()),int(flag.sum()),len(y),int(y.sum())))
            yield row
    if "all" in groups:
        y = current.Response.to_numpy()
        for key in groups["all"]:
            pair = [groups[g][key].get("threshold") for g in ("outside","present")]
            row = dict(meta,scope="Global_pair",criterion=key,history_n=len(hist),
                       history_end=hist.end.max(),history=fields["history"])
            if None in pair:
                yield dict(row,status="NOT_REACHABLE")
                continue
            flag = current[model].to_numpy()>=np.where(current.outside,*pair)
            yield dict(row,status="OK",outside_threshold=pair[0],present_threshold=pair[1],
                       **threshold_counts(int(y[flag].sum()),int(flag.sum()),len(y),int(y.sum())))


def threshold_checkpoint(out, meta, y, score):
    import hashlib, inspect
    path = out/"threshold_metrics"/("{model}_W{fold}_{scope}.parquet".format(**meta))
    code = "".join(inspect.getsource(fn) for fn in (scan_thresholds, threshold_counts, bm.metric_counts))
    tag = hashlib.sha256(code.encode()+sklearn_version.encode()+y.tobytes()+score.tobytes()).hexdigest()
    if path.exists():
        cached = pd.read_parquet(path)
        if cached.attrs.get("signature")==tag:
            return cached
    t = scan_thresholds(y,score)
    t.attrs["signature"] = tag
    tmp = path.with_suffix(".tmp")
    t.to_parquet(tmp,compression="zstd",index=False)
    tmp.replace(path)
    return t



def error_comparison(frame, models, fold, scope):
    """Same local budget across models. Archive and selection diagnostics are excluded."""
    y = frame.Response.to_numpy()==1
    flags = np.column_stack([top_mask(frame[m].to_numpy(),1) for m in models])
    votes = flags.sum(axis=1)
    rows = []
    for i,m in enumerate(models):
        for j,b in enumerate(models):
            common = flags[:,i] & flags[:,j]
            missed = ~flags[:,i] & ~flags[:,j]
            rows.append(dict(fold=fold,scope=scope,model=m,other=b,common_fn=int((missed&y).sum()),
                             common_fp=int((common&~y).sum()),common_tp=int((common&y).sum()),
                             only_vs_other=int((flags[:,i]&~flags[:,j]&y).sum()),
                             unique_tp=int((flags[:,i]&(votes==1)&y).sum()),
                             missed_by_all=int(((votes==0)&y).sum()),models=len(models)))
    return rows, votes


def threshold_evaluation(root, inventory_only=False):
    import time
    from scipy.stats import ks_2samp
    start = time.perf_counter()
    base = root/"results/modeling"
    out = base/"threshold_optimization"
    free = shutil.disk_usage(base).free
    need(free>1_000_000_000, "Insufficient free space")
    out.mkdir(exist_ok=True)
    x, names = threshold_inputs(base,out)
    if inventory_only:
        return
    (out/"threshold_metrics").mkdir(exist_ok=True)
    best, budgets, forward, summaries, overlaps, cases, fronts = [], [], [], [], [], [], []
    for f in (1,2,3):
        ref = x[x.fold==f]
        active = [m for m in names if f>1 or not m.startswith("S")]
        for m in active:
            test = ref[ref.outside] if m in EXPERTS else ref
            need(np.isfinite(test[m]).all(),m)
            meta = dict(model=m, fold=f, protocol="archive" if m in GATES else
                        "selection" if m=="Trial18" and f<3 else "exploratory")
            if f>1:
                forward.extend(forward_points(forward_history(x,m,f),test,m,meta))
            for group,mask in budget_masks(test).items():
                if m in EXPERTS and group!="outside":
                    continue
                scope = "Global" if group=="all" else group.title()
                info = dict(meta,scope=scope)
                y = test.Response.to_numpy()[mask]
                s = test[m].to_numpy()[mask]
                t = threshold_checkpoint(out,info,y,s)
                choices = operating_points(t)
                best.extend(dict(info,criterion=key,**v) for key,v in choices.items())
                budgets.extend(dict(info,**v) for v in threshold_budgets(y,s))
                frontier = pr_frontier(t).assign(**info)
                fronts.append(frontier)
                pos,neg = s[y==1],s[y==0]
                bins = np.linspace(0,1,101)
                overlap = np.minimum(np.histogram(pos,bins)[0]/len(pos),
                                     np.histogram(neg,bins)[0]/len(neg)).sum()
                row = dict(info,n=len(y),defects=int(y.sum()),prevalence=y.mean(),
                           overlap_100=overlap,ap=t.ap.iloc[0],roc_auc=t.roc_auc.iloc[0],
                           n_cuts=len(t),max_f1=choices["f1"]["f1"],max_mcc=choices["mcc"]["mcc"],
                           balanced_min=min(choices["balanced"][k] for k in ("precision","recall")))
                for label,values in (("pos",pos),("neg",neg)):
                    for q in (10,50,90,99):
                        row[f"{label}_q{q}"] = np.percentile(values,q)
                for k in (30,50,70):
                    row[f"above_{k}"] = bool(((t.precision>k/100)&(t.recall>k/100)&(t.f1>k/100)).any())
                if f>1 and (f>2 or not m.startswith("S")):
                    prev = x[x.fold==f-1]
                    old = prev.loc[budget_masks(prev)[group],m].to_numpy()
                    row["ks_previous"] = ks_2samp(s,old,method="asymp").statistic
                summaries.append(row)
                del t
        for group,mask in budget_masks(ref).items():
            scope = "Global" if group=="all" else group.title()
            models = [m for m in active if m not in GATES and (m not in EXPERTS or group=="outside")
                      and (m!="Trial18" or f==3)]
            frame = ref[mask]
            records,votes = error_comparison(frame,models,f,scope)
            overlaps.extend(records)
            if group=="all":
                for m in models:
                    pick = top_mask(frame[m].to_numpy(),1)
                    for cohort,subset in budget_masks(frame).items():
                        yy = frame.Response.to_numpy()[subset]
                        decisions = pick[subset]
                        cases.append(dict(model=m,fold=f,scope=cohort,**threshold_counts(
                            int(yy[decisions].sum()),int(decisions.sum()),len(yy),int(yy.sum()))))
                if f==3:
                    sample = frame[["Id","outside","Response","Trial18","B_full","S14_Compact_purged","S16_Weak_Reg_purged"]].copy()
                    sample["votes"] = votes
                    sample["rank"] = sample.Trial18.rank(ascending=False,method="min").astype(int)
                    sample["outcome"] = np.select([sample.Response==1,top_mask(sample.Trial18.to_numpy(),1)],
                                                 ["FN","FP"],default="TN")
                    sample.loc[(sample.Response==1)&top_mask(sample.Trial18.to_numpy(),1),"outcome"]="TP"
                    errors = sample[sample.outcome.isin(["FP","FN"])]
                    errors.sort_values("rank").to_csv(out/"errors_W3.csv",index=False)
        gc.collect()
        print("W",f,"evaluations",len(summaries),flush=True)
    front = pd.concat(fronts,ignore_index=True)
    front["joint"] = False
    for _,part in front[front.protocol=="exploratory"].groupby(["scope","fold"]):
        front.loc[combined_frontier(part).index,"joint"] = True
    transfer = pd.DataFrame(forward)
    selection = transfer.protocol=="selection"
    for name,rows in (("best_operating_points",best),("budget_comparison",budgets),
                      ("forward_threshold_evaluation",transfer[~selection]),
                      ("selection_diagnostic_W2",transfer[selection]),("cohort_comparison",summaries),
                      ("model_error_overlap",overlaps),("global_budget_breakdown",cases),
                      ("pareto_frontier",front)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    run = dict(seconds=time.perf_counter()-start, free_before=free, free_after=shutil.disk_usage(base).free,
               groups=len(summaries),cuts=sum(r["n_cuts"] for r in summaries),source_sha=sha(Path(__file__)))
    (out/"run.json").write_text(json.dumps(run,indent=2),encoding="utf8")
    print(run,flush=True)



def replay_specialists(base):
    """Verify all four unsealed prediction files against trusted project checkpoints."""
    import hashlib
    import pyarrow as pa
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    from threadpoolctl import threadpool_limits
    output = base/"threshold_optimization"
    output.mkdir(exist_ok=True)
    logs = []
    ref = pd.read_parquet(base/VIEW_ID/"fit_oof.parquet",columns=["Id","fold"])
    with threadpool_limits(limits=1):
        for f in (1,2,3):
            w = f"W{f}"
            store = base/VIEW_ID/w
            matrix = bm.read_json(store/"matrix.json")
            raw = (store/"data.zst").read_bytes()
            need(hashlib.sha256(raw).hexdigest()==matrix["store_sha"],"Store checksum")
            n = matrix["train"]+matrix["forecast"]
            for model,suffix in SPECIALISTS.items():
                d = base/"multiview_specialists"/w
                ck = d/(model+suffix)
                fields = bm.read_json(d/(model+"_features.json"))["columns"]
                data = np.empty((matrix["forecast"],len(fields)),np.uint8)
                for j,k in enumerate(fields):
                    off,size,_ = matrix["columns"][k]
                    col = pa.decompress(memoryview(raw)[off:off+size],n,codec="zstd")
                    data[:,j] = np.frombuffer(col,np.uint8)[matrix["train"]:]
                if suffix==".json":
                    clf = XGBClassifier(n_jobs=1)
                    clf.load_model(ck)
                elif suffix==".cbm":
                    clf = CatBoostClassifier().load_model(str(ck))
                else:
                    clf = joblib.load(ck)
                    if model=="RF_Global":
                        clf.n_jobs = 1
                saved = checked_scores(d/(model+".parquet"),ref[ref.fold==f])
                pred = np.concatenate([clf.predict_proba(data[j:j+8192])[:,1]
                                       for j in range(0,len(data),8192)])
                delta = np.max(np.abs(saved-pred))
                need(delta<1e-6,model+" checkpoint mismatch")
                logs.append(dict(model=model,fold=f,rows=len(pred),max_error=delta,
                                 model_sha=sha(ck),pred_sha=sha(d/(model+".parquet"))))
                print(w, model, len(pred), delta, flush=True)
                pd.DataFrame(logs).to_csv(output/"specialist_replay.csv",index=False)
                del clf,data
                gc.collect()
            del raw



def threshold_figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import PercentFormatter
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    def table(name):
        return pd.read_csv(out/(name+".csv"))
    def curve(m,scope="Global"):
        return pd.read_parquet(out/"threshold_metrics"/f"{m}_W3_{scope}.parquet")
    def panel(title, wide=False):
        fig,ax = plt.subplots(figsize=(10,6.7) if wide else (9,5.6))
        fig.subplots_adjust(left=.12,bottom=.2,right=.95,top=.85)
        fig.text(.08,.92,title,weight="bold",fontsize=15,color="#142942")
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        return fig,ax
    def save(i,note,legend=True):
        if legend:
            ax.legend(frameon=True,fontsize=9)
        fig.text(.08,.045,note,fontsize=10,color="#374b62")
        fig.savefig(figures/f"{i:02}.png",dpi=155,bbox_inches="tight")
        plt.close(fig)
    models = {"B_full":"B_full","Trial18":"Thử nghiệm 18","S9_No_Association_purged":"S9",
              "S14_Compact_purged":"S14","S16_Weak_Reg_purged":"S16"}
    colors = ["#636d84","#007c86","#d05226","#713bab","#9b3360"]
    budget = table("budget_comparison").query("fold==3 and scope=='Global'")
    best = table("best_operating_points").query("fold==3 and scope=='Global'")
    c = table("cohort_comparison")
    frontier = table("pareto_frontier").query("fold==3 and scope=='Global' and joint")
    fig,ax = panel("01   Chính xác và bao phủ lỗi  ·  W3 toàn bộ")
    for (m,label),color in zip(models.items(),colors):
        v = curve(m).iloc[1:]
        ax.step(v.recall*100,v.precision*100,where="post",label=label,color=color,lw=1.2)
    ax.set(xlabel="Độ bao phủ lỗi (%)",ylabel="Độ chính xác dương (%)",xlim=(0,100))
    save(1,"Các đường tiến sát nhau khi tăng độ bao phủ. S9, S14, S16 đã lọc lịch sử qua ranh giới.")
    v = curve("Trial18")
    for i,title,metrics in [(2,"Đánh đổi theo ngưỡng",{"precision":"Chính xác dương","recall":"Bao phủ","f1":"F1"}),
                            (3,"Tương quan Matthews theo ngưỡng",{"mcc":"MCC"})]:
        fig,ax = panel(f"0{i}   {title}  ·  Thử nghiệm 18, W3")
        for (key,label),color in zip(metrics.items(),colors[1:]):
            ax.step(v.threshold,v[key],where="post",color=color,label=label)
        optimum = "mcc" if i==3 else "f1"
        at = v.loc[v[optimum].idxmax()]
        ax.axvline(at.threshold,ls="--",color="#33485a",label=f"Đỉnh {optimum.upper()} tại {at.threshold:.4f}")
        ax.set(xlabel="Ngưỡng điểm (quy tắc ≥)",ylabel="MCC (hệ số)" if i==3 else "Tỷ lệ (%)")
        if i==2:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        save(i,"Đỉnh tính trên chính W3 chỉ dùng chẩn đoán. Ngưỡng cao làm giảm số lỗi được phát hiện.")
    fig,ax = panel("04   Hiệu quả theo ngân sách kiểm tra  ·  W3 toàn bộ")
    for m,color in zip(["Trial18","S14_Compact_purged","S16_Weak_Reg_purged"],colors[1:]):
        z = budget[budget.model==m]
        for key,style,name in (("precision","-","chính xác"),("recall","--","bao phủ")):
            ax.plot(z.budget_pct,z[key]*100,style+"o",ms=3,color=color,label=models[m]+" · "+name)
    ax.set(xscale="log",xlabel="Tỷ lệ kiểm tra yêu cầu (%, thang logarit)",ylabel="Tỷ lệ (%)")
    ax.set_xticks([.05,.1,.2,.5,1,2,5,10,20],labels=["0,05","0,1","0,2","0,5","1","2","5","10","20"])
    save(4,"Mỗi điểm dùng cùng số lượt kiểm tra. Đường nối chỉ dẫn mắt giữa các mức đã đo.")
    for i,key,title in ((5,"f1","F1 tối đa"),(6,"mcc","MCC tối đa"),(7,"budget","ngân sách 1%")):
        row = (budget.query("model=='Trial18' and budget_pct==1") if key=="budget" else
               best[(best.model=="Trial18")&(best.criterion==key)]).iloc[0]
        fig,ax = panel(f"0{i}   Ma trận nhầm lẫn tại {title}  ·  Thử nghiệm 18, W3")
        cells = np.array([[row.tn,row.fp],[row.fn,row.tp]])
        ax.grid(False)
        im = ax.imshow(cells,cmap="Blues",norm=LogNorm(vmin=1,vmax=cells.max()))
        fig.colorbar(im,ax=ax,label="Số sản phẩm (thang logarit)")
        for j,label in enumerate(("TN","FP","FN","TP")):
            r,s = divmod(j,2)
            ax.text(s,r,f"{label}\n{cells[r,s]:.0f}",ha="center",va="center",fontsize=16,
                    color="white" if im.norm(cells[r,s])>.55 else "#172a43")
        ax.set_xticks([0,1],["Bình thường","Lỗi"])
        ax.set_yticks([0,1],["Bình thường","Lỗi"])
        ax.set(xlabel="Dự đoán",ylabel="Thực tế")
        save(i,f"Phát hiện {row.tp:.0f} lỗi, bỏ sót {row.fn:.0f} lỗi và báo nhầm {row.fp:.0f} sản phẩm.",False)
    fig,ax = panel("08   Phân bố điểm theo nhãn  ·  Thử nghiệm 18, W3")
    for scope,color in zip(("Present","Outside"),colors[1:]):
        z = curve("Trial18",scope)
        for label,key,ls in (("Lỗi","tp","-"),("Bình thường","fp","--")):
            ax.step(z.threshold,z[key]*100/z[key].iloc[-1],where="post",ls=ls,color=color,label=f"{scope} · {label}")
    ax.set(xlabel="Ngưỡng điểm",ylabel="Tỷ lệ trong từng lớp có điểm ≥ ngưỡng (%)",xscale="log")
    save(8,"Hai đường của Outside gần nhau hơn. Ở Present, điểm của sản phẩm lỗi thường cao hơn rõ rệt.")
    fig,ax = panel("09   Khả năng phân biệt theo nhóm  ·  Thử nghiệm 18, W3")
    z = c.query("model=='Trial18' and fold==3").set_index("scope").loc[["Global","Present","Outside"]]
    for j,(key,label) in enumerate([("ap","AP"),("max_f1","F1 tối đa"),("max_mcc","MCC tối đa")]):
        bars=ax.bar(np.arange(3)+(j-1)*.24,z[key],width=.23,color=colors[j],label=label)
        ax.bar_label(bars,fmt="%.3f",fontsize=9)
    ax.set_xticks(range(3),["Toàn bộ","Có F3850","Thiếu F3850"])
    ax.set(ylabel="Giá trị chỉ số",ylim=(0,.83))
    save(9,"Mỗi nhóm có mẫu số riêng. Kết quả cao ở Present chỉ phản ánh một phần nhỏ sản lượng.")
    fig,ax = panel("10   Độ ổn định của AP theo thời gian  ·  Toàn bộ")
    for (m,label),color in zip(models.items(),colors):
        z = c[(c.model==m)&(c.scope=="Global")]
        ax.plot(z.fold,z.ap,"o-",label=label,color=color,ms=5)
    ax.set_xticks([1,2,3],["W1","W2","W3"])
    ax.set(xlabel="Cửa sổ thời gian",ylabel="Độ chính xác trung bình AP")
    save(10,"AP giảm từ W2 sang W3. Thử nghiệm 18 được chọn trên W1–W2. Stacking bắt đầu từ W2.")
    fig,ax = panel("11   Biên Pareto chính xác – bao phủ  ·  W3 toàn bộ")
    for m,z in frontier.groupby("model"):
        label=models.get(m,m.split("_")[0])
        ax.scatter(100*z.recall,100*z.precision,s=13,label=label)
    ax.set(xlabel="Độ bao phủ lỗi (%)",ylabel="Độ chính xác dương (%)")
    save(11,"Mỗi chấm là một lựa chọn không bị trội. Mô hình dẫn đầu thay đổi theo vùng bao phủ.")
    fig,ax = panel("12   Số lỗi cùng bỏ sót  ·  W3, ngân sách 1% toàn bộ",True)
    z = table("model_error_overlap").query("fold==3 and scope=='Global'")
    mat = z.pivot(index="model",columns="other",values="common_fn").loc[list(models),list(models)]
    ax.grid(False)
    im = ax.imshow(mat,cmap="BuPu")
    fig.colorbar(im,ax=ax,label="Số sản phẩm lỗi")
    labels = ["B_full","Lần 18","S9","S14","S16"]
    ax.set_xticks(range(5),labels)
    ax.set_yticks(range(5),labels)
    for (i,j),n in np.ndenumerate(mat.to_numpy()):
        ax.text(j,i,str(n),ha="center",va="center",color="white" if im.norm(n)>.55 else "#142942")
    save(12,"Đường chéo là tổng lỗi bỏ sót của từng mô hình. Các ô còn lại đếm giao của hai tập bỏ sót.",False)



# Retrospective comparison with the pinned Bosch solutions. No submission or holdout labels.
def reference_design(x, out, full=False):
    """Whole connected components, including transitive links between duplicate sets."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    import feature_selection as fs
    keys=["start","series","duplicate","date_duplicate"]
    n=len(x)
    masks_path=out/("memberships_full.parquet" if full else "memberships.parquet")
    log_path=out/("splits_full.csv" if full else "splits.csv")
    if masks_path.is_file() and log_path.is_file():
        masks=pd.read_parquet(masks_path)
        aligned(masks,x.Id.to_numpy())
        design={}
        for k in masks.columns[2:]:
            te=np.flatnonzero(masks[k].to_numpy())
            if k.startswith("W"):
                tr,expected,_=fs.forecast_indices(x,x.fold.to_numpy(),int(k[1:]))
                need(np.array_equal(te,expected),"temporal split")
            else:
                tr=np.flatnonzero(~masks[k].to_numpy())
            if k.startswith("D"):
                for col in keys:
                    need(not np.isin(x[col].to_numpy()[te],x[col].to_numpy()[tr]).any(),col)
            design[k]=(tr,te)
        return design
    left,right=[],[]
    for k in keys:
        v=x[k].to_numpy()
        ix=np.argsort(v,kind="stable")
        same=v[ix[1:]]==v[ix[:-1]]
        left.append(ix[1:][same])
        right.append(ix[:-1][same])
    src,dst=np.concatenate(left),np.concatenate(right)
    graph=coo_matrix((np.ones(len(src),np.int8),(src,dst)),shape=(n,n))
    _,component=connected_components(graph,directed=False)
    design={}
    for j in (1,2,3):
        tr,te,cut=fs.forecast_indices(x,x.fold.to_numpy(),j)
        need(x.end.iloc[tr].max()<cut, "Temporal boundary")
        design["W"+str(j)]=(tr,te)
    y=x.Response.to_numpy()
    for key, splitter in [("A",StratifiedKFold(4,shuffle=True,random_state=0)),
                          ("C",StratifiedKFold(5,shuffle=True,random_state=42)),
                          ("D",StratifiedGroupKFold(5,shuffle=True,random_state=42))]:
        for j,(tr,te) in enumerate(splitter.split(x,y,component if key=="D" else None)):
            design[key+str(j+1)]=(tr,te)
            if key!="A" and not full:
                break
    report=[]
    for name,(tr,te) in design.items():
        need(not np.intersect1d(tr,te).size and len(np.unique(y[te]))==2,"Split")
        row=dict(split=name,train=len(tr),test=len(te),positive=int(y[te].sum()),
                 train_positive=int(y[tr].sum()),rate=y[te].mean(),
                 train_max_end=int(x.end.iloc[tr].max()),test_min_start=int(x.start.iloc[te].min()))
        for key in keys+["component"]:
            v=component if key=="component" else x[key].to_numpy()
            row[key+"_shared_rows"]=int(np.isin(v[te],v[tr]).sum())
            if name.startswith("D"):
                need(row[key+"_shared_rows"]==0,key)
        report.append(row)
    pd.DataFrame(report).to_csv(log_path,index=False)
    membership=pd.DataFrame(dict(Id=x.Id,component=component,**{k:np.isin(np.arange(n),v[1]) for k,v in design.items()}))
    if full and (out/"memberships.parquet").exists():
        old=pd.read_parquet(out/"memberships.parquet")
        need(old.equals(membership[list(old)]),"Inconsistent cached folds")
    membership.to_parquet(masks_path,index=False)
    return design


def reference_block(out,x,key):
    z=pd.read_parquet(out/(key+".parquet"))
    aligned(z,x.Id.to_numpy())
    return z.drop(columns="Id")


def reference_diagnostics(out,x):
    z=reference_block(out,x,"R1")
    groups=[]
    for key in ("duplicate","date_duplicate","series","start"):
        a=x.groupby(key).Response.agg(["min","max","size"])
        pairs=a[(a["min"]!=a["max"])&(a["size"]==2)]
        sub=x[x[key].isin(pairs.index)].sort_values("Id")
        groups.append(dict(key=key,repeated=int((a["size"]>1).sum()),conflicting=int((a["min"]!=a["max"]).sum()),
                           pairs=len(pairs),smaller_id_fault=int(sub.groupby(key).Response.first().sum())))
    pd.DataFrame(groups).to_csv(out/"duplicate_audit.csv",index=False)
    r=reference_block(out,x,"R2")
    pd.DataFrame(dict(window=x.fold,series=z.SeriesLen>1,first=x.position==0,next_one=r.station_next==-1,
                      outside=x.outside,y=x.Response)).groupby(["window","outside","series","first","next_one"]).y.agg(
                          ["size","sum","mean"]).reset_index().to_csv(out/"order_audit.csv",index=False)


def reference_features(root,out,x,method):
    import advanced_feature_engineering as af
    if method in ("R3path","R4date","R4enc","R6"):
        if not (out/"cat_count.npy").exists():
            af.reference_station_views(root,out,x)
        if method=="R6" and not (out/"R6.parquet").exists():
            af.reference_nominal(root,out,x)
        return reference_block(out,x,method)
    if method.startswith("R5"):
        dates=reference_block(out,x,"fit_dates")
        v=reference_block(out,x,"R5")
        cache=root/"results/data_understanding/cross_modality_analysis/cache"
        names=np.load(cache/"active_numeric.npz")["names"]
        sensors={k:af.competition_column(root,"numeric",k,len(x)) for k in names if k in af.R5_SENSORS}
        need(len(sensors)==40,"R5 sensor selection")
        if method=="R5_no_gap":
            v=v.drop(columns=["min_Id_prev","min_Id_next"])
        # Match date, numeric, minmax, lexical station order used in the RF notebook.
        tail=["mindate","maxdate","min_time_station","max_time_station","min_Id_next","min_Id_prev",
              "start_station","end_station"]
        data=pd.concat([dates,pd.DataFrame(sensors),v[[k for k in tail if k in v]]],axis=1)
        return data.fillna(0).astype(np.float32)
    if method.startswith("R2csr") and not (out/"R2csr.parquet").exists():
        af.reference_csr(root,out,x)
    z=reference_block(out,x,method.split("_")[0])
    if method.startswith("R2"):
        z=z[["index_prev","index_next","station_prev","station_next","start_time"]]
        if method.endswith("_no_f4"):
            z=z.drop(columns="station_next")
        if method=="R2_time":
            z=z[["start_time"]]
    return z.astype(np.float32)


def reference_commit(path,frame,meta):
    tmp=path.with_suffix(".tmp")
    frame.to_parquet(tmp,index=False)
    tmp.replace(path)
    bm.put_json(path.with_suffix(".json"),dict(meta,pred_sha=sha(path)))


def reference_xgb(data,y,tr,te,params,rounds,ck):
    import xgboost as xgb
    train=xgb.DMatrix(data[tr],label=y[tr],nthread=2)
    model=xgb.train(dict(objective="binary:logistic",nthread=2,**params),train,num_boost_round=rounds)
    model.save_model(ck)
    score=model.inplace_predict(data[te])
    test=xgb.Booster(params={"nthread":2})
    test.load_model(ck)
    need(np.allclose(score,test.inplace_predict(data[te])),"XGB reload")
    return score


def reference_rf(data,y,tr,te,out,tag):
    """Same seed stream as sklearn RF(500), checkpoint small tree batches on disk."""
    from sklearn.ensemble import RandomForestClassifier
    import hashlib
    rng=np.random.RandomState(11)
    good=tr[y[tr]==0]
    need(len(good)>=400000,"R5 requires 400000 negatives")
    rows=rng.permutation(np.r_[rng.permutation(good)[:400000],tr[y[tr]==1]])
    need(not np.intersect1d(rows,te).size,"RF sample")
    features=data[rows]
    target=y[rows]
    signature=hashlib.sha256(features.tobytes()+target.tobytes()+rows.tobytes()+te.tobytes()).hexdigest()
    checkpoints=out/(tag+"_trees")
    checkpoints.mkdir(exist_ok=True)
    state=checkpoints/"progress.json"
    log=bm.read_json(state) if state.exists() else dict(signature=signature,batches={})
    need(log["signature"]==signature,"RF inputs changed")
    combined=np.zeros(len(te))
    seeds=np.random.RandomState(11)
    for start in range(0,500,20):
        ck=checkpoints/f"{start:03}.joblib"
        if ck.name in log["batches"]:
            need(sha(ck)==log["batches"][ck.name],"RF checkpoint")
            forest=joblib.load(ck)
            seeds.randint(np.iinfo(np.int32).max,size=20)
        else:
            forest=RandomForestClassifier(n_estimators=20,n_jobs=2,random_state=seeds)
            forest.fit(features,target)
            joblib.dump(forest,ck,compress=1)
            log["batches"][ck.name]=sha(ck)
            bm.put_json(state,log)
            print(tag,start+20,flush=True)
        combined+=forest.predict_proba(data[te])[:,1]
        del forest
        gc.collect()
    return combined/25,sha(state)


def reference_fit(root,out,x,design,method,split):
    import time
    start=time.perf_counter()
    tr,te=design[split]
    tag=method+"_"+split
    path=out/(tag+".parquet")
    y=x.Response.to_numpy()
    if path.with_suffix(".json").exists():
        meta=bm.read_json(path.with_suffix(".json"))
        need(meta["pred_sha"]==sha(path) and meta["method"]==method and meta["split"]==split,tag)
        if "checkpoint" in meta:
            need(sha(out/meta["checkpoint"])==meta["model_sha"],"stale checkpoint")
        return checked_scores(path,x.iloc[te])
    record=dict(method=method,split=split,train=len(tr),test=len(te),protocol="RETROSPECTIVE")
    if method.startswith("B+"):
        score,more=reference_augment(root,out,x,method,split,tr,te)
        record.update(more)
    elif method.startswith("R1"):
        score,more=reference_fisher(root,out,x,method,split,tr,te)
        record.update(more)
    elif method.startswith("R3V") or method=="R3meta":
        score,more=reference_stage(root,out,x,method,split,tr,te)
        record.update(more)
    else:
        frame=reference_features(root,out,x,method)
        need(not {"Id","Response"}.intersection(frame),"Raw identifier")
        record.update(features=list(frame),width=len(frame.columns))
        data=frame.to_numpy(dtype=np.float32,copy=False)
        if method.startswith("R5"):
            score,digest=reference_rf(data,y,tr,te,out,tag)
            record.update(checkpoint=tag+"_trees/progress.json",model_sha=digest,trees=500,negatives=400000)
        else:
            need(method.startswith("R2"),method)
            params=dict(seed=0 if split.startswith("A") else 123,colsample_bytree=.7,subsample=.7,eta=.1,max_depth=4,min_child_weight=2,
                        eval_metric="auc",base_score=float(y[tr].mean()),num_parallel_tree=1)
            ck=out/(tag+".ubj")
            score=reference_xgb(data,y,tr,te,params,10,ck)
            record.update(checkpoint=ck.name,model_sha=sha(ck),params=params,rounds=10)
    need(len(score)==len(te) and np.isfinite(score).all() and ((score>=0)&(score<=1)).all(),tag)
    record.update(seconds=time.perf_counter()-start)
    reference_commit(path,pd.DataFrame(dict(Id=x.Id.to_numpy()[te],prediction=score)),record)
    print(tag,record["seconds"],"AP",average_precision_score(y[te],score),flush=True)
    return score



def fisher_levels(count,bad,n,positives,cache):
    """Two-sided Fisher probability order. Memoize repeated 2x2 margins."""
    from scipy.special import gammaln
    # Use the smaller margin to limit the size of the enumerated support.
    reverse=count>n//2
    sizes=np.where(reverse,n-count,count)
    hits=np.where(reverse,positives-bad,bad)
    if -1 not in cache:
        cache[-1]=gammaln(np.arange(n+1,dtype=float)+1)
    fac=cache[-1]
    p=np.ones(len(sizes))
    for size in np.unique(sizes):
        if not size:
            continue
        select=sizes==size
        data=cache.get(int(size))
        if data is None:
            k=np.arange(min(size,positives)+1)
            logpmf=fac[positives]-fac[k]-fac[positives-k]+fac[n-positives]-fac[size-k]-fac[n-positives-size+k]
            prob=np.exp(logpmf-logpmf.max())
            prob/=prob.sum()
            order=np.sort(logpmf)
            cdf=np.cumsum(np.sort(prob))
            data=np.minimum(1,cdf[np.searchsorted(order,logpmf+1e-8,"right")-1])
            if size<3000:
                cache[int(size)]=data
        p[select]=data[hits[select]]
    return p


def reference_fisher(root,out,x,method,split,tr,te):
    """R1 adaptation. No Xi binary, no fault dates, no ResponseSum."""
    from scipy.sparse import csc_matrix
    import xgboost as xgb
    base=root/"results/data_understanding"
    cache=base/"cross_modality_analysis/cache"
    magic=reference_block(out,x,"R1")
    if method=="R1station":
        import advanced_feature_engineering as af
        if not (out/"R1stations.parquet").exists():
            af.reference_station_series(root,out,x)
        magic=pd.concat([magic,reference_block(out,x,"R1stations")],axis=1)
    else:
        routes=pd.read_parquet(base/"station_production_flow/active_routes.parquet",columns=["Id","stations","lines"]).iloc[:len(x)]
        aligned(routes,x.Id.to_numpy())
        magic["StationPath"]=pd.factorize(routes.stations)[0]
        magic["LinePath"]=routes.lines.to_numpy()
    series=(magic.SeriesLen>1).to_numpy()
    y=x.Response.to_numpy()
    score=np.full(len(te),np.nan)
    meta={}
    for is_series,alpha,depth,rounds in [(True,.01,8,10),(False,.02,7,15)]:
        tag=method+"_"+split+("_series" if is_series else "_single")
        ck=out/(tag+".ubj")
        train=tr[series[tr]==is_series]
        test=te[series[te]==is_series]
        valid=np.r_[train,test]
        n=len(train)
        pos=int(y[train].sum())
        need(0<pos<n//2 and len(test)>0,tag)
        loc=np.full(len(x),-1,np.int32)
        loc[valid]=np.arange(len(valid),dtype=np.int32)
        memo,chosen,columns={},[],[]
        tested=0
        def consider(name,ids,values):
            nonlocal tested
            train_mask=ids<n
            if not train_mask.any():
                return
            levels,inv,counts=np.unique(values[train_mask],return_inverse=True,return_counts=True)
            hits=np.bincount(inv,weights=y[train][ids[train_mask]],minlength=len(levels)).astype(int)
            if counts[0]==n:
                return
            tested+=len(counts)
            probs=fisher_levels(counts,hits,n,pos,memo)
            selected=np.flatnonzero(probs<=alpha)
            if not len(selected):
                return
            pick=np.searchsorted(levels[selected],values)
            good=(pick<len(selected))&(levels[selected[np.minimum(pick,len(selected)-1)]]==values)
            p=pick[good]
            sorted_ids=ids[good][np.argsort(p,kind="stable")]
            for j,ix in enumerate(np.split(sorted_ids,np.cumsum(np.bincount(p,minlength=len(selected)))[:-1])):
                k=selected[j]
                # For a dense level store its complement. The binary partition is identical.
                flip=counts[k]>n//2
                if flip:
                    complement=np.ones(len(valid),bool)
                    complement[ix]=False
                    ix=np.flatnonzero(complement)
                columns.append(ix.astype(np.int32))
                chosen.append(dict(feature=name,level=levels[k],support=counts[k],defects=hits[k],p=probs[k],inverted=flip))
        all_ids=np.arange(len(valid),dtype=np.int32)
        for k in magic:
            values=magic[k].to_numpy()[valid]
            ok=values>=0 if k.startswith("StartEndSame") else np.isfinite(values)
            consider(k,all_ids[ok],values[ok])
        for kind in ("numeric","categorical"):
            with np.load(cache/f"active_{kind}.npz") as z:
                names,offsets=z["names"],z["offsets"]
            buf=np.load(cache/f"active_{kind}.npy",mmap_mode="r")
            for j,name in enumerate(names):
                source=buf[offsets[j]:offsets[j+1]]
                source=source[source[:,0]<len(x)]
                ix=loc[source[:,0]]
                keep=ix>=0
                consider(str(name),ix[keep],source[keep,1])
            del buf
            print(tag,kind,tested,len(chosen),sum(map(len,columns)),flush=True)
        need(len(chosen)>0,"Fisher empty")
        pd.DataFrame(chosen).to_csv(out/(tag+"_selection.csv"),index=False)
        ptr=np.r_[0,np.cumsum(list(map(len,columns)))]
        rows=np.concatenate(columns)
        columns.clear(); memo.clear()
        mat=csc_matrix((np.ones(len(rows),np.uint8),rows,ptr),shape=(len(valid),len(chosen)))
        del rows
        mat.sort_indices()
        params=dict(objective="binary:logistic",max_depth=depth,eta=.1,reg_lambda=1.,gamma=0.,
                    min_child_weight=1.,seed=42,nthread=2,tree_method="hist",max_bin=2)
        dtrain=xgb.DMatrix(mat[:n].tocsr(),label=y[train],nthread=2)
        model=xgb.train(params,dtrain,num_boost_round=rounds)
        del dtrain
        model.save_model(ck)
        check=xgb.Booster(params={"nthread":2})
        check.load_model(ck)
        dm=xgb.DMatrix(mat[n:].tocsr(),nthread=2)
        pred=model.predict(dm)
        need(np.array_equal(pred,check.predict(dm)),"R1 reload")
        score[series[te]==is_series]=pred
        meta[tag]=dict(tested=tested,selected=len(chosen),n_train=n,n_test=len(test),alpha=alpha,
                       params=params,rounds=rounds,model_sha=sha(ck))
        del mat,model,check,dm
        gc.collect()
    return score,dict(branches=meta)



def reference_augment(root,out,x,method,split,tr,te):
    """Frozen B_full history plus the named reference block, identical training rule."""
    import pyarrow as pa
    need(split in ("W1","W2","W3"),"B_full store is temporal only")
    f=int(split[1])
    source=root/"results/modeling"/VIEW_ID
    fold=ViewFold(x,f,out,threads=2,store=source)
    need(np.array_equal(fold.tr,tr) and np.array_equal(fold.te,te),"B_full split")
    cfg=bm.read_json(source/split/"B_full.json")["configuration"]
    cols=cfg["columns"].copy()
    data={k:pa.array(fold.column(k)) for k in cols}
    del fold
    keys=method.split("+")[1:]
    for key in keys:
        frame=reference_features(root,out,x,key)
        for k in frame:
            # Old LightGBM has zero_as_missing. Preserve true zeros via strictly increasing codes.
            values=frame[k].to_numpy()[np.r_[tr,te]]
            finite=np.isfinite(values)
            codes=np.zeros(len(values),dtype=np.int32)
            codes[finite]=np.searchsorted(np.unique(values[:len(tr)][finite[:len(tr)]]),values[finite])+1
            data[key+"_"+k]=pa.array(codes)
        del frame
    table=pa.table(data)
    cats=[j for j,k in enumerate(cols) if k.startswith(("native_","cross_","maskx_","catx_","numx_"))]
    params=dict(cfg["params"],num_threads=2)
    names=list(data)
    path=out/(method+"_"+split+".txt")
    y=x.Response.to_numpy()[tr]
    pred,_,_=vm.train_model("lightgbm",table[:len(tr)],y,table[len(tr):],None,names,cats,
                            params,np.where(y==1,5.,1.).astype(np.float32),cfg["rounds"],0,path,balance=False)
    repeated=vm.predict_model("lightgbm",path,table[len(tr):],names,cats,params)
    need(np.allclose(pred,repeated),"B_full reload")
    return pred,dict(checkpoint=path.name,model_sha=sha(path),width=len(names),features=names,params=params)


def reference_report(root,out,x,design):
    """Use the existing evaluation engine. Oracle, fixed and historical decisions stay separate."""
    from collections import defaultdict
    runs=defaultdict(dict)
    for file in out.glob("*.json"):
        meta=bm.read_json(file)
        if "pred_sha" not in meta:
            continue
        m,k=meta["method"],meta["split"]
        p=file.with_suffix(".parquet")
        need(meta["pred_sha"]==sha(p),"prediction integrity")
        if "branches" in meta:
            for tag,row in meta["branches"].items():
                need(sha(out/(tag+".ubj"))==row["model_sha"],tag)
        if "checkpoint" in meta:
            ck=out/meta["checkpoint"]
            need(sha(ck)==meta["model_sha"],"checkpoint")
            if ck.name=="progress.json":
                for key,val in bm.read_json(ck)["batches"].items():
                    need(sha(ck.parent/key)==val,"RF batch")
        runs[m][k]=checked_scores(p,x.iloc[design[k][1]])
    for k in ("W1","W2","W3"):
        for m,folder in [("B_full",VIEW_ID),("A1_Retro","b_full_extended_ablation"),("A4_Extended","b_full_extended_ablation")]:
            d=root/"results/modeling"/folder/k
            need(sha(d/(m+".parquet"))==bm.read_json(d/(m+".json"))["pred_sha"],m)
            runs[m][k]=checked_scores(d/(m+".parquet"),x.iloc[design[k][1]])
    design=dict(design)
    for parts in runs.values():
        for prefix,num in [("A",4),("C",5),("D",5)]:
            folds=[prefix+str(j+1) for j in range(num)]
            if not all(k in parts for k in folds):
                continue
            order=np.concatenate([design[k][1] for k in folds])
            need(np.array_equal(np.sort(order),np.arange(len(x))),"Incomplete competition OOF")
            pooled=np.concatenate([parts[k] for k in folds])[np.argsort(order)]
            for label,ix in [("_OOF",np.arange(len(x))),("_on_W3",design["W3"][1])]:
                parts[prefix+label]=pooled[ix]
                design[prefix+label]=(None,ix)
    metrics,points,budget,curves=[],[],[],[]
    for m,parts in sorted(runs.items()):
        for k,pred in sorted(parts.items()):
            te=design[k][1]
            frame=x.iloc[te]
            for scope,mask in budget_masks(frame).items():
                y=frame.Response.to_numpy()[mask]
                p=pred[mask]
                meta=dict(model=m,split=k,scope=scope,n=len(y),positive=int(y.sum()))
                t=scan_thresholds(y,p)
                choices=operating_points(t)
                points.extend(dict(meta,criterion=key,**v) for key,v in choices.items())
                cuts=t.tp.diff().fillna(1)>0
                curves.append(t.loc[cuts,["tp","fp","threshold","precision","recall"]].assign(**meta))
                budgets=list(threshold_budgets(y,p))
                budget.extend(dict(meta,**r) for r in budgets)
                top=next(r for r in budgets if r["budget_pct"]==1)
                metrics.append(dict(meta,decision="budget_1",**top))
                for key in ("mcc","f1"):
                    metrics.append(dict(meta,decision="oracle_"+key,**choices[key]))
                fixed=[("fixed_05",.5)]
                if m=="R3meta":
                    fixed.append(("stage1_history",bm.read_json(out/f"{m}_{k}.json")["meta_cut"]))
                if m in ("B+R4","B+R4date","B+R4enc","R4"):
                    fixed.append(("quantile_998",float(np.quantile(pred,.998))))
                if k in ("W2","W3"):
                    prior=[w for w in sorted(parts) if w.startswith("W") and w<k]
                    if prior:
                        history=np.concatenate([design[w][1] for w in prior])
                        keep=x.end.to_numpy()[history]<frame.start.min()
                        keep &= budget_masks(x.iloc[history])[scope]
                        h=history[keep]
                        need(not np.intersect1d(h,te).size and x.end.iloc[h].max()<frame.start.min(),"forward")
                        scores=np.concatenate([parts[w] for w in prior])[keep]
                        policy=operating_points(scan_thresholds(x.Response.to_numpy()[h],scores))["mcc"]
                        fixed.append(("forward_"+"+".join(prior),policy["threshold"]))
                for name,cut in fixed:
                    flag=p>cut if (m.startswith("R5") and name=="fixed_05") or name=="quantile_998" else p>=cut
                    metrics.append(dict(meta,decision=name,threshold=cut,
                                        **threshold_counts(int(y[flag].sum()),int(flag.sum()),len(y),int(y.sum()))))
                for r in reversed(metrics):
                    if "roc_auc" in r and r["decision"]=="budget_1":
                        break
                    r.update(ap=t.ap.iloc[0],roc_auc=t.roc_auc.iloc[0])
                    if r["decision"]=="budget_1":
                        break
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(points).to_csv(out/"operating_points.csv",index=False)
    pd.DataFrame(budget).to_csv(out/"budgets.csv",index=False)
    pd.concat(curves,ignore_index=True).to_parquet(out/"pr_curves.parquet",index=False)


def competition_run(a):
    import advanced_feature_engineering as af
    from threadpoolctl import threadpool_limits
    root=a.root.resolve()
    out=root/"results/modeling/kaggle_reproduction"
    out.mkdir(exist_ok=True)
    need(shutil.disk_usage(out).free>1_500_000_000,"Disk space")
    with threadpool_limits(limits=2):
        if not (out/"R5.parquet").exists():
            af.competition_cache(root,out)
            af.competition_features(root,out)
        x=pd.read_parquet(out/"population.parquet")
        full=(out/"memberships_full.parquet").exists() or any(
            k[0] in "CD" and k[1:]!="1" for k in a.reference_splits.split(",") if k)
        design=reference_design(x,out,full=full)
        reference_diagnostics(out,x)
        for m in a.reproduce.split(","):
            if m=="report":
                continue
            for split in a.reference_splits.split(","):
                reference_fit(root,out,x,design,m,split)
                gc.collect()
        reference_report(root,out,x,design)



def reference_stage(root,out,x,method,split,tr,te):
    """Reduced-memory Liam views. Use forward OOF for both stages."""
    import advanced_feature_engineering as af
    import xgboost as xgb
    need(split.startswith("W"),"Forward views only")
    y=x.Response.to_numpy()
    tag=method+"_"+split
    if method=="R3meta":
        data=np.full((len(x),6),np.nan,np.float32)
        for j in range(6):
            for f in range(1,int(split[1])+1):
                p=out/f"R3V{j+1}_W{f}.parquet"
                meta=bm.read_json(p.with_suffix(".json"))
                rows=x.fold==f
                need(meta["pred_sha"]==sha(p) and meta["max_end"]<x.start[rows].min(),"OOF boundary")
                data[rows,j]=checked_scores(p,x[rows])
        tr=tr[np.isin(x.fold.to_numpy()[tr],[1,2])]
        need(len(tr)>0 and np.isfinite(data[np.r_[tr,te]]).all(),"Missing Stage 0")
        params=dict(eta=.1,max_depth=3,subsample=.95,colsample_bytree=.8,seed=44)
        cols=[f"V{j}" for j in range(1,7)]
    else:
        v=int(method[-1])
        if not (out/"R3neighbor5.parquet").exists():
            af.reference_sort_views(root,out,x)
        if not (out/"cat_count.npy").exists():
            af.reference_station_views(root,out,x)
        # Use the authors' 21 named SortFeatures3 sensors and representative timestamps.
        keys=["R3num","R3"] if v==2 else ["R3num","R3sort2","R3path"]
        if v!=4:
            keys+=["fit_dates"]
        if v in (4,6):
            keys+=["R4date"]
        if v in (5,6):
            keys+=["R3neighbor5"]
        cols=[]
        blocks=[]
        for key in keys:
            block=reference_block(out,x,key)
            if key=="R3":
                block=block.replace(9999999,np.nan)
            if key=="R3path":
                block=block[["num_sum","positive","negative","zero","missing","path_count"]]
            if key=="R3neighbor5":
                block=block[[k for k in block if k.endswith("_diff")]]
            if key=="R3sort2":
                block=block[[k for k in block if k.endswith("Diff")]]
                times=reference_block(out,x,"R3")
                block=block.assign(**{k:times[k] for k in ("StartTime","EndTime","TotalTime")})
            if key=="R4date":
                # Per timestamp, previous and next sorted time differences on Fit telemetry.
                d={}
                for k in block:
                    if "_S24_" not in k and "_S25_" not in k and "_S32_" not in k:
                        continue
                    values=block[k].to_numpy()
                    order=np.lexsort((x.Id.to_numpy(),values))
                    d[k+"_prev"],d[k+"_next"]=af.competition_neighbors(values,order,np.arange(len(x)),boundary=np.nan)
                block=pd.DataFrame(d)
            cols.extend([key+"_"+k for k in block])
            blocks.append(block.to_numpy(dtype=np.float32,copy=False))
        if v!=4:
            for sensor in ("L3_S32_F3851","L3_S32_F3853","L3_S32_F3854"):
                col=af.competition_column(root,"categorical",sensor,len(x))
                blocks.append(np.nan_to_num(col)[:,None])
                cols.append(sensor)
        data=np.column_stack(blocks)
        del blocks,block
        params=dict(eta=.1,max_depth=10 if v<=4 else 5,subsample=.95,
                    colsample_bytree={5:.4,6:.7}.get(v,.5),seed=12 if v==3 else 44)
    need(x.end.iloc[tr].max()<x.start.iloc[te].min(),"Stage overlap")
    cut=np.quantile(x.start.to_numpy()[tr],.8,method="higher")
    learn=tr[x.end.to_numpy()[tr]<cut]
    check=tr[x.start.to_numpy()[tr]>=cut]
    need(len(learn)>0 and len(check)>0 and not np.intersect1d(learn,check).size,"inner split")
    params.update(objective="binary:logistic",eval_metric="auc",nthread=2,tree_method="hist")
    d=xgb.QuantileDMatrix(data[learn],label=y[learn],nthread=2)
    hold=xgb.DMatrix(data[check],label=y[check],nthread=2)
    trial=xgb.train(params,d,10000,evals=[(hold,"past")],early_stopping_rounds=10,verbose_eval=False)
    rounds=trial.best_iteration+1
    info={}
    if method=="R3meta":
        # Seven thresholds, selected entirely inside the historical meta-training sample.
        q=trial.predict(hold,iteration_range=(0,rounds))
        def metric(cutoff):
            flag=q>=cutoff
            return float(threshold_counts(int(y[check][flag].sum()),int(flag.sum()),len(check),int(y[check].sum()))["mcc"])
        info["meta_cut"]=float(max(np.arange(20,51,5)/100,key=metric))
        info["meta_history_mcc"]=metric(info["meta_cut"])
    del trial,d,hold
    gc.collect()
    d=xgb.QuantileDMatrix(data[tr],label=y[tr],nthread=2)
    model=xgb.train(params,d,rounds)
    ck=out/(tag+".ubj")
    model.save_model(ck)
    pred=model.inplace_predict(data[te])
    verify=xgb.Booster(params={"nthread":2})
    verify.load_model(ck)
    need(np.allclose(pred,verify.inplace_predict(data[te])),"Stage reload")
    return pred,dict(checkpoint=ck.name,model_sha=sha(ck),rounds=rounds,params=params,train=len(tr),
                     width=len(cols),features=cols,max_end=int(x.end.iloc[tr].max()),inner_cut=int(cut),
                     inner_train=len(learn),inner_check=len(check),**info)


if __name__=="__main__":
    main()
