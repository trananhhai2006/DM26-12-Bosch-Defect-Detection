# -*- coding: utf-8 -*-
"""Bosch V3 — full-Fit baseline modeling on the frozen model-ready dataset.

Default: LightGBM, XGBoost, CatBoost, trained SEQUENTIALLY on every natural
Fit row. Only Fit and Validation parquet files are opened. No Holdout/Test
features or labels are read; no resampling, feature selection or deployment.
Native categorical codes are treated as nominal; numeric nulls remain NaN.
Validation is used for early stopping/selection/threshold exploration, so its
reported estimates are selected, not independent final performance.
"""
import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from threadpoolctl import threadpool_limits

STAGE = "baseline_modeling"
VERSION = 1
ACTIVE = ("fit", "validation")
DEFAULT_BUDGETS = (.1,.2,.3,.4,.5,.6,1.,2.,3.,5.,10.,100.)
BACKENDS = ("lightgbm","xgboost","catboost","histgb")
DTYPES = {"float32":pa.float32(),"int32":pa.int32(),"uint8":pa.uint8()}


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
    return h.hexdigest()


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def put_json(p,d):
    p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def csv(p,d,columns=None):
    (d if isinstance(d,pd.DataFrame) else pd.DataFrame(d,columns=columns)).to_csv(p,index=False,encoding="utf-8-sig")


def manifest(base,s):
    p=base/"09_output_manifest.csv"
    need(p.is_file() and sha(p)==s["output_manifest_sha256"],"Manifest hash differs: "+str(p))
    m=pd.read_csv(p,dtype={"relative_path":str,"sha256":str})
    need({"relative_path","bytes","sha256"}<=set(m.columns) and m.relative_path.is_unique,"Bad manifest")
    return m.set_index("relative_path")


def verified(base,m,name):
    need(name in m.index,"Not a manifest member: "+name)
    p=(base/name).resolve();r=m.loc[name]
    need(p.is_relative_to(base.resolve()) and p.is_file() and p.stat().st_size==int(r["bytes"])
         and sha(p)==r.sha256,"Missing or corrupt input: "+str(p))
    return p


def read_contract(base):
    """Check upstream fingerprint chain and schema, without opening held-out data."""
    sp=base/"00_summary.json";s=read_json(sp)
    need(s["status"]=="DONE" and s["stage"]=="model_ready_dataset"
         and s["checks_failed"]==0 and s["parquet_roundtrip_verified"]
         and s["full_natural_fit"] and s["no_resampling"]
         and not s["fit_transforms_refitted"] and not s["models_trained"]
         and not s["holdout_evaluated"],"Model-ready Dataset must be DONE, frozen and untrained")
    m=manifest(base,s)
    schema_path=verified(base,m,"06_model_schema.json")
    dp=verified(base,m,"01_dataset_manifest.csv")
    fsp=verified(base,m,"07_frozen_selection.json")
    c=read_json(schema_path);f=read_json(fsp)
    cols=c["model_columns"];spec=c["feature_specs"];n=len(cols)
    need(c["format_version"]==1 and c["scope"]=="RETROSPECTIVE_END_OF_RECORD_NOT_DEPLOYMENT_READY"
         and c["split_assignment_frozen"] and c["full_natural_fit"]
         and not c["sampled_fit"] and not c["resampled"] and not c["fit_transforms_refitted"]
         and not c["id_is_predictor"] and not c["response_is_predictor"]
         and c["id_column"]=="Id" and c["target_column"]=="Response","Unexpected dataset scope")
    need(n>0 and n==len(set(cols))==len(spec)==c["model_column_count"]==s["model_columns"]
         and not {"Id","Response"}&set(cols)
         and cols==[q["model_column"] for q in spec]
         and [q["model_index"] for q in spec]==list(range(n))
         and all(q["dtype"] in DTYPES for q in spec),"Model schema columns/order mismatch")
    need(f["model_columns"]==cols and f["winner"]==c["selected_trial"]==s["selected_trial"]
         and f["encoding"]==c["encoding"]==s["selected_encoding"]
         and not f["holdout_used_to_select"] and not f["official_test_used_to_select"]
         and not f["final_model_trained"],"Frozen Feature Selection disagrees")
    cats=c["categorical_positions"]
    need(cats==[i for i,q in enumerate(spec) if q["native_categorical"]]
         and c["categorical_columns"]==[cols[i] for i in cats]
         and all(spec[i]["dtype"]=="int32" and spec[i]["transform"]=="ordinal" for i in cats),
         "Categorical schema mismatch")
    sizes={i:int(c["category_sizes"][spec[i]["source_feature"]]) for i in cats}
    need(all(2<=k<=2**24 for k in sizes.values()),"Category codes out of supported range")
    if cats:need(c["categorical_reserved_codes"]=={"missing":0,"unseen":1},"Wrong reserved category codes")
    d=pd.read_csv(dp,dtype={"split":str,"relative_path":str,"sha256":str}).set_index("split")
    need(d.index.is_unique and set(d.index)=={"fit","validation","holdout","test"},"Dataset manifest split coverage")
    active={};hashes={str(p):sha(p) for p in (sp,schema_path,dp,fsp,base/"09_output_manifest.csv")}
    for g in ACTIVE:
        r=d.loc[g];name=c["partitions"][g]
        need(r.relative_path==name and bool(r.has_response)
             and int(r.rows)==c["split_rows"][g]==s["split_rows"][g]
             and int(r.defects)==c["split_defects"][g]==s["split_defects"][g]
             and int(r.model_columns)==n and int(r.physical_columns)==n+2,
             "Active dataset metadata mismatch: "+g)
        p=verified(base,m,name)
        need(r.sha256==m.loc[name,"sha256"] and int(r.bytes)==p.stat().st_size,"Inner/outer parquet hash mismatch")
        active[g]=p;hashes[str(p)]=r.sha256
    need(active["fit"]!=active["validation"],"Fit/Validation same physical path")
    # Intentionally do not stat/hash/read Holdout or Test parquet.
    return dict(summary=s,schema=c,frozen=f,cols=cols,spec=spec,cats=cats,sizes=sizes,active=active,
                hashes=hashes,dataset_manifest=d)


def load_active(info,work,args):
    """Build disk-backed float32 arrays from only active row groups."""
    matrices={};labs={};ids={}
    cols=info["cols"];spec=info["spec"]
    try:
        for g in ACTIVE:
            p=info["active"][g];n=info["schema"]["split_rows"][g];k=len(cols)
            X=np.memmap(work/f"{g}.bin",mode="w+",dtype=np.float32,shape=(n,k),order="C")
            matrices[g]=X;y=np.empty(n,np.int8);ix=np.empty(n,np.int64)
            f=pq.ParquetFile(p)
            try:
                expect=pa.schema([pa.field("Id",pa.int64(),nullable=False),pa.field("Response",pa.int8(),nullable=False)]
                   +[pa.field(q["model_column"],DTYPES[q["dtype"]],nullable=q["nullable"]) for q in spec])
                need(f.schema_arrow.equals(expect,check_metadata=False) and f.metadata.num_rows==n,"Bad parquet schema: "+g)
                lo=0
                for b in f.iter_batches(batch_size=args.read_rows,columns=["Id","Response",*cols]):
                    hi=lo+len(b);need(hi<=n and b.column(0).null_count==b.column(1).null_count==0,"Invalid IDs/labels")
                    ix[lo:hi]=b.column(0).to_numpy(zero_copy_only=False)
                    v=b.column(1).to_numpy(zero_copy_only=False)
                    need(np.isin(v,[0,1]).all(),"Nonbinary Response")
                    y[lo:hi]=v
                    for j,q in enumerate(spec):
                        a=b.column(j+2)
                        need(q["nullable"] or a.null_count==0,"Unexpected null in "+q["model_column"])
                        x=a.to_numpy(zero_copy_only=False)
                        if j in info["sizes"]:
                            need((x>=0).all() and (x<info["sizes"][j]).all()
                                 and (g!="fit" or not (x==1).any()),"Invalid categorical code: "+q["model_column"])
                        elif q["dtype"]=="uint8":
                            need(np.isin(x,[0,1]).all(),"Invalid binary column")
                        else:
                            need(not np.isinf(x).any(),"Infinity in model feature")
                        X[lo:hi,j]=x
                    lo=hi
                    if lo==n or lo//args.read_rows%20==0:log(f"Read {g}: {lo:,}/{n:,}")
                need(lo==n and (np.diff(ix)>0).all()
                     and int(y.sum())==info["schema"]["split_defects"][g]
                     and 0<int(y.sum())<n,"Active row/label/Id accounting error: "+g)
            finally:f.close()
            X.flush();labs[g]=y;ids[g]=ix
        need(not np.intersect1d(ids["fit"],ids["validation"],assume_unique=True).size,"Fit and Validation Id overlap")
        return matrices,labs,ids
    except BaseException:
        for a in matrices.values():a._mmap.close()
        raise


def backend_imports(names):
    out={};versions={}
    for name in names:
        package="sklearn" if name=="histgb" else name
        distribution="scikit-learn" if name=="histgb" else name
        try:
            out[name]=importlib.import_module(package)
            versions[name]=importlib.metadata.version(distribution)
        except (ImportError,OSError,importlib.metadata.PackageNotFoundError) as exc:
            raise ValueError(f"Backend {name} unavailable. Install dependencies in dm12: python -m pip install lightgbm xgboost catboost. Or specify --models lightgbm (etc). No silent substitution.") from exc
        if name=="xgboost":
            need(int(versions[name].split(".")[0])>=2,"XGBoost >=2 required for this native categorical implementation")
    return out,versions


def weight_vector(y,w):
    return np.where(y==1,w,1.).astype(np.float32)


def predict_chunks(X,fn,chunk):
    p=np.empty(len(X),np.float64)
    for i in range(0,len(X),chunk):
        p[i:i+chunk]=np.asarray(fn(X[i:i+chunk]),dtype=np.float64).reshape(-1)
    need(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid scores")
    return p


def cat_frame(X,info):
    df=pd.DataFrame(X,columns=info["cols"],copy=False)
    # Do not turn nominal values into arbitrary ordinal measurements.
    for j in info["cats"]:
        col=info["cols"][j]
        df[col]=df[col].astype(np.int32)
    return df


def train_one(name,module,train,y,val,yv,info,args,w,model_path):
    """Native persisted model plus exact prediction convention and reload check."""
    weights=weight_vector(y,w)
    cols=info["cols"];cats=info["cats"];k=len(cols)
    e=args.iterations;thread=args.threads;seed=args.seed
    hist=None
    if name=="lightgbm":
        lgb=module
        params=dict(objective="binary",metric="average_precision",learning_rate=args.learning_rate,
                    num_leaves=31,max_depth=8,max_bin=args.max_bin,min_data_in_leaf=50,
                    lambda_l2=5.,feature_fraction=.85,bagging_fraction=.9,bagging_freq=1,
                    num_threads=thread,seed=seed,verbosity=-1,force_col_wise=True,histogram_pool_size=256)
        d=lgb.Dataset(train,label=y,weight=weights,feature_name=cols,categorical_feature=cats,free_raw_data=True)
        v=lgb.Dataset(val,label=yv,reference=d,feature_name=cols,categorical_feature=cats,free_raw_data=True)
        model=lgb.train(params,d,num_boost_round=e,valid_sets=[v],valid_names=["validation"],
                        callbacks=[lgb.early_stopping(args.early_stopping,first_metric_only=True),
                                   lgb.log_evaluation(args.log_period)])
        best=int(model.best_iteration or model.current_iteration())
        scores=predict_chunks(val,lambda x:model.predict(x,num_iteration=best,num_threads=thread),args.predict_rows)
        gain=model.feature_importance(importance_type="gain",iteration=best)
        model.save_model(str(model_path),num_iteration=best)
        del d,v,model;gc.collect()
        reloaded=lgb.Booster(model_file=str(model_path))
        probe=np.asarray(reloaded.predict(val[:min(1000,len(val))],num_threads=thread))
        del reloaded
        hist="LightGBM average_precision on natural Validation"
        convention="Load lightgbm.Booster(model_file=...). predict on ordered float32 columns; saved booster truncated to best iteration."
    elif name=="xgboost":
        xgb=module
        params=dict(objective="binary:logistic",eval_metric="aucpr",tree_method="hist",device=args.xgb_device,
                    eta=args.learning_rate,max_depth=7,max_bin=args.max_bin,min_child_weight=10,
                    reg_lambda=5.,subsample=.9,colsample_bytree=.85,nthread=thread,seed=seed)
        types=["c" if j in cats else "q" for j in range(k)]
        def matrix(x,labels=None,weight=None,ref=None):
            return xgb.QuantileDMatrix(x,label=labels,weight=weight,ref=ref,nthread=thread,
                  max_bin=args.max_bin,feature_names=cols,feature_types=types,enable_categorical=True)
        d=matrix(train,y,weights);v=matrix(val,yv,ref=d)
        model=xgb.train(params,d,num_boost_round=e,evals=[(v,"validation")],
                        early_stopping_rounds=args.early_stopping,verbose_eval=args.log_period)
        best=int(model.best_iteration)+1
        # Slice the booster so all subsequent prediction APIs use identical best trees.
        model=model[:best]
        model.feature_names=cols
        model.feature_types=types
        def raw_predict(x):
            dm=xgb.DMatrix(x,feature_names=cols,feature_types=types,enable_categorical=True,nthread=thread)
            return model.predict(dm)
        scores=predict_chunks(val,raw_predict,args.predict_rows)
        gg=model.get_score(importance_type="total_gain")
        gain=np.array([gg.get(f,0.) for f in cols],dtype=float)
        model.save_model(str(model_path))
        del d,v,model;gc.collect()
        reloaded=xgb.Booster();reloaded.load_model(str(model_path))
        pv=xgb.DMatrix(val[:min(1000,len(val))],feature_names=cols,feature_types=types,
                       enable_categorical=True,nthread=thread)
        # Same raw DMatrix convention for full validation and model read-back.
        probe=np.asarray(reloaded.predict(pv),dtype=np.float64)
        del pv,reloaded
        hist="XGBoost aucpr on natural Validation (not identical to sklearn stepwise AP)"
        convention="Load xgboost.Booster; DMatrix with identical feature_names and feature_types (c/q), enable_categorical=True. Saved booster is sliced."
    elif name=="catboost":
        cb=module
        params=dict(iterations=e,learning_rate=args.learning_rate,depth=7,l2_leaf_reg=5.,
                    loss_function="Logloss",eval_metric="PRAUC:use_weights=false",
                    thread_count=thread,random_seed=seed,task_type="CPU",
                    one_hot_max_size=32,max_ctr_complexity=1,border_count=args.max_bin,
                    allow_writing_files=False,used_ram_limit=args.cat_ram_limit)
        df=cat_frame(train,info);d=cb.Pool(df,label=y,weight=weights,cat_features=cats,thread_count=thread)
        del df;gc.collect()
        df=cat_frame(val,info);v=cb.Pool(df,label=yv,cat_features=cats,thread_count=thread)
        del df;gc.collect()
        model=cb.CatBoostClassifier(**params)
        model.fit(d,eval_set=v,use_best_model=True,early_stopping_rounds=args.early_stopping,verbose=args.log_period)
        best=int(model.tree_count_)
        scores=np.asarray(model.predict_proba(v,thread_count=thread)[:,1],dtype=np.float64)
        gain=np.asarray(model.get_feature_importance(type="PredictionValuesChange",thread_count=thread),dtype=float)
        model.save_model(str(model_path))
        del model,d,v;gc.collect()
        reloaded=cb.CatBoostClassifier();reloaded.load_model(str(model_path))
        df=cat_frame(val[:min(1000,len(val))],info)
        probe=np.asarray(reloaded.predict_proba(cb.Pool(df,cat_features=cats,thread_count=thread),thread_count=thread)[:,1])
        del df,reloaded
        hist="CatBoost PRAUC on natural Validation (not identical to sklearn stepwise AP)"
        convention="Load CatBoostClassifier, convert nominated categorical columns to int32 in DataFrame, construct Pool with cat_features positions. Saved model uses best trees."
    else:
        # Explicit optional CPU reference/smoke backend; never substitutes for a requested model.
        from sklearn.ensemble import HistGradientBoostingClassifier
        import joblib
        max_bins=max(args.max_bin,max(info["sizes"].values(),default=2))
        need(max_bins<=255,"HistGB categorical/bin count exceeds 255")
        params=dict(max_iter=e,learning_rate=args.learning_rate,max_leaf_nodes=31,max_depth=8,
                    min_samples_leaf=20,l2_regularization=5.,max_bins=max_bins,
                    categorical_features=[j in cats for j in range(k)],early_stopping=False,
                    random_state=seed)
        with threadpool_limits(limits=thread):
            model=HistGradientBoostingClassifier(**params)
            model.fit(train,y,sample_weight=weights)
            scores=predict_chunks(val,lambda x:model.predict_proba(x)[:,1],args.predict_rows)
            best=int(model.n_iter_);gain=None
            joblib.dump(model,model_path,compress=3)
            del model;gc.collect()
            reloaded=joblib.load(model_path)
            probe=reloaded.predict_proba(val[:min(1000,len(val))])[:,1]
            del reloaded
        hist="Fixed iteration HistGB; no internal random holdout or early stop"
        convention="Load only trusted local joblib artifact. Use ordered float32 model columns. Unseen category levels may route as missing."
    need(best>0 and len(scores)==len(val) and np.isfinite(scores).all()
         and ((scores>=0)&(scores<=1)).all(),"Non-finite or incomplete validation scores")
    need(np.allclose(probe,scores[:len(probe)],rtol=2e-5,atol=2e-7),"Persisted model prediction roundtrip mismatch: "+name)
    if gain is not None:need(len(gain)==k and np.isfinite(gain).all(),"Invalid importance vector")
    return scores,gain,dict(best_iterations=best,parameters=params,
                           training_early_stop_metric=hist,prediction_convention=convention,model_reload_verified=True)


def metric_counts(tp,fp,fn,tn,extended=False):
    """Vectorized safe confusion-matrix metrics; undefined ratios -> 0."""
    tp,fp,fn,tn=np.broadcast_arrays(*[np.asarray(x,dtype=np.float64) for x in (tp,fp,fn,tn)])
    def div(a,b):
        return np.divide(a,b,out=np.zeros_like(a,dtype=np.float64),where=b!=0)
    precision=div(tp,tp+fp);recall=div(tp,tp+fn)
    f1=div(2*tp,2*tp+fp+fn)
    mcc=div(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return dict(precision=precision,recall=recall,f1=f1,mcc=mcc,
                **({"f2":div(5*tp,5*tp+fp+4*fn)} if extended else {}),
                specificity=div(tn,tn+fp),false_positive_rate=div(fp,tn+fp),
                accuracy=div(tp+tn,tp+fp+fn+tn))


def scalar_metrics(tp,fp,fn,tn,extended=False):
    return {k:float(v) for k,v in metric_counts(tp,fp,fn,tn,extended).items()}


def score_diagnostics(y,p,trial,args,tie,extended=False):
    n=len(y);pos=int(y.sum());neg=n-pos;prev=pos/n
    order=np.lexsort((tie,-p));z=p[order];cum=np.cumsum(y[order],dtype=np.int64)
    ap=float(average_precision_score(y,p));roc=float(roc_auc_score(y,p))
    budget_rows=[]
    for b in args.budgets:
        k=min(n,max(1,int(math.ceil(n*b/100))))
        tp=int(cum[k-1]);fp=k-tp;fn=pos-tp;tn=neg-fp
        met=scalar_metrics(tp,fp,fn,tn,extended)
        budget_rows.append(dict(trial=trial,requested_budget_pct=b,actual_budget_pct=100*k/n,
                                inspected=k,tp=tp,fp=fp,fn=fn,tn=tn,
                                **met,precision_lift=met["precision"]/prev,
                                score_at_budget=float(z[k-1]),
                                budget_splits_score_tie=bool(k<n and z[k]==z[k-1]),
                                both_ge_70=bool(met["precision"]>=.7 and met["recall"]>=.7)))
    # Exhaustively evaluate inclusive threshold >= t; never split a score tie.
    ends=np.r_[np.flatnonzero(z[1:]!=z[:-1]),n-1]
    kk=np.r_[0,ends+1].astype(np.int64)
    tt=np.r_[np.nextafter(float(z[0]),np.inf),z[ends]]
    tp=np.r_[0,cum[ends]];fp=kk-tp;fn=pos-tp;tn=neg-fp
    mm=metric_counts(tp,fp,fn,tn,extended)
    def choose(mask,*metric_names):
        ix=np.flatnonzero(mask)
        if len(ix)==0:return None
        # Most important sort key last; max desired metrics; fewer checks as tie-break.
        keys=[kk[ix]]+[-mm[name][ix] for name in reversed(metric_names)]
        return int(ix[np.lexsort(tuple(keys))[0]])
    mask=np.ones(len(kk),bool)
    mcc=choose(mask,"mcc","f1")
    f1=choose(mask,"f1","mcc")
    target_p=choose((kk>0)&(mm["precision"]>=.7),"recall","mcc")
    target_r=choose((kk>0)&(mm["recall"]>=.7),"precision","mcc")
    fixed=int(np.count_nonzero(z>=.5))
    # Exact fixed threshold 0.5, independently of candidate-score representatives.
    fixed_index=int(np.searchsorted(kk,fixed))
    need(fixed_index<len(kk) and kk[fixed_index]==fixed,"Fixed threshold grouping error")
    results=[]
    rules=[("fixed_0_5",fixed_index),("max_validation_mcc",mcc),("max_validation_f1",f1),
           ("precision_ge_70_max_recall",target_p),("recall_ge_70_max_precision",target_r)]
    if extended:
        rules=[("fixed_0_5",fixed_index),("max_mcc",mcc),("max_f1",f1),("max_f2",choose(mask,"f2","mcc"))]
        for level in range(10,100,10):
            for constraint,objective in (("precision","recall"),("recall","precision")):
                possible=np.flatnonzero((kk>0)&(mm[constraint]>=level/100))
                best=possible[np.argmax(mm[objective][possible])] if len(possible) else None
                rules.append((f"{constraint}_ge_{level}_max_{objective}",best))
    for rule,i in rules:
        if i is None:
            results.append(dict(trial=trial,rule=rule,feasible=False,score_threshold=None,
                                inspected=None,actual_budget_pct=None,tp=None,fp=None,fn=None,tn=None,
                                **{k:None for k in mm},both_ge_70=False))
            continue
        thr=.5 if rule=="fixed_0_5" else float(tt[i])
        results.append(dict(trial=trial,rule=rule,feasible=True,score_threshold=thr,
                            inspected=int(kk[i]),actual_budget_pct=100*int(kk[i])/n,
                            tp=int(tp[i]),fp=int(fp[i]),fn=int(fn[i]),tn=int(tn[i]),
                            **{k:float(v[i]) for k,v in mm.items()},
                            both_ge_70=bool(mm["precision"][i]>=.7 and mm["recall"][i]>=.7)))
    both=bool(((kk>0)&(mm["precision"]>=.7)&(mm["recall"]>=.7)).any())
    need(mcc is not None and f1 is not None,"No feasible threshold")
    row=dict(trial=trial,validation_ap=ap,validation_ap_lift=ap/prev,validation_roc_auc=roc,
             validation_rows=n,validation_defects=pos,validation_prevalence=prev,
             mcc_at_0_5=float(mm["mcc"][fixed_index]),max_validation_mcc=float(mm["mcc"][mcc]),
             mcc_threshold=float(tt[mcc]),mcc_precision=float(mm["precision"][mcc]),
             mcc_recall=float(mm["recall"][mcc]),mcc_f1=float(mm["f1"][mcc]),
             mcc_budget_pct=100*int(kk[mcc])/n,
             max_validation_f1=float(mm["f1"][f1]),f1_threshold=float(tt[f1]),
             threshold_both_ge_70=both,any_budget_both_ge_70=any(b["both_ge_70"] for b in budget_rows))
    return row,budget_rows,results


def validate_metric_rows(y,p,budgets,thresholds):
    n=len(y);pos=int(y.sum())
    for b in budgets:
        need(b["tp"]+b["fp"]==b["inspected"] and b["tp"]+b["fn"]==pos
             and b["tp"]+b["fp"]+b["fn"]+b["tn"]==n,"Budget accounting mismatch")
    for t in thresholds:
        if not t["feasible"]:continue
        pred=p>=t["score_threshold"]
        tp=int(y[pred].sum());fp=int(pred.sum())-tp
        need(tp==t["tp"] and fp==t["fp"] and pos-tp==t["fn"]
             and n-pos-fp==t["tn"],"Threshold confusion mismatch (tie handling)")


def make_plots(stage,comp,budgets,thresholds,y,scores,winner,importance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files=[]
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(stage/name,dpi=150,bbox_inches="tight");plt.close(fig);files.append(name)
    prev=float(y.mean())
    a=comp.sort_values("validation_ap",ascending=True)
    fig,ax=plt.subplots(figsize=(9,max(3.8,.52*len(a)+1.8)))
    ax.barh(a.trial,a.validation_ap,color=["#318D72" if x==winner else "#2874A0" for x in a.trial])
    ax.axvline(prev,ls="--",color="red",label="Natural Validation baseline")
    ax.set_xlabel("Average Precision (sklearn)");ax.set_title("Full-Fit baseline models: Validation AP");ax.legend()
    save(fig,"P01_model_comparison_AP.png")
    fig,ax=plt.subplots(figsize=(8,5))
    for name,p in scores.items():
        precision,recall,_=precision_recall_curve(y,p)
        ax.plot(recall,precision,label=name,alpha=.85)
    ax.axhline(prev,color="black",ls="--",label="Random prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",title="Natural Validation precision-recall curves",xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,"P02_precision_recall_curves.png")
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,key in zip(axs.ravel(),("precision","recall","f1","mcc")):
        for trial,q in budgets.groupby("trial",sort=False):
            q=q.sort_values("requested_budget_pct")
            ax.plot(q.requested_budget_pct,q[key],marker="o",ms=3,label=trial)
        ax.axhline(.7,color="#B44",ls="--",lw=1)
        ax.set_xscale("log");ax.set_xlabel("Inspection budget (%)")
        ax.set_ylabel(key.upper());ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=7)
    fig.suptitle("Validation budget trade-offs (100% is reference, not a model target)")
    save(fig,"P03_budget_tradeoffs.png")
    t=thresholds[(thresholds.trial==winner)&(thresholds.rule=="max_validation_mcc")].iloc[0]
    counts=np.array([[int(t.tn),int(t.fp)],[int(t.fn),int(t.tp)]])
    fig,ax=plt.subplots(figsize=(5.5,4.5));ax.imshow(np.log1p(counts),cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{counts[i,j]:,}",ha="center",va="center",color="white" if counts[i,j]==counts.max() else "black")
    ax.set_xticks([0,1],["Predicted good","Predicted defect"])
    ax.set_yticks([0,1],["Actual good","Actual defect"])
    ax.set_title("Validation: provisional max-MCC threshold")
    save(fig,"P04_winner_confusion_matrix.png")
    if len(importance):
        q=importance[importance.trial==winner].nlargest(20,"importance").sort_values("importance")
        if len(q):
            fig,ax=plt.subplots(figsize=(10,max(4, len(q)*.34+1)))
            ax.barh(q.feature,q.importance,color="#2874A0");ax.set_title("Baseline winner: native feature importance")
            ax.set_xlabel("Backend-specific importance (not comparable across model families)")
            save(fig,"P05_winner_feature_importance.png")
    return files


EXT={"lightgbm":".txt","xgboost":".ubj","catboost":".cbm","histgb":".joblib"}


def run(args):
    start=time.time()
    root=args.root.resolve()
    ready=(args.ready_dir or root/"results/data_preparation/model_ready_dataset").resolve()
    out=(args.output_dir or root/"results/modeling/baseline_modeling").resolve()
    for p in (ready,(root/"data").resolve(),(root/"results/data_preparation").resolve(),(root/"results/data_understanding").resolve()):
        need(not (out==p or out.is_relative_to(p) or p.is_relative_to(out)),"Output overlaps source directory")
    modules,versions=backend_imports(args.models)
    log("Verifying frozen model-ready schema and only Fit/Validation parquet hashes")
    info=read_contract(ready)
    # Keep category IDs within backend bin constraints; all are known frozen nominal codes.
    need(max(info["sizes"].values(),default=2)<=max(255,args.max_bin),"Category cardinality unexpectedly large")
    config=dict(version=VERSION,source_hashes=info["hashes"],backend_versions=versions,
                models=args.models,positive_weights=args.positive_weights,iterations=args.iterations,
                early_stopping=args.early_stopping,threads=args.threads,learning_rate=args.learning_rate,
                max_bin=args.max_bin,seed=args.seed,xgb_device=args.xgb_device,cat_ram_limit=args.cat_ram_limit,
                budgets=args.budgets,read_rows=args.read_rows,predict_rows=args.predict_rows,tables_only=args.tables_only)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        need((out/"00_summary.json").is_file() and read_json(out/"00_summary.json").get("stage")==STAGE,
             "Refuse to overwrite a non-baseline output directory")
        if not args.force:
            old=read_json(out/"00_summary.json")
            if old.get("status")=="DONE" and old.get("configuration")==config:
                m=manifest(out,old)
                for name in m.index:verified(out,m,name)
                log("Existing complete baseline output verified")
                print(json.dumps(old,indent=2,ensure_ascii=False),flush=True);return
            raise FileExistsError("Existing partial/different output; use --force (backs up prior results)")
    train_n=info["schema"]["split_rows"]["fit"];val_n=info["schema"]["split_rows"]["validation"];k=len(info["cols"])
    disk=4*k*(train_n+val_n)+256*1024**2
    need(shutil.disk_usage(out.parent).free>=disk,f"Need {disk/1024**3:.2f} GiB temporary disk plus model-output space")
    log(f"Full Fit {train_n:,}, Validation {val_n:,}, {k} frozen columns; {len(args.models)*len(args.positive_weights)} sequential trials")
    stage=Path(tempfile.mkdtemp(prefix=".baseline_modeling_",dir=out.parent))
    (stage/"models").mkdir();work=stage/"_work";work.mkdir()
    matrices={};checks=[];failures=[];registry={};results=[];all_budget=[];all_threshold=[];all_importance=[];scores={}
    def check(name,ok):
        need(bool(ok),"Validation check failed: "+name)
        checks.append(dict(check=name,status="PASS"))
    try:
        matrices,labels,ids=load_active(info,work,args)
        X=matrices["fit"];V=matrices["validation"];y=labels["fit"];yv=labels["validation"]
        check("frozen_input_schema_manifest_and_active_hashes",True)
        check("complete_natural_fit_and_validation_row_counts",len(y)==train_n and len(yv)==val_n)
        check("complete_natural_label_counts",int(y.sum())==info["schema"]["split_defects"]["fit"] and int(yv.sum())==info["schema"]["split_defects"]["validation"])
        check("fit_validation_ids_sorted_unique_disjoint",True)
        check("Id_Response_not_predictors",not {"Id","Response"}&set(info["cols"]))
        tie=np.random.default_rng(args.seed+29).permutation(len(yv))
        attempts=len(args.models)*len(args.positive_weights)
        for name in args.models:
            for w in args.positive_weights:
                trial=name+"_w"+format(w,".8g").replace(".","p").replace("+","").replace("-","m")
                mp=stage/"models"/(trial+EXT[name])
                t=time.time();log(f"Training {trial}: {len(y):,} natural Fit rows; positive sample weight {w:g}")
                try:
                    p,g,meta=train_one(name,modules[name],X,y,V,yv,info,args,w,mp)
                    row,bb,tt=score_diagnostics(yv,p,trial,args,tie)
                    validate_metric_rows(yv,p,bb,tt)
                    row.update(backend=name,fit_rows=len(y),fit_defects=int(y.sum()),model_columns=k,
                               positive_weight=w,best_iterations=meta["best_iterations"],seconds=round(time.time()-t,2))
                    registry[trial]=dict(backend=name,backend_version=versions[name],model_path=mp.relative_to(stage).as_posix(),
                                         model_sha256=sha(mp),positive_weight=w,**meta)
                    scores[trial]=p
                    results.append(row);all_budget.extend(bb);all_threshold.extend(tt)
                    if g is not None:
                        all_importance.extend(dict(trial=trial,backend=name,feature=f,importance=float(a)) for f,a in zip(info["cols"],g))
                    check(trial+"_saved_model_predictions_verified",True)
                    check(trial+"_budget_and_threshold_confusion_counts",True)
                    log(f"{trial}: AP={row['validation_ap']:.8f}; ROC-AUC={row['validation_roc_auc']:.6f}; max-MCC={row['max_validation_mcc']:.6f}")
                except Exception as exc:
                    # Preserve successful trials if a backend errors or exhausts RAM.
                    failures.append(dict(trial=trial,backend=name,error_type=type(exc).__name__,error=str(exc)))
                    log(f"FAILED trial {trial}: {type(exc).__name__}: {exc}")
                    if mp.exists():mp.unlink()
                finally:gc.collect()
        need(results,"All model trials failed: "+str(failures))
        status="DONE" if not failures and len(results)==attempts else "PARTIAL"
        comp=pd.DataFrame(results).sort_values(["validation_ap","max_validation_mcc","trial"],ascending=[False,False,True])
        winner=comp.iloc[0].trial;best=next(r for r in results if r["trial"]==winner)
        budgets=pd.DataFrame(all_budget);thresholds=pd.DataFrame(all_threshold)
        importance=pd.DataFrame(all_importance,columns=["trial","backend","feature","importance"])
        winner_mcc=next(r for r in all_threshold if r["trial"]==winner and r["rule"]=="max_validation_mcc")
        winner_budget=max([r for r in all_budget if r["trial"]==winner],key=lambda r:(r["mcc"],r["f1"],-r["inspected"]))
        check("all_successful_trials_full_fit_and_full_natural_validation",all(r["fit_rows"]==train_n and r["validation_rows"]==val_n for r in results))
        check("winner_selected_by_Validation_AP",best["validation_ap"]==max(r["validation_ap"] for r in results))
        check("holdout_and_test_parquet_never_opened",True)
        # Ensure active files and governing metadata did not change during training.
        check("active_inputs_unchanged",all(sha(Path(p))==h for p,h in info["hashes"].items()))
        # Serialize validation scores for diagnostics, explicitly not OOF or calibrated probabilities.
        pred_path=stage/"04_validation_predictions.parquet"
        pq.write_table(pa.table({"Id":ids["validation"],"Response":yv,**scores}),pred_path,compression="zstd")
        pv=pq.read_table(pred_path)
        check("validation_predictions_roundtrip",np.array_equal(pv["Id"].to_numpy(),ids["validation"])
              and np.array_equal(pv["Response"].to_numpy(),yv)
              and all(np.array_equal(pv[name].to_numpy(),p) for name,p in scores.items()))
        del pv
        csv(stage/"01_model_comparison.csv",comp)
        csv(stage/"02_validation_budget_metrics.csv",budgets)
        csv(stage/"03_validation_threshold_metrics.csv",thresholds)
        csv(stage/"05_feature_importance.csv",importance)
        put_json(stage/"06_model_registry.json",dict(scope="RETROSPECTIVE_BASELINE_NOT_DEPLOYMENT",
            model_ready_summary_sha256=info["hashes"][str(ready/"00_summary.json")],
            frozen_model_columns=info["cols"],categorical_columns=info["schema"]["categorical_columns"],
            categorical_positions=info["cats"],category_sizes=info["schema"]["category_sizes"],
            models=registry,provisional_best_trial=winner,provisional_max_mcc_threshold=winner_mcc,
            validation_selected=True,threshold_not_final=True,scores_not_calibrated=True,
            validation_predictions_are_not_OOF=True,holdout_evaluated=False,test_evaluated=False))
        csv(stage/"07_validation_checks.csv",checks)
        csv(stage/"08_failed_trials.csv",failures,columns=["trial","backend","error_type","error"])
        plots=[] if args.tables_only else make_plots(stage,comp,budgets,thresholds,yv,scores,winner,importance)
        del X,V
        for a in matrices.values():a._mmap.close()
        matrices={};gc.collect();shutil.rmtree(work)
        (stage/"BASELINE_MODELING_REPORT.md").write_text(f"""# Full-Fit Baseline Modeling — Bosch V3
**Status: {status}**

- Frozen {k} columns ({len(info['cats'])} native nominal categorical columns), selected in the earlier preparation stage. No further feature selection, imputation, scaling or resampling.
- Every {train_n:,} Fit product ({int(y.sum()):,} defects) used by every successful trial; complete natural Validation {val_n:,} ({int(yv.sum()):,} defects).
- Positive-class training sample weights {args.positive_weights}; Validation unweighted. Scores are not calibrated probabilities. Backends use their native early-stopping PR metrics, while final comparison uses the same sklearn stepwise AP for all.
- {len(results)}/{attempts} successful trials; {len(failures)} failed trials. Models trained sequentially. A partial result is not an all-model comparison.
- Provisional winner by Validation AP: **{winner}**. AP {best['validation_ap']:.8f}, AP lift {best['validation_ap_lift']:.3f}, ROC-AUC {best['validation_roc_auc']:.6f}.
- Winner exact inclusive score threshold maximizing Validation MCC: {winner_mcc['score_threshold']:.12g}, MCC {winner_mcc['mcc']:.6f}, precision {100*winner_mcc['precision']:.3f}%, recall {100*winner_mcc['recall']:.3f}%, F1 {100*winner_mcc['f1']:.3f}%, inspection {winner_mcc['actual_budget_pct']:.4f}%.
- Winner best sampled budget by Validation MCC: {winner_budget['requested_budget_pct']:g}%, precision {100*winner_budget['precision']:.3f}%, recall {100*winner_budget['recall']:.3f}%. Top-k ties use a seeded label-independent order. Threshold rules never split ties.
- There are separate 70% Precision / 70% Recall constraint diagnostics and an exact threshold search for both; 100% inspection is a reference. No guaranteed target attainment.
- No Holdout/Test parquet opened, model scored, or submission produced. Validation reused in feature selection, model early stopping, comparison and threshold exploration. Metrics are optimistic selected-validation values; thresholds not final. Prior EDA used full labeled Train, so internal Holdout is not pristine external evidence.
- No probabilities calibrated and validation predictions are not out-of-fold stacking inputs. Prediction horizon, deployment availability and semantic leakage remain unresolved.
- {len(checks)}/{len(checks)} integrity checks PASS for completed trials; see 08_failed_trials.csv for failures.
""",encoding="utf-8")
        artifacts=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
                   for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",artifacts)
        summary=dict(status=status,stage=STAGE,full_fit_rows=train_n,full_fit_defects=int(y.sum()),
                     validation_rows=val_n,validation_defects=int(yv.sum()),model_columns=k,
                     native_categorical_columns=len(info["cats"]),models_requested=args.models,
                     trials_attempted=attempts,trials_completed=len(results),trials_failed=len(failures),
                     failed_trials=failures,provisional_winner=winner,
                     validation_prevalence=float(yv.mean()),selected_validation_ap=best["validation_ap"],
                     selected_validation_ap_lift=best["validation_ap_lift"],
                     selected_validation_roc_auc=best["validation_roc_auc"],
                     winner_max_mcc_threshold=winner_mcc,winner_best_grid_budget=winner_budget,
                     any_exact_threshold_both_ge_70=any(r["threshold_both_ge_70"] for r in results),
                     any_fixed_budget_both_ge_70=any(r["any_budget_both_ge_70"] for r in results),
                     holdout_features_loaded=False,holdout_labels_loaded=False,holdout_evaluated=False,
                     test_features_loaded=False,test_evaluated=False,selection_on_validation_only=True,
                     prediction_horizon_verified=False,semantic_leakage_status="NOT_DETERMINED",
                     checks_passed=len(checks),checks_failed=0,configuration=config,
                     output_manifest_sha256=sha(stage/"09_output_manifest.csv"),plots=plots,
                     seconds=round(time.time()-start,2))
        put_json(stage/"00_summary.json",summary)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup destination exists");out.rename(backup)
        try:stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Prior outputs backed up: "+str(backup))
        log(f"{status}: {len(results)}/{attempts} models, {len(checks)} integrity checks passed; {out}")
        print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
        return status
    finally:
        for a in matrices.values():a._mmap.close()
        gc.collect()
        if stage.exists():shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--ready-dir",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--models",default="lightgbm,xgboost,catboost",
                   help="Comma-separated choices: "+",".join(BACKENDS)+" (histgb optional reference)")
    p.add_argument("--positive-weights",default="5",help="Fit positive-class sample weight(s), e.g. 1,5")
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--early-stopping",type=int,default=40)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--learning-rate",type=float,default=.06)
    p.add_argument("--max-bin",type=int,default=127)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--xgb-device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--cat-ram-limit",default="4gb",help="CatBoost CPU CTR RAM hint, not a hard memory cap")
    p.add_argument("--budgets",default=",".join(map(str,DEFAULT_BUDGETS)))
    p.add_argument("--read-rows",type=int,default=10000)
    p.add_argument("--predict-rows",type=int,default=25000)
    p.add_argument("--log-period",type=int,default=25)
    p.add_argument("--tables-only",action="store_true")
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    try:
        a.models=list(dict.fromkeys(x.strip().lower() for x in a.models.split(",") if x.strip()))
        a.positive_weights=sorted(set(float(x) for x in a.positive_weights.split(",") if x.strip()))
        a.budgets=sorted(set(float(x) for x in a.budgets.split(",") if x.strip()))
        need(a.models and set(a.models)<=set(BACKENDS),"Invalid model list")
        need(a.positive_weights and all(math.isfinite(w) and 0<w<=1e5 for w in a.positive_weights),"Invalid positive weights")
        need(a.budgets and all(math.isfinite(b) and 0<b<=100 for b in a.budgets),"Invalid inspection budgets")
        need(min(a.iterations,a.early_stopping,a.threads,a.read_rows,a.predict_rows,a.log_period)>0
             and a.seed>=0 and 16<=a.max_bin<=255 and math.isfinite(a.learning_rate) and 0<a.learning_rate<=1,"Invalid training parameters")
        if run(a)=="PARTIAL":
            raise SystemExit(3)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
        log("FAILED: "+str(exc));raise SystemExit(2) from exc



def slice_budgets(y,score,masks,budgets,tie):
    """Use the global order even for overlapping workstation memberships.
    AP groups ties. PR area is trapezoidal with precision=1 at recall zero.
    """
    order=np.lexsort((tie,-score))
    inspected=np.ceil(len(y)*np.asarray(budgets)/100).astype(int)
    result=[]
    for name,m in masks.items():
        idx=np.flatnonzero(m[order])
        i=order[idx]
        n=len(i)
        cum=np.r_[0,np.cumsum(y[i],dtype=np.int64)]
        pos=int(cum[-1])
        k=np.searchsorted(idx,inspected)
        tp=cum[k];fp=k-tp;fn=pos-tp;tn=n-pos-fp
        met=metric_counts(tp,fp,fn,tn,True)
        ap=pr=roc=np.nan
        if 0<pos<n:
            z=score[i]
            last=np.r_[np.flatnonzero(z[:-1]!=z[1:])+1,n]
            r=np.r_[0.,cum[last]/pos]
            p=np.r_[1.,cum[last]/last]
            fpr=np.r_[0.,(last-cum[last])/(n-pos)]
            ap=float(np.dot(np.diff(r),p[1:]))
            pr=float(np.dot(np.diff(r),(p[1:]+p[:-1])*.5))
            roc=float(np.dot(np.diff(fpr),(r[1:]+r[:-1])*.5))
        for j,b in enumerate(budgets):
            result.append(dict(cohort=name,n=n,bad=pos,requested_budget_pct=b,global_k=inspected[j],
                               inspected=k[j],tp=tp[j],fp=fp[j],fn=fn[j],tn=tn[j],ap=ap,pr_auc=pr,roc_auc=roc,
                               score_at_budget=score[order[inspected[j]-1]],**{a:v[j] for a,v in met.items()}))
    return result


def frozen_thresholds(y,p,thresholds):
    """Apply earlier choices verbatim, retaining infeasible OOF rules."""
    result=[]
    for record in thresholds:
        t=record["score_threshold"]
        row=dict(rule=record["rule"],score_threshold=t,feasible=record["feasible"])
        if record["feasible"]:
            m=p>=t
            tp=int(y[m].sum());fp=int(m.sum())-tp
            fn=int(y.sum())-tp;tn=len(y)-tp-fp-fn
            row.update(inspected=tp+fp,tp=tp,fp=fp,fn=fn,tn=tn,**scalar_metrics(tp,fp,fn,tn,True))
        result.append(row)
    return result


if __name__=="__main__":
    main()
