# -*- coding: utf-8 -*-
"""Ablation, gain selection, Optuna, purged OOF stacking, single frozen Holdout evaluation.
Run only after v4_features.py. Never change the original V3 artifacts.
"""
import argparse, gc, json, math, shutil, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import data_splitting as ds
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
import baseline_modeling as bm
import v4_features as vf

need,log,sha=bm.need,bm.log,bm.sha
BUDGETS=[.05,.1,.15,.2,.3,.4,.5,.6,1,2,3,5,10,20,30,50,70,100]
MODEL_STAGE="v4_full_balanced_1_1"

def artifacts(dir):
    s=bm.read_json(dir/"00_summary.json")
    for name,digest in s["files"].items():
        p=(dir/name).resolve();need(p.is_relative_to(dir.resolve()) and p.is_file() and sha(p)==digest,"Artifact mismatch: "+str(p))
    return s

def load_data(root, work):
    ready, split, raw, info, ss, targets, hashes = vf.context(root)

    fdir = root / "results/data_preparation" / vf.FEATURE_STAGE
    audit = artifacts(fdir)

    need(
        audit["source_hashes"] == {**info["hashes"], **hashes},
        "V4 feature lineage mismatch"
    )

    X, y, ids = bm.load_active(
        info,
        work,
        SimpleNamespace(read_rows=10000)
    )

    data = {}

    # ==================================================
    # LOAD ORIGINAL FEATURES
    # ==================================================

    for g in bm.ACTIVE:
        q = pd.read_parquet(fdir / f"{g}.parquet")

        need(
            np.array_equal(q.Id.to_numpy(), ids[g])
            and np.array_equal(ids[g], targets[g]),
            "ID alignment " + g
        )

        data[g] = q

    # ==================================================
    # RANDOM UNDERSAMPLING 1:1
    # ==================================================

    rng = np.random.default_rng(42)

    for g in ("fit", "validation"):

        old_y = np.asarray(y[g]).ravel()

        positive = np.flatnonzero(old_y == 1)
        negative = np.flatnonzero(old_y == 0)

        need(
            0 < len(positive) <= len(negative),
            f"Invalid class distribution: {g}"
        )

        log("=" * 60)
        log(f"BALANCING DATASET: {g.upper()}")
        log(f"Before - Normal: {len(negative):,}")
        log(f"Before - Defect: {len(positive):,}")
        log(f"Before - Total: {len(old_y):,}")

        # Giữ toàn bộ sản phẩm lỗi
        # Lấy ngẫu nhiên số sản phẩm tốt tương ứng

        idx = ds.sample_good(old_y, rng)

        X[g] = X[g][idx].copy()
        y[g] = old_y[idx]
        ids[g] = ids[g][idx]

        data[g] = (
            data[g]
            .iloc[idx]
            .reset_index(drop=True)
        )

        # ==================================================
        # VALIDATE BALANCED DATASET
        # ==================================================

        need(
            np.array_equal(
                ids[g],
                data[g].Id.to_numpy()
            ),
            f"ID mismatch: {g}"
        )

        need(
            len(X[g]) == len(y[g])
            == len(ids[g]) == len(data[g]),
            f"Row mismatch: {g}"
        )

        n0 = int((y[g] == 0).sum())
        n1 = int((y[g] == 1).sum())

        need(
            n0 == n1 == len(positive),
            f"Balance failed: {g}"
        )

        log(f"After - Normal: {n0:,}")
        log(f"After - Defect: {n1:,}")
        log(f"After - Total: {len(y[g]):,}")
        log("Class ratio: 1:1")
        log("Defect rate: 50.00%")
        log("=" * 60)

    log("ALL ACTIVE DATASETS BALANCED 1:1")

    return info, X, y, ids, data, audit

def assemble(X,data,info,columns,path,indices=None):
    """Disk-backed float32 matrix; no dense full-data concatenation."""
    n=len(X) if indices is None else len(indices)
    need(len(columns)==len(set(columns)) and n>0,"Bad matrix spec")
    result=np.memmap(path,mode="w+",dtype="float32",shape=(n,len(columns)))
    old={c:i for i,c in enumerate(info["cols"])}
    source_new={c:data[c].to_numpy(np.float32,copy=False) for c in columns if c not in old}
    for lo in range(0,n,10000):
        hi=min(lo+10000,n)
        idx=slice(lo,hi) if indices is None else indices[lo:hi]
        for j,c in enumerate(columns):
            result[lo:hi,j]=X[idx,old[c]] if c in old else source_new[c][idx]
    result.flush();return result

def close_mm(a):
    if isinstance(a, np.memmap):
        a.flush()
        a._mmap.close()

def balanced_indices(y, seed=42):
    y=np.asarray(y).ravel()
    need(np.isin(y,[0,1]).all(), "Nonbinary labels")
    neg=np.flatnonzero(y==0); pos=np.flatnonzero(y==1)
    k=min(len(neg),len(pos))
    need(k>0,"Both classes required")
    rng=np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(neg,k,replace=False),rng.choice(pos,k,replace=False)]))

def defaults(backend,a):
    if backend=="lightgbm":
        return dict(objective="binary",metric="average_precision",verbosity=-1,
                    learning_rate=.06,num_leaves=31,max_depth=8,min_data_in_leaf=50,
                    lambda_l2=5.,feature_fraction=.85,bagging_fraction=.9,bagging_freq=1,
                    max_bin=127,num_threads=a.threads,seed=a.seed,force_col_wise=True,histogram_pool_size=256)
    return dict(objective="binary:logistic",eval_metric="aucpr",tree_method="hist",
                device=a.xgb_device,eta=.06,max_depth=7,min_child_weight=10,
                reg_lambda=5.,subsample=.9,colsample_bytree=.85,max_bin=127,nthread=a.threads,seed=a.seed)

def sampled_params(t,backend,a):
    p=defaults(backend,a)
    lr=t.suggest_float("learning_rate",.015,.15,log=True)
    depth=t.suggest_int("max_depth",3,10)
    w=1.0
    reg=t.suggest_float("l2",.1,30.,log=True)
    frac=t.suggest_float("feature_fraction",.55,1.)
    row=t.suggest_float("row_fraction",.65,1.)
    if backend=="lightgbm":
        p.update(learning_rate=lr,max_depth=depth,num_leaves=min(2**depth,t.suggest_int("num_leaves",15,127)),
                 min_data_in_leaf=t.suggest_int("min_data_in_leaf",20,240,log=True),lambda_l2=reg,
                 feature_fraction=frac,bagging_fraction=row)
    else:
        p.update(eta=lr,max_depth=depth,min_child_weight=t.suggest_float("min_child_weight",1.,30.,log=True),
                 reg_lambda=reg,colsample_bytree=frac,subsample=row)
    return p,w

def cat_positions(columns,info):
    return [j for j,c in enumerate(columns) if c in info["schema"]["categorical_columns"]]
def undersampling_1_1(X, y, seed=42):
    y = np.asarray(y).ravel()

    good_idx = np.flatnonzero(y == 0)
    defect_idx = np.flatnonzero(y == 1)

    need(
        len(defect_idx) > 0
        and len(good_idx) >= len(defect_idx),
        "Invalid training distribution"
    )

    rng = np.random.default_rng(seed)

    selected_good = rng.choice(
        good_idx,
        size=len(defect_idx),
        replace=False
    )

    idx = np.sort(
        np.concatenate([
            selected_good,
            defect_idx
        ])
    )

    X_balanced = X[idx]
    y_balanced = y[idx]

    log("=" * 50)
    log("RANDOM UNDERSAMPLING 1:1")

    log(f"Before: Good={len(good_idx):,}")
    log(f"Before: Defect={len(defect_idx):,}")

    log(f"After: Good={(y_balanced == 0).sum():,}")
    log(f"After: Defect={(y_balanced == 1).sum():,}")

    log(f"Total: {len(y_balanced):,}")
    log("=" * 50)

    return X_balanced, y_balanced

def forecast_blocks(original, sampled, folds, margin):
    """Reuse the time boundaries of the full Fit supervised features."""
    _, blocks = vf.temporal_blocks(original.start_date.to_numpy(), original.end_date.to_numpy(),
                                    len(original), folds, margin)
    start, end = sampled.start_date.to_numpy(), sampled.end_date.to_numpy()
    result = []
    for _, q in blocks:
        dates = original.start_date.iloc[q]
        h = np.flatnonzero(end + margin < dates.min())
        forecast = np.flatnonzero((start >= dates.min()) & (start <= dates.max()))
        if len(forecast):
            result.append((h, forecast))
    return result


def train_model(backend, train, y, val, yv, columns, cats,
                params, weight, rounds, early, model_path=None, stats=None, *, balance=True):
    """Balance V4 or preserve the requested population and weights for ablations."""
    y = np.asarray(y).ravel()
    need(len(train) == len(y) and np.isin(y, [0, 1]).all(), "Invalid training labels")
    params = params.copy()
    if balance:
        idx = balanced_indices(y, params.get("seed", 42))
        if len(idx) != len(y):
            train = train.take(idx) if isinstance(train, pa.Table) else train[idx]
            y = y[idx]
        weights = np.ones(len(y), np.float32)
        params["scale_pos_weight"] = 1.0
        if backend == "lightgbm":
            params["is_unbalance"] = False
    else:
        weights = (bm.weight_vector(y, weight) if np.ndim(weight) == 0
                   else np.asarray(weight, dtype=np.float32))
        need(weights.shape == y.shape and np.isfinite(weights).all() and (weights > 0).all(),
             "Invalid training weights")
    log(f"Training: normal={int((y==0).sum())}, defect={int((y==1).sum())}")

    # TRAIN LIGHTGBM
    # ==================================================

    if backend == "lightgbm":
        import lightgbm as lgb
        import time

        tick = time.perf_counter()


        d = lgb.Dataset(
            train,
            label=y,
            weight=weights,
            feature_name=columns,
            categorical_feature=cats
        )

        if early:
            v = lgb.Dataset(
                val,
                label=yv,
                reference=d,
                feature_name=columns,
                categorical_feature=cats
            )

            b = lgb.train(
                params,
                d,
                num_boost_round=rounds,
                valid_sets=[v],
                callbacks=[
                    lgb.early_stopping(
                        early,
                        first_metric_only=True,
                        verbose=False
                    )
                ]
            )
        else:
            b = lgb.train(
                params,
                d,
                num_boost_round=rounds
            )

        it = int(b.best_iteration or b.current_iteration())

        fitted = time.perf_counter()

        score = bm.predict_chunks(
            val,
            lambda x: b.predict(
                x,
                num_iteration=it,
                num_threads=params["num_threads"]
            ),
            25000
        )

        if stats is not None:
            stats.update(
                train_seconds=fitted - tick,
                inference_seconds=time.perf_counter() - fitted
            )

        gain = b.feature_importance(
            importance_type="gain",
            iteration=it
        )

        if model_path is not None:
            b.save_model(
                str(model_path),
                num_iteration=it
            )

    # ==================================================
    # TRAIN XGBOOST
    # ==================================================

    elif backend == "xgboost":
        import xgboost as xgb

        kinds = [
            "c" if j in cats else "q"
            for j in range(len(columns))
        ]

        def dm(x, y=None, weights=None, ref=None):
            return xgb.QuantileDMatrix(
                x,
                label=y,
                weight=weights,
                ref=ref,
                max_bin=params["max_bin"],
                nthread=params["nthread"],
                feature_names=columns,
                feature_types=kinds,
                enable_categorical=True
            )

        d = dm(
            train,
            y,
            weights
        )

        v = dm(val, yv, ref=d) if early else None

        kwargs = dict(
            evals=[(v, "validation")],
            early_stopping_rounds=early,
            verbose_eval=False
        ) if early else {}

        b = xgb.train(
            params,
            d,
            num_boost_round=rounds,
            **kwargs
        )

        it = (
            int(b.best_iteration) + 1
            if early else int(rounds)
        )

        b = b[:it]
        b.feature_names = columns
        b.feature_types = kinds

        score = bm.predict_chunks(
            val,
            lambda x: b.predict(
                xgb.DMatrix(
                    x,
                    feature_names=columns,
                    feature_types=kinds,
                    nthread=params["nthread"],
                    enable_categorical=True
                )
            ),
            25000
        )

        gg = b.get_score(
            importance_type="total_gain"
        )

        gain = np.array([
            gg.get(c, 0.)
            for c in columns
        ])

        if model_path is not None:
            b.save_model(str(model_path))

    else:
        raise ValueError(
            "Unsupported backend " + backend
        )

    # ==================================================
    # KIỂM TRA KẾT QUẢ
    # ==================================================

    need(
        np.isfinite(score).all()
        and ((score >= 0) & (score <= 1)).all(),
        "Invalid prediction"
    )

    if model_path is not None:

        probe = predict_model(
            backend,
            model_path,
            val[:min(1000, len(val))],
            columns,
            cats,
            params
        )

        need(
            np.allclose(
                probe,
                score[:len(probe)],
                rtol=5e-5,
                atol=1e-6
            ),
            "Persisted model prediction mismatch"
        )

    return score, np.asarray(gain), it

def predict_model(backend,path,X,columns,cats,params):
    if backend=="lightgbm":
        import lightgbm as lgb
        b=lgb.Booster(model_file=str(path))
        need(b.feature_name()==columns,"LightGBM persisted column mismatch")
        return bm.predict_chunks(X,lambda z:b.predict(z,num_threads=params["num_threads"]),25000)
    import xgboost as xgb
    b=xgb.Booster();b.load_model(str(path));b.set_param({"nthread":params["nthread"],"device":params["device"]})
    kinds=["c" if j in cats else "q" for j in range(len(columns))]
    need(b.feature_names==columns and b.feature_types==kinds,"XGB persisted schema mismatch")
    return bm.predict_chunks(X,lambda z:b.predict(xgb.DMatrix(z,feature_names=columns,feature_types=kinds,
                       enable_categorical=True,nthread=params["nthread"])),25000)

def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))

def compose(name,reg,pred,ensemble):
    if name in pred:return pred[name]
    e=ensemble[name];P=np.column_stack([compose(k,reg,pred,ensemble) for k in e["members"]])
    if e["type"]=="blend":return P@np.array(e["weights"])
    x=logit(P)@np.array(e["coef"])+e["intercept"]
    return 1/(1+np.exp(-np.clip(x,-35,35)))

def train(root,a):
    out=root/"results/modeling"/MODEL_STAGE
    need(not out.exists(),"Output exists. Rename prior V4 modeling folder to rerun; V3 untouched.")
    bm.backend_imports(a.models)
    if a.trials:
        try:import optuna
        except ImportError as exc:raise ValueError("Install optuna or use --trials 0") from exc
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=".v4_modeling_",dir=out.parent));work=temp/"_work";work.mkdir()
    (temp/"models").mkdir();X={};reg={};ensembles={};pred={};rows=[];budgets=[];thresholds=[];importance=[]
    tie=None
    try:
        info,X,y,ids,data,audit=load_data(root,work)
        base=info["cols"];features=pd.DataFrame(audit["features"])
        families=list(dict.fromkeys(features.family))
        sets={"baseline":base,**{f"plus_{f}":base+features.loc[features.family==f,"feature"].tolist() for f in families},
              "all_v4":base+features.feature.tolist()}
        tie=np.random.default_rng(a.seed).permutation(len(y["validation"]))
        def record(name,p):
            r,b,t=bm.score_diagnostics(y["validation"],p,name,SimpleNamespace(budgets=BUDGETS),tie)
            rows.append(r);budgets.extend(b);thresholds.extend(t);pred[name]=p
            log(f"{name}: AP {r['validation_ap']:.6f}, MCC {r['max_validation_mcc']:.6f}")
            return r
        def pair(cols,fi=None,vi=None,inner=False):
            tx=assemble(X["fit"],data["fit"],info,cols,work/"tr.bin",fi)
            try:
                vx=assemble(X["fit"] if inner else X["validation"],data["fit"] if inner else data["validation"],
                            info,cols,work/"va.bin",vi)
            except BaseException:close_mm(tx);raise
            return tx,vx
        def release(tx,vx):
            close_mm(tx);close_mm(vx);gc.collect()
            for n in ["tr.bin","va.bin"]:(work/n).unlink(missing_ok=True)
        def fit_trial(name,backend,cols,params,w,tx=None,vx=None):
            w = 1.0
            own=tx is None
            if own:tx,vx=pair(cols)
            cats=cat_positions(cols,info)
            path=temp/"models"/(name+(".txt" if backend=="lightgbm" else ".ubj"))
            try:
                p,g,it=train_model(backend,tx,y["fit"],vx,y["validation"],cols,cats,params,w,a.iterations,a.early_stopping,path)
            finally:
                if own:release(tx,vx)
            reg[name]=dict(backend=backend,columns=cols,cats=cats,params=params,weight=w,iterations=it,path=path.relative_to(temp).as_posix())
            for c,v in zip(cols,g):importance.append(dict(trial=name,feature=c,gain=float(v)))
            r=record(name,p)
            return r,g
        # Controlled ablation with one reference backend, same parameters.
        ref=a.models[0]
        all_gain=None
        for label,cols in sets.items():
            log("Ablation "+label)
            _,g=fit_trial(ref+"__"+label,ref,cols,defaults(ref,a),5.)
            if label=="all_v4":all_gain=g
        # Additional gain-ranked candidate. Preserve native category semantics.
        if a.top_k>0 and len(sets["all_v4"])>a.top_k:
            ix=np.argsort(-all_gain,kind="stable")[:a.top_k]
            cols=[sets["all_v4"][j] for j in sorted(ix)]
            sets[f"top_{a.top_k}"]=cols
            fit_trial(ref+f"__top_{a.top_k}",ref,cols,defaults(ref,a),5.)
        chosen=max(rows,key=lambda r:r["validation_ap"])["trial"]
        cols=reg[chosen]["columns"]
        log(f"Selected feature representation: {chosen} ({len(cols)} columns).")
        # Fit/tune every requested backend on the same selected representation.
        best_members=[]
        for backend in a.models:
            tx,vx=pair(cols)
            try:
                base_name=backend+"__selected_default"
                fit_trial(base_name,backend,cols,defaults(backend,a),5.,tx,vx)
                if a.trials:
                    candidates={}
                    def objective(t):
                        p,w=sampled_params(t,backend,a)
                        score,_,it=train_model(backend,tx,y["fit"],vx,y["validation"],cols,cat_positions(cols,info),
                                               p,w,a.iterations,a.early_stopping)
                        candidates[t.number]=(p,w)
                        t.set_user_attr("best_iterations",it)
                        return float(average_precision_score(y["validation"],score))
                    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=a.seed))
                    study.optimize(objective,n_trials=a.trials,gc_after_trial=True)
                    study.trials_dataframe().to_csv(temp/f"optuna_{backend}.csv",index=False)
                    p,w=candidates[study.best_trial.number]
                    fit_trial(backend+"__tuned",backend,cols,p,w,tx,vx)
            finally:release(tx,vx)
            # Compare to same-backend ablation too.
            best_members.append(max((r for r in rows if r["trial"] in reg and reg[r["trial"]]["backend"]==backend),
                                    key=lambda r:r["validation_ap"])["trial"])
        if len(best_members)>1:
            for w in (.25,.5,.75) if len(best_members)==2 else (.5,):
                weights=[w,1-w] if len(best_members)==2 else [1/len(best_members)]*len(best_members)
                name="blend_"+str(w).replace(".","p")
                ensembles[name]=dict(type="blend",members=best_members,weights=weights)
                record(name,compose(name,reg,pred,ensembles))
            if not a.skip_stacking:
                # Fit OOF meta-model; crossfit blocks match supervised encodings.
                original=pd.read_parquet(root/"results/data_preparation"/vf.FEATURE_STAGE/"fit.parquet",columns=["start_date","end_date"])
                blocks=forecast_blocks(original,data["fit"],audit["config"]["folds"],audit["margin"])
                start=data["fit"].start_date.to_numpy()
                del original
                O=np.full((len(start),len(best_members)),np.nan)
                for h,q in blocks:
                    if not 0<y["fit"][h].sum()<len(h):continue
                    h=h[balanced_indices(y["fit"][h],a.seed)]
                    for j,name in enumerate(best_members):
                        r=reg[name];log(f"OOF {name}: {len(h):,} -> {len(q):,}")
                        tx,vx=pair(r["columns"],h,q,True)
                        try:
                            O[q,j],_,_=train_model(r["backend"],tx,y["fit"][h],vx,None,r["columns"],r["cats"],
                                 r["params"],r["weight"],r["iterations"],0)
                        finally:release(tx,vx)
                m=np.isfinite(O).all(1)
                need(m.sum()>100 and 0<y["fit"][m].sum()<m.sum(),"Insufficient OOF stacking support")
                clf=LogisticRegression(max_iter=1000,C=1.).fit(logit(O[m]),y["fit"][m])
                ensembles["stacking"]=dict(type="stack",members=best_members,coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),oof_rows=int(m.sum()))
                pd.DataFrame({"Id":ids["fit"][m],"Response":y["fit"][m],**{name:O[m,j] for j,name in enumerate(best_members)}}).to_parquet(temp/"fit_oof.parquet",index=False)
                record("stacking",compose("stacking",reg,pred,ensembles))
        comparison=pd.DataFrame(rows).sort_values(["validation_ap","max_validation_mcc"],ascending=False)
        winner=str(comparison.iloc[0].trial);r=comparison.iloc[0];p=pred[winner]
        comparison.to_csv(temp/"01_model_comparison.csv",index=False)
        pd.DataFrame(budgets).to_csv(temp/"02_validation_budget_metrics.csv",index=False)
        pd.DataFrame(thresholds).to_csv(temp/"03_validation_threshold_metrics.csv",index=False)
        pd.DataFrame(importance).to_csv(temp/"04_feature_importance.csv",index=False)
        d=pd.DataFrame({"Id":ids["validation"],"Response":y["validation"],**pred})
        d.to_parquet(temp/"05_validation_predictions.parquet",index=False)
        threshold=float(r.mcc_threshold);flag=p>=threshold
        d[["Id","Response",winner]].rename(columns={winner:"score"}).assign(predicted_defect=flag).query("Response==1 and not predicted_defect").to_csv(temp/"06_false_negatives.csv",index=False)
        cohort=[]
        for n in data["validation"].columns:
            if re_is_cohort(n):
                z=data["validation"][n].to_numpy()
                mask=(z==1) if n.startswith("v4_route_cluster_") else np.isfinite(z)
                pp=y["validation"][mask];f=flag[mask]
                cohort.append(dict(cohort=n,rows=int(mask.sum()),defects=int(pp.sum()),missed=int(((pp==1)&~f).sum()),
                    recall=float(((pp==1)&f).sum()/pp.sum()) if pp.sum() else None))
        pd.DataFrame(cohort).to_csv(temp/"07_FN_cohorts.csv",index=False)
        make_plots(temp,comparison,pd.DataFrame(budgets),winner,y["validation"],p)
        freeze=dict(winner=winner,threshold=threshold,models=reg,ensembles=ensembles,
                    selected_validation_ap=float(r.validation_ap),selected_validation_mcc=float(r.max_validation_mcc),
                    validation_reused=True,holdout_evaluated=False,feature_summary_sha256=sha(root/"results/data_preparation"/vf.FEATURE_STAGE/"00_summary.json"),
                    source_hashes=audit["source_hashes"],
                    note="Frozen V3 selected with Fit/Val; OOF meta-training excludes its forecast fold labels but upstream design and hyperparameters used Validation. Not independent evaluation.")
        bm.put_json(temp/"08_frozen_model.json",freeze)
        for v in X.values():close_mm(v)
        X={};shutil.rmtree(work)
        summary=dict(status="DONE",sampling="1:1",fit_rows=len(y["fit"]),validation_rows=len(y["validation"]),winner=winner,validation_ap=float(r.validation_ap),validation_mcc=float(r.max_validation_mcc),
                     validation_roc_auc=float(r.validation_roc_auc),validation_precision=float(r.mcc_precision),validation_recall=float(r.mcc_recall),validation_f1=float(r.mcc_f1),
                     models_trained=len(reg),ensembles=len(ensembles),files={p.relative_to(temp).as_posix():sha(p) for p in temp.rglob("*") if p.is_file()})
        bm.put_json(temp/"00_summary.json",summary);temp.rename(out);log("DONE: "+str(out))
    finally:
        for v in X.values():close_mm(v)
        if temp.exists():shutil.rmtree(temp)

def re_is_cohort(n):
    return (n.startswith("v4_route_cluster_") and n.rsplit("_",1)[1].isdigit()) or (n.startswith("v4_seq_") and n.endswith("all_count_log"))

def make_plots(out,c,b,winner,y,p):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    fig,ax=plt.subplots(figsize=(11,max(4,.34*len(c))))
    rev=c.iloc[::-1];ax.barh(rev.trial,rev.validation_ap,color=["#32896a" if t==winner else "#2474a0" for t in rev.trial])
    ax.axvline(y.mean(),ls="--",color="red",label="Balanced baseline");ax.set_xlabel("Validation Average Precision");ax.legend()
    fig.tight_layout();fig.savefig(out/"P01_AP.png",dpi=150);plt.close(fig)
    q=b[b.trial==winner];fig,ax=plt.subplots(figsize=(9,5))
    for m in ["precision","recall","f1","mcc"]:ax.plot(q.requested_budget_pct,q[m],marker=".",label=m)
    ax.set_xscale("log");ax.axhline(.7,ls="--",color="red");ax.legend();ax.set_xlabel("Inspection budget (%)");fig.tight_layout();fig.savefig(out/"P02_budget.png",dpi=150);plt.close(fig)
    pp,rr,_=precision_recall_curve(y,p);fig,ax=plt.subplots(figsize=(8,5));ax.plot(rr,pp);ax.axhline(y.mean(),ls="--",c="black");ax.set(xlabel="Recall",ylabel="Precision",title=winner)
    fig.tight_layout();fig.savefig(out/"P03_PR.png",dpi=150);plt.close(fig)

def holdout_indices(info, y):
    """Replay the same RNG stream as export_balanced_dataset."""
    rng = np.random.default_rng(42)
    for part in ("fit", "validation"):
        labels = pq.read_table(info["active"][part], columns=["Response"]).column(0).to_numpy()
        ds.sample_good(labels, rng)
    return ds.sample_good(y, rng)


def evaluate(root,a):
    """One final evaluation; no threshold/model selection on Holdout."""
    need(a.confirm_holdout,"Use --confirm-holdout only after locking final configuration")
    mdir=root/"results/modeling"/MODEL_STAGE
    fdir=root/"results/data_preparation"/vf.FEATURE_STAGE
    out=root/"results/modeling"/(MODEL_STAGE+"_holdout")
    need(not out.exists(),"Final Holdout already evaluated; do not tune on it")
    artifacts(mdir);fa=artifacts(fdir);locked=bm.read_json(mdir/"08_frozen_model.json")
    need(locked["feature_summary_sha256"]==sha(fdir/"00_summary.json") and locked["source_hashes"]==fa["source_hashes"],"Frozen feature lineage changed")
    need(vf.JIT,"Install numba")
    frame,ids,audit=vf.build(root,fa["config"],holdout=True)
    need(audit["features"]==fa["features"] and audit["source_hashes"]==fa["source_hashes"] and audit["versions"]==fa["versions"],"Recomputed representation changed")
    # Recomputed features must match development artifact BEFORE opening Holdout labels.
    off=0
    for g in ["fit","validation"]:
        q=pd.read_parquet(fdir/f"{g}.parquet")
        v=frame.iloc[off:off+len(q)];off+=len(q)
        need(list(q.columns)==list(v.columns) and np.array_equal(q.Id,v.Id),"Recomputed development IDs")
        for c in q.columns[1:]:
            need(np.allclose(q[c],v[c],equal_nan=True,rtol=2e-6,atol=1e-7),"Feature drift on replay: "+c)
        del q,v
    hold=frame.iloc[off:].reset_index(drop=True);del frame;gc.collect()
    ready,split,raw,info,ss,targets,hashes=vf.context(root)
    path=bm.verified(ready,bm.manifest(ready,info["summary"]),info["schema"]["partitions"]["holdout"])
    work=Path(tempfile.mkdtemp(prefix=".v4_final_",dir=out.parent))
    try:
        n=len(hold);base=np.memmap(work/"base.bin",mode="w+",dtype="float32",shape=(n,len(info["cols"])))
        hold_ids=np.empty(n,np.int64);y=np.empty(n,np.int8);lo=0
        with pq.ParquetFile(path) as f:
            for b in f.iter_batches(batch_size=10000,columns=["Id","Response",*info["cols"]]):
                hi=lo+len(b);hold_ids[lo:hi]=b.column(0).to_numpy();values=b.column(1).to_numpy()
                need(np.isin(values,[0,1]).all(),"Invalid Holdout labels")
                y[lo:hi]=values
                for j,c in enumerate(info["cols"]):base[lo:hi,j]=b.column(j+2).to_numpy(zero_copy_only=False)
                lo=hi
        need(lo==n and np.array_equal(hold_ids,hold.Id) and y.sum()==info["schema"]["split_defects"]["holdout"],"Holdout ID/label alignment")
        idx=holdout_indices(info,y)
        y=y[idx];hold_ids=hold_ids[idx];hold=hold.iloc[idx].reset_index(drop=True)
        selected_base=base[idx].copy()
        close_mm(base);base=selected_base
        n=len(y)
        log(f"Holdout balanced: normal={int((y==0).sum())}, defect={int((y==1).sum())}")
        required=set()
        def collect(name):
            if name in locked["models"]:required.add(name)
            else:
                for k in locked["ensembles"][name]["members"]:collect(k)
        collect(locked["winner"]);pred={}
        for name in sorted(required):
            r=locked["models"][name];X=assemble(base,hold,info,r["columns"],work/"scoring.bin")
            try:pred[name]=predict_model(r["backend"],mdir/r["path"],X,r["columns"],r["cats"],r["params"])
            finally:close_mm(X);del X;(work/"scoring.bin").unlink()
        close_mm(base);del base;(work/"base.bin").unlink()
        p=compose(locked["winner"],locked["models"],pred,locked["ensembles"]);flag=p>=locked["threshold"]
        tp=int(((y==1)&flag).sum());fp=int(((y==0)&flag).sum());fn=int(y.sum())-tp;tn=len(y)-tp-fp-fn
        summary=dict(status="DONE",sampling="1:1",holdout_rows=n,winner=locked["winner"],fixed_validation_threshold=locked["threshold"],
                     holdout_ap=float(average_precision_score(y,p)),holdout_roc_auc=float(roc_auc_score(y,p)),
                     tp=tp,fp=fp,fn=fn,tn=tn,**bm.scalar_metrics(tp,fp,fn,tn),
                     holdout_inspected_pct=float(flag.mean()*100),
                     note="Balanced 1:1 internal Holdout; not representative of natural prevalence. No threshold refit or model selection.")
        # Fixed, predeclared budgets only (not choosing a Holdout threshold).
        order=np.lexsort((np.random.default_rng(a.seed).permutation(n),-p));cum=np.cumsum(y[order])
        bs=[]
        for k in BUDGETS:
            z=min(n,max(1,math.ceil(n*k/100)));t=int(cum[z-1]);f=z-t;miss=int(y.sum())-t
            bs.append(dict(requested_budget_pct=k,inspected=z,tp=t,fp=f,fn=miss,tn=n-t-f-miss,**bm.scalar_metrics(t,f,miss,n-t-f-miss)))
        pd.DataFrame(bs).to_csv(work/"budget_metrics.csv",index=False)
        pd.DataFrame(dict(Id=hold_ids,Response=y,score=p,predicted_defect=flag)).to_parquet(work/"holdout_predictions.parquet",index=False)
        bm.put_json(work/"00_summary.json",summary);work.rename(out);log(json.dumps(summary,indent=2))
    finally:
        if work.exists():shutil.rmtree(work)

def self_test():
    x=np.array([.2,.6,.9]);p={"a":x,"b":1-x}
    e={"m":{"type":"blend","members":["a","b"],"weights":[.25,.75]},
       "s":{"type":"stack","members":["a","b"],"coef":[1.,0.],"intercept":0.}}
    assert np.allclose(compose("m",{},p,e),.25*x+.75*(1-x))
    assert np.allclose(compose("s",{},p,e),x)
    q=np.array([0,0,1,1]);t=np.array([.1,.2,.6,.8])
    r,_,_=bm.score_diagnostics(q,t,"test",SimpleNamespace(budgets=BUDGETS),np.arange(4))
    assert r["validation_ap"]==1. and r["max_validation_mcc"]==1.
    for labels in ([0,0,0,1],[0,1,1,1],[0,1]):
        yy=np.array(labels); ii=balanced_indices(yy)
        assert (yy[ii]==0).sum()==(yy[ii]==1).sum()
    close_mm(np.zeros(2))
    print("Modeling self-tests PASS (blend, logit stacking, metrics)")

def fixed_inputs(root):
    folder = root/"results/data_preparation"/vf.REVIEW
    artifacts(folder)
    read = lambda key: pd.read_parquet(folder/(key+".parquet"))
    meta = read("active")
    source = bm.read_json(folder/"source.json")
    original, digests = vf.fixed_manifest(root,folder)
    need(digests==source["hashes"] and original.Id.equals(meta.Id) and
         np.array_equal(original.Response,meta.Response), "Fixed manifest changed")
    need(meta.split.tolist()==["fit"]*10182+["validation"]*1424, "Split order")
    top = read("top400")
    ranks = bm.read_json(folder/"ranking.json")
    policy = read("inventory")
    columns = policy.loc[policy.eligible,"feature"].tolist()
    base = read("inventory_values")[columns]
    pd.testing.assert_frame_equal(base[list(top)],top,check_dtype=False)
    history = read("history_online")
    mining = read("mining")
    frame = pd.concat([base,history,mining],axis=1,verify_integrity=True)
    need(len(frame)==11606 and history.shape[1]==318 and
         np.array_equal(meta.outside,frame.L3_S32_F3850.isna()),"Cohort mismatch")
    families = dict(numeric_raw="numeric",numeric_stats="numeric",categorical_raw="categorical",
                    numeric_mask="missing",categorical_mask="missing",coverage_numeric="missing",
                    coverage_categorical="missing",cross_interactions="cross",date_route="route",
                    route_frequency="route")
    groups = {r.feature:families[r.family] for r in policy.itertuples() if r.eligible}
    groups.update({k:"history" for k in history})
    groups.update({k:k.split("__")[0] for k in mining})
    need(set(frame)==set(groups), "Missing ablation group")
    return SimpleNamespace(meta=meta, frame=frame, groups=groups, ranks=ranks, top=list(top),
              history=list(history), mining=list(mining), folder=folder, source=source,
              cats=set(policy.loc[policy.kind.eq("nominal"),"feature"]),
              params_hash=sha(folder/"00_summary.json"))


def fixed_lgb(frame, labels, h, q, cats, args, path=None, rounds=140):
    params = defaults("lightgbm",args)
    params.update(bagging_freq=0,bagging_fraction=1.)
    columns = frame.columns.tolist()
    cat = [i for i,c in enumerate(columns) if c in cats]
    x = frame.to_numpy(dtype=np.float32)
    need(len(h)==len(np.unique(h)) and max(h)<10182, "Expected unique Fit rows")
    return train_model("lightgbm",x[h],labels[h],x[q],None,columns,cat,params,1.,
                       rounds,0,path,balance=False)[:2]


def fixed_screen(d, h, args):
    """Select on supplied Fit prefix only. Keep both general and outside signals."""
    y = d.meta.Response.to_numpy()
    subset = h[d.meta.outside.to_numpy()[h]]
    gains = []
    for ix in (h,subset):
        _, g = fixed_lgb(d.frame,y,ix,ix[:1],d.cats,args,rounds=80)
        gains.append(pd.Series(g,index=d.frame.columns))
    selected = []
    for g in gains:
        selected.extend(g[g>0].nlargest(160).index)
    return list(dict.fromkeys(selected))


def fixed_metrics(rows, preds, dimensions, threshold=.5):
    """Three chronological windows, keeping products with the same start together."""
    cuts = np.quantile(rows.start,[1/3,2/3],method="higher")
    w = np.searchsorted(cuts,rows.start,side="right")+1
    need(set(w)=={1,2,3}, "Validation windows")
    result = []
    for name,score in preds.items():
        need(len(score)==len(rows) and np.isfinite(score).all(), "Incomplete Validation")
        for window in (0,1,2,3):
            for cohort in ("all","outside"):
                m = ((w==window)|(window==0)) & (rows.outside.to_numpy()|(cohort=="all"))
                p,y = score[m],rows.Response.to_numpy()[m]
                tn,fp,fn,tp = np.bincount(2*y.astype(int)+(p>=threshold),minlength=4).tolist()
                result.append(dict(model=name,n_features=dimensions[name],threshold=threshold,window=window,cohort=cohort,
                    n=len(y),start_min=int(rows.start[m].min()),start_max=int(rows.start[m].max()),
                    tn=tn,fp=fp,fn=fn,tp=tp,**bm.scalar_metrics(tp,fp,fn,tn),
                    auc=roc_auc_score(y,p),ap=average_precision_score(y,p)))
    return pd.DataFrame(result)


def rank_outside_history(d, h, args):
    """Rank History features using Outside Fit rows only."""

    y = d.meta.Response.to_numpy()
    outside = d.meta.outside.to_numpy()
    train = h[outside[h]]

    need(
        len(np.unique(y[train])) == 2,
        "Outside Fit must contain both classes"
    )

    base = d.ranks["top700"] + d.mining
    cols = list(dict.fromkeys(base + d.history))

    _, gain = fixed_lgb(
        d.frame[cols],
        y,
        train,
        train[:1],
        d.cats,
        args,
        rounds=140
    )

    importance = pd.Series(gain, index=cols)

    ranked = (
        importance.loc[d.history]
        .sort_values(ascending=False)
        .index.tolist()
    )

    log(f"Outside Fit rows: {len(train)}")
    log(f"Outside Fit defects: {int(y[train].sum())}")
    log(f"Ranked History features: {len(ranked)}")

    return ranked


def evaluate_competition_holdout(root):
    """Evaluate frozen 30-feature LightGBM on balanced holdout."""
    import json
    import hashlib
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    import v4_features as vf
    import advanced_feature_engineering as af

    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        accuracy_score, matthews_corrcoef,
        roc_auc_score, average_precision_score,
        confusion_matrix, balanced_accuracy_score
    )

    d = fixed_inputs(root)

    source = d.folder/"competition_fixed"
    dest = d.folder/"competition_holdout"

    model_dir = root/"results/modeling/competition_fixed"
    output = root/"results/modeling/competition_holdout"

    output.mkdir(parents=True,exist_ok=True)

    model_path = model_dir/"no_membership_top30.txt"
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

    model = lgb.Booster(model_file=str(model_path))
    columns = model.feature_name()

    assert len(columns)==30
    assert model.num_trees()==140

    test_path = (
        root/"results/data_preparation/"
        "balanced_1_1/datasets/holdout.parquet"
    )

    route = "fe__date__L3_S33__start_since_product_first"

    test = pd.read_parquet(
        test_path,columns=["Id",route]
    )

    assert len(test)==1928
    assert test.Id.is_unique
    assert not test.Id.isin(d.meta.Id).any()

    sensors = [
        "L3_S33_F3857",
        "L3_S33_F3865",
        "L3_S33_F3855"
    ]

    history_names = [
        c for c in columns if c.startswith("hist__")
    ]

    assert len(history_names)==4

    print("STEP 1/6: Load historical telemetry",flush=True)

    rows = vf.active_telemetry(root)
    store = vf.active_store(
        root,rows,"numeric",verify=False
    )

    n = len(rows)

    old_end = rows.end.to_numpy(dtype=np.float64)

    old_pos = pd.Index(rows.Id).get_indexer(d.meta.Id)

    assert (old_pos>=0).all()
    assert not test.Id.isin(rows.Id).any()

    raw = pd.read_parquet(
        root/"results/modeling/kaggle_reproduction/train_order.parquet",
        columns=["Id","start","end"]
    )

    assert raw.Id.is_unique

    raw_pos = pd.Index(raw.Id).get_indexer(rows.Id)

    assert (raw_pos>=0).all()

    raw_start = np.rint(
        raw.start.to_numpy(dtype=np.float64)*100
    )

    raw_end = np.rint(
        raw.end.to_numpy(dtype=np.float64)*100
    )

    assert np.array_equal(
        raw_start[raw_pos],
        rows.start.to_numpy()
    ), "Start time mismatch"

    assert np.array_equal(
        raw_end[raw_pos],
        old_end
    ), "End time mismatch"

    print("TIMESTAMP ALIGNMENT PASS",flush=True)

    later = (
        np.isfinite(raw_start)
        & np.isfinite(raw_end)
        & (raw_start>old_end.max())
        & ~raw.Id.isin(rows.Id).to_numpy()
    )

    extension = raw.loc[later,["Id"]].copy()
    extension["end"] = raw_end[later]
    extension.reset_index(drop=True,inplace=True)

    assert extension.Id.is_unique

    assert test.Id.isin(extension.Id).all(), (
        "Test not entirely inside later telemetry"
    )

    ids = pd.Index(extension.Id)
    test_pos = ids.get_indexer(test.Id)

    print("OLD TELEMETRY:",n,flush=True)
    print("LATER TELEMETRY:",len(extension),flush=True)
    print("TEST COVERAGE:",len(test_pos),flush=True)

    print("STEP 2/6: Read three raw sensors",flush=True)

    values = {
        c:np.full(len(extension),np.nan,np.float64)
        for c in sensors
    }

    seen = np.zeros(len(extension),bool)

    for block in pd.read_csv(
        root/"data/raw/train_numeric.csv",
        usecols=["Id"]+sensors,
        chunksize=40000,
        dtype={c:"float64" for c in sensors},
        float_precision="round_trip"
    ):
        pos = ids.get_indexer(block.Id)
        keep = pos>=0
        ix = pos[keep]

        assert len(np.unique(ix))==len(ix)
        assert not seen[ix].any()

        seen[ix] = True

        for c in sensors:
            v = block.loc[keep,c].to_numpy()
            values[c][ix] = np.rint(v*1e6)/1e6

    assert seen.all(),"Incomplete telemetry"

    print("RAW SENSOR COVERAGE PASS",flush=True)

    print("STEP 3/6: Replay and extend history",flush=True)

    previous = pd.read_parquet(
        source/"clean_candidates.parquet",
        columns=["Id"]+history_names
    )

    assert np.array_equal(previous.Id,d.meta.Id)

    all_end = np.r_[
        old_end,
        extension.end.to_numpy(dtype=np.float64)
    ]

    reference = np.ones(len(all_end),bool)

    history = pd.DataFrame({"Id":test.Id})

    for c in sensors:
        pairs = store[c]
        ix,v = pairs.T

        old = np.full(n,np.nan,np.float64)
        old[ix.astype(np.int64)] = v/1e6

        full = np.r_[old,values[c]]

        for w,stats in zip(
            [100,500],
            af.sensor_history(
                all_end,full,reference,
                [100,500],5
            )
        ):
            name = f"hist__{c}__mean_w{w//100}"

            if name not in history_names:
                continue

            mean = stats[1].astype(np.float32)

            replay = mean[old_pos]
            expected = previous[name].to_numpy(
                dtype=np.float32
            )

            assert np.array_equal(
                replay,expected,equal_nan=True
            ), name+" replay mismatch"

            history[name] = mean[n+test_pos]

            print(name,"REPLAY PASS",flush=True)

    assert history.shape==(1928,5)

    history.to_parquet(
        dest/"holdout_history4.parquet",index=False
    )

    print("HISTORY REPLAY: 4/4 PASS",flush=True)

    print("STEP 4/6: Assemble frozen 30 features",flush=True)

    competition = pd.read_parquet(
        dest/"holdout_competition25.parquet"
    )

    assert competition.shape==(1928,26)
    assert np.array_equal(competition.Id,test.Id)
    assert np.array_equal(history.Id,test.Id)

    frame = pd.concat([
        competition.drop(columns="Id").reset_index(drop=True),
        history.drop(columns="Id").reset_index(drop=True),
        test[[route]].reset_index(drop=True)
    ],axis=1,verify_integrity=True)

    assert set(frame.columns)==set(columns)

    frame = frame[columns].astype(np.float32)

    assert frame.shape==(1928,30)
    assert not np.isinf(frame.to_numpy()).any()

    frame.assign(Id=test.Id.to_numpy()).to_parquet(
        output/"test_features30.parquet",index=False
    )

    print("FEATURE MATRIX:",frame.shape,flush=True)

    print("STEP 5/6: Frozen model prediction",flush=True)

    old_frame = pd.read_parquet(
        source/"clean_candidates.parquet",
        columns=columns
    )

    old_scores = model.predict(
        old_frame.iloc[10182:][columns].astype(np.float32),
        validate_features=True
    )

    old_y = d.meta.Response.to_numpy()[10182:]

    old_cm = confusion_matrix(
        old_y,old_scores>=0.5,labels=[0,1]
    )

    assert np.array_equal(
        old_cm,np.array([[675,37],[152,560]])
    ), "Frozen model validation mismatch"

    print("VALIDATION MODEL REPLAY PASS",flush=True)

    scores = model.predict(
        frame,validate_features=True
    )

    assert np.isfinite(scores).all()
    assert ((scores>=0)&(scores<=1)).all()

    prediction = (scores>=0.5).astype(np.int8)

    assert hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()==model_hash

    print("STEP 6/6: Evaluate holdout labels",flush=True)

    labels = pd.read_parquet(
        test_path,columns=["Id","Response"]
    )

    assert np.array_equal(labels.Id,test.Id)

    y = labels.Response.to_numpy(dtype=np.int8)

    assert np.bincount(y).tolist()==[964,964]

    tn,fp,fn,tp = confusion_matrix(
        y,prediction,labels=[0,1]
    ).ravel()

    metrics = dict(
        model="no_membership_top30",
        n_features=30,
        n_test=len(y),
        threshold=0.5,
        precision=float(precision_score(
            y,prediction,zero_division=0
        )),
        recall=float(recall_score(
            y,prediction,zero_division=0
        )),
        f1=float(f1_score(
            y,prediction,zero_division=0
        )),
        accuracy=float(accuracy_score(y,prediction)),
        balanced_accuracy=float(
            balanced_accuracy_score(y,prediction)
        ),
        mcc=float(matthews_corrcoef(y,prediction)),
        auc=float(roc_auc_score(y,scores)),
        ap=float(average_precision_score(y,scores)),
        tn=int(tn),fp=int(fp),
        fn=int(fn),tp=int(tp),
        model_retrained=False,
        test_labels_used_for_features=False,
        retrospective=True,
        future_covariates_allowed=True,
        model_sha256=model_hash
    )

    metrics["target_70_pass"] = min(
        metrics["precision"],
        metrics["recall"],
        metrics["f1"]
    )>=0.70

    pd.DataFrame({
        "Id":test.Id,
        "Response":y,
        "probability":scores,
        "prediction":prediction
    }).to_parquet(
        output/"test_predictions.parquet",index=False
    )

    pd.DataFrame([metrics]).to_csv(
        output/"test_metrics.csv",index=False
    )

    (output/"00_summary.json").write_text(
        json.dumps(metrics,indent=2),
        encoding="utf-8"
    )

    print("\n"+"="*55)
    print("FINAL BALANCED HOLDOUT RESULTS")
    print("="*55)

    for k in (
        "precision","recall","f1","accuracy",
        "balanced_accuracy","mcc","auc","ap"
    ):
        print(f"{k:20s}: {metrics[k]:.6f}")

    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")
    print("TARGET 70%:",metrics["target_70_pass"])
    print("MODEL RETRAINED: NO")
    print("TEST LABELS USED FOR FEATURES: NO")
    print("OUTPUT:",output)
    print("HOLDOUT EVALUATION COMPLETE")


def fixed_competition_comparison(root, args):
    """Retrospective feature-set comparison on frozen balanced IDs."""
    d = fixed_inputs(root)

    source = d.folder/"competition_fixed"

    folder = root/"results/modeling/competition_fixed"
    folder.mkdir(exist_ok=True,parents=True)

    data = pd.read_parquet(
        source/"clean_candidates.parquet"
    )

    need(np.array_equal(data.Id,d.meta.Id),
         "Candidate ID mismatch")

    frame = data.drop(columns="Id").copy()

    need(frame.shape==(11606,2315),
         "Candidate shape")

    h = np.arange(10182)
    q = np.arange(10182,11606)

    y = d.meta.Response.to_numpy()

    need(np.bincount(y[h].astype(int)).tolist()
         ==[5091,5091],"Fit balance")

    need(np.bincount(y[q].astype(int)).tolist()
         ==[712,712],"Validation balance")

    improved = pd.read_csv(
        source/"competition_ranking.csv"
    ).feature.tolist()

    original = pd.read_csv(
        source/"competition_ranking_original.csv"
    ).feature.tolist()

    need(len(improved)==len(set(improved))==2315,
         "Improved ranking")

    need(set(improved)==set(original)==set(frame.columns),
         "Ranking mismatch")

    cats = set(d.cats)&set(frame.columns)

    cats |= set(frame.columns)&{
        "R1stations__StationPath",
        "R1stations__LinePath",
        "R5__start_station",
        "R5__end_station",
        "R5__min_time_station",
        "R5__max_time_station"
    }

    # Encode nominal values using Fit vocabulary only.
    for c in cats:
        levels = pd.Index(
            pd.unique(frame[c].iloc[h].dropna())
        )

        frame[c] = (
            levels.get_indexer(frame[c])+1
        ).astype(np.int32)

    sets = {}

    for k in (10,30,50,100,200,400,700,1000,1500):
        sets[f"improved_top{k}"] = improved[:k]

    sets["improved_full"] = improved

    for k in (30,100,400,700,1000):
        sets[f"original_top{k}"] = original[:k]

    old_columns = set(d.frame.columns)

    new = [c for c in improved if c not in old_columns]
    old = [c for c in improved if c in old_columns]

    sets["new_features_only"] = new
    sets["old_features_only"] = old

    # Exclude explicit population membership counts.
    blocked = {
        "R1__SeriesTrainLen",
        "R1__SeriesTestLen"
    }

    reduced = [
        c for c in improved if c not in blocked
    ]

    for k in (30,100,400,700):
        sets[f"no_membership_top{k}"] = reduced[:k]

    sets["no_membership_full"] = reduced

    print("TOTAL TRIALS:",len(sets),flush=True)

    print("OLD FEATURES:",len(old),flush=True)
    print("NEW FEATURES:",len(new),flush=True)

    print("TRAIN:",len(h),flush=True)
    print("VALIDATION:",len(q),flush=True)

    scores = {}
    importance = []
    dimensions = {}

    valid = d.meta.iloc[q].reset_index(drop=True)

    import time

    timings = []

    for i,(name,cols) in enumerate(sets.items(),1):

        need(len(cols)==len(set(cols)) and len(cols)>0,
             "Invalid feature set")

        print(
            f"\n[{i}/{len(sets)}] {name}: {len(cols)} features",
            flush=True
        )

        t = time.perf_counter()

        scores[name],g = fixed_lgb(
            frame[cols],y,h,q,cats,args,
            folder/(name+".txt"),
            rounds=140
        )

        elapsed = time.perf_counter()-t

        dimensions[name] = len(cols)

        timings.append(dict(
            model=name,
            seconds=elapsed
        ))

        importance.extend(
            dict(
                model=name,
                feature=c,
                group=d.groups.get(c,c.split("__")[0]),
                gain=float(v)
            )
            for c,v in zip(cols,g)
        )

        report = fixed_metrics(
            valid,
            {name:scores[name]},
            {name:len(cols)}
        )

        report = report.loc[report.window.eq(0)]

        print(
            report[[
                "model","cohort","n_features",
                "tn","fp","fn","tp","auc","ap"
            ]].to_string(index=False),
            flush=True
        )

        print(
            f"TRAINING TIME: {elapsed:.2f}s",
            flush=True
        )

        gc.collect()

    metrics = fixed_metrics(
        valid,scores,dimensions
    )

    metrics.to_csv(
        folder/"metrics.csv",index=False
    )

    valid.assign(**scores).to_parquet(
        folder/"validation.parquet",index=False
    )

    pd.DataFrame(importance).to_csv(
        folder/"gain.csv",index=False
    )

    pd.DataFrame(timings).to_csv(
        folder/"timings.csv",index=False
    )

    bm.put_json(folder/"sets.json",sets)

    # Explicit metrics for comparison.
    result = metrics.loc[
        metrics.window.eq(0)
    ].copy()

    result["precision"] = (
        result.tp/(result.tp+result.fp).clip(lower=1)
    )

    result["recall"] = (
        result.tp/(result.tp+result.fn).clip(lower=1)
    )

    result["f1"] = (
        2*result.tp/
        (2*result.tp+result.fp+result.fn).clip(lower=1)
    )

    result["min_pr"] = result[
        ["precision","recall"]
    ].min(axis=1)

    result.sort_values(
        ["cohort","min_pr","f1","auc"],
        ascending=[True,False,False,False],
        inplace=True
    )

    result.to_csv(
        folder/"model_comparison.csv",index=False
    )

    fields = [
        "model","n_features",
        "precision","recall","f1","auc","ap",
        "tn","fp","fn","tp"
    ]

    print("\nOVERALL VALIDATION RESULTS",flush=True)

    print(
        result.loc[
            result.cohort.eq("all"),fields
        ].to_string(index=False),
        flush=True
    )

    print("\nOUTSIDE S32 RESULTS",flush=True)

    print(
        result.loc[
            result.cohort.eq("outside"),fields
        ].to_string(index=False),
        flush=True
    )

    bm.put_json(
        folder/"00_summary.json",
        dict(
            protocol="retrospective",
            train_rows=len(h),
            validation_rows=len(q),
            candidate_features=2315,
            trials=len(sets),
            rounds=140,
            threshold=.5,
            seed=args.seed,
            threads=args.threads,
            test_used=False,
            future_covariates_allowed=True,
            files={
                p.name:sha(p)
                for p in folder.iterdir()
                if p.is_file()
                and p.name!="00_summary.json"
            }
        )
    )

    print("\nTOTAL TRIALS:",len(sets))
    print("TEST USED: NO")
    print("RETROSPECTIVE COMPARISON COMPLETE",flush=True)


def fixed_comparison(root,args):
    d = fixed_inputs(root)
    folder = root/"results/modeling"/vf.REVIEW
    folder.mkdir(exist_ok=True,parents=True)
    h,q = np.arange(10182),np.arange(10182,11606)
    y = d.meta.Response.to_numpy()
    selected = fixed_screen(d,h,args)
    top = d.ranks["top700"]
    full = top+d.history+d.mining
    sets = dict(acceptance160=d.source["prior_cols"],top400=d.top,top700=top,
                ranked700=d.ranks["ranked700"],top400_history=d.top+d.history,
                top700_history=top+d.history,fit_only=top+d.history,
                full=full,screened=selected)
    for group in sorted(set(d.groups.values())):
        sets["drop_"+group] = [k for k in full if d.groups[k]!=group]
        need(len(sets["drop_"+group])<len(full),"Empty group "+group)
    ranked_history = rank_outside_history(d, h, args)
    base = sets["drop_history"]

    for k in (20, 50, 100, 150, 200):
        sets[f"outside_history_{k}"] = list(
            dict.fromkeys(base + ranked_history[:k])
        )

    scores, importance = {}, []
    for name,cols in sets.items():
        path = folder/(name+".txt")
        cats = d.cats
        if name=="acceptance160":
            frame = pd.read_parquet(d.folder/"prior160.parquet")[cols]
            cats = set(d.source["prior_cat"])
        elif name=="fit_only":
            frame = pd.concat([d.frame[top],pd.read_parquet(d.folder/"history_fit-only.parquet")],axis=1)
        else:
            frame = d.frame[cols]
        need(frame.columns.tolist()==cols and frame.columns.is_unique, "Column order")
        log(f"Fixed V4 {name} ({len(cols)})")
        scores[name],g = fixed_lgb(frame,y,h,q,cats,args,path)
        importance.extend(dict(model=name,feature=c,group=d.groups.get(c,"prior"),gain=float(v))
                          for c,v in zip(cols,g))
    dimensions = {k:len(v) for k,v in sets.items()}
    valid = d.meta.iloc[q].reset_index(drop=True)
    fixed_metrics(valid,scores,dimensions).to_csv(folder/"metrics.csv",index=False)
    valid.assign(**scores).to_parquet(folder/"validation.parquet",index=False)
    pd.DataFrame(importance).to_csv(folder/"gain.csv",index=False)
    bm.put_json(folder/"sets.json",sets)
    bm.put_json(folder/"00_summary.json",dict(feature_hash=d.params_hash,seed=args.seed,threads=args.threads,
                rounds=140,threshold=.5,files={p.name:sha(p) for p in folder.iterdir()
                                              if p.is_file() and p.name!="00_summary.json"}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--models",default="lightgbm,xgboost")
    p.add_argument("--xgb-device",choices=["cpu","cuda"],default="cpu");p.add_argument("--threads",type=int,default=4)
    p.add_argument("--trials",type=int,default=10,help="Optuna trials per backend; 0 skips")
    p.add_argument("--iterations",type=int,default=400);p.add_argument("--early-stopping",type=int,default=40)
    p.add_argument("--top-k",type=int,default=400);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--skip-stacking",action="store_true");p.add_argument("--final",action="store_true")
    p.add_argument("--confirm-holdout",action="store_true");p.add_argument("--self-test",action="store_true")
    p.add_argument("--fixed-history",action="store_true")
    a=p.parse_args()
    if a.fixed_history:
        need(not a.final, "Validation only")
        return fixed_comparison(a.root.resolve(),a)
    if a.self_test:self_test();return
    a.root=a.root.resolve();a.models=list(dict.fromkeys(a.models.split(",")))
    need(set(a.models)<=set(["lightgbm","xgboost"]) and a.models and a.trials>=0 and min(a.threads,a.iterations,a.early_stopping)>0,"Invalid options")
    if a.final:evaluate(a.root,a)
    else:train(a.root,a)
if __name__=="__main__":main()
