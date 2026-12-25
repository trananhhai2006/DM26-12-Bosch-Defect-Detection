"""Lựa chọn cấu hình bằng Validation và chấm Test sau khi đóng băng mô hình."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, average_precision_score, matthews_corrcoef, precision_recall_curve, roc_auc_score
from threadpoolctl import threadpool_limits

from src import isolation_forest, lof
from src.baseline import random_ranking
from src.evaluation import normal_sample
from src.study_data import materialize, metadata
import argparse
import gc
import warnings

from pathlib import Path

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
BUDGETS = (5,10,20)  # Số phần nghìn.
LEVELS = (10,25,50,100)


def assess(labels,scores):
    y = np.asarray(labels,dtype=np.uint8)
    scores = np.asarray(scores)
    if scores.shape != y.shape or not np.isfinite(scores).all() or set(np.unique(y)) != {0,1}:
        raise ValueError("Nhãn hoặc điểm không hợp lệ")
    order = np.argsort(-scores,kind="stable")
    precision,recall,_ = precision_recall_curve(y,scores)
    common = dict(ap=average_precision_score(y,scores),pr_auc=auc(recall,precision),roc_auc=roc_auc_score(y,scores))
    rows = []
    for budget in BUDGETS:
        k = len(y)*budget//1000
        if k < 1:
            raise ValueError("Cần ít nhất 200 sản phẩm để đánh giá 0,5%")
        pred = np.zeros(len(y),dtype=bool)
        pred[order[:k]] = True
        hits = int(y[pred].sum())
        rows.append(dict(budget=budget/10,k=k,hits=hits,missed=int(y.sum())-hits,false_checks=k-hits,
                         precision=hits/k,recall=hits/y.sum(),mcc=matthews_corrcoef(y,pred),
                         lift=hits/k/y.mean(),expected_hits=k*y.mean(),**common))
    return rows


def label_rows(labels,percent,seed=42):
    defects = np.random.default_rng(seed).permutation(np.flatnonzero(labels==1))
    n = max(1,len(defects)*percent//100)
    return np.sort(np.r_[np.flatnonzero(labels==0),defects[:n]]), n


def predict(model, matrix):
    start = perf_counter()
    values = []

    for i in range(0, len(matrix), 2048):

        block = matrix[i:i + 2048]

        if hasattr(model, "predict_proba"):

            score = model.predict_proba(block)[:, 1]

        elif hasattr(model, "score_samples"):

            score = -model.score_samples(block)

        else:

            raise TypeError(
                "Mô hình không hỗ trợ tính điểm."
            )

        values.append(score)

    return (
        np.concatenate(values),
        perf_counter() - start
    )


def train_models(data,prep,work):
    x = np.load(prep/"train.npy",mmap_mode="r")
    v = np.load(prep/"validation.npy",mmap_mode="r")
    y = metadata(data,"train").Response.to_numpy()
    val = metadata(data,"validation")
    vy = val.Response.to_numpy()
    trials, selected, budgets = [], {}, []
    def fit(name,model,features,labels,params):
        start = perf_counter()
        if labels is None:
            model.fit(features)
        else:
            model.fit(features,labels)
        seconds = perf_counter()-start
        values,infer = predict(model,v)
        rows = assess(vy,values)
        row = dict(model=name,params=json.dumps(params),fit_s=seconds,infer_s=infer,
                   rss_mib=psutil.Process().memory_info().rss/2**20,**rows[1])
        if labels is not None:
            fitted,_ = predict(model,features)
            row["train_ap"] = average_precision_score(labels,fitted)
        trials.append(row)
        return (row["precision"],row["ap"]),row,values,rows

    def keep(name,model,result):
        _,row,values,rows = result
        joblib.dump(model,work/(name+".joblib"),compress=1)
        selected[name] = row
        val[name] = values
        budgets.extend(dict(model=name,**r) for r in rows)

    with threadpool_limits(limits=1):
        for name,grid,limit in [("IF",isolation_forest.candidates(),16384),("LOF",lof.candidates(),2048)]:
            sample = normal_sample(x,y,limit)
            best = None
            for params,model in grid:
                result = fit(name,model,sample,None,params)
                if best is None or result[0] > best[0]:
                    best,chosen = result,model
            keep(name,chosen,best)
            print("Validation",name,best[1]["hits"],flush=True)
        # Chọn cấu hình tại mức nhãn nhỏ nhất; cố định cho mọi mức còn lại.
        rows,n = label_rows(y,10)
        grid = [dict(n_estimators=48,max_depth=10,min_samples_leaf=6,class_weight="balanced"),
                dict(n_estimators=72,max_depth=16,min_samples_leaf=3,class_weight="balanced_subsample")]
        best = None
        for params in grid:
            model = RandomForestClassifier(**params,n_jobs=1,random_state=42)
            result = fit("RF10",model,x[rows],y[rows],params)
            if best is None or result[0] > best[0]:
                best,chosen,chosen_params = result,model,params
        keep("RF10",chosen,best)
        selected["RF10"]["labels_used"] = n
        for level in LEVELS[1:]:
            name = f"RF{level}"
            rows,n = label_rows(y,level)
            model = RandomForestClassifier(**chosen_params,n_jobs=1,random_state=42)
            result = fit(name,model,x[rows],y[rows],chosen_params)
            keep(name,model,result)
            selected[name]["labels_used"] = n
            print("Validation",name,result[1]["hits"],flush=True)
        names = pd.read_csv(prep/"features.csv").feature
        pd.DataFrame(dict(feature=names,importance=model.feature_importances_)).sort_values(
            "importance",ascending=False).to_csv(work/"importance.csv",index=False)
    val["Random"],_ = random_ranking(len(val))
    budgets.extend(dict(model="Random",**r) for r in assess(vy,val.Random))
    pd.DataFrame(trials).to_csv(work/"trials.csv",index=False)
    pd.DataFrame(budgets).to_csv(work/"validation.csv",index=False)
    val.to_parquet(work/"validation_scores.parquet",index=False)
    (work/"lock.json").write_text(json.dumps(selected,indent=2),encoding="utf8")


def final_scores(data,prep,models,work):
    selected = json.loads((models/"lock.json").read_text())
    processor = joblib.load(prep/"processor.joblib")
    materialize(data,"test",processor,work)
    x = np.load(work/"test.npy",mmap_mode="r")
    scores = metadata(data,"test")
    scores["Random"],random_seconds = random_ranking(len(scores))
    rows = []
    with threadpool_limits(limits=1):
        for name in ["Random", *selected]:
            info = selected.get(name,{})
            seconds = random_seconds
            if name in selected:
                model = joblib.load(models/(name+".joblib"))
                scores[name],seconds = predict(model,x)
            rows.extend(dict(model=name,labels_used=info.get("labels_used",0),fit_s=info.get("fit_s",0),
                             infer_s=seconds,**r) for r in assess(scores.Response,scores[name]))
    pd.DataFrame(rows).to_csv(work/"budgets.csv",index=False)
    scores.to_parquet(work/"scores.parquet",index=False)

# ============================================================
# STUDY MODELS V2.1
# MULTI-FEATURE MODEL SCREENING
# ============================================================

FEATURE_SETS = ("F1", "F2", "F3", "F4", "F5", "F6")

FINITE_SETS = ("F1", "F2", "F6")

SEED = 42

CPU_THREADS = 4

DEFAULT_FEATURE_DIR = Path(
    "results/study_v2/feature_sets"
)

DEFAULT_MODEL_DIR = Path(
    "results/study_v2/model_screening"
)


# ============================================================
# 1. KIỂM TRA CUDA
# ============================================================

def check_cuda():

    try:

        x = np.random.default_rng(SEED).random(
            (256, 8)
        ).astype(np.float32)

        y = np.tile([0, 1], 128)

        model = XGBClassifier(
            n_estimators=2,
            max_depth=2,
            tree_method="hist",
            device="cuda",
            random_state=SEED,
            verbosity=0
        )

        with warnings.catch_warnings():

            warnings.simplefilter("ignore")

            model.fit(x, y)

        config = json.loads(
            model.get_booster().save_config()
        )

        device = config["learner"][
            "generic_param"
        ]["device"]

        available = device.startswith("cuda")

        print("XGBoost device:", device)

        del model

        return available

    except Exception as error:

        print("CUDA unavailable:", error)

        return False


# ============================================================
# 2. NẠP BỘ ĐẶC TRƯNG
# ============================================================

def load_feature_set(feature_dir, config):

    directory = Path(feature_dir) / config

    x = np.load(
        directory / "train.npy",
        mmap_mode="r"
    )

    v = np.load(
        directory / "validation.npy",
        mmap_mode="r"
    )

    y = np.load(
        directory / "train_labels.npy"
    )

    vy = np.load(
        directory / "validation_labels.npy"
    )

    train_ids = np.load(
        directory / "train_ids.npy"
    )

    val_ids = np.load(
        directory / "validation_ids.npy"
    )

    names = pd.read_csv(
        directory / "features.csv"
    )["feature"].tolist()

    if x.shape != (len(y), len(names)):

        raise ValueError(
            f"{config}: Sai Train shape."
        )

    if v.shape != (len(vy), len(names)):

        raise ValueError(
            f"{config}: Sai Validation shape."
        )

    if len(train_ids) != len(y):

        raise ValueError(
            "Sai số lượng Train Id."
        )

    if len(val_ids) != len(vy):

        raise ValueError(
            "Sai số lượng Validation Id."
        )

    if set(np.unique(y)) != {0, 1}:

        raise ValueError("Train thiếu lớp.")

    if set(np.unique(vy)) != {0, 1}:

        raise ValueError("Validation thiếu lớp.")

    if len(np.unique(train_ids)) != len(train_ids):

        raise ValueError("Train Id trùng.")

    if len(np.unique(val_ids)) != len(val_ids):

        raise ValueError("Validation Id trùng.")

    if np.intersect1d(train_ids, val_ids).size:

        raise ValueError("Id giao tập.")

    # So sánh thứ tự Id và nhãn với F1.

    baseline = Path(feature_dir) / "F1"

    for split, ids, labels in [

        ("train", train_ids, y),

        ("validation", val_ids, vy)

    ]:

        if not np.array_equal(
            ids,
            np.load(baseline / f"{split}_ids.npy")
        ):

            raise ValueError(
                f"{config}: Id khác F1."
            )

        if not np.array_equal(
            labels,
            np.load(baseline / f"{split}_labels.npy")
        ):

            raise ValueError(
                f"{config}: Nhãn khác F1."
            )

    return x, v, y, vy, val_ids, names


# ============================================================
# 3. KHỞI TẠO MÔ HÌNH
# ============================================================

def build_screening_models(config, y, cuda):

    negatives = int((y == 0).sum())

    positives = int((y == 1).sum())

    weight = negatives / positives

    if config in FINITE_SETS:

        if_params, if_model = next(
            iter(isolation_forest.candidates())
        )

        yield (
            "IF",
            if_model,
            if_params,
            False,
            "cpu"
        )

        lof_params, lof_model = next(
            iter(lof.candidates())
        )

        yield (
            "LOF",
            lof_model,
            lof_params,
            False,
            "cpu"
        )

        rf_params = dict(
            n_estimators=48,
            max_depth=10,
            min_samples_leaf=6,
            class_weight="balanced",
            n_jobs=CPU_THREADS,
            random_state=SEED
        )

        yield (
            "RF",
            RandomForestClassifier(**rf_params),
            rf_params,
            True,
            "cpu"
        )

    lgbm_params = dict(
        objective="binary",
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=50,
        scale_pos_weight=weight,
        random_state=SEED,
        n_jobs=CPU_THREADS,
        verbosity=-1
    )

    yield (
        "LightGBM",
        LGBMClassifier(**lgbm_params),
        lgbm_params,
        True,
        "cpu"
    )

    xgb_params = dict(
        objective="binary:logistic",
        n_estimators=100,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        max_bin=128,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight,
        tree_method="hist",
        device="cuda" if cuda else "cpu",
        random_state=SEED,
        n_jobs=CPU_THREADS,
        verbosity=0
    )

    yield (
        "XGBoost",
        XGBClassifier(**xgb_params),
        xgb_params,
        True,
        xgb_params["device"]
    )


# ============================================================
# 4. HUẤN LUYỆN MỘT THỰC NGHIỆM
# ============================================================

def screening_trial(
    name,
    config,
    model,
    params,
    supervised,
    device,
    x,
    v,
    y,
    vy,
    val_ids,
    names,
    output
):

    trial_name = f"{name}_{config}"

    directory = Path(output) / trial_name

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "-" * 65)

    print("Model:", name)

    print("Feature set:", config)

    print("Features:", len(names))

    print("Device:", device)

    print("-" * 65)

    # --------------------------------------------
    # CHỌN DỮ LIỆU HUẤN LUYỆN
    # --------------------------------------------

    if supervised:

        features = x

        labels = y

        labels_used = int(y.sum())

    else:

        limit = 16384 if name == "IF" else 2048

        features = normal_sample(
            x,
            y,
            limit
        )

        labels = None

        labels_used = 0

    # --------------------------------------------
    # FIT
    # --------------------------------------------

    start = perf_counter()

    if supervised:

        model.fit(features, labels)

    else:

        model.fit(features)

    fit_seconds = perf_counter() - start

    if name == "XGBoost":

        booster_config = json.loads(
            model.get_booster().save_config()
        )

        device = booster_config["learner"][
            "generic_param"
        ]["device"]

    # --------------------------------------------
    # VALIDATION
    # --------------------------------------------

    values, inference_seconds = predict(
        model,
        v
    )

    rows = assess(vy, values)

    main_result = next(
        row for row in rows
        if row["budget"] == 1.0
    )

    report = dict(

        model=name,

        configuration=config,

        trial=trial_name,

        device=device,

        features=len(names),

        train_rows=len(features),

        labels_used=labels_used,

        fit_s=fit_seconds,

        infer_s=inference_seconds,

        rss_mib=(
            psutil.Process().memory_info().rss
            / 2**20
        ),

        params=json.dumps(params),

        **main_result
    )

    # Kiểm tra chênh lệch Train/Validation.

    if supervised:

        train_scores, _ = predict(
            model,
            x
        )

        report["train_ap"] = float(
            average_precision_score(
                y,
                train_scores
            )
        )

        report["ap_gap"] = float(
            report["train_ap"] -
            report["ap"]
        )

        del train_scores

    # --------------------------------------------
    # LƯU MÔ HÌNH VÀ KẾT QUẢ
    # --------------------------------------------

    joblib.dump(
        model,
        directory / "model.joblib",
        compress=1
    )

    pd.DataFrame({

        "Id": val_ids,

        "Response": vy,

        "score": values

    }).to_parquet(

        directory / "validation_scores.parquet",

        index=False
    )

    pd.DataFrame([

        dict(

            model=name,

            configuration=config,

            **row
        )

        for row in rows

    ]).to_csv(

        directory / "budgets.csv",

        index=False
    )

    if hasattr(model, "feature_importances_"):

        pd.DataFrame({

            "feature": names,

            "importance":
                model.feature_importances_

        }).sort_values(

            "importance",

            ascending=False

        ).to_csv(

            directory / "importance.csv",

            index=False
        )

    pd.DataFrame([report]).to_csv(

        directory / "result.csv",

        index=False
    )

    # Ghi trạng thái cuối cùng sau khi lưu kết quả.

    (directory / "COMPLETE").write_text(
        "PASS",
        encoding="utf-8"
    )

    print("TP@1%:", report["hits"])

    print(
        "Precision:",
        f'{report["precision"]:.4%}'
    )

    print(
        "Recall:",
        f'{report["recall"]:.4%}'
    )

    print(
        "MCC:",
        f'{report["mcc"]:.6f}'
    )

    print(
        "AP:",
        f'{report["ap"]:.6f}'
    )

    print(
        "PR-AUC:",
        f'{report["pr_auc"]:.6f}'
    )

    print(
        "Fit:",
        f"{fit_seconds:.2f}s"
    )

    print(
        "Inference:",
        f"{inference_seconds:.2f}s"
    )

    return report


# ============================================================
# 5. TỔNG HỢP VÀ XẾP HẠNG
# ============================================================

def export_screening_results(output):

    output = Path(output)

    results = []

    budgets = []

    for directory in sorted(output.iterdir()):

        if not directory.is_dir():

            continue

        if not (directory / "COMPLETE").exists():

            continue

        results.append(

            pd.read_csv(
                directory / "result.csv"
            )
        )

        budgets.append(

            pd.read_csv(
                directory / "budgets.csv"
            )
        )

    if not results:

        return None

    ranking = pd.concat(

        results,

        ignore_index=True

    ).sort_values(

        ["hits", "ap", "fit_s"],

        ascending=[False, False, True]

    ).reset_index(drop=True)

    ranking.insert(

        0,

        "rank",

        np.arange(1, len(ranking) + 1)
    )

    ranking.to_csv(

        output / "ranking.csv",

        index=False
    )

    pd.concat(

        budgets,

        ignore_index=True

    ).to_csv(

        output / "all_budgets.csv",

        index=False
    )

    ranking.groupby(

        "model",

        sort=False

    ).head(1).to_csv(

        output / "best_per_model.csv",

        index=False
    )

    ranking.groupby(

        "configuration",

        sort=False

    ).head(1).to_csv(

        output / "best_per_feature_set.csv",

        index=False
    )

    return ranking


# ============================================================
# 6. CHẠY TOÀN BỘ MODEL SCREENING
# ============================================================

def run_screening(
    feature_dir,
    output,
    use_cuda=True
):

    import hashlib
    import shutil

    started = perf_counter()

    feature_dir = Path(feature_dir)

    output = Path(output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        feature_dir /
        "multi_feature_summary.json"
    )

    summary = json.loads(

        summary_path.read_text(
            encoding="utf-8"
        )
    )

    if summary.get("status") != "PASS":

        raise ValueError(
            "Feature pipeline chưa nghiệm thu."
        )

    if summary.get("pipeline_version") != "2.1":

        raise ValueError(
            "Sai phiên bản dữ liệu."
        )

    cuda = use_cuda and check_cuda()

    # Kiểm tra dấu vết nguồn trước khi resume.

    source_digest = hashlib.sha256(
        summary_path.read_bytes()
    ).hexdigest()

    run_config = dict(

        feature_dir=str(feature_dir.resolve()),

        source_digest=source_digest,

        seed=SEED,

        cuda=bool(cuda),

        threads=CPU_THREADS,

        screening_version="2.1"
    )

    run_path = output / "run_config.json"

    if run_path.exists():

        old = json.loads(

            run_path.read_text(
                encoding="utf-8"
            )
        )

        if old != run_config:

            raise ValueError(
                "Cấu hình thay đổi. "
                "Hãy sử dụng output mới."
            )

    else:

        if any(output.iterdir()):

            raise ValueError(
                "Output không rỗng và thiếu "
                "run_config.json."
            )

        run_path.write_text(

            json.dumps(run_config, indent=2),

            encoding="utf-8"
        )

    print("=" * 65)

    print("DM26-12 - MODEL SCREENING V2.1")

    print("CUDA:", cuda)

    print("CPU threads:", CPU_THREADS)

    print("=" * 65)

    completed = 0

    failures = []

    with threadpool_limits(limits=CPU_THREADS):

        for config in FEATURE_SETS:

            x, v, y, vy, val_ids, names = (
                load_feature_set(
                    feature_dir,
                    config
                )
            )

            for (
                name,
                model,
                params,
                supervised,
                device
            ) in build_screening_models(
                config,
                y,
                cuda
            ):

                trial = f"{name}_{config}"

                directory = output / trial

                if (directory / "COMPLETE").exists():

                    print("SKIP completed:", trial)

                    completed += 1

                    del model

                    continue

                # Dọn riêng kết quả chưa hoàn thành
                # của thực nghiệm đang chạy lại.

                if directory.exists():

                    shutil.rmtree(directory)

                try:

                    screening_trial(

                        name,

                        config,

                        model,

                        params,

                        supervised,

                        device,

                        x,

                        v,

                        y,

                        vy,

                        val_ids,

                        names,

                        output
                    )

                    completed += 1

                    export_screening_results(output)

                    print(
                        f"Progress: {completed}/21"
                    )

                except Exception as error:

                    failures.append({

                        "trial": trial,

                        "error": repr(error)

                    })

                    print("FAIL:", trial, error)

                    pd.DataFrame(
                        failures
                    ).to_csv(

                        output / "failures.csv",

                        index=False
                    )

                finally:

                    del model

                    gc.collect()

            del x, v, y, vy, val_ids, names

            gc.collect()

    ranking = export_screening_results(output)

    report = dict(

        pipeline_version="2.1",

        expected_trials=21,

        completed_trials=completed,

        failed_trials=len(failures),

        cuda_enabled=bool(cuda),

        elapsed_seconds=perf_counter() - started,

        test_used=False,

        model_locked=False,

        status=(
            "PASS"
            if completed == 21 and not failures
            else "PARTIAL"
        )
    )

    (output / "screening_summary.json").write_text(

        json.dumps(report, indent=2),

        encoding="utf-8"
    )

    print("\n" + "=" * 65)

    print("KẾT QUẢ MODEL SCREENING")

    print("=" * 65)

    if ranking is not None:

        print(

            ranking[[

                "rank",

                "model",

                "configuration",

                "features",

                "hits",

                "precision",

                "recall",

                "mcc",

                "ap",

                "pr_auc",

                "roc_auc",

                "fit_s"

            ]].to_string(index=False)
        )

    print(json.dumps(report, indent=2))

    return report



# ============================================================
# 7. HYPERPARAMETER TUNING V2.2
# ============================================================

import hashlib
import itertools
import shutil

from sklearn.model_selection import ParameterSampler

DEFAULT_TUNING_DIR = Path(
    "results/study_v2/model_tuning"
)

DEFAULT_LABEL_DIR = Path(
    "results/study_v2/label_budget"
)

DEFAULT_LOCK_DIR = Path(
    "results/study_v2/model_lock"
)

DEFAULT_FINAL_DIR = Path(
    "results/study_v2/final"
)

DEFAULT_V2_DATA = Path(
    "data/processed/week1_v2"
)

TUNING_TARGETS = {

    "LightGBM": ("F3", "F4", "F5"),

    "XGBoost": ("F3", "F4", "F5"),

    "RF": ("F1", "F2"),

}

TREE_STEPS = (
    5, 10, 20, 30, 50,
    75, 100, 150, 200
)


# ============================================================
# 7.1. TIỆN ÍCH
# ============================================================

def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def write_json(path, value):

    path = Path(path)

    temporary = path.with_suffix(".tmp")

    temporary.write_text(

        json.dumps(
            value,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"
    )

    temporary.replace(path)


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def json_safe(value):

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(value, dict):

        return {
            k: json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [
            json_safe(v)
            for v in value
        ]

    return value


def main_budget(labels, scores):

    return next(

        row for row in assess(labels, scores)

        if row["budget"] == 1.0
    )


def selection_key(row):

    return (

        int(row["hits"]),

        float(row["ap"]),

        -float(row.get("fit_s", 0))

    )


def initialize_run(output, config):

    output = Path(output)

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    path = output / "run_config.json"

    config = json_safe(config)

    if path.exists():

        if read_json(path) != config:

            raise ValueError(
                "Cấu hình thực nghiệm thay đổi. "
                "Hãy dùng thư mục output khác."
            )

    else:

        if any(output.iterdir()):

            raise ValueError(
                "Output không rỗng."
            )

        write_json(path, config)


def feature_fingerprint(feature_dir):

    feature_dir = Path(feature_dir)

    digest = hashlib.sha256()

    files = [

        feature_dir /
        "multi_feature_summary.json"

    ]

    for config in FEATURE_SETS:

        for filename in (

            "train.npy",

            "validation.npy",

            "train_ids.npy",

            "validation_ids.npy",

            "train_labels.npy",

            "validation_labels.npy",

            "features.csv"

        ):

            files.append(
                feature_dir / config / filename
            )

    for path in files:

        digest.update(
            str(path.relative_to(feature_dir))
            .encode("utf-8")
        )

        digest.update(
            sha256_file(path).encode("ascii")
        )

    return digest.hexdigest()


# ============================================================
# 7.2. KHÔNG GIAN SIÊU THAM SỐ
# ============================================================

def tuning_candidates(
    name,
    y,
    cuda,
    n_trials=8
):

    ratio = float(
        (y == 0).sum() /
        (y == 1).sum()
    )

    if name == "LightGBM":

        fixed = dict(

            objective="binary",

            n_estimators=max(TREE_STEPS),

            random_state=SEED,

            n_jobs=CPU_THREADS,

            verbosity=-1

        )

        space = dict(

            learning_rate=[
                0.025, 0.05, 0.1
            ],

            num_leaves=[
                15, 31, 63
            ],

            max_depth=[
                4, 6, 8
            ],

            min_child_samples=[
                30, 50, 100
            ],

            scale_pos_weight=[
                1.0, 5.0, 10.0, ratio
            ],

            reg_alpha=[
                0.0, 0.1, 1.0
            ],

            reg_lambda=[
                1.0, 5.0, 10.0
            ],

            colsample_bytree=[
                0.7, 1.0
            ]

        )

        reference = dict(

            learning_rate=0.05,

            num_leaves=31,

            max_depth=6,

            min_child_samples=50,

            scale_pos_weight=ratio,

            reg_alpha=0.0,

            reg_lambda=0.0,

            colsample_bytree=1.0

        )

    elif name == "XGBoost":

        fixed = dict(

            objective="binary:logistic",

            n_estimators=max(TREE_STEPS),

            tree_method="hist",

            device="cuda" if cuda else "cpu",

            max_bin=128,

            random_state=SEED,

            n_jobs=CPU_THREADS,

            verbosity=0

        )

        space = dict(

            learning_rate=[
                0.025, 0.05, 0.1
            ],

            max_depth=[
                3, 4, 6, 8
            ],

            min_child_weight=[
                3, 5, 10
            ],

            scale_pos_weight=[
                1.0, 5.0, 10.0, ratio
            ],

            subsample=[
                0.8, 1.0
            ],

            colsample_bytree=[
                0.7, 0.8, 1.0
            ],

            reg_alpha=[
                0.0, 0.1, 1.0
            ],

            reg_lambda=[
                1.0, 5.0, 10.0
            ]

        )

        reference = dict(

            learning_rate=0.05,

            max_depth=6,

            min_child_weight=5,

            scale_pos_weight=ratio,

            subsample=0.8,

            colsample_bytree=0.8,

            reg_alpha=0.0,

            reg_lambda=1.0

        )

    elif name == "RF":

        fixed = dict(

            random_state=SEED,

            n_jobs=CPU_THREADS

        )

        space = dict(

            n_estimators=[
                48, 72, 100, 150
            ],

            max_depth=[
                8, 10, 14, 18
            ],

            min_samples_leaf=[
                3, 6, 12
            ],

            max_features=[
                "sqrt", 0.1, 0.2
            ],

            class_weight=[
                "balanced",
                "balanced_subsample"
            ]

        )

        reference = dict(

            n_estimators=48,

            max_depth=10,

            min_samples_leaf=6,

            max_features="sqrt",

            class_weight="balanced"

        )

    else:

        raise ValueError(name)

    candidates = [

        dict(
            fixed,
            **reference
        )

    ]

    if n_trials > 1:

        for params in ParameterSampler(

            space,

            n_iter=n_trials - 1,

            random_state=SEED

        ):

            candidates.append(

                dict(
                    fixed,
                    **json_safe(params)
                )

            )

    return candidates


# ============================================================
# 7.3. KHỞI TẠO MÔ HÌNH TỪ THAM SỐ
# ============================================================

def create_model(name, params):

    if name == "LightGBM":

        return LGBMClassifier(**params)

    if name == "XGBoost":

        return XGBClassifier(**params)

    if name == "RF":

        return RandomForestClassifier(
            **params
        )

    raise ValueError(
        f"Mô hình không hợp lệ: {name}"
    )


# ============================================================
# 7.4. DỰ ĐOÁN THEO SỐ CÂY
# ============================================================

def predict_tuned(
    model,
    matrix,
    trees=None,
    batch_size=8192
):

    start = perf_counter()

    values = []

    for offset in range(

        0,

        len(matrix),

        batch_size

    ):

        block = matrix[
            offset:offset + batch_size
        ]

        if isinstance(model, LGBMClassifier):

            # Dùng Booster trực tiếp để giảm
            # overhead kiểm tra dữ liệu.

            score = model.booster_.predict(

                block,

                num_iteration=trees,

                num_threads=CPU_THREADS

            )

        elif isinstance(model, XGBClassifier):

            kwargs = {}

            if trees is not None:

                kwargs["iteration_range"] = (
                    0, trees
                )

            score = (
                model.predict_proba(
                    block,
                    **kwargs
                )[:, 1]
            )

        elif hasattr(model, "predict_proba"):

            score = model.predict_proba(
                block
            )[:, 1]

        else:

            score = -model.score_samples(
                block
            )

        values.append(

            np.asarray(
                score,
                dtype=np.float64
            )

        )

    return (

        np.concatenate(values),

        perf_counter() - start

    )


# ============================================================
# 7.5. LỰA CHỌN SỐ CÂY THEO TP@1%
# ============================================================

def choose_tree_count(
    name,
    model,
    validation,
    labels
):

    if name == "LightGBM":

        available = int(
            model.booster_.current_iteration()
        )

    elif name == "XGBoost":

        available = int(

            model.get_booster()
            .num_boosted_rounds()

        )

    else:

        available = int(
            model.n_estimators
        )

    if name == "RF":

        checkpoints = [available]

    else:

        checkpoints = sorted(set(

            [1, available] +

            [

                step for step in TREE_STEPS

                if step <= available

            ]

        ))

    best = None

    curve = []

    for trees in checkpoints:

        scores, infer_s = predict_tuned(

            model,

            validation,

            trees=trees

        )

        result = main_budget(
            labels,
            scores
        )

        result["trees"] = trees

        result["infer_s"] = infer_s

        curve.append(result)

        key = (

            result["hits"],

            result["ap"],

            -trees

        )

        if best is None or key > best[0]:

            best = (

                key,

                result,

                scores

            )

        print(

            f"Trees={trees:3d} | "

            f"TP@1%={result['hits']:3d} | "

            f"AP={result['ap']:.6f}",

            flush=True

        )

    return best[1], best[2], curve


# ============================================================
# 7.6. HUẤN LUYỆN MỘT CẤU HÌNH TUNING
# ============================================================

def tuning_trial(

    name,

    config,

    trial_id,

    params,

    x,

    v,

    y,

    vy,

    val_ids,

    names,

    output

):

    directory = Path(output) / trial_id

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    model = create_model(
        name,
        params
    )

    started = perf_counter()

    model.fit(x, y)

    fit_seconds = (
        perf_counter() - started
    )

    if name == "XGBoost":

        device = json.loads(

            model.get_booster()
            .save_config()

        )["learner"]["generic_param"]["device"]

        if params["device"] == "cuda":

            if not device.startswith("cuda"):

                raise RuntimeError(
                    "XGBoost không chạy CUDA."
                )

    else:

        device = "cpu"

    best, values, curve = choose_tree_count(

        name,

        model,

        v,

        vy

    )

    selected_params = dict(params)

    selected_params["n_estimators"] = int(
        best["trees"]
    )

    # Giữ nguyên mô hình đã Fit.
    # Khi dự đoán chỉ dùng số cây đã chọn.

    train_values, _ = predict_tuned(

        model,

        x,

        trees=best["trees"]

    )

    train_ap = float(

        average_precision_score(
            y,
            train_values
        )

    )

    result = dict(

        trial=trial_id,

        model=name,

        configuration=config,

        device=device,

        features=len(names),

        labels_used=int(y.sum()),

        fit_s=fit_seconds,

        train_ap=train_ap,

        ap_gap=train_ap - best["ap"],

        params=json.dumps(
            selected_params
        ),

        original_params=json.dumps(
            params
        ),

        **best

    )

    joblib.dump(

        model,

        directory / "model.joblib",

        compress=1

    )

    pd.DataFrame([result]).to_csv(

        directory / "result.csv",

        index=False

    )

    pd.DataFrame(curve).to_csv(

        directory / "tree_curve.csv",

        index=False

    )

    pd.DataFrame({

        "Id": val_ids,

        "Response": vy,

        "score": values

    }).to_parquet(

        directory /
        "validation_scores.parquet",

        index=False

    )

    pd.DataFrame(

        assess(vy, values)

    ).to_csv(

        directory / "budgets.csv",

        index=False

    )

    write_json(

        directory / "selected_params.json",

        selected_params

    )

    write_json(

        directory / "result.json",

        json_safe(result)

    )

    (directory / "COMPLETE").write_text(

        "PASS",

        encoding="utf-8"

    )

    print(

        f"BEST {trial_id}: "

        f"TP@1%={best['hits']} | "

        f"Trees={best['trees']} | "

        f"AP={best['ap']:.6f}",

        flush=True

    )

    del model, train_values

    gc.collect()

    return result


# ============================================================
# 7.7. XẾP HẠNG TUNING
# ============================================================

def export_tuning_results(output):

    output = Path(output)

    results = []

    for directory in sorted(output.iterdir()):

        if not directory.is_dir():

            continue

        if not (
            directory / "COMPLETE"
        ).exists():

            continue

        result = read_json(

            directory / "result.json"

        )

        results.append(result)

    if not results:

        return None

    ranking = pd.DataFrame(

        results

    ).sort_values(

        ["hits", "ap", "fit_s", "trial"],

        ascending=[
            False, False, True, True
        ]

    ).reset_index(drop=True)

    ranking.insert(

        0,

        "rank",

        np.arange(
            1,
            len(ranking) + 1
        )

    )

    ranking.to_csv(

        output / "ranking.csv",

        index=False

    )

    ranking.groupby(

        "model",

        sort=False

    ).head(1).to_csv(

        output / "best_per_model.csv",

        index=False

    )

    ranking.groupby(

        ["model", "configuration"],

        sort=False

    ).head(1).to_csv(

        output / "best_per_configuration.csv",

        index=False

    )

    return ranking


# ============================================================
# 7.8. CHẠY TOÀN BỘ TUNING
# ============================================================

def run_tuning(

    feature_dir,

    screening_dir,

    output,

    use_cuda=True,

    n_trials=8

):

    started = perf_counter()

    feature_dir = Path(feature_dir)

    screening_dir = Path(screening_dir)

    output = Path(output)

    if n_trials < 1:

        raise ValueError(
            "n_trials phải lớn hơn 0."
        )

    screening = read_json(

        screening_dir /
        "screening_summary.json"

    )

    if screening["status"] != "PASS":

        raise ValueError(
            "Screening chưa hoàn thành."
        )

    summary = read_json(

        feature_dir /
        "multi_feature_summary.json"

    )

    if summary["status"] != "PASS":

        raise ValueError(
            "Feature sets chưa nghiệm thu."
        )

    print(
        "Đang kiểm tra SHA-256 dữ liệu...",
        flush=True
    )

    fingerprint = feature_fingerprint(
        feature_dir
    )

    cuda = bool(
        use_cuda and check_cuda()
    )

    if use_cuda and not cuda:

        raise RuntimeError(
            "CUDA không khả dụng. "
            "Dùng --cpu nếu muốn chạy CPU."
        )

    initialize_run(

        output,

        dict(

            version="2.2",

            source_fingerprint=fingerprint,

            feature_dir=str(
                feature_dir.resolve()
            ),

            screening_digest=sha256_file(

                screening_dir /
                "ranking.csv"

            ),

            seed=SEED,

            cuda=cuda,

            n_trials=n_trials,

            targets=TUNING_TARGETS,

            tree_steps=TREE_STEPS

        )

    )

    expected = sum(

        len(configs) * n_trials

        for configs in TUNING_TARGETS.values()

    )

    completed = 0

    failures = []

    print("=" * 65)

    print("DM26-12 - MODEL TUNING V2.2")

    print("Expected trials:", expected)

    print("CUDA:", cuda)

    print("=" * 65)

    with threadpool_limits(
        limits=CPU_THREADS
    ):

        for name, configs in (
            TUNING_TARGETS.items()
        ):

            for config in configs:

                x, v, y, vy, val_ids, names = (

                    load_feature_set(

                        feature_dir,

                        config

                    )

                )

                candidates = tuning_candidates(

                    name,

                    y,

                    cuda,

                    n_trials

                )

                for index, params in enumerate(

                    candidates,

                    start=1

                ):

                    trial_id = (

                        f"{name}_{config}_"

                        f"T{index:03d}"

                    )

                    directory = (
                        output / trial_id
                    )

                    if (

                        directory /
                        "COMPLETE"

                    ).exists():

                        completed += 1

                        print(

                            "SKIP:", trial_id

                        )

                        continue

                    if directory.exists():

                        shutil.rmtree(directory)

                    print(

                        "\nTRIAL:", trial_id,

                        flush=True

                    )

                    try:

                        tuning_trial(

                            name,

                            config,

                            trial_id,

                            params,

                            x,

                            v,

                            y,

                            vy,

                            val_ids,

                            names,

                            output

                        )

                        completed += 1

                        export_tuning_results(
                            output
                        )

                    except Exception as error:

                        failures.append({

                            "trial": trial_id,

                            "error": repr(error)

                        })

                        print(

                            "FAIL:",

                            trial_id,

                            error

                        )

                    finally:

                        gc.collect()

                    print(

                        f"Progress: "

                        f"{completed}/{expected}",

                        flush=True

                    )

                del x, v, y, vy

                del val_ids, names

                gc.collect()

    ranking = export_tuning_results(
        output
    )

    pd.DataFrame(

        failures,

        columns=["trial", "error"]

    ).to_csv(

        output / "failures.csv",

        index=False

    )

    if ranking is not None:

        baseline = pd.read_csv(

            screening_dir / "ranking.csv"

        )

        comparison = ranking.groupby(

            ["model", "configuration"],

            sort=False

        ).head(1).merge(

            baseline[[

                "model",

                "configuration",

                "hits",

                "ap"

            ]],

            on=[

                "model",

                "configuration"

            ],

            suffixes=(

                "_tuned",

                "_screening"

            )

        )

        comparison["delta_hits"] = (

            comparison["hits_tuned"] -

            comparison["hits_screening"]

        )

        comparison["delta_ap"] = (

            comparison["ap_tuned"] -

            comparison["ap_screening"]

        )

        comparison.to_csv(

            output /

            "before_after_tuning.csv",

            index=False

        )

        print(

            ranking[[

                "rank",

                "model",

                "configuration",

                "trees",

                "hits",

                "precision",

                "recall",

                "ap",

                "pr_auc",

                "mcc",

                "fit_s"

            ]].head(20).to_string(

                index=False

            )

        )

    report = dict(

        pipeline_version="2.2",

        expected_trials=expected,

        completed_trials=completed,

        failed_trials=len(failures),

        cuda_enabled=cuda,

        test_used=False,

        model_locked=False,

        elapsed_seconds=(

            perf_counter() - started

        ),

        status=(

            "PASS"

            if completed == expected

            and not failures

            else "PARTIAL"

        )

    )

    write_json(

        output / "tuning_summary.json",

        report

    )

    print(

        json.dumps(
            report,
            indent=2
        )

    )

    return report


# ============================================================
# 8. LABEL BUDGET V2.2
# ============================================================

def run_label_budget(

    feature_dir,

    tuning_dir,

    output,

    seed=42

):

    feature_dir = Path(feature_dir)

    tuning_dir = Path(tuning_dir)

    output = Path(output)

    summary = read_json(

        tuning_dir /
        "tuning_summary.json"

    )

    if summary["status"] != "PASS":

        raise ValueError(
            "Tuning chưa hoàn thành."
        )

    fingerprint = feature_fingerprint(
        feature_dir
    )

    tuning_config = read_json(

        tuning_dir / "run_config.json"

    )

    if fingerprint != tuning_config[
        "source_fingerprint"
    ]:

        raise ValueError(
            "Dữ liệu đã thay đổi."
        )

    best_models = pd.read_csv(

        tuning_dir /
        "best_per_model.csv"

    )

    initialize_run(

        output,

        dict(

            version="2.2",

            source_fingerprint=fingerprint,

            tuning_digest=sha256_file(

                tuning_dir /
                "best_per_model.csv"

            ),

            seed=seed,

            levels=LEVELS

        )

    )

    reports = []

    with threadpool_limits(
        limits=CPU_THREADS
    ):

        for record in best_models.to_dict(
            orient="records"
        ):

            name = record["model"]

            config = record["configuration"]

            params = json.loads(
                record["params"]
            )

            x, v, y, vy, val_ids, names = (

                load_feature_set(

                    feature_dir,

                    config

                )

            )

            for level in LEVELS:

                trial = (

                    f"{name}_{config}_"

                    f"L{level}"

                )

                directory = output / trial

                if (

                    directory / "COMPLETE"

                ).exists():

                    reports.append(

                        read_json(

                            directory /
                            "result.json"

                        )

                    )

                    print("SKIP:", trial)

                    continue

                directory.mkdir(

                    parents=True,

                    exist_ok=True

                )

                rows, count = label_rows(

                    y,

                    level,

                    seed

                )

                local_params = dict(params)

                # Giữ nguyên trọng số đã chọn
                # để kiểm tra tác động của
                # ngân sách nhãn.

                model = create_model(

                    name,

                    local_params

                )

                started = perf_counter()

                if level == 100:

                    model.fit(x, y)

                else:

                    model.fit(

                        x[rows],

                        y[rows]

                    )

                fit_s = (

                    perf_counter() - started

                )

                values, infer_s = predict_tuned(

                    model,

                    v

                )

                metrics = main_budget(

                    vy,

                    values

                )

                report = dict(

                    trial=trial,

                    model=name,

                    configuration=config,

                    label_percent=level,

                    labels_used=count,

                    train_rows=len(rows),

                    seed=seed,

                    fit_s=fit_s,

                    infer_s=infer_s,

                    params=json.dumps(

                        local_params

                    ),

                    **metrics

                )

                joblib.dump(

                    model,

                    directory / "model.joblib",

                    compress=1

                )

                pd.DataFrame({

                    "Id": val_ids,

                    "Response": vy,

                    "score": values

                }).to_parquet(

                    directory /
                    "validation_scores.parquet",

                    index=False

                )

                pd.DataFrame(

                    assess(vy, values)

                ).to_csv(

                    directory / "budgets.csv",

                    index=False

                )

                write_json(

                    directory / "result.json",

                    json_safe(report)

                )

                (directory / "COMPLETE").write_text(

                    "PASS",

                    encoding="utf-8"

                )

                reports.append(report)

                print(

                    f"{trial}: "

                    f"Labels={count:,} | "

                    f"TP@1%={report['hits']} | "

                    f"AP={report['ap']:.6f}",

                    flush=True

                )

                pd.DataFrame(reports).to_csv(

                    output / "label_budget.csv",

                    index=False

                )

                del model, values, rows

                gc.collect()

            del x, v, y, vy

            del val_ids, names

            gc.collect()

    result = pd.DataFrame(reports)

    result.to_csv(

        output / "label_budget.csv",

        index=False

    )

    write_json(

        output / "label_budget_summary.json",

        dict(

            expected_trials=12,

            completed_trials=len(reports),

            test_used=False,

            status=(

                "PASS"

                if len(reports) == 12

                else "PARTIAL"

            )

        )

    )

    print(

        result[[

            "model",

            "configuration",

            "label_percent",

            "labels_used",

            "hits",

            "precision",

            "recall",

            "ap",

            "mcc"

        ]].to_string(index=False)

    )

    return result


# ============================================================
# 9. KHÓA MÔ HÌNH
# ============================================================

def lock_models(

    feature_dir,

    screening_dir,

    tuning_dir,

    output

):

    feature_dir = Path(feature_dir)

    screening_dir = Path(screening_dir)

    tuning_dir = Path(tuning_dir)

    output = Path(output)

    if output.exists():

        raise FileExistsError(

            "Model lock đã tồn tại. "

            "Không được ghi đè."

        )

    summary = read_json(

        tuning_dir / "tuning_summary.json"

    )

    if summary["status"] != "PASS":

        raise ValueError(
            "Tuning chưa hoàn thành."
        )

    fingerprint = feature_fingerprint(
        feature_dir
    )

    if fingerprint != read_json(

        tuning_dir / "run_config.json"

    )["source_fingerprint"]:

        raise ValueError(
            "Feature sets đã thay đổi."
        )

    tuned = pd.read_csv(

        tuning_dir / "ranking.csv"

    )

    baseline = pd.read_csv(

        screening_dir / "ranking.csv"

    )

    candidates = []

    for record in tuned.to_dict(
        orient="records"
    ):

        candidates.append({

            "model": record["model"],

            "configuration":
                record["configuration"],

            "trial": record["trial"],

            "source": "tuning",

            "trees": int(record["trees"]),

            "hits": int(record["hits"]),

            "ap": float(record["ap"]),

            "fit_s": float(record["fit_s"]),

            "labels_used":
                int(record["labels_used"]),

            "model_path": str(

                tuning_dir /

                record["trial"] /

                "model.joblib"

            )

        })

    for record in baseline.to_dict(
        orient="records"
    ):

        candidates.append({

            "model": record["model"],

            "configuration":
                record["configuration"],

            "trial": record["trial"],

            "source": "screening",

            "trees": None,

            "hits": int(record["hits"]),

            "ap": float(record["ap"]),

            "fit_s": float(record["fit_s"]),

            "labels_used":
                int(record["labels_used"]),

            "model_path": str(

                screening_dir /

                record["trial"] /

                "model.joblib"

            )

        })

    selected = {}

    for name in (

        "IF",

        "LOF",

        "RF",

        "LightGBM",

        "XGBoost"

    ):

        available = [

            row for row in candidates

            if row["model"] == name

        ]

        if not available:

            raise ValueError(
                f"Thiếu mô hình {name}"
            )

        selected[name] = max(

            available,

            key=selection_key

        )

    champion = max(

        selected.values(),

        key=selection_key

    )

    output.mkdir(
        parents=True
    )

    for name, record in selected.items():

        source = Path(
            record["model_path"]
        )

        destination = (
            output / f"{name}.joblib"
        )

        shutil.copy2(

            source,

            destination

        )

        record["model_path"] = (
            destination.name
        )

        record["sha256"] = sha256_file(

            destination

        )

        record["features_sha256"] = (

            sha256_file(

                feature_dir /

                record["configuration"] /

                "features.csv"

            )

        )

    processor_path = (

        feature_dir /
        "multi_processor.joblib"

    )

    shutil.copy2(

        processor_path,

        output / "multi_processor.joblib"

    )

    lock = dict(

        version="2.2",

        selection_metric="TP@1%",

        tie_breaker="AP then fit time",

        source_fingerprint=fingerprint,

        processor_sha256=sha256_file(

            output / "multi_processor.joblib"

        ),

        champion=champion["model"],

        selected=selected,

        test_used=False,

        status="LOCKED"

    )

    write_json(

        output / "lock.json",

        lock

    )

    print(

        "CHAMPION:",

        champion["model"],

        champion["configuration"],

        champion["hits"]

    )

    print(

        "PASS: Đã khóa 5 mô hình."

    )

    return lock


# ============================================================
# 10. FINAL TEST EVALUATION V2.2
# ============================================================

def run_final_v2(

    data,

    feature_dir,

    lock_dir,

    output

):

    from src.study_data import frames

    # Hỗ trợ đọc Joblib cũ đã được lưu
    # khi study_data chạy bằng python -m.

    from src.study_data import (

        MedianRoute,

        MultiFeatureProcessor

    )

    import __main__

    __main__.MedianRoute = MedianRoute

    __main__.MultiFeatureProcessor = (
        MultiFeatureProcessor
    )

    data = Path(data)

    feature_dir = Path(feature_dir)

    lock_dir = Path(lock_dir)

    output = Path(output)

    if output.exists():

        raise FileExistsError(

            "Kết quả Test đã tồn tại. "

            "Không được ghi đè."

        )

    lock = read_json(

        lock_dir / "lock.json"

    )

    if lock["status"] != "LOCKED":

        raise ValueError(
            "Mô hình chưa khóa."
        )

    if feature_fingerprint(

        feature_dir

    ) != lock["source_fingerprint"]:

        raise ValueError(
            "Feature sets đã thay đổi."
        )

    processor_path = (

        lock_dir /
        "multi_processor.joblib"

    )

    if sha256_file(

        processor_path

    ) != lock["processor_sha256"]:

        raise ValueError(
            "Processor đã thay đổi."
        )

    processor = joblib.load(
        processor_path
    )

    models = {}

    names_by_config = {}

    for name, record in (

        lock["selected"].items()

    ):

        model_path = (

            lock_dir /
            record["model_path"]

        )

        if sha256_file(

            model_path

        ) != record["sha256"]:

            raise ValueError(

                f"{name}: Model thay đổi."

            )

        config = record["configuration"]

        feature_path = (

            feature_dir /

            config /

            "features.csv"

        )

        if sha256_file(

            feature_path

        ) != record["features_sha256"]:

            raise ValueError(

                f"{config}: Schema thay đổi."

            )

        names_by_config[config] = (

            pd.read_csv(
                feature_path
            )["feature"].tolist()

        )

        models[name] = joblib.load(

            model_path

        )

    output.mkdir(
        parents=True
    )

    predictions = {

        name: []

        for name in models

    }

    inference_times = {

        name: 0.0

        for name in models

    }

    ids = []

    labels = []

    offset = 0

    with threadpool_limits(

        limits=CPU_THREADS

    ):

        for block in frames(

            data,

            "test"

        ):

            configurations = (

                processor.transform_all(
                    block
                )

            )

            ids.append(

                block["Id"].to_numpy()

            )

            labels.append(

                block["Response"].to_numpy()

            )

            for name, model in models.items():

                record = lock["selected"][name]

                config = record["configuration"]

                matrix, names = (

                    configurations[config]

                )

                if names != names_by_config[config]:

                    raise ValueError(

                        f"{config}: Sai schema."

                    )

                values, seconds = predict_tuned(

                    model,

                    matrix,

                    trees=record["trees"]

                )

                predictions[name].append(

                    values

                )

                inference_times[name] += seconds

            offset += len(block)

            print(

                f"Test: {offset:,} sản phẩm",

                flush=True

            )

    scores = pd.DataFrame({

        "Id": np.concatenate(ids),

        "Response": np.concatenate(labels)

    })

    expected = metadata(
        data,
        "test"
    )

    if not np.array_equal(

        scores["Id"].to_numpy(),

        expected["Id"].to_numpy()

    ):

        raise ValueError(
            "Sai thứ tự Test Id."
        )

    if not np.array_equal(

        scores["Response"].to_numpy(),

        expected["Response"].to_numpy()

    ):

        raise ValueError(
            "Sai thứ tự Test labels."
        )

    for name in models:

        scores[name] = np.concatenate(

            predictions[name]

        )

    scores["Random"], random_seconds = (

        random_ranking(len(scores))

    )

    inference_times["Random"] = (
        random_seconds
    )

    reports = []

    for name in ["Random", *models]:

        info = lock["selected"].get(

            name,

            {}

        )

        for row in assess(

            scores["Response"],

            scores[name]

        ):

            reports.append(

                dict(

                    model=name,

                    configuration=info.get(

                        "configuration",

                        "None"

                    ),

                    labels_used=info.get(

                        "labels_used",

                        0

                    ),

                    fit_s=info.get(

                        "fit_s",

                        0

                    ),

                    infer_s=inference_times[name],

                    **row

                )

            )

    result = pd.DataFrame(reports)

    result.to_csv(

        output / "budgets.csv",

        index=False

    )

    scores.to_parquet(

        output / "scores.parquet",

        index=False

    )

    write_json(

        output / "final_summary.json",

        dict(

            version="2.2",

            champion=lock["champion"],

            rows=len(scores),

            defects=int(

                scores["Response"].sum()

            ),

            models=list(models),

            test_used=True,

            model_refitted=False,

            status="PASS"

        )

    )

    print(

        result[

            result["budget"] == 1.0

        ].sort_values(

            "hits",

            ascending=False

        ).to_string(index=False)

    )

    return result


# ============================================================
# 11. COMMAND LINE INTERFACE V2.2
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(

            "DM26-12 Model Pipeline V2.2"

        )

    )

    parser.add_argument(

        "--mode",

        choices=[

            "screening",

            "tuning",

            "label-budget",

            "lock",

            "final"

        ],

        default="screening"

    )

    parser.add_argument(

        "--features",

        type=Path,

        default=DEFAULT_FEATURE_DIR

    )

    parser.add_argument(

        "--screening-dir",

        type=Path,

        default=DEFAULT_MODEL_DIR

    )

    parser.add_argument(

        "--tuning-dir",

        type=Path,

        default=DEFAULT_TUNING_DIR

    )

    parser.add_argument(

        "--lock-dir",

        type=Path,

        default=DEFAULT_LOCK_DIR

    )

    parser.add_argument(

        "--data",

        type=Path,

        default=DEFAULT_V2_DATA

    )

    parser.add_argument(

        "--output",

        type=Path,

        default=None

    )

    parser.add_argument(

        "--trials",

        type=int,

        default=8

    )

    parser.add_argument(

        "--cpu",

        action="store_true"

    )

    args = parser.parse_args()

    if args.mode == "screening":

        run_screening(

            args.features,

            args.output or DEFAULT_MODEL_DIR,

            use_cuda=not args.cpu

        )

    elif args.mode == "tuning":

        run_tuning(

            args.features,

            args.screening_dir,

            args.output or DEFAULT_TUNING_DIR,

            use_cuda=not args.cpu,

            n_trials=args.trials

        )

    elif args.mode == "label-budget":

        run_label_budget(

            args.features,

            args.tuning_dir,

            args.output or DEFAULT_LABEL_DIR

        )

    elif args.mode == "lock":

        lock_models(

            args.features,

            args.screening_dir,

            args.tuning_dir,

            args.output or DEFAULT_LOCK_DIR

        )

    elif args.mode == "final":

        run_final_v2(

            args.data,

            args.features,

            args.lock_dir,

            args.output or DEFAULT_FINAL_DIR

        )


# ============================================================
# V2.4 - MODEL LOCK AND FINAL AUDIT
# ============================================================

from pathlib import Path

_original_lock_models = lock_models
_original_run_final = run_final_v2

LABEL_DIR_V24 = Path("results/study_v2/label_budget")
MINING_DIR_V24 = Path("results/study_v2/mining")
DATA_DIR_V24 = Path("data/processed/week1_v2")


# ============================================================
# 1. KIỂM TOÁN PROCESSOR
# ============================================================

def audit_processor_v24(data, feature_dir):

    from src.study_data import frames

    data = Path(data)
    feature_dir = Path(feature_dir)

    processor = joblib.load(
        feature_dir / "multi_processor.joblib"
    )

    configs = ["F1", "F2", "F3", "F4", "F5", "F6"]

    reports = []

    for split in ("train", "validation"):

        matrices = {}
        schemas = {}

        for config in configs:

            folder = feature_dir / config

            matrices[config] = np.load(
                folder / f"{split}.npy",
                mmap_mode="r"
            )

            schemas[config] = pd.read_csv(
                folder / "features.csv"
            ).feature.tolist()

        ids = np.load(
            feature_dir / "F1" / f"{split}_ids.npy"
        )

        labels = np.load(
            feature_dir / "F1" / f"{split}_labels.npy"
        )

        offset = 0

        for block in frames(data, split):

            end = offset + len(block)

            if not np.array_equal(
                block.Id.to_numpy(),
                ids[offset:end]
            ):
                raise RuntimeError("Id mismatch.")

            if not np.array_equal(
                block.Response.to_numpy(),
                labels[offset:end]
            ):
                raise RuntimeError("Label mismatch.")

            transformed = processor.transform_all(block)

            for config in configs:

                matrix, names = transformed[config]

                expected = matrices[config][offset:end]

                if list(names) != schemas[config]:
                    raise RuntimeError(
                        f"{config}: Schema mismatch."
                    )

                if matrix.dtype != expected.dtype:
                    raise RuntimeError(
                        f"{config}: Dtype mismatch."
                    )

                if not np.array_equal(
                    matrix,
                    expected,
                    equal_nan=True
                ):
                    raise RuntimeError(
                        f"{split}/{config}: "
                        f"Matrix mismatch at {offset}."
                    )

            offset = end

            print(
                f"Processor audit: {split} "
                f"{offset:,}/{len(ids):,}",
                flush=True
            )

        if offset != len(ids):
            raise RuntimeError("Row count mismatch.")

        for config in configs:

            reports.append({
                "split": split,
                "configuration": config,
                "rows": offset,
                "features": len(schemas[config]),
                "mismatched_values": 0,
                "status": "PASS"
            })

        del matrices
        gc.collect()

    return pd.DataFrame(reports)


# ============================================================
# 2. KIỂM TOÁN MANIFEST VÀ DATA SPLIT
# ============================================================

def audit_manifest_v24(data):

    data = Path(data)

    manifest = pd.read_parquet(
        data / "assignments.parquet"
    )

    required = {
        "Id", "Response", "fingerprint", "assignment"
    }

    if not required.issubset(manifest.columns):
        raise RuntimeError("Manifest thiếu cột.")

    if manifest.Id.duplicated().any():
        raise RuntimeError("Manifest trùng Id.")

    if manifest[list(required)].isna().any().any():
        raise RuntimeError("Manifest chứa giá trị thiếu.")

    if not manifest.assignment.isin([0, 1, 2, 3]).all():
        raise RuntimeError("Assignment không hợp lệ.")

    if not manifest.Response.isin([0, 1]).all():
        raise RuntimeError("Response không hợp lệ.")

    train_full = manifest[
        manifest.assignment.isin([0, 3])
    ]

    validation = manifest[
        manifest.assignment == 1
    ]

    test = manifest[
        manifest.assignment == 2
    ]

    groups = {
        "train": set(train_full.fingerprint),
        "validation": set(validation.fingerprint),
        "test": set(test.fingerprint)
    }

    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]:

        overlap = len(groups[a] & groups[b])

        if overlap:
            raise RuntimeError(
                f"Fingerprint overlap {a}/{b}: {overlap}"
            )

    expected = {
        "train": (74739, 4127, 0),
        "validation": (236749, 1376, 1),
        "test": (236750, 1376, 2)
    }

    records = []

    for split, (rows, defects, code) in expected.items():

        part = manifest[
            manifest.assignment == code
        ]

        actual = metadata(data, split)

        if len(part) != rows or len(actual) != rows:
            raise RuntimeError(
                f"{split}: Sai số lượng sản phẩm."
            )

        if int(part.Response.sum()) != defects:
            raise RuntimeError(
                f"{split}: Sai số lượng nhãn lỗi."
            )

        left = part[
            ["Id", "Response"]
        ].sort_values("Id").reset_index(drop=True)

        right = actual[
            ["Id", "Response"]
        ].sort_values("Id").reset_index(drop=True)

        if not np.array_equal(
            left.to_numpy(),
            right.to_numpy()
        ):
            raise RuntimeError(
                f"{split}: Manifest mismatch."
            )

        records.append({
            "split": split,
            "rows": rows,
            "defects": defects,
            "status": "PASS"
        })

    return pd.DataFrame(records)


# ============================================================
# 3. KIỂM CHỨNG ĐIỂM VALIDATION
# ============================================================

def audit_validation_v24(
    feature_dir, model_path, score_path, record
):

    feature_dir = Path(feature_dir)

    config = record["configuration"]

    folder = feature_dir / config

    x = np.load(
        folder / "validation.npy",
        mmap_mode="r"
    )

    y = np.load(
        folder / "validation_labels.npy"
    )

    ids = np.load(
        folder / "validation_ids.npy"
    )

    saved = pd.read_parquet(score_path)

    if not np.array_equal(
        saved.Id.to_numpy(), ids
    ):
        raise RuntimeError("Validation Id mismatch.")

    if not np.array_equal(
        saved.Response.to_numpy(), y
    ):
        raise RuntimeError("Validation label mismatch.")

    model = joblib.load(model_path)

    scores, seconds = predict_tuned(
        model,
        x,
        trees=record["trees"]
    )

    if not np.isfinite(scores).all():
        raise RuntimeError("Invalid scores.")

    expected_scores = saved.score.to_numpy()

    max_difference = float(
        np.max(np.abs(scores - expected_scores))
    )

    if not np.allclose(
        scores,
        expected_scores,
        rtol=1e-5,
        atol=1e-6
    ):
        raise RuntimeError(
            f"Score mismatch: {max_difference}"
        )

    result = next(
        row for row in assess(y, scores)
        if row["budget"] == 1.0
    )

    if int(result["hits"]) != int(record["hits"]):
        raise RuntimeError("Validation TP mismatch.")

    if not np.isclose(
        result["ap"],
        record["ap"],
        rtol=1e-5,
        atol=1e-6
    ):
        raise RuntimeError("Validation AP mismatch.")

    report = {
        "configuration": config,
        "hits": int(result["hits"]),
        "ap": float(result["ap"]),
        "max_score_difference": max_difference,
        "inference_seconds": seconds,
        "status": "PASS"
    }

    del model, x
    gc.collect()

    return report


# ============================================================
# 4. MODEL LOCK V2.4
# ============================================================

def lock_models(
    feature_dir,
    screening_dir,
    tuning_dir,
    output
):

    feature_dir = Path(feature_dir)
    screening_dir = Path(screening_dir)
    tuning_dir = Path(tuning_dir)
    output = Path(output)

    data = DATA_DIR_V24
    label_dir = LABEL_DIR_V24

    if output.exists():
        raise FileExistsError(output)

    staging = output.with_name(
        output.name + "_staging"
    )

    if staging.exists():
        raise FileExistsError(staging)

    checks = [
        screening_dir / "screening_summary.json",
        tuning_dir / "tuning_summary.json",
        label_dir / "label_budget_summary.json",
        MINING_DIR_V24 / "mining_summary.json"
    ]

    for path in checks:

        summary = read_json(path)

        if summary.get("status") != "PASS":
            raise RuntimeError(
                f"Stage chưa PASS: {path}"
            )

        if summary.get("test_used", False):
            raise RuntimeError(
                f"Test đã sử dụng: {path}"
            )

    print("\n[1/5] AUDIT PROCESSOR")

    processor_audit = audit_processor_v24(
        data, feature_dir
    )

    print("\n[2/5] AUDIT DATA MANIFEST")

    manifest_audit = audit_manifest_v24(data)

    print("\n[3/5] LOCK FULL-LABEL MODELS")

    lock = _original_lock_models(
        feature_dir,
        screening_dir,
        tuning_dir,
        staging
    )

    print("\n[4/5] ADD LOW-LABEL MODELS")

    budget = pd.read_csv(
        label_dir / "label_budget.csv"
    )

    extra = [
        ("LightGBM_L10", "LightGBM", 10),
        ("XGBoost_L50", "XGBoost", 50)
    ]

    for alias, model_name, percent in extra:

        selected = budget[
            (budget.model == model_name)
            & (budget.label_percent == percent)
        ]

        if len(selected) != 1:
            raise RuntimeError(
                f"Invalid label budget: {alias}"
            )

        row = selected.iloc[0]

        config = str(row.configuration)

        trial = f"{model_name}_{config}_L{percent}"

        folder = label_dir / trial

        source = folder / "model.joblib"

        if not source.is_file():
            raise FileNotFoundError(source)

        model = joblib.load(source)

        trees = int(model.get_params()["n_estimators"])

        del model

        destination = staging / f"{alias}.joblib"

        shutil.copy2(source, destination)

        lock["selected"][alias] = {
            "model": model_name,
            "configuration": config,
            "trial": trial,
            "source": "label_budget",
            "label_percent": percent,
            "trees": trees,
            "hits": int(row.hits),
            "ap": float(row.ap),
            "fit_s": float(row.fit_s),
            "labels_used": int(row.labels_used),
            "model_path": destination.name,
            "sha256": sha256_file(destination),
            "features_sha256": sha256_file(
                feature_dir / config / "features.csv"
            )
        }

    print("\n[5/5] REPRODUCE VALIDATION SCORES")

    source_dirs = {
        "screening": screening_dir,
        "tuning": tuning_dir,
        "label_budget": label_dir
    }

    reports = []

    for name, record in lock["selected"].items():

        source = source_dirs[record["source"]]

        score_path = (
            source
            / record["trial"]
            / "validation_scores.parquet"
        )

        report = audit_validation_v24(
            feature_dir,
            staging / record["model_path"],
            score_path,
            record
        )

        report["model"] = name

        reports.append(report)

        print(
            f"{name}: PASS | "
            f"TP={report['hits']} | "
            f"AP={report['ap']:.6f}"
        )

    processor_audit.to_csv(
        staging / "processor_audit.csv",
        index=False
    )

    manifest_audit.to_csv(
        staging / "manifest_audit.csv",
        index=False
    )

    pd.DataFrame(reports).to_csv(
        staging / "validation_audit.csv",
        index=False
    )

    lock.update({
        "version": "2.4",
        "locked_models": len(lock["selected"]),
        "processor_audit": "PASS",
        "manifest_audit": "PASS",
        "validation_audit": "PASS",
        "data_sha256": {
            filename: sha256_file(data / filename)
            for filename in [
                "train.parquet",
                "validation.parquet",
                "test.parquet",
                "assignments.parquet"
            ]
        },
        "test_used": False,
        "status": "LOCKED"
    })

    if len(lock["selected"]) != 7:
        raise RuntimeError("Chưa đủ 7 cấu hình.")

    if lock["champion"] != "XGBoost":
        raise RuntimeError("Champion không khớp.")

    write_json(
        staging / "lock.json",
        lock
    )

    staging.rename(output)

    print("\nMODEL LOCK V2.4: PASS")
    print("Locked models: 7")
    print("Champion: XGBoost")
    print("Test evaluated: False")

    return lock


# ============================================================
# 5. FINAL TEST V2.4
# ============================================================

def run_final_v2(
    data,
    feature_dir,
    lock_dir,
    output
):

    data = Path(data)
    lock_dir = Path(lock_dir)
    output = Path(output)

    lock = read_json(
        lock_dir / "lock.json"
    )

    if lock.get("version") != "2.4":
        raise RuntimeError("Yêu cầu Model Lock V2.4.")

    if lock.get("status") != "LOCKED":
        raise RuntimeError("Model chưa khóa.")

    for name in [
        "processor_audit",
        "manifest_audit",
        "validation_audit"
    ]:

        if lock.get(name) != "PASS":
            raise RuntimeError(
                f"Audit chưa PASS: {name}"
            )

    if len(lock["selected"]) != 7:
        raise RuntimeError("Sai số lượng mô hình.")

    for filename, digest in lock["data_sha256"].items():

        actual = sha256_file(data / filename)

        if actual != digest:
            raise RuntimeError(
                f"Dataset thay đổi: {filename}"
            )

    if output.exists():
        raise FileExistsError(output)

    print("FINAL TEST V2.4")
    print("Dataset integrity: PASS")
    print("Model refitting: FALSE")
    print("Champion:", lock["champion"])

    result = _original_run_final(
        data,
        feature_dir,
        lock_dir,
        output
    )

    summary_path = output / "final_summary.json"

    summary = read_json(summary_path)

    summary.update({
        "version": "2.4",
        "locked_models": 7,
        "random_baseline": True,
        "dataset_integrity": "PASS",
        "champion_selected_on": "validation",
        "model_refitted": False
    })

    write_json(summary_path, summary)

    return result

if __name__ == "__main__":

    main()
