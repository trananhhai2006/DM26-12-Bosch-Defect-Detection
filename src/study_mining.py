"""Thống kê Train, khai phá Apriori giới hạn ba trạm và đối chiếu hồ sơ Test."""
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from src.study_data import frames,metadata


def describe(data,processor,work):
    sensors = processor.route.sensors
    records = []
    for start in range(0,len(sensors),32):
        group = sensors[start:start+32]
        block = pd.concat(frames(data,"train",group),ignore_index=True)
        summary = block.describe().T
        iqr = summary["75%"]-summary["25%"]
        summary["outside_iqr"] = ((block.lt(summary["25%"]-1.5*iqr)) | (block.gt(summary["75%"]+1.5*iqr))).sum()
        summary["missing"] = 1-summary["count"]/len(block)
        records.append(summary)
    stats = pd.concat(records).rename_axis("feature")
    stats.to_csv(work/"descriptive.csv")
    cols = stats[stats["std"]>0].nsmallest(8,"missing").index.tolist()
    narrow = pd.concat(frames(data,"train",cols),ignore_index=True)
    narrow.corr(min_periods=30).to_csv(work/"correlation.csv")
    narrow.notna().astype("int32").T.dot(narrow.notna().astype("int32")).to_csv(work/"coobserved.csv")
    return stats


def bitset(mask):
    return int.from_bytes(np.packbits(mask,bitorder="little").tobytes(),"little")


def associations(flags,y,names):
    bits = [bitset(col) for col in flags.T]
    defect = bitset(y==1)
    n = len(y)
    rate = y.mean()
    minimum = max(10,int(np.ceil(.001*n)))
    frequent = {(): (1<<n)-1}
    rules = {}
    for size in range(1,4):
        level = {}
        for key in combinations(range(len(bits)),size):
            if any(sub not in frequent for sub in combinations(key,size-1)):
                continue
            match = frequent[key[:-1]] & bits[key[-1]]
            failures = (match & defect).bit_count()
            if failures < minimum:
                continue
            level[key] = match
            count = match.bit_count()
            conf = failures/count
            rules[key] = dict(stations=" + ".join(names[i] for i in key),antecedent=count,hits=failures,
                              support=failures/n,confidence=conf,lift=conf/rate,leverage=failures/n-count/n*rate)
        frequent = level
    chosen = []
    for key,r in rules.items():
        simpler = [rules[sub]["confidence"] for k in range(1,len(key)) for sub in combinations(key,k)]
        if r["antecedent"]>=100 and r["lift"]>1 and r["confidence"]>max([rate,*simpler])+.002:
            chosen.append((key,r))
    chosen.sort(key=lambda pair:(-pair[1]["lift"],-pair[1]["hits"],pair[0]))
    counts = [dict(min_support=s,frequent=sum(r["support"]>=s for r in rules.values()),
                   filtered=sum(r["support"]>=s for _,r in chosen)) for s in (.001,.002,.005)]
    return chosen[:15],counts


def investigate(data,prep,work):
    processor = joblib.load(prep/"processor.joblib")
    stats = describe(data,processor,work)
    names = pd.read_csv(prep/"features.csv").feature.to_list()
    stations = [x for x in names if x.endswith("_observed") and "_S" in x]
    index = [names.index(x) for x in stations]
    station_names = [x.removesuffix("_observed") for x in stations]
    arrays = {}
    for split in ("train","validation"):
        x = np.load(prep/(split+".npy"),mmap_mode="r")
        y = metadata(data,split).Response.to_numpy()
        flags = x[:,index].astype(bool)
        arrays[split] = (flags,y)
        table = pd.DataFrame(dict(station=station_names,observed=flags.sum(axis=0),hits=flags[y==1].sum(axis=0)))
        table["rate"] = table.hits/table.observed.clip(lower=1)
        table["features"] = [len(v) for v in processor.route.stations.values()]
        table["missing_cells"] = [stats.loc[[processor.route.sensors[i] for i in v],"missing"].mean()
                                  for v in processor.route.stations.values()] if split=="train" else np.nan
        table.to_csv(work/(split+"_stations.csv"),index=False)
        codes, inverse = np.unique(np.packbits(flags,axis=1),return_inverse=True,axis=0)
        count = np.bincount(inverse)
        hits = np.bincount(inverse,weights=y)
        routes = [" ".join(np.array(station_names)[r]) for r in np.unpackbits(codes,axis=1,count=len(stations)).astype(bool)]
        pd.DataFrame(dict(route=routes,count=count,hits=hits.astype(int),rate=hits/count)).sort_values("count",ascending=False).to_csv(work/(split+"_routes.csv"),index=False)
        if split=="train":
            products = pd.DataFrame({col:x[:,names.index(col)] for col in ("measurement_count","station_count","missing_fraction")})
            products["Response"] = y
            products.groupby("Response").describe().T.to_csv(work/"by_class.csv")
            for col in ("measurement_count","station_count"):
                products.groupby(["Response",col]).size().rename("products").to_csv(work/(col+".csv"))
    chosen,counts = associations(*arrays["train"],station_names)
    pd.DataFrame(counts).to_csv(work/"support_grid.csv",index=False)
    flags,y = arrays["validation"]
    result=[]
    for key,r in chosen:
        observed = flags[:,list(key)].all(axis=1)
        count = int(observed.sum())
        hits = int(y[observed].sum())
        conf = hits/count if count else 0
        result.append(dict(**r,val_n=count,val_hits=hits,val_conf=conf,val_support=hits/len(y),
                           val_lift=conf/y.mean(),val_leverage=hits/len(y)-observed.mean()*y.mean()))
    cols = ["stations","antecedent","hits","support","confidence","lift","leverage","val_n","val_hits","val_conf","val_support","val_lift","val_leverage"]
    pd.DataFrame(result,columns=cols).to_csv(work/"rules.csv",index=False)


def cases(data,prep,work):
    # Quy tắc chọn định trước: IF, ngân sách 1%; năm vị trí cách đều theo hạng trong mỗi nhóm.
    scores = pd.read_parquet(work/"scores.parquet")
    scores["rank"] = scores.IF.rank(ascending=False,method="first").astype(int)
    scores["pred"] = (scores["rank"]<=len(scores)//100).astype(int)
    selected=[]
    for _,g in scores.groupby(["Response","pred"]):
        g = g.sort_values("rank")
        selected.append(g.iloc[np.linspace(0,len(g)-1,min(5,len(g)),dtype=int)])
    rows = pd.concat(selected).set_index("Id")
    processor = joblib.load(prep/"processor.joblib")
    stats = pd.read_csv(prep.parent/"mining/descriptive.csv",index_col="feature")
    out=[]
    for block in frames(data,"test"):
        for _,r in block[block.Id.isin(rows.index)].iterrows():
            ident=int(r.Id)
            record=rows.loc[ident]
            observed=r[processor.route.sensors].dropna()
            stations=sorted({"_".join(k.split("_")[:2]) for k in observed.index})
            spread=stats["75%"]-stats["25%"]
            deviation=((observed-stats["50%"]).abs()/spread.where(spread>0)).dropna().nlargest(2)
            kind={(1,1):"TP",(0,1):"FP",(1,0):"FN",(0,0):"TN"}[int(record.Response),int(record.pred)]
            text={"TP":"Hồ sơ được ưu tiên và kiểm tra cuối xác nhận lỗi.","FP":"Hồ sơ hiếm có thể vẫn nằm trong biến thiên cho phép.",
                  "FN":"Có thể tín hiệu lỗi gần vùng sản phẩm đạt trong dữ liệu số.","TN":"Hồ sơ dưới ngưỡng ưu tiên và kết quả cuối là đạt."}[kind]
            out.append(dict(Id=ident,Response=int(record.Response),score=record.IF,rank=int(record["rank"]),pred=int(record.pred),
                            group=kind,lines=" ".join(sorted({s.split("_")[0] for s in stations})),stations=" ".join(stations),
                            route=" | ".join(stations),measurements=len(observed),missing=len(processor.route.sensors)-len(observed),
                            missing_fraction=1-len(observed)/len(processor.route.sensors),
                            signals=", ".join(f"{k}={observed[k]:.4g} (lệch {v:.2f} IQR)" for k,v in deviation.items()),
                            interpretation=text,limit="Trạm có số đo; chưa có hồ sơ nguyên nhân hoặc thứ tự thời gian."))
    pd.DataFrame(out).sort_values("rank").to_csv(work/"cases.csv",index=False)


# ============================================================
# V2.3 - ADVANCED DATA MINING
# Khai phá dữ liệu nâng cao trên Train và Validation
# ============================================================

import argparse
import gc
import json
import time
from pathlib import Path

from mlxtend.frequent_patterns import fpgrowth


DEFAULT_DATA = Path("data/processed/week1_v2")
DEFAULT_PREP = Path("results/study_v2/prepare")
DEFAULT_FEATURES = Path("results/study_v2/feature_sets")
DEFAULT_TUNING = Path("results/study_v2/model_tuning")
DEFAULT_LABEL_BUDGET = Path("results/study_v2/label_budget")
DEFAULT_MINING = Path("results/study_v2/mining")

MIN_SUPPORT = 0.001
MIN_ANTECEDENT = 100
SEED = 42


# ============================================================
# 1. KIỂM TRA DỮ LIỆU ĐẦU VÀO
# ============================================================

def require_pass(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as f:
        summary = json.load(f)

    if summary.get("status") != "PASS":
        raise RuntimeError(f"Chưa nghiệm thu: {path}")

    if summary.get("test_used", False):
        raise RuntimeError("Không được sử dụng Test.")

    return summary


def load_processor_v23(prep):
    # Tương thích với processor V2 được lưu dưới __main__.
    # Đây là workaround, chưa phải sửa serialization triệt để.

    import __main__
    from src.study_data import MedianRoute

    __main__.MedianRoute = MedianRoute

    return joblib.load(prep / "processor.joblib")


def load_split_v23(data, features, config, split):

    folder = features / config

    x = np.load(
        folder / f"{split}.npy",
        mmap_mode="r"
    )

    y = np.load(
        folder / f"{split}_labels.npy"
    ).reshape(-1)

    ids = np.load(
        folder / f"{split}_ids.npy"
    ).reshape(-1)

    names = pd.read_csv(
        folder / "features.csv"
    )["feature"].tolist()

    meta = metadata(data, split)

    if x.shape != (len(y), len(names)):
        raise RuntimeError("Sai kích thước ma trận.")

    if not np.array_equal(ids, meta.Id.to_numpy()):
        raise RuntimeError("Id không khớp.")

    if not np.array_equal(y, meta.Response.to_numpy()):
        raise RuntimeError("Nhãn không khớp.")

    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("Id bị trùng.")

    if not np.isin(y, [0, 1]).all():
        raise RuntimeError("Nhãn không hợp lệ.")

    return x, y, ids, names


# ============================================================
# 2. THỐNG KÊ CẢM BIẾN THEO NHÃN
# ============================================================

def sensor_statistics_v23(data, processor, output):

    sensors = processor.route.sensors
    records = []

    for start in range(0, len(sensors), 32):

        group = sensors[start:start + 32]

        block = pd.concat(
            frames(data, "train", ["Response", *group]),
            ignore_index=True
        )

        for label in (0, 1):

            part = block.loc[
                block.Response == label, group
            ]

            stats = part.describe().T

            stats["Response"] = label
            stats["products"] = len(part)
            stats["missing_fraction"] = part.isna().mean()
            stats["observed_count"] = part.notna().sum()

            records.append(
                stats.rename_axis("feature").reset_index()
            )

        print(
            f"Sensor statistics: "
            f"{min(start + 32, len(sensors))}/{len(sensors)}"
        )

        del block
        gc.collect()

    result = pd.concat(records, ignore_index=True)

    result.to_csv(
        output / "sensor_statistics_by_class.csv",
        index=False
    )

    return result


# ============================================================
# 3. TRẠM SẢN XUẤT VÀ TUYẾN SẢN XUẤT
# ============================================================

def station_data_v23(data, features, split):

    x, y, ids, names = load_split_v23(
        data, features, "F1", split
    )

    indices = [
        i for i, name in enumerate(names)
        if name.endswith("_observed") and "_S" in name
    ]

    stations = [
        names[i].removesuffix("_observed")
        for i in indices
    ]

    flags = x[:, indices]

    if not np.isin(flags, [0, 1]).all():
        raise RuntimeError("Station flags không hợp lệ.")

    flags = flags.astype(bool)

    return flags, y, ids, stations


def station_statistics_v23(flags, y, names, split, output):

    observed = flags.sum(axis=0)
    hits = flags[y == 1].sum(axis=0)
    normal = observed - hits
    prevalence = float(y.mean())

    rate = np.divide(
        hits,
        observed,
        out=np.zeros(len(names), dtype=float),
        where=observed > 0
    )

    table = pd.DataFrame({
        "station": names,
        "observed": observed,
        "normal": normal,
        "defects": hits,
        "defect_rate": rate,
        "prevalence": prevalence,
        "lift": rate / prevalence,
        "support": hits / len(y),
        "coverage": observed / len(y)
    })

    table = table.sort_values(
        ["lift", "defects"],
        ascending=False
    )

    table.to_csv(
        output / f"{split}_station_statistics.csv",
        index=False
    )

    return table


def route_statistics_v23(flags, y, names, split, output):

    packed = np.packbits(flags, axis=1)

    codes, inverse = np.unique(
        packed,
        return_inverse=True,
        axis=0
    )

    inverse = inverse.reshape(-1)

    count = np.bincount(inverse)

    hits = np.bincount(
        inverse,
        weights=y
    ).astype(int)

    decoded = np.unpackbits(
        codes,
        axis=1,
        count=len(names)
    ).astype(bool)

    names = np.asarray(names)

    routes = [
        " + ".join(names[row]) if row.any()
        else "EMPTY_ROUTE"
        for row in decoded
    ]

    table = pd.DataFrame({
        "route": routes,
        "products": count,
        "defects": hits,
        "normal": count - hits,
        "defect_rate": hits / count,
        "lift": (hits / count) / y.mean()
    })

    table = table.sort_values(
        "products",
        ascending=False
    )

    table.to_csv(
        output / f"{split}_route_statistics.csv",
        index=False
    )

    if table.products.sum() != len(y):
        raise RuntimeError("Sai tổng sản phẩm theo route.")

    if table.defects.sum() != y.sum():
        raise RuntimeError("Sai tổng sản phẩm lỗi theo route.")

    return table


# ============================================================
# 4. APRIORI - KHAI PHÁ LUẬT KẾT HỢP
# ============================================================

def apriori_v23(flags, y, names):

    start = time.perf_counter()

    n = len(y)
    rate = float(y.mean())

    minimum = int(np.ceil(MIN_SUPPORT * n))

    bits = [bitset(col) for col in flags.T]
    defect_bits = bitset(y == 1)

    previous = {(): (1 << n) - 1}

    records = []

    for size in range(1, 4):

        current = {}

        for key in combinations(range(len(names)), size):

            subsets = combinations(key, size - 1)

            if any(sub not in previous for sub in subsets):
                continue

            match = previous[key[:-1]] & bits[key[-1]]

            hits = (match & defect_bits).bit_count()

            if hits < minimum:
                continue

            current[key] = match

            count = match.bit_count()
            confidence = hits / count

            records.append({
                "key": tuple(key),
                "stations": " + ".join(
                    names[i] for i in key
                ),
                "size": size,
                "antecedent": count,
                "hits": hits,
                "support": hits / n,
                "confidence": confidence,
                "lift": confidence / rate,
                "leverage": (
                    hits / n - count / n * rate
                )
            })

        previous = current

        print(
            f"Apriori: size={size}, "
            f"frequent={len(current):,}"
        )

    result = pd.DataFrame(records)

    elapsed = time.perf_counter() - start

    return result, elapsed


# ============================================================
# 5. FP-GROWTH
# ============================================================

def fpgrowth_v23(flags, y, names):

    start = time.perf_counter()

    n = len(y)
    rate = float(y.mean())

    # Chỉ khai phá các giao dịch lỗi.
    # Điều chỉnh support để tương đương Apriori trên toàn Train.

    defect_flags = flags[y == 1]

    minimum = int(np.ceil(MIN_SUPPORT * n))

    defect_support = minimum / len(defect_flags)

    transactions = pd.DataFrame(
        defect_flags,
        columns=names,
        dtype=bool
    )

    frequent = fpgrowth(
        transactions,
        min_support=defect_support,
        use_colnames=True,
        max_len=3
    )

    index = {
        name: i for i, name in enumerate(names)
    }

    records = []

    for row in frequent.itertuples(index=False):

        key = tuple(sorted(
            index[name] for name in row.itemsets
        ))

        match = flags[:, list(key)].all(axis=1)

        count = int(match.sum())
        hits = int(y[match].sum())

        if hits < minimum:
            continue

        confidence = hits / count

        records.append({
            "key": key,
            "stations": " + ".join(
                names[i] for i in key
            ),
            "size": len(key),
            "antecedent": count,
            "hits": hits,
            "support": hits / n,
            "confidence": confidence,
            "lift": confidence / rate,
            "leverage": (
                hits / n - count / n * rate
            )
        })

    result = pd.DataFrame(records)

    elapsed = time.perf_counter() - start

    return result, elapsed


# ============================================================
# 6. KIỂM TOÁN APRIORI VÀ FP-GROWTH
# ============================================================


def audit_rules_v23(apriori, fp):
    """
    Kiểm toán tính tương đương giữa Apriori và FP-Growth.

    Kiểm tra:
    - Cấu trúc bảng kết quả.
    - Itemset trùng lặp.
    - Số lượng sản phẩm và sản phẩm lỗi.
    - Support, Confidence, Lift, Leverage.
    - Tính nhất quán của tên và kích thước itemset.

    Không thay đổi kết quả khai phá.
    """

    required = {
        "key",
        "stations",
        "size",
        "antecedent",
        "hits",
        "support",
        "confidence",
        "lift",
        "leverage"
    }

    metrics = [
        "support",
        "confidence",
        "lift",
        "leverage"
    ]

    tables = {}

    for name, frame in (
        ("Apriori", apriori),
        ("FP-Growth", fp)
    ):

        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name}: thiếu cột {sorted(missing)}"
            )

        if frame.empty:
            raise ValueError(
                f"{name}: bảng kết quả rỗng."
            )

        frame = frame.copy()

        frame["key"] = frame["key"].map(tuple)

        if frame["key"].duplicated().any():
            raise ValueError(
                f"{name}: phát hiện itemset trùng."
            )

        numeric = [
            "size",
            "antecedent",
            "hits",
            *metrics
        ]

        if not np.isfinite(
            frame[numeric].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"{name}: có NaN hoặc Infinity."
            )

        for col in ("size", "antecedent", "hits"):

            values = frame[col].to_numpy()

            if not np.equal(
                values,
                np.floor(values)
            ).all():
                raise ValueError(
                    f"{name}: {col} không nguyên."
                )

        if (
            (frame["antecedent"] <= 0).any()
            or (frame["hits"] <= 0).any()
            or (
                frame["hits"] > frame["antecedent"]
            ).any()
        ):
            raise ValueError(
                f"{name}: số lượng không hợp lệ."
            )

        for row in frame.itertuples(index=False):

            if not 1 <= len(row.key) <= 3:
                raise ValueError(
                    f"{name}: kích thước key không hợp lệ."
                )

            if row.size != len(row.key):
                raise ValueError(
                    f"{name}: size không khớp key."
                )

            if tuple(sorted(set(row.key))) != row.key:
                raise ValueError(
                    f"{name}: key không hợp lệ."
                )

        if not frame["support"].between(0, 1).all():
            raise ValueError(
                f"{name}: Support không hợp lệ."
            )

        if not frame["confidence"].between(0, 1).all():
            raise ValueError(
                f"{name}: Confidence không hợp lệ."
            )

        if not np.allclose(
            frame["confidence"],
            frame["hits"] / frame["antecedent"],
            rtol=1e-9,
            atol=1e-12
        ):
            raise ValueError(
                f"{name}: sai công thức Confidence."
            )

        if (frame["lift"] <= 0).any():
            raise ValueError(
                f"{name}: Lift không hợp lệ."
            )

        tables[name] = {
            row.key: row
            for row in frame.itertuples(index=False)
        }

    a = tables["Apriori"]
    b = tables["FP-Growth"]

    only_apriori = set(a) - set(b)

    only_fp = set(b) - set(a)

    mismatch_counts = 0

    mismatch_metrics = 0

    mismatch_schema = 0

    for key in set(a) & set(b):

        x = a[key]
        y = b[key]

        if (
            x.antecedent != y.antecedent
            or x.hits != y.hits
        ):
            mismatch_counts += 1

        if (
            x.size != y.size
            or x.stations != y.stations
        ):
            mismatch_schema += 1

        if not np.allclose(
            [getattr(x, m) for m in metrics],
            [getattr(y, m) for m in metrics],
            rtol=1e-9,
            atol=1e-12
        ):
            mismatch_metrics += 1

    passed = (
        not only_apriori
        and not only_fp
        and mismatch_counts == 0
        and mismatch_metrics == 0
        and mismatch_schema == 0
    )

    return {
        "apriori_itemsets": len(a),
        "fpgrowth_itemsets": len(b),
        "only_apriori": len(only_apriori),
        "only_fpgrowth": len(only_fp),
        "mismatched_counts": mismatch_counts,
        "mismatched_metrics": mismatch_metrics,
        "mismatched_schema": mismatch_schema,
        "status": "PASS" if passed else "FAIL"
    }



def filter_rules_v23(rules, prevalence):

    lookup = {
        tuple(row.key): row.confidence
        for row in rules.itertuples()
    }

    selected = []

    for row in rules.itertuples(index=False):

        key = tuple(row.key)

        simpler = [
            lookup[sub]
            for size in range(1, len(key))
            for sub in combinations(key, size)
        ]

        minimum_confidence = max(
            [prevalence, *simpler]
        ) + 0.002

        if (
            row.antecedent >= MIN_ANTECEDENT
            and row.lift > 1
            and row.confidence > minimum_confidence
        ):
            selected.append(row._asdict())

    result = pd.DataFrame(
        selected,
        columns=rules.columns
    )

    return result.sort_values(
        ["lift", "hits"],
        ascending=False
    )


# ============================================================
# 7. KIỂM CHỨNG LUẬT TRÊN VALIDATION
# ============================================================

def validate_rules_v23(rules, flags, y):

    records = []
    prevalence = float(y.mean())

    for row in rules.itertuples(index=False):

        key = tuple(row.key)

        match = flags[:, list(key)].all(axis=1)

        count = int(match.sum())
        hits = int(y[match].sum())

        confidence = hits / count if count else np.nan

        result = row._asdict()

        result.update({
            "val_antecedent": count,
            "val_hits": hits,
            "val_support": hits / len(y),
            "val_confidence": confidence,
            "val_lift": confidence / prevalence,
            "val_leverage": (
                hits / len(y)
                - count / len(y) * prevalence
            ),
            "positive_association": bool(
                count > 0 and confidence > prevalence
            )
        })

        records.append(result)

    return pd.DataFrame(records)


# ============================================================
# 8. FEATURE IMPORTANCE
# ============================================================

def resolve_trial_v23(tuning, row):

    trial = str(row["trial"])
    folder = tuning / trial

    if not (folder / "COMPLETE").exists():
        raise RuntimeError(f"Trial chưa hoàn tất: {trial}")

    model_path = folder / "model.joblib"

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    return folder, model_path


def feature_importance_v23(
    model, name, features, trees, output
):

    if name == "XGBoost":

        booster = model.get_booster()[:int(trees)]

        scores = booster.get_score(
            importance_type="gain"
        )

        values = np.array([
            scores.get(f"f{i}", 0.0)
            for i in range(len(features))
        ])

        method = "gain"

    elif name == "LightGBM":

        values = model.booster_.feature_importance(
            importance_type="gain",
            iteration=int(trees)
        )

        method = "gain"

    else:

        values = np.asarray(
            model.feature_importances_
        )

        method = "impurity"

    if len(values) != len(features):
        raise RuntimeError("Sai số lượng feature importance.")

    total = float(values.sum())

    table = pd.DataFrame({
        "feature": features,
        "importance": values,
        "importance_normalized": (
            values / total if total else values
        ),
        "method": method
    })

    table = table.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    table.insert(0, "rank", np.arange(1, len(table) + 1))

    table.to_csv(
        output / f"{name}_feature_importance.csv",
        index=False
    )

    print(f"\nTop 10 features - {name}")
    print(table.head(10).to_string(index=False))

    return table


# ============================================================
# 9. SHAP - GIẢI THÍCH XGBOOST
# ============================================================

def shap_v23(
    model, trees, x, y, ids, names, output
):

    rng = np.random.default_rng(SEED)

    # Lấy mẫu ngẫu nhiên Validation.
    # Giới hạn 1024 sản phẩm để tiết kiệm RAM.

    sample = np.sort(
        rng.choice(
            len(y),
            size=min(1024, len(y)),
            replace=False
        )
    )

    values = np.asarray(
        x[sample],
        dtype=np.float32
    )

    import xgboost as xgb

    booster = model.get_booster()[:int(trees)]

    matrix = xgb.DMatrix(values)

    # TreeSHAP trực tiếp từ XGBoost.
    # Cột cuối cùng là bias / expected value.

    contributions = booster.predict(
        matrix,
        pred_contribs=True
    )

    margins = booster.predict(
        matrix,
        output_margin=True
    )

    if not np.allclose(
        contributions.sum(axis=1),
        margins,
        rtol=1e-4,
        atol=1e-4
    ):
        raise RuntimeError("SHAP additivity FAIL.")

    shap_values = contributions[:, :-1]

    table = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": np.abs(
            shap_values
        ).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0)
    })

    table = table.sort_values(
        "mean_abs_shap",
        ascending=False
    )

    table.to_csv(
        output / "XGBoost_shap_importance.csv",
        index=False
    )

    np.save(
        output / "XGBoost_shap_values.npy",
        shap_values
    )

    pd.DataFrame({
        "Id": ids[sample],
        "Response": y[sample],
        "bias": contributions[:, -1],
        "margin": margins
    }).to_csv(
        output / "XGBoost_shap_sample.csv",
        index=False
    )

    summary = {
        "sample_rows": len(sample),
        "sample_defects": int(y[sample].sum()),
        "features": len(names),
        "trees": int(trees),
        "additivity_pass": True,
        "split": "validation",
        "scale": "raw_margin",
        "seed": SEED
    }

    with (
        output / "XGBoost_shap_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(summary, f, indent=2)

    return table


# ============================================================
# 10. ERROR ANALYSIS - VALIDATION
# ============================================================

def error_analysis_v23(
    data, folder, y, ids, output
):

    scores = pd.read_parquet(
        folder / "validation_scores.parquet"
    )

    if not np.array_equal(
        scores.Id.to_numpy(), ids
    ):
        raise RuntimeError("Score Id không khớp.")

    if not np.array_equal(
        scores.Response.to_numpy(), y
    ):
        raise RuntimeError("Score label không khớp.")

    if not np.isfinite(scores.score).all():
        raise RuntimeError("Score không hợp lệ.")

    scores = scores.copy()

    scores["rank"] = scores.score.rank(
        ascending=False,
        method="first"
    ).astype(int)

    k = len(scores) // 100

    scores["pred"] = (
        scores["rank"] <= k
    ).astype(int)

    scores["group"] = np.select(
        [
            (scores.Response == 1)
            & (scores.pred == 1),

            (scores.Response == 0)
            & (scores.pred == 1),

            (scores.Response == 1)
            & (scores.pred == 0)
        ],
        ["TP", "FP", "FN"],
        default="TN"
    )

    summary = (
        scores.groupby("group")
        .size()
        .reindex(["TP", "FP", "FN", "TN"], fill_value=0)
        .rename("products")
        .reset_index()
    )

    summary.to_csv(
        output / "error_summary.csv",
        index=False
    )

    selected = []

    for group, part in scores.groupby("group"):

        part = part.sort_values("rank")

        positions = np.linspace(
            0,
            len(part) - 1,
            min(5, len(part)),
            dtype=int
        )

        selected.append(part.iloc[positions])

    selected = pd.concat(
        selected,
        ignore_index=True
    )

    lookup = selected.set_index("Id")

    records = []

    for block in frames(data, "validation"):

        matched = block[
            block.Id.isin(lookup.index)
        ]

        for _, row in matched.iterrows():

            ident = int(row.Id)

            info = lookup.loc[ident]

            observed = row.drop(
                labels=["Id", "Response"]
            ).dropna()

            stations = sorted({
                "_".join(name.split("_")[:2])
                for name in observed.index
            })

            records.append({
                "Id": ident,
                "Response": int(info.Response),
                "score": float(info.score),
                "rank": int(info["rank"]),
                "pred": int(info.pred),
                "group": info.group,
                "measurements": len(observed),
                "missing_fraction": (
                    1 - len(observed) / (len(row) - 2)
                ),
                "station_count": len(stations),
                "stations": " + ".join(stations)
            })

    if len(records) != len(selected):
        raise RuntimeError("Thiếu hồ sơ phân tích lỗi.")

    pd.DataFrame(records).sort_values(
        ["group", "rank"]
    ).to_csv(
        output / "validation_cases.csv",
        index=False
    )

    print("\nConfusion Matrix - Validation")
    print(summary.to_string(index=False))

    return summary


# ============================================================
# 11. PHÂN TÍCH LABEL BUDGET
# ============================================================

def label_budget_analysis_v23(label_dir, output):

    table = pd.read_csv(
        label_dir / "label_budget.csv"
    )

    if len(table) != 12:
        raise RuntimeError("Label Budget chưa đủ 12 dòng.")

    records = []

    for name, part in table.groupby("model"):

        part = part.sort_values("label_percent").copy()

        if part.label_percent.tolist() != [10, 25, 50, 100]:
            raise RuntimeError("Sai mức ngân sách nhãn.")

        full_hits = int(
            part.loc[
                part.label_percent == 100,
                "hits"
            ].iloc[0]
        )

        part["retained_effectiveness"] = (
            part.hits / full_hits
        )

        part["labels_saved"] = (
            part.labels_used.max() - part.labels_used
        )

        part["additional_hits"] = part.hits.diff()

        part["additional_labels"] = (
            part.labels_used.diff()
        )

        part["hits_per_100_extra_labels"] = (
            100 * part.additional_hits
            / part.additional_labels
        )

        records.append(part)

    result = pd.concat(
        records,
        ignore_index=True
    )

    result.to_csv(
        output / "label_budget_analysis.csv",
        index=False
    )

    return result


# ============================================================
# 12. PIPELINE CHÍNH
# ============================================================

def run_mining_v23(
    data=DEFAULT_DATA,
    prep=DEFAULT_PREP,
    features=DEFAULT_FEATURES,
    tuning=DEFAULT_TUNING,
    label_dir=DEFAULT_LABEL_BUDGET,
    output=DEFAULT_MINING
):

    start = time.perf_counter()

    if output.exists():
        raise FileExistsError(
            f"Thư mục đã tồn tại: {output}. "
            "Không ghi đè kết quả cũ."
        )

    require_pass(
        tuning / "tuning_summary.json"
    )

    require_pass(
        features / "multi_feature_summary.json"
    )

    output.mkdir(parents=True)

    print("=" * 65)
    print("DM26-12 - ADVANCED DATA MINING V2.3")
    print("TEST USED: FALSE")
    print("=" * 65)

    # --------------------------------------------------------
    # Stage 1: Sensor statistics
    # --------------------------------------------------------

    print("\n[1/8] SENSOR STATISTICS")

    processor = load_processor_v23(prep)

    describe(data, processor, output)

    sensor_statistics_v23(
        data, processor, output
    )

    # --------------------------------------------------------
    # Stage 2: Station and route statistics
    # --------------------------------------------------------

    print("\n[2/8] STATION AND ROUTE ANALYSIS")

    tf, ty, tids, stations = station_data_v23(
        data, features, "train"
    )

    vf, vy, vids, val_stations = station_data_v23(
        data, features, "validation"
    )

    if stations != val_stations:
        raise RuntimeError("Station schema mismatch.")

    if np.intersect1d(tids, vids).size:
        raise RuntimeError("Train/Validation Id overlap.")

    for split, flags, labels in [
        ("train", tf, ty),
        ("validation", vf, vy)
    ]:

        station_statistics_v23(
            flags, labels, stations, split, output
        )

        route_statistics_v23(
            flags, labels, stations, split, output
        )

    # --------------------------------------------------------
    # Stage 3: Apriori and FP-Growth
    # --------------------------------------------------------

    print("\n[3/8] APRIORI AND FP-GROWTH")

    apriori, apriori_s = apriori_v23(
        tf, ty, stations
    )

    fp, fp_s = fpgrowth_v23(
        tf, ty, stations
    )

    apriori.to_csv(
        output / "apriori_all.csv",
        index=False
    )

    fp.to_csv(
        output / "fpgrowth_all.csv",
        index=False
    )

    audit = audit_rules_v23(apriori, fp)

    with (
        output / "association_audit.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(audit, f, indent=2)

    if audit["status"] != "PASS":
        raise RuntimeError("Association audit FAIL.")

    pd.DataFrame([
        {
            "algorithm": "Apriori",
            "itemsets": len(apriori),
            "seconds": apriori_s
        },
        {
            "algorithm": "FP-Growth",
            "itemsets": len(fp),
            "seconds": fp_s
        }
    ]).to_csv(
        output / "association_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # Stage 4: Validate association rules
    # --------------------------------------------------------

    print("\n[4/8] VALIDATE ASSOCIATION RULES")

    rules = filter_rules_v23(
        apriori, float(ty.mean())
    )

    rules.to_csv(
        output / "filtered_rules.csv",
        index=False
    )

    grid = []

    for support in (0.001, 0.002, 0.005):

        grid.append({
            "min_support": support,
            "frequent": int(
                (apriori.support >= support).sum()
            ),
            "filtered": int(
                (rules.support >= support).sum()
            )
        })

    pd.DataFrame(grid).to_csv(
        output / "support_grid.csv",
        index=False
    )

    validated = validate_rules_v23(
        rules.head(15), vf, vy
    )

    validated.to_csv(
        output / "rules.csv",
        index=False
    )

    # --------------------------------------------------------
    # Stage 5: Feature importance
    # --------------------------------------------------------

    print("\n[5/8] FEATURE IMPORTANCE")

    best = pd.read_csv(
        tuning / "best_per_model.csv"
    )

    for _, row in best.iterrows():

        name = str(row["model"])
        config = str(row["configuration"])
        trees = int(row["trees"])

        folder, model_path = resolve_trial_v23(
            tuning, row
        )

        model = joblib.load(model_path)

        x, y, ids, names = load_split_v23(
            data, features, config, "validation"
        )

        feature_importance_v23(
            model, name, names, trees, output
        )

        del model, x
        gc.collect()

    # --------------------------------------------------------
    # Stage 6: SHAP
    # --------------------------------------------------------

    print("\n[6/8] SHAP ANALYSIS")

    champion = best.loc[
        best.model == "XGBoost"
    ].iloc[0]

    folder, model_path = resolve_trial_v23(
        tuning, champion
    )

    model = joblib.load(model_path)

    x, y, ids, names = load_split_v23(
        data,
        features,
        str(champion["configuration"]),
        "validation"
    )

    shap_v23(
        model,
        int(champion["trees"]),
        x, y, ids, names,
        output
    )

    del model, x
    gc.collect()

    # --------------------------------------------------------
    # Stage 7: Error analysis
    # --------------------------------------------------------

    print("\n[7/8] ERROR ANALYSIS")

    errors = error_analysis_v23(
        data, folder, y, ids, output
    )

    actual_hits = int(
        errors.loc[
            errors.group == "TP",
            "products"
        ].iloc[0]
    )

    if actual_hits != int(champion["hits"]):
        raise RuntimeError(
            "TP không khớp kết quả Tuning."
        )

    # --------------------------------------------------------
    # Stage 8: Label budget analysis
    # --------------------------------------------------------

    print("\n[8/8] LABEL BUDGET ANALYSIS")

    budget = label_budget_analysis_v23(
        label_dir, output
    )

    elapsed = time.perf_counter() - start

    summary = {
        "pipeline_version": "2.3",
        "completed_stages": 8,
        "train_rows": len(ty),
        "validation_rows": len(vy),
        "stations": len(stations),
        "apriori_itemsets": len(apriori),
        "fpgrowth_itemsets": len(fp),
        "filtered_rules": len(rules),
        "validated_rules": len(validated),
        "association_audit": audit["status"],
        "label_budget_trials": len(budget),
        "champion": str(champion["model"]),
        "champion_configuration": str(
            champion["configuration"]
        ),
        "champion_trees": int(champion["trees"]),
        "validation_hits": actual_hits,
        "test_used": False,
        "model_locked": False,
        "elapsed_seconds": elapsed,
        "status": "PASS"
    }

    with (
        output / "mining_summary.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("ADVANCED DATA MINING COMPLETED")
    print(json.dumps(summary, indent=2))
    print("=" * 65)

    return summary


# ============================================================
# 13. COMMAND LINE
# ============================================================

def main_v23():

    parser = argparse.ArgumentParser(
        description="Bosch Advanced Data Mining V2.3"
    )

    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA
    )

    parser.add_argument(
        "--prep", type=Path, default=DEFAULT_PREP
    )

    parser.add_argument(
        "--features", type=Path, default=DEFAULT_FEATURES
    )

    parser.add_argument(
        "--tuning", type=Path, default=DEFAULT_TUNING
    )

    parser.add_argument(
        "--label-budget",
        type=Path,
        default=DEFAULT_LABEL_BUDGET
    )

    parser.add_argument(
        "--output", type=Path, default=DEFAULT_MINING
    )

    args = parser.parse_args()

    run_mining_v23(
        data=args.data,
        prep=args.prep,
        features=args.features,
        tuning=args.tuning,
        label_dir=args.label_budget,
        output=args.output
    )


if __name__ == "__main__":
    main_v23()
