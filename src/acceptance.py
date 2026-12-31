"""Rebuild and score the Bosch acceptance experiment without legacy model caches."""
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn import metrics

import data_splitting as ds
import v4_features as vf
import v4_modeling as vm
import v5_modeling as v5

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "acceptance"
SENSOR = "L3_S32_F3850"
BASE = ["lightgbm", "xgboost", "catboost", "randomforest", "extratrees"]
OPTIONS = SimpleNamespace(threads=3, seed=42, xgb_device="cpu", cat_device="cpu",
                          cat_iterations=180, trees=160, forest_depth=18,
                          specialist_iterations=160, cat_negatives=None,
                          specialist_negatives=None, forest_negatives=None)


def population(root):
    sources = {f"{s}_{k}": root / "data/raw" / f"{s}_{k}.csv"
               for s in ("train", "test") for k in ds.MODS}
    headers = {k: ds.schema(p, *k.split("_", 1)) for k, p in sources.items()}
    for k in ds.MODS:
        ds.require(set(headers["train_"+k]) == set(headers["test_"+k]), k)
    args = SimpleNamespace(root=root, refresh_cache=False, id_chunksize=20000, date_chunksize=2500)
    blocks, _ = ds.load_data(args, sources, headers, {k: ds.fingerprint(p) for k, p in sources.items()})
    tr = blocks["train"]
    masks, c1, c2 = ds.make_splits(tr, .6, .2, 0.)
    checks = ds.audit_splits(tr, blocks["test"], masks, c1, c2, 0., 10)
    ds.require(all(c["status"] == "PASS" for c in checks), str(checks))
    rows = pd.DataFrame(dict(Id=tr["ids"], Response=tr["y"], start=tr["first"], end=tr["last"]))
    rows["part"] = np.select(list(masks.values()), list(masks), default="invalid")
    rows["balanced"] = False
    rng = np.random.default_rng(42)
    for part in ds.ACTIVE:
        group = rows.loc[masks[part]]
        keep = ds.sample_good(group.Response.to_numpy(), rng)
        ids = group.iloc[keep]
        path = root / "results/data_preparation/balanced_1_1/datasets" / (part+".parquet")
        if path.is_file():
            v5.aligned(pd.read_parquet(path, columns=["Id", "Response"]),
                       ids.Id.to_numpy(), ids.Response.to_numpy())
        rows.loc[ids.index, "balanced"] = True
    print(rows.groupby(["part", "balanced"]).Response.agg(["size", "sum"]), flush=True)
    return rows, checks


def date_features(frame, start, end):
    """Use only the current product. Durations are in hundredths of a Date unit."""
    ticks = np.rint(frame.to_numpy(dtype=np.float64) * 100)
    lo = np.rint(start * 100)
    hi = np.rint(end * 100)
    ds.require(np.array_equal(np.nanmin(ticks, axis=1), lo) and
               np.array_equal(np.nanmax(ticks, axis=1), hi), "Date bounds mismatch")
    by_station = {}
    for j, col in enumerate(frame):
        by_station.setdefault(col.rsplit("_", 1)[0], []).append(j)
    added = {"duration": hi-lo, "date_count": np.isfinite(ticks).sum(axis=1)}
    starts = []
    for station, ix in by_station.items():
        vals = ticks[:, ix]
        first = np.fmin.reduce(vals, axis=1)
        last = np.fmax.reduce(vals, axis=1)
        starts.append(first)
        added["span_"+station] = last-first
        added["tail_"+station] = hi-last
    ordered = np.sort(np.column_stack(starts), axis=1)
    gaps = np.diff(ordered, axis=1)
    added["stations"] = np.isfinite(ordered).sum(axis=1)
    added["ties"] = (gaps == 0).sum(axis=1)
    added["longest_wait"] = np.fmax.reduce(gaps, axis=1)
    added["wait_share"] = added["longest_wait"] / np.maximum(hi-lo, 1)
    return pd.concat([pd.DataFrame(ticks-lo[:, None], columns=frame.columns),
                      pd.DataFrame(added)], axis=1).astype("float32")


def raw_batches(root, group, kind, selected=None):
    # Bosch CSV fields contain no quoting or embedded newlines. Keep RAM bounded.
    with (root / "data/raw" / f"train_{kind}.csv").open("rb", buffering=4 << 20) as source:
        header = source.readline()
        fields = header.decode().strip().split(",")
        wanted = set(group.Id)
        cols = [c for c in fields if selected is None or kind == "date" or
                c in selected or c in ("Id", "Response", SENSOR)]
        meta = group.set_index("Id")
        buf = []
        def parse(lines):
            data = b"".join(lines)
            if kind == "categorical":
                data = data.replace(b",T", b",")
            frame = pd.read_csv(io.BytesIO(header+data), usecols=cols,
                                dtype={"Id": "int64", **{k: "float64" if kind != "numeric" else "float32"
                                                         for k in cols if k != "Id"}})
            ids = frame.pop("Id").to_numpy()
            ref = meta.loc[ids]
            if kind == "numeric":
                ds.require(np.array_equal(frame.pop("Response"), ref.Response), "Label mismatch")
            if kind == "date":
                frame = date_features(frame, ref.start.to_numpy(), ref.end.to_numpy())
            return ids, frame
        for line in source:
            if int(line[:line.index(b",")]) in wanted:
                buf.append(line)
                if len(buf) == 2000:
                    yield parse(buf)
                    buf = []
        if buf:
            yield parse(buf)


def matrix(root, group, selected=None, modes=ds.MODS):
    ids = pd.Index(group.Id)
    ds.require(ids.is_unique, "Duplicate product")
    pieces = []
    for kind in modes:
        print("Reading", kind, len(group), flush=True)
        seen = np.zeros(len(group), bool)
        values = None
        for keys, frame in raw_batches(root, group, kind, selected):
            ix = ids.get_indexer(keys)
            ds.require((ix >= 0).all() and len(np.unique(ix)) == len(ix) and
                       not seen[ix].any(), "Unexpected or repeated raw Id")
            seen[ix] = True
            if values is None:
                names = [c for c in frame if selected is None or c in selected or c == SENSOR]
                values = np.empty((len(ids), len(names)), frame.to_numpy().dtype)
            values[ix] = frame[names].to_numpy()
        ds.require(seen.all(), "Missing raw Id")
        pieces.append(pd.DataFrame(values, columns=names))
    result = pd.concat(pieces, axis=1, copy=False)
    ds.require(result.columns.is_unique and not {"Id", "Response"}.intersection(result), "Feature schema")
    return result


def nominal(frame, vocab):
    """0 is missing, 1 unseen, 2+ are dense training-only token indices."""
    result = {}
    for c, levels in vocab.items():
        z = frame[c]
        result[c] = np.where(z.isna(), 0, pd.Index(levels).get_indexer(z) + 2).astype(np.float32)
    return pd.DataFrame(result, index=frame.index)


def select(frame, y, categorical):
    """Rank by gain, fitting the selector independently on each training prefix."""
    import lightgbm as lgb
    names = [c for c in frame if frame[c].nunique(dropna=False) > 1]
    cats = [c for c in names if c in categorical]
    model = lgb.LGBMClassifier(n_estimators=100, num_leaves=23, min_child_samples=25,
                               learning_rate=.06, reg_lambda=5., colsample_bytree=.8,
                               importance_type="gain", n_jobs=3, random_state=42,
                               verbosity=-1, force_col_wise=True)
    vocab = {c: np.unique(frame[c].dropna()).tolist() for c in cats}
    model.fit(pd.concat([frame[[k for k in names if k not in vocab]], nominal(frame, vocab)],
                        axis=1)[names], y, categorical_feature=cats)
    rank = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False, kind="stable")
    cols = rank[rank > 0].head(160).index.tolist()
    ds.require(cols and not {"Id", "Response"}.intersection(cols), "Invalid selection")
    return cols, len(names), {c: vocab[c] for c in cols if c in vocab}


def train_prefix(frame, group, h, q, categories, out=None):
    labels = group.Response.to_numpy()
    h = h[vm.balanced_indices(labels[h])]
    y = labels[h]
    cols, n, vocab = select(frame.iloc[h], y, categories)
    cats = [i for i, name in enumerate(cols) if name in categories]
    print("Selection", len(h), len(q), frame.shape[1], n, len(cols), len(cats), flush=True)
    x = frame[cols].to_numpy(np.float32, copy=True)
    if cats:
        x[:, cats] = nominal(frame, vocab).to_numpy()
    reg, pred = {}, {}
    for name in BASE + ["specialist"]:
        if name == "specialist":
            eligible = h[frame[SENSOR].isna().to_numpy()[h]]
        else:
            eligible = h
        suffix = {"lightgbm": ".txt", "xgboost": ".ubj", "catboost": ".cbm",
                  "specialist": ".txt"}.get(name, ".joblib")
        path = out / (name+suffix) if out else None
        if name in BASE[:2]:
            params = vm.defaults(name, OPTIONS)
            pred[name], _, it = vm.train_model(name, x[h], y, x[q], None, cols, cats,
                                                params, 1., 140, 0, path)
            reg[name] = dict(params=params, iterations=it, train_rows=len(h))
        else:
            pred[name], reg[name] = v5.train_new(name, x, labels, eligible, x[q], cols, cats,
                                                 OPTIONS, 42, path)
        if path:
            reg[name]["path"] = path.name
            reg[name]["sha256"] = ds.sha256(path)
    return pred, dict(models=reg, cols=cols, cats=cats, vocab=vocab, candidates=frame.shape[1], variable=n)


def train(frame, group, categories, out):
    y = group.Response.to_numpy()
    start, end = group.start.to_numpy(), group.end.to_numpy()
    warm, blocks = vf.temporal_blocks(start, end, len(y), 4, 0.)
    oof = {k: np.full(len(y), np.nan) for k in BASE + ["specialist"]}
    folds = []
    for h, q in blocks:
        ds.require(end[h].max() < start[q].min(), "Forecast overlap")
        p, detail = train_prefix(frame, group, h, q, categories)
        for k in oof:
            oof[k][q] = p[k]
        folds.append(dict(history=len(h), forecast=len(q), end=float(end[h].max()),
                          start=float(start[q].min()), selected=len(detail["cols"]),
                          train=detail["models"]["lightgbm"]["train_rows"]))
    known = np.ones(len(y), bool)
    known[warm] = False
    ds.require(all(np.array_equal(np.isfinite(p), known) for p in oof.values()), "OOF coverage")
    pd.DataFrame(dict(Id=group.Id.to_numpy(), Response=y, **oof)).to_parquet(out/"oof.parquet", index=False)
    outside = frame[SENSOR].isna().to_numpy()
    ensembles = dict(blend=dict(type="blend", members=BASE, weights=[.2]*5),
                     stack=v5.stack_fit(oof, y, BASE, known),
                     absent=v5.stack_fit(oof, y, BASE+["specialist"], known & outside),
                     gated=dict(type="gate", present="stack", absent="absent"))
    # The probe below only verifies persistence, it never contributes to metrics.
    _, state = train_prefix(frame, group, np.arange(len(y)), warm[:128], categories, out)
    state.update(ensembles=ensembles, folds=folds)
    return state


def predict(frame, state, out):
    x = frame[state["cols"]].to_numpy(np.float32, copy=True)
    if state["cats"]:
        x[:, state["cats"]] = nominal(frame, state["vocab"]).to_numpy()
    p = {}
    for name, reg in state["models"].items():
        path = out / reg["path"]
        ds.require(ds.sha256(path) == reg["sha256"], "Model changed")
        if name in BASE[:2]:
            p[name] = vm.predict_model(name, path, x, state["cols"], state["cats"], reg["params"])
        else:
            p[name] = v5.predict_new(reg, path, x)
    for k in ("blend", "stack", "gated"):
        p[k] = v5.compose(k, p, state["ensembles"], frame[SENSOR].notna().to_numpy())
    ds.require(all(np.isfinite(s).all() and ((0 <= s) & (s <= 1)).all() for s in p.values()), "Scores")
    return p


def freeze(y, scores):
    # Maximize the smaller of positive precision and recall. Prefer AP on ties.
    points = {}
    for k, score in scores.items():
        curve = v5.scan_thresholds(y, score)
        point = v5.operating_points(curve)["balanced"]
        points[k] = {key: float(point[key]) for key in ("threshold", "precision", "recall", "ap")}
    winner = max((k for k in points if k != "specialist"),
                 key=lambda k: (min(points[k]["precision"], points[k]["recall"]), points[k]["ap"]))
    return dict(winner=winner, points=points)


def performance(y, score, threshold):
    flags = np.asarray(score, float) >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(y, flags, labels=[0, 1]).ravel()
    return dict(threshold=threshold, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=metrics.precision_score(y, flags, zero_division=0),
                recall=metrics.recall_score(y, flags), f1=metrics.f1_score(y, flags),
                mcc=metrics.matthews_corrcoef(y, flags), auc=metrics.roc_auc_score(y, score),
                ap=metrics.average_precision_score(y, score))


def run(root=ROOT, out=OUT):
    out.mkdir(parents=True, exist_ok=False)
    rows, checks = population(root)
    group = rows[(rows.part == "fit") & rows.balanced]
    categories = set(ds.schema(root/"data/raw/train_categorical.csv", "train", "categorical"))
    fit = matrix(root, group)
    fit.assign(Id=group.Id.to_numpy()).to_parquet(out/"fit_features.parquet", index=False)
    state = train(fit, group, categories, out)
    del fit
    state.update(checks=checks)
    ds.write_json(out/"training.json", state)
    evaluate(root, out, rows, state)


def evaluate(root, out, rows, state):
    results = []
    active = rows[rows.part.isin(["validation", "holdout"])]
    raw = matrix(root, active, state["cols"])
    for part in ("validation", "holdout"):
        mask = active.part.eq(part).to_numpy()
        group = active[mask]
        frame = raw.loc[mask].reset_index(drop=True)
        scores = predict(frame, state, out)
        saved = pd.DataFrame(dict(Id=group.Id.to_numpy(), Response=group.Response.to_numpy(),
                                  balanced=group.balanced.to_numpy(), outside=frame[SENSOR].isna().to_numpy(),
                                  **scores))
        saved.to_parquet(out/(part+".parquet"), index=False)
        del frame
        for protocol in ("balanced", "natural"):
            sample = saved[saved.balanced] if protocol == "balanced" else saved
            y = sample.Response.to_numpy()
            path = out/(protocol+".json")
            if part == "validation":
                ds.write_json(path, freeze(y, {k: sample[k].to_numpy() for k in scores}))
            lock = ds.read_json(path)
            for k in scores:
                result = performance(y, sample[k].to_numpy(), lock["points"][k]["threshold"])
                results.append(dict(part=part, protocol=protocol, model=k, winner=k==lock["winner"], **result))
            print(part, protocol, lock["winner"], flush=True)
        pd.DataFrame(results).to_csv(out/"metrics.csv", index=False)


def compare_export(root=ROOT, out=OUT):
    """Separate diagnostic on the 400-column legacy export, never used for primary selection."""
    from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                                  IsolationForest)
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn import config_context

    path = root/"results/data_preparation/balanced_1_1/datasets"
    datasets = [pd.read_parquet(path/(name+".parquet")) for name in ds.ACTIVE]
    fit, val, test = datasets
    cols = list(fit.drop(columns=["Id", "Response"]))
    cats = [j for j, c in enumerate(cols) if fit[c].dtype.kind in "iu"]
    ds.require(all(list(x.columns) == list(fit.columns) and x.Id.is_unique and
                   x.Response.isin([0, 1]).all() and x.Response.sum()*2 == len(x)
                   for x in datasets), "Invalid balanced export")
    ds.require(pd.concat([x.Id for x in datasets]).is_unique, "Overlapping export IDs")
    x = fit[cols].to_numpy(np.float32)
    y = fit.Response.to_numpy()
    z = pd.concat([val[cols], test[cols]]).to_numpy(np.float32)
    scores = {}
    for name in BASE[:2]:
        scores[name], _, _ = vm.train_model(name, x, y, z, None, cols, cats,
                                            vm.defaults(name, OPTIONS), 1., 140, 0)
    for name in BASE[2:]:
        scores[name], _ = v5.train_new(name, x, y, np.arange(len(y)), z, cols, cats, OPTIONS, 42)
    scores["blend"] = np.mean([scores[k] for k in BASE], axis=0)
    transform = v5.fit_tree_input(x, cats)
    a, b = v5.transform_tree(x, transform), v5.transform_tree(z, transform)
    for name, model in [
        ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ("GB", GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=.08,
                                          subsample=.8, random_state=42)),
        ("HistGB", HistGradientBoostingClassifier(max_iter=60, early_stopping=False,
                                                   learning_rate=.08, l2_regularization=5., random_state=42))]:
        scores[name] = model.fit(a, y).predict_proba(b)[:, 1]
    normal = a[y == 0]
    scale = StandardScaler().fit(normal)
    for name, model in [("IsolationForest", IsolationForest(n_estimators=100, max_samples=4096,
                                                            random_state=42, n_jobs=2)),
                        ("LOF", LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=2))]:
        with config_context(working_memory=64):
            scores[name] = -model.fit(scale.transform(normal)).score_samples(scale.transform(b))
    lock = freeze(val.Response.to_numpy(), {k: p[:len(val)] for k, p in scores.items()})
    ds.write_json(out/"export_lock.json", lock)
    result = []
    for name, group, ix in [("validation", val, slice(None, len(val))),
                            ("holdout", test, slice(len(val), None))]:
        for k, p in scores.items():
            row = performance(group.Response.to_numpy(), p[ix], lock["points"][k]["threshold"])
            result.append(dict(part=name, model=k, winner=lock["winner"] == k, **row))
    pd.DataFrame(result).to_csv(out/"export_metrics.csv", index=False)
    pd.concat([val[["Id", "Response"]], test[["Id", "Response"]]], ignore_index=True).assign(
        **scores).to_parquet(out/"export_predictions.parquet", index=False)
    print("Export:", len(cols), "columns,", len(cats), "categorical,", a.shape[1], "expanded", flush=True)


def mine_paths(root=ROOT, out=OUT):
    """Reconcile historical station data with active IDs before retrospective mining."""
    import advanced_feature_engineering as af
    import feature_selection as fs
    base = root/"results/modeling"
    columns = ["Id", "Response", "start", "end", "part", "outside"]
    rows = pd.concat([pd.read_parquet(base/p, columns=columns)
                      for p in ("kaggle_reproduction/population.parquet",
                                "mv_20261228_01/validation.parquet")], ignore_index=True)
    original, _ = population(root)
    reference = original[original.part.isin(["fit", "validation"])].sort_values(["part", "Id"])
    v5.aligned(rows, reference.Id.to_numpy(), reference.Response.to_numpy())
    ds.require(np.array_equal(reference.part.eq("validation"), rows.part), "Wrong cohort")
    for c in ("start", "end"):
        ds.require(np.array_equal(rows[c], np.rint(reference[c]*100)), "Date mismatch")
    win = fs.review_windows(rows)
    af.ext_graph(rows, win, out)
    af.ext_sequence(rows, win, out)


def verify(root=ROOT, out=OUT):
    """Recompute frozen decisions, ensemble scores and all metrics from saved rows."""
    rows, checks = population(root)
    state = ds.read_json(out/"training.json")
    ds.require(checks == state["checks"], "Split changed")
    for reg in state["models"].values():
        ds.require(ds.sha256(out/reg["path"]) == reg["sha256"], "Model digest mismatch")
    fit = rows[rows.part.eq("fit") & rows.balanced]
    oof = pd.read_parquet(out/"oof.parquet")
    v5.aligned(oof, fit.Id.to_numpy(), fit.Response.to_numpy())
    warm, blocks = vf.temporal_blocks(fit.start.to_numpy(), fit.end.to_numpy(), len(fit), 4, 0.)
    mask = np.ones(len(fit), bool)
    mask[warm] = False
    for k in state["models"]:
        ds.require(np.array_equal(oof[k].notna(), mask), "Unexpected OOF coverage")
    for (h, q), saved in zip(blocks, state["folds"], strict=True):
        ds.require(len(q) == saved["forecast"] and len(h) == saved["history"] and
                   fit.end.iloc[h].max() == saved["end"] < saved["start"] == fit.start.iloc[q].min(),
                   "Invalid fold")
    for export in (False, True):
        prefix = "export_" if export else ""
        table = pd.read_csv(out/(prefix+"metrics.csv"))
        if export:
            combined = pd.read_parquet(out/"export_predictions.parquet")
            ds.require(combined.Id.is_unique, "Duplicate predictions")
            expected = set(combined.columns) - {"Id", "Response"}
            ds.require(len(combined) == rows[rows.balanced & ~rows.part.eq("fit")].shape[0],
                       "Export coverage")
        else:
            expected = set(state["models"]) | {"blend", "stack", "gated"}
        protocols = ["export"] if export else ["balanced", "natural"]
        ds.require(len(table) == 2*len(protocols)*len(expected), "Missing experiment")
        for part in ("validation", "holdout"):
            ref = rows[rows.part.eq(part)]
            if export:
                ref = ref[ref.balanced]
                scores = combined[combined.Id.isin(ref.Id)]
            else:
                scores = pd.read_parquet(out/(part+".parquet"))
                ds.require(np.array_equal(scores.balanced, ref.balanced), "Sampling drift")
                base = {k: scores[k].to_numpy() for k in state["models"]}
                for k in ("blend", "stack", "gated"):
                    p = v5.compose(k, base, state["ensembles"], ~scores.outside.to_numpy())
                    ds.require(np.allclose(p, scores[k]), "Ensemble drift")
            v5.aligned(scores, ref.Id.to_numpy(), ref.Response.to_numpy())
            for protocol in protocols:
                group = table[table.part == part]
                if not export:
                    group = group[group.protocol == protocol]
                ds.require(set(group.model) == expected and len(group) == len(expected), "Model coverage")
                lock = ds.read_json(out/("export_lock.json" if export else protocol+".json"))
                sample = scores[scores.balanced] if protocol == "balanced" else scores
                y = sample.Response.to_numpy()
                for row in group.itertuples():
                    score = sample[row.model].to_numpy()
                    t = lock["points"][row.model]["threshold"]
                    ds.require(row.winner == (lock["winner"] == row.model), "Winner mismatch")
                    values = performance(y, score, t)
                    ds.require(all(np.isclose(value, getattr(row, key), rtol=1e-10, atol=1e-12)
                                   for key, value in values.items()), "Metric mismatch")
                    counts = np.bincount(2*y+(score >= t), minlength=4)
                    ds.require(tuple(counts) == (row.tn, row.fp, row.fn, row.tp), "Confusion mismatch")
        print(prefix+"metrics.csv", len(table), "verified", flush=True)


AUDIT = OUT / "v3_audit" / "balanced"
ROUTE = "fe__date__L3_S33__start_since_product_first"
SENSORS = ["L3_S33_F3857", "L3_S33_F3865", "L3_S33_F3855", "L3_S33_F3859",
           "L3_S38_F3952", "L3_S30_F3494", "L3_S30_F3754", "L3_S30_F3744"]
LOCK = "16bbac80f9b56148ec1abc80f4b6e15d202b7d1a599951263c17a352c2a9df3d"
GIT_LOCK = "6ecc17360097b24a525ce774a9cca033e7f787438a8d4a4be6f2bdb18cfa06d4"


def check_final(path):
    # Git stores LF. The released Windows model uses CRLF.
    digest = ds.sha256(path)
    ds.require(digest in (LOCK, GIT_LOCK), "Final changed")
    return digest


def online_mean(times, values, window):
    """Reference implementation independent of split, sampling, other CSVs and labels."""
    observed = np.flatnonzero(np.isfinite(times) & np.isfinite(values))
    order = observed[np.argsort(times[observed], kind="stable")]
    t = times[order]
    sums = np.r_[0., np.cumsum(values[order], dtype=np.float64)]
    lo = np.searchsorted(t, t-window, side="left")
    hi = np.searchsorted(t, t, side="left")
    result = np.full(len(times), np.nan)
    result[order] = np.divide(sums[hi]-sums[lo], hi-lo, out=np.full(len(t), np.nan),
                              where=hi-lo >= 5)
    return result


def raw_projection(root=ROOT, out=AUDIT):
    """Stream the four CSVs actually consumed by the frozen 30 columns."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    out.mkdir(parents=True, exist_ok=True)
    raw = root / "data/raw"
    pilot = pd.read_csv(raw/"train_date.csv", nrows=10000).drop(columns="Id")
    order = pilot.count().reset_index().sort_values(0, ascending=False)["index"]
    reps = order[~order.str.split("_").str[1].duplicated()].tolist()
    ds.require(len(reps) == 52, "R5 pilot")
    del pilot
    for split in ("train", "test"):
        for kind in ("numeric", "date"):
            path = raw / f"{split}_{kind}.csv"
            dst = out / path.with_suffix(".parquet").name
            print("Reading", path, flush=True)
            writer = None
            seen = 0
            names = list(pd.read_csv(path, nrows=0))[1:]
            if kind == "numeric" and split == "train":
                ds.require(names.pop() == "Response", "Label column")
                stations = np.array([int(c.split("_")[1][1:]) for c in names])
                offsets = np.r_[0, np.flatnonzero(np.diff(stations))+1]
                bits = np.left_shift(np.uint64(1), stations[offsets].astype("uint64"))
                ds.require(len(set(bits)) == len(bits), "Station order")
            use = ["Id", *SENSORS] if (kind, split) == ("numeric", "test") else None
            try:
                for b in pd.read_csv(path, usecols=use, chunksize=4000,
                                     dtype=np.float64 if kind == "date" else np.float32):
                    ids = b.pop("Id").to_numpy(np.int32)
                    z = dict(Id=ids)
                    if kind == "date":
                        v = b.to_numpy()
                        ok = np.isfinite(v)
                        j = ok.argmax(axis=1)
                        first = np.where(ok, v, np.inf).min(axis=1)
                        last = np.where(ok, v, -np.inf).max(axis=1)
                        empty = ~ok.any(axis=1)
                        first[empty] = last[empty] = np.nan
                        z.update(start=first, end=last, first_col=np.where(empty, -1, j).astype("int16"),
                                 first_time=v[np.arange(len(b)), j].astype("float32"),
                                 rep_start=b[reps].min(axis=1).to_numpy("float32"))
                        if split == "train":
                            z[ROUTE] = (b.filter(regex="^L3_S33_").min(axis=1).to_numpy()-first).astype("float32")
                    else:
                        z.update({c: b[c].to_numpy() for c in SENSORS})
                        if split == "train":
                            z["Response"] = b.pop("Response").to_numpy("int8")
                            z["missing"] = b[SENSOR].isna().to_numpy()
                            present = np.logical_or.reduceat(np.isfinite(b.to_numpy()), offsets, axis=1)
                            z["path"] = present @ bits
                    table = pa.table(z)
                    if writer is None:
                        writer = pq.ParquetWriter(dst.with_suffix(".tmp"), table.schema)
                    writer.write_table(table)
                    seen += len(b)
            finally:
                if writer:
                    writer.close()
            ds.require(seen == (1183747 if split == "train" else 1183748), "CSV coverage")
            dst.with_suffix(".tmp").replace(dst)
            print(dst.name, seen, flush=True)



def audit_raw(root=ROOT, out=AUDIT):
    """Recompute split membership before touching scores. No label enters the projection."""
    import advanced_feature_engineering as af
    import lightgbm as lgb
    import json
    model_dir = root/"results/modeling/competition_fixed"
    model_file = model_dir/"no_membership_top30.txt"
    lock = check_final(model_file)
    model = lgb.Booster(model_file=str(model_file))
    cols = model.feature_name()
    folder = root/"results/data_preparation/v4_history_1_1/competition_fixed"
    blocked = {"R1__SeriesTrainLen", "R1__SeriesTestLen"}
    table = pd.read_csv(folder/"competition_ranking.csv", float_precision="round_trip")
    ranking = table.feature
    computed = sum(weight * table[key].fillna(default).rank(pct=True)
                   for key, weight, default in [
                       ("weighted_mi_nats", .2, 0), ("gain", .3, 0),
                       ("temporal_median_lift", .2, 1), ("temporal_auc", .1, .5),
                       ("outside_temporal_auc", .2, .5)])
    ds.require(np.allclose(computed, table.score_improved, atol=1e-12, rtol=0)
               and table.score_improved.is_monotonic_decreasing, "Combined ranking")
    ds.require(len(ranking) == ranking.nunique() == 2315 and
               [k for k in ranking if k not in blocked][:30] == cols and
               ds.read_json(model_dir/"sets.json")["no_membership_top30"] == cols, "Ranking drift")
    woe = pd.read_csv(folder/"woe_fixed_audit.csv")
    ds.require(len(woe)==4 and woe.n_train.max()==10182 and (woe.max_end < woe.min_start).all()
               and not woe.validation_labels_used.any(), "WoE")
    policy = pd.read_csv(root/"results/data_preparation/missing_value_handling/03_fit_missing_policy.csv")
    numeric = policy[policy.modality=="numeric"].set_index("feature")
    retained = numeric.fit_missing_pct <= 95
    ds.require(len(numeric)==968 and retained.loc[SENSORS[:3]].all(), "Fit sensor filter")
    def read(split, kind, names=None):
        return pd.read_parquet(out/f"{split}_{kind}.parquet", columns=names, use_threads=False)
    dates = []
    for split in ("train", "test"):
        z = read(split, "date")
        ids = read(split, "numeric", ["Id"]).Id
        ds.require(np.array_equal(ids, z.Id) and (np.diff(ids)>0).all(), "CSV Id mismatch")
        z["first_col"] = z.first_col.mask(z.first_col < 0).bfill().fillna(-1).astype("int16")
        if split == "train":
            route = z.pop(ROUTE).to_numpy()
        archive = root/f"results/modeling/kaggle_reproduction/{split}_order.parquet"
        if archive.exists():
            for c in z:
                old = pd.read_parquet(archive,columns=[c])[c]
                ds.require(np.array_equal(z[c], old, equal_nan=True), "Date mismatch "+split+" "+c)
        dates.append(z)
    tr = dates[0]
    masks, c1, c2 = ds.make_splits(dict(first=tr.start.to_numpy(), last=tr.end.to_numpy()), .6, .2, 0.)
    labels = read("train", "numeric", ["Response", "missing", "path"])
    y = labels.Response.to_numpy()
    ds.require(np.isin(y,[0,1]).all() and y.sum()==6879, "Raw labels")
    rng = np.random.default_rng(42)
    selected = {}
    for k, m in masks.items():
        idx = np.flatnonzero(m)
        ids = pd.read_csv(root/f"results/data_preparation/data_splitting/ids/{k}.csv").Id
        ds.require(np.array_equal(tr.Id.to_numpy()[idx], ids), "Split "+k)
        if k in ds.ACTIVE:
            selected[k] = idx[ds.sample_good(y[idx], rng)]
            archive = root/f"results/data_preparation/balanced_1_1/datasets/{k}.parquet"
            if archive.exists():
                ref = pd.read_parquet(archive,columns=["Id","Response",ROUTE])
                v5.aligned(ref, tr.Id.to_numpy()[selected[k]], y[selected[k]])
                ds.require(np.allclose(ref[ROUTE], route[selected[k]], equal_nan=True, atol=1e-6), "Route "+k)
    fit = np.flatnonzero(masks["fit"])
    for seed in (17, 73):
        selected[str(seed)] = fit[ds.sample_good(y[fit], np.random.default_rng(seed))]
    target = np.unique(np.concatenate(list(selected.values())))
    ds.require(tr.end[masks["fit"]].max() < c1 and tr.end[masks["validation"]].max() < c2, "Purge")
    meta = labels.iloc[target].copy()
    meta["Id"] = tr.Id.to_numpy()[target]
    meta["end"] = tr.end.to_numpy()[target]
    for k, ix in selected.items():
        meta[k] = np.isin(target,ix)
    meta.reset_index(drop=True,inplace=True)
    del labels, y
    raw = pd.concat(dates, ignore_index=True)
    del dates, z
    ids, t, e = (raw[k].to_numpy() for k in ("Id","start","end"))
    order = np.argsort(ids)
    ds.require((np.diff(ids[order])>0).all(), "Merged Id collision")
    X = pd.DataFrame({ROUTE: route[target]})
    future = {}
    def following(key, sort):
        rank = np.empty(len(sort),np.int32)
        rank[sort] = np.arange(len(sort),dtype=np.int32)
        at = rank[target]+1
        valid = at<len(sort)
        other = sort[at.clip(max=len(sort)-1)]
        q = meta.holdout.to_numpy()
        future[key] = dict(fit_later=int((meta.fit.to_numpy() & valid & (e[other]>e[target])).sum()),
                           fit_to_holdout=int((meta.fit.to_numpy() & valid & np.isin(other,selected["holdout"])).sum()),
                           later=int((q & valid & (e[other]>e[target])).sum()),
                           tied=int((q & valid & (e[other]==e[target])).sum()),
                           kaggle=int((q & valid & (other>=len(tr))).sum()),
                           unknown=int((q & (~valid | ~np.isfinite(e[other]))).sum()))
        return other,valid

    begin,lens,groups = af.bosch_series(ids[order],t[order])
    inverse = np.empty(len(order),np.int32)
    inverse[order] = groups
    gid = inverse[target]
    X["R1__SeriesLen"] = lens[gid]
    future["series_later_end"] = int(((np.fmax.reduceat(e[order],begin)[gid]>e[target]) &
                                      meta.holdout.to_numpy()).sum())
    del begin,lens,groups,inverse,gid
    span = e-t
    def gap(name, sort, boundary):
        X[name] = list(af.competition_neighbors(ids,sort,target,boundary=boundary))[1]
    for j, keys in [(5,None),(1,(ids,t)),(0,()),(2,(ids,e,t))]:
        sort = order if j==5 else (np.lexsort(keys) if keys else np.arange(len(ids),dtype=np.int32))
        near, valid = following("s"+str(j),sort)
        if j==1:
            gap("R3__start_next",sort,9999999)
        if j==5:
            for key,v in (("start",t),("stop",e)):
                X["R4__"+key+"1_next"] = list(af.competition_neighbors(v,sort,target,np.nan,True))[1]
        for key,v in (("Id",ids),("Start",t),("End",e),("Duration",span)):
            for suffix in ("","Diff"):
                name = f"R3sort2__s{j}_next_{key}{suffix}"
                if name in cols:
                    value = v[target]-v[near] if suffix else v[near]
                    X[name] = np.trunc(np.where(valid,value,np.nan))
        for name in cols:
            prefix = f"R3neighbor{j}__s{j}_next_"
            if name.startswith(prefix):
                sensor = name[len(prefix):].removesuffix("_diff")
                v = np.concatenate([read(s,"numeric",[sensor])[sensor] for s in ("train","test")])
                value = np.where(valid,v[near],np.nan)
                X[name] = v[target]-value if name.endswith("_diff") else value
        del sort
    del order
    for name,keys,boundary in [
        ("R3__end_next",(ids,e),9999999),("R3__total_next",(ids,span),9999999),
        ("R2__station_next",(ids,np.round(raw.first_time.to_numpy().astype(float),2),raw.first_col),0),
        ("R5__min_Id_next",(ids,raw.rep_start),0)]:
        sort = np.lexsort(keys)
        gap(name,sort,boundary)
        following(name,sort)
        del sort
    del raw,ids,t,e,span,keys
    # Use every completed reference row from the historical stream, before any sampling.
    ref = masks["fit"] | masks["validation"] | (tr.start.to_numpy()>tr.end[masks["validation"]].max())
    times = np.rint(tr.end.to_numpy()*100)
    past_frame = pd.DataFrame({ROUTE: route[target]})
    changes = {}
    for sensor in SENSORS[:3]:
        v = np.round(read("train","numeric",[sensor])[sensor].to_numpy(dtype=float),6)
        for window,stats in zip((1,5),af.sensor_history(times,v,ref,[100,500],5)):
            name = f"hist__{sensor}__mean_w{window}"
            if name in cols:
                X[name] = stats[1][target]
                online = online_mean(times,v,100*window)
                past_frame[name] = online[target].astype("float32")
                changes[name] = int((~np.isclose(online[target],X[name],equal_nan=True,atol=1e-8,rtol=0)).sum())
                # Independent prefix check, excluding equal timestamps and all later products.
                for ix in target[::5003]:
                    m = ref & (times>=times[ix]-100*window) & (times<times[ix]) & np.isfinite(v)
                    mu = v[m].mean() if np.isfinite(v[ix]) and m.sum()>=5 else np.nan
                    ds.require(np.isclose(mu,stats[1][ix],atol=1e-8,equal_nan=True), "History window")
                    obs = (times>=times[ix]-100*window) & (times<times[ix]) & np.isfinite(v)
                    expected_mu = v[obs].mean() if np.isfinite(v[ix]) and obs.sum()>=5 else np.nan
                    ds.require(np.isclose(online[ix],expected_mu,atol=1e-8,equal_nan=True), "Past window")
    ds.require(set(X)==set(cols) and len(cols)==30 and model.num_trees()==140, "Final schema")
    X = X[cols].astype("float32")
    q = root/"results/modeling/competition_holdout"
    import hashlib
    reference = root/"results/acceptance/v3_audit/balanced/checks.json"
    expected = ds.read_json(reference)["digests"] if reference.exists() else {}
    digests = {}
    for ix,path in [(np.r_[selected["fit"],selected["validation"]],folder/"clean_candidates.parquet"),
                    (selected["holdout"],q/"test_features30.parquet")]:
        cur = X.iloc[np.searchsorted(target,ix)]
        matrix = cur.to_numpy(dtype="<f4",copy=True)
        matrix[np.isnan(matrix)] = np.nan
        digest = hashlib.sha256(tr.Id.to_numpy()[ix].astype("<i8").tobytes())
        digest.update(matrix.tobytes())
        digests[path.stem] = digest.hexdigest()
        if not path.exists():
            ds.require(expected.get(path.stem)==digest.hexdigest(),"Missing or different "+path.stem)
            continue
        old = pd.read_parquet(path,columns=["Id"]+cols)
        ds.require(np.array_equal(old.Id,tr.Id.to_numpy()[ix]), "Frozen Id order")
        for c in cols:
            ok = np.isclose(cur[c].to_numpy(),old[c].to_numpy(np.float32),rtol=0,atol=1e-7,equal_nan=True)
            ds.require(ok.all(), f"{c}: {sum(~ok)} mismatches")
    for part, path, field in [("validation",model_dir/"validation.parquet","no_membership_top30"),
                              ("holdout",q/"test_predictions.parquet","probability")]:
        p = model.predict(X[meta[part]],num_threads=3)
        digests[part] = hashlib.sha256(np.round(p,12).astype("<f8").tobytes()+
                                       meta.Response[meta[part]].to_numpy("int8").tobytes()).hexdigest()
        if path.exists():
            old = pd.read_parquet(path)
            v5.aligned(old, meta.Id[meta[part]].to_numpy(),meta.Response[meta[part]].to_numpy())
            ds.require(np.allclose(p,old[field],rtol=0,atol=1e-12), "Score replay "+part)
        else:
            ds.require(expected.get(part)==digests[part],"Missing or different "+part)
    doubles = {}
    for a,b in [("fit","validation"), ("fit","holdout"), ("validation","holdout")]:
        for label,frame in [("Final",X),("Past",past_frame)]:
            matches = frame[meta[a]].drop_duplicates().merge(frame[meta[b]].drop_duplicates(),
                                                             on=list(frame))
            doubles[label+"_"+a+"_"+b] = len(matches)
    audit = dict(protocol="1:1", cutoffs=[c1,c2], duplicates=doubles, future=future, model_sha256=lock,
                 online_changes=changes, numeric_above95=int((~retained).sum()),
                 sample_counts={k:np.bincount(meta.Response[meta[k]]).tolist() for k in selected},
                 rows=len(X), history_reference=int(ref.sum()), digests=digests,
                 replay_rows=sum(len(selected[k]) for k in ds.ACTIVE))
    print(json.dumps(audit), flush=True)
    pd.concat([meta,X,past_frame.drop(columns=ROUTE).add_prefix("online_")],
              axis=1).to_parquet(out/"projection.parquet",index=False)
    audit["projection_sha256"] = ds.sha256(out/"projection.parquet")
    return audit



def budget_scores(y, scores):
    """Preserve the project's ceiling and deterministic random tie break."""
    out = {}
    for k in (.5, 1, 2):
        mask = v5.top_mask(scores, k)
        tp = int(y[mask].sum())
        out[str(k)] = dict(inspected=int(mask.sum()), tp=tp, precision=tp/int(mask.sum()),
                           recall=tp/int(y.sum()), mcc=float(metrics.matthews_corrcoef(y,mask)))
    return out


def interval(y, p, times, repeats=400):
    """Paired non-overlapping block bootstrap, equal end times kept together."""
    rng = np.random.default_rng(42)
    order = np.argsort(-p,kind="stable")
    score = p[order]
    group = np.r_[0,np.cumsum(np.diff(score)!=0)]
    block = np.searchsorted(np.quantile(times,np.arange(1,50)/50),times[order],side="right")
    bins = 2*group+y[order]
    size = 2*int(group[-1]+1)
    samples = []
    # Aggregate score ties once. Avoid materialising all bootstrap samples.
    use = np.flatnonzero(score>=.5)
    cut = group[use[-1]]+1 if len(use) else 0
    for _ in range(repeats):
        weight = rng.multinomial(50,np.full(50,.02))
        neg,pos = np.bincount(bins,weights=weight[block],minlength=size).reshape(-1,2).T
        n,d = int(neg.sum()),int(pos.sum())
        if not n or not d:
            continue
        fp,tp = int(neg[:cut].sum()),int(pos[:cut].sum())
        selected = fp+tp
        denom = np.sqrt(float(n*d*selected*(n+d-selected)))
        u,v = neg.cumsum(),pos.cumsum()
        samples.append([tp/max(1,selected),tp/d,2*tp/(d+selected),
                        (tp*n-fp*d)/denom if denom else 0.,
                        float((neg*(v-.5*pos)).sum()/(n*d)),
                        float((pos*v/np.maximum(u+v,1)).sum()/d)])
    return dict(zip(("precision","recall","f1","mcc","auc","ap"),
                    np.quantile(samples,[.025,.975],axis=0).T.tolist()))


def score_table(y,p,threshold=.5):
    precision, recall, _ = metrics.precision_recall_curve(y,p)
    return dict(**performance(y,p,threshold), pr_auc=float(metrics.auc(recall,precision)),
                budgets=budget_scores(y,p))


def balanced_contract(data):
    ds.require(data.Id.is_unique and np.isfinite(data.end).all(), "Invalid IDs or timestamps")
    for key, count in [("fit",5091),("validation",712),("holdout",964),("17",5091),("73",5091)]:
        ds.require(np.bincount(data.Response[data[key]]).tolist()==[count,count], "Expected 1:1 "+key)
    train = data[["fit","17","73"]].any(axis=1)
    ds.require((train.astype(int)+data.validation.astype(int)+data.holdout.astype(int)==1).all(),
               "Split overlap or extra rows")
    ds.require(data.end[train].max()<data.end[data.validation].min() and
               data.end[data.validation].max()<data.end[data.holdout].min(), "Split order")


def audit_experiment(root=ROOT, out=AUDIT):
    """Only run against a projection that passed raw replay. Test is evaluation-only."""
    import lightgbm as lgb
    import psutil
    import time
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    from sklearn import config_context
    checks = ds.read_json(out/"checks.json")
    path = out/"projection.parquet"
    file = root/"results/modeling/competition_fixed/no_membership_top30.txt"
    ds.require(ds.sha256(path)==checks["projection_sha256"] and
               check_final(file)==checks["model_sha256"] and checks["replay_rows"]==13534
               and checks["protocol"]=="1:1",
               "Complete raw audit first")
    data = pd.read_parquet(path)
    balanced_contract(data)
    frozen = lgb.Booster(model_file=str(file))
    columns = frozen.feature_name()
    inter = [c for c in columns if c.startswith("R")]
    hist = [c for c in columns if c.startswith("hist__")]
    past = ["online_"+c for c in hist]+[ROUTE]
    ds.require(len(inter)==25 and len(hist)==4 and set(columns)==set(inter+hist+[ROUTE]), "Protocol")
    fit = data[data.fit]
    test = data[data.holdout].reset_index(drop=True)
    ids = test.Id.to_numpy()
    y = test.Response.to_numpy(dtype=int)
    params = vm.defaults("lightgbm",OPTIONS)
    params.update(bagging_freq=0,bagging_fraction=1.)
    result = dict(protocol="1:1", n=len(y), positives=int(y.sum()), past=past, metrics={},
                  timings={}, groups={}, features={}, errors={}, windows={})
    cuts = np.quantile(test.end,[1/3,2/3])
    windows = np.searchsorted(cuts,test.end,side="right")
    result["end_cuts"] = cuts.tolist()
    def fit_model(frame, cols, weight=False):
        x = frame[cols].to_numpy("float32")
        labels = frame.Response.to_numpy()
        weights = np.ones(len(frame),np.float32)
        if weight:
            weights = (len(labels)/(2*np.bincount(labels)[labels])).astype(np.float32)
        train = lgb.Dataset(x,label=labels,weight=weights,feature_name=cols)
        return lgb.train(params,train,num_boost_round=140)
    def record(name,p,main=False):
        scores = score_table(y,p)
        if main:
            scores["ci95"] = interval(y,p,test.end.to_numpy())
            for missing in (True,False):
                take = test.missing.to_numpy()==missing
                result["groups"][f"{name}_missing_{missing}"] = performance(y[take],p[take],.5)
            result["windows"][name] = [performance(y[windows==i],p[windows==i],.5) for i in range(3)]
        result["metrics"][name] = scores
        print(name, scores["f1"], flush=True)
    def predict(name,frame,cols,model=None):
        tick = time.perf_counter()
        train_time = None
        if model is None:
            model = fit_model(frame,cols)
            train_time = time.perf_counter()-tick
        if name in ("Final","Past"):
            val = data[data.validation]
            result.setdefault("validation",{})[name] = performance(
                val.Response, model.predict(val[cols],num_threads=3), .5)
        tick = time.perf_counter()
        p = model.predict(test[cols],num_threads=3)
        result["timings"][name] = dict(train_s=train_time,predict_s=time.perf_counter()-tick,
                                       rss_mib=psutil.Process().memory_info().rss/2**20)
        return p
    baseline = predict("Final",fit,columns,frozen)
    # Verify training settings on the historical frozen sample before ablations.
    clone = predict("replay",fit,columns)
    ds.require(np.allclose(clone,baseline,atol=1e-12,rtol=0), "Training replay drift")
    record("Final",baseline,True)
    for name,cols in [("Past",past),("no_inter",hist+[ROUTE]),
                      ("no_history",[c for c in columns if c not in hist]),
                      ("no_route",[c for c in columns if c!=ROUTE]),("inter",inter),
                      ("history",hist),("route",[ROUTE])]:
        pred = predict(name,fit,cols)
        record(name,pred,name=="Past")
    for seed in ("17","73"):
        for name,cols in [("Final",columns),("Past",past)]:
            tag = name+"_"+seed
            record(tag,predict(tag,data[data[seed]],cols))
    # Native TreeSHAP on all balanced cases, including every FP and FN.
    z = test[columns]
    contributions = frozen.predict(z,pred_contrib=True,num_threads=3)
    ds.require(np.allclose(contributions.sum(1),frozen.predict(z,raw_score=True,num_threads=3)),
               "SHAP additivity")
    shap = contributions[:,:-1]
    truth = y
    pred = baseline
    for j,c in enumerate(columns):
        stats = []
        for i in range(3):
            keep = windows==i
            x = test.loc[keep,c]
            stats.append([int(keep.sum()),float(x.isna().mean()),
                          None if x.count()==0 else float(x.median()),
                          float(np.abs(shap[keep,j]).mean())])
        result["features"][c] = dict(mean_abs=float(np.abs(shap[:,j]).mean()),windows=stats,
                                      gain=float(frozen.feature_importance("gain")[j]))
    for tag,sel in [("FN",(truth==1)&(pred<.5)),("FP",(truth==0)&(pred>=.5))]:
        signed = shap[sel].mean(0)
        selected = np.flatnonzero(sel)
        rows = []
        for i in selected:
            j = int(np.argmax(np.abs(shap[i])))
            rows.append([int(ids[i]),float(pred[i]),columns[j],float(shap[i,j]),bool(test.missing[i])])
        result["errors"][tag] = dict(n=len(rows), cases=rows, mean_shap=dict(zip(columns,signed.tolist())),
                                     median=float(np.median(pred[sel])),
                                     single=int((z["R1__SeriesLen"].to_numpy()[sel]==1).sum()))
    # Same five variables for coursework controls. Fit preprocessing on good Fit only.
    normal = fit.loc[fit.Response==0,past]
    med = normal.median()
    ds.require(med.notna().all(), "Undefined normal median")
    scale = StandardScaler().fit(normal.fillna(med))
    a = scale.transform(normal.fillna(med))
    b = scale.transform(test[past].fillna(med))
    result["course"] = {}
    for name,model in [("IF",IsolationForest(n_estimators=100,max_samples=4096,random_state=42,n_jobs=2)),
                       ("LOF",LocalOutlierFactor(n_neighbors=20,novelty=True,n_jobs=2))]:
        with config_context(working_memory=64):
            model.fit(a)
            p = np.concatenate([-model.score_samples(block) for block in np.array_split(b,32)])
        result["course"][name] = score_table(y,p,-float(model.offset_))
        if name=="IF":
            cases = []
            for i in np.lexsort((ids,-p))[:20]:
                j = int(np.argmax(np.abs(b[i])))
                cases.append(dict(Id=int(ids[i]),label=int(y[i]),score=float(p[i]),path=int(test.path[i]),
                                  feature=past[j],z=float(b[i,j]),missing=bool(test.missing[i])))
            result["anomalies"] = cases
    train = fit.copy()
    train[past] = train[past].fillna(med)
    positives = np.random.default_rng(42).permutation(train.index[train.Response==1])
    negatives = np.random.default_rng(43).permutation(train.index[train.Response==0])
    for pct in (10,25,50,100):
        count = round(len(positives)*pct/100)
        sub = train[train.index.isin(np.r_[positives[:count],negatives[:count]])]
        model = fit_model(sub,past,True)
        p = model.predict(test[past].fillna(med),num_threads=3)
        result["course"][str(pct)] = dict(n_pos=int(sub.Response.sum()), **score_table(y,p))
    result["routes"] = []
    for route in test.path.value_counts().head(10).index:
        m = test.path==route
        result["routes"].append([int(route),int(m.sum()),int(y[m].sum())])
    result["peak_mib"] = getattr(psutil.Process().memory_info(),"peak_wset",0)/2**20
    ds.require(check_final(file)==checks["model_sha256"],"Frozen model modified")
    ds.write_json(out/"results.json",result)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Output or verification directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Only check existing scores and models")
    mode.add_argument("--audit-raw", action="store_true", help="Stream V3 CSV inputs and verify frozen predictions")
    mode.add_argument("--audit-run", action="store_true", help="Run predeclared comparisons after --audit-raw")
    args = parser.parse_args()
    if args.audit_raw:
        out = args.out or AUDIT
        raw_projection(out=out)
        ds.write_json(out/"checks.json",audit_raw(out=out))
        raise SystemExit(0)
    if args.audit_run:
        audit_experiment(out=args.out or AUDIT)
        raise SystemExit(0)
    args.out = args.out or OUT
    if not args.verify:
        run(out=args.out)
        compare_export(out=args.out)
        mine_paths(out=args.out)
    verify(out=args.out)
