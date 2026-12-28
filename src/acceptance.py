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


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="New directory for training or existing results to verify")
    parser.add_argument("--verify", action="store_true", help="Only check existing scores and models")
    args = parser.parse_args()
    if not args.verify:
        run(out=args.out)
        compare_export(out=args.out)
        mine_paths(out=args.out)
    verify(out=args.out)
