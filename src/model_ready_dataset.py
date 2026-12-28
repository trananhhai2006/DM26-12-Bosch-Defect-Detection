# -*- coding: utf-8 -*-
"""Bosch V3: final, retrospective model-ready dataset.
Uses Feature Selection's frozen winner; never refits filters, vocabulary,
statistics, selection, weights or decision thresholds. Builds complete natural
Fit/Validation/internal Holdout/official Test, keyed by Id. No model training.
Requires feature_selection.py, feature_engineering.py, categorical_encoding.py
and pyarrow. The raw training label scan includes inactive rows for accounting;
purged/undated rows are excluded from all model datasets. Holdout is internal
and was explored earlier in EDA; feature availability remains unverified.
"""
import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import data_splitting as ds

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit("Install PyArrow in dm12: python -m pip install pyarrow") from exc
try:
    import categorical_encoding as ce
    import feature_selection as fs
except ImportError as exc:
    raise SystemExit("Keep feature_selection.py, feature_engineering.py and categorical_encoding.py in src.") from exc

STAGE = "model_ready_dataset"
VERSION = 1
ACTIVE = ("fit", "validation", "holdout", "test")
LABELED = ACTIVE[:3]
CODE = ce.CODE
need, log, sha, js, put_json, csv = ce.need, ce.log, ce.sha, ce.js, ce.put_json, ce.csv
manifest, verified = ce.manifest, ce.verified


def frozen_selection(info, selection_dir):
    """Resolve and verify the EXACT winning configuration and selected columns."""
    sp = selection_dir / "00_summary.json"
    s = js(sp)
    need(s["stage"] == "feature_selection" and s["status"] == "DONE"
         and s["checks_failed"] == 0, "Feature Selection must be DONE with zero failed checks")
    need(s["configuration"]["source_fingerprints"] == info["sig"]
         and s["configuration"]["upstream_file_hashes"] == info["hashes"],
         "Feature Selection lineage differs from current prerequisite files")
    sm = manifest(selection_dir, s, "09_output_manifest.csv")
    cp = verified(selection_dir, sm, "07_selected_configuration.json")
    fp = verified(selection_dir, sm, "06_selected_features.csv")
    tp = verified(selection_dir, sm, "04_feature_set_comparison.csv")
    lp = verified(selection_dir, sm, "12_trial_feature_lists.json")
    c = js(cp)
    need(c["scope"] == "RETROSPECTIVE_SELECTION_NOT_FINAL_MODEL"
         and not c["holdout_used_to_select"] and not c["official_test_used_to_select"]
         and not c["final_model_trained"], "Unexpected selection scope")
    idx = c["selected_source_indices"]
    d = info["inventory"]
    need(isinstance(idx, list) and idx and all(type(i) is int and 0 <= i < len(d) for i in idx)
         and len(set(idx)) == len(idx), "Invalid selected indices")
    selected = d.iloc[idx].reset_index(drop=True)
    need(selected.eligible.all() and selected.feature.tolist() == c["selected_source_features"]
         and len(selected) == c["source_feature_count"] == s["selected_source_features"]
         and s["raw_candidates"] == len(d), "Selected features differ from inventory")
    rep = c["encoding"]
    need(rep in ("ordinal", "frequency", "onehot") and rep == s["selected_encoding"]
         and c["winner"] == s["selected_trial"], "Winning configuration mismatch")
    a = pd.read_csv(fp)
    need(len(a) == len(selected)
         and a.selected_order.tolist() == list(range(len(selected)))
         and a.column_index.tolist() == idx
         and a.feature.tolist() == selected.feature.tolist()
         and a.kind.tolist() == selected.kind.tolist()
         and a.block.tolist() == selected.block.tolist()
         and a.array.tolist() == selected.array.tolist()
         and a.source_index.tolist() == selected.source_index.tolist(),
         "Selected-feature table differs from frozen source inventory")
    trial = pd.read_csv(tp)
    t = trial[trial.trial.eq(c["winner"])]
    need(trial.trial.is_unique and len(t) == 1
         and np.isclose(float(t.validation_ap.iloc[0]), float(c["validation_ap"]), rtol=1e-12, atol=1e-14)
         and float(t.validation_ap.iloc[0]) >= float(trial.validation_ap.max()) - 1e-14
         and t.encoding.iloc[0] == rep
         and int(t.source_features.iloc[0]) == len(selected)
         and int(t.validation_rows.iloc[0]) == info["split"]["split_rows"]["validation"],
         "Winning trial evidence mismatch")
    lists = js(lp)
    need(lists[c["winner"]]["features"] == c["selected_source_features"]
         and lists[c["winner"]]["encoding"] == rep, "Trial list mismatch")
    # Source column -> final column(s), preserving original selected order.
    plan = []
    widths = []
    for j, r in enumerate(selected.itertuples()):
        if r.kind == "nominal" and rep == "onehot":
            specs = [(f"oh__{r.feature}__code_{k}", "uint8", "onehot", k)
                     for k in range(info["cat_sizes"][r.feature])]
        elif r.kind == "nominal" and rep == "frequency":
            specs = [("freq__" + r.feature, "float32", "frequency", None)]
        elif r.kind == "nominal":
            specs = [(r.feature, "int32", "ordinal", None)]
        elif r.kind == "mask":
            specs = [(r.feature, "uint8", "missing_mask", None)]
        else:
            specs = [(r.feature, "float32", "identity", None)]
        widths.append(len(specs))
        for name, dtype, transform, code in specs:
            plan.append(dict(model_column=name, model_index=len(plan), source_feature=r.feature,
                             source_selected_index=j, block=r.block, family=r.family,
                             transform=transform, dtype=dtype, onehot_code=code,
                             nullable=transform == "identity",
                             native_categorical=transform == "ordinal"))
    columns = [q["model_column"] for q in plan]
    need(columns == c["model_columns"] and len(columns) == len(set(columns))
         == c["model_column_count"] == s["selected_model_columns"] == int(t.model_columns.iloc[0])
         and not {"Id", "Response"}.intersection(columns)
         and a.model_width.tolist() == widths, "Expanded model schema mismatch")
    selected["matrix_index"] = np.arange(len(selected), dtype=int)
    info["hashes"].update({str(p): sha(p) for p in (sp, cp, fp, tp, lp, selection_dir/"09_output_manifest.csv")})
    return s, c, selected, plan


def split_indices(info):
    result = {}
    for src, (ids, codes) in info["indices"].items():
        for g in ACTIVE:
            if g == "test" and src != "test" or g != "test" and src != "train":
                continue
            a = np.sort(ids[codes == CODE[g]].to_numpy(dtype=np.int64))
            need(len(a) == info["split"]["split_rows"][g] and len(a) > 0
                 and (np.diff(a) > 0).all(), f"Invalid frozen {g} Id count")
            result[g] = pd.Index(a)
    allids = np.concatenate([result[g].to_numpy() for g in ACTIVE])
    need(pd.Index(allids).is_unique, "Partition Id overlap")
    del allids
    return result


def read_labels(info, targets, args):
    """Account for ALL labeled rows; keep only active natural labels."""
    idx, codes = info["indices"]["train"]
    seen = np.zeros(len(idx), bool)
    counts = np.zeros(len(CODE), np.int64)
    positives = np.zeros(len(CODE), np.int64)
    data = {g: np.full(len(targets[g]), -1, np.int8) for g in LABELED}
    for df in pd.read_csv(info["raw"]["train_numeric"], usecols=["Id", "Response"],
                          dtype={"Id": "int64", "Response": "float64"},
                          chunksize=args.label_chunksize):
        ids, _, groups = ce.locate(df, idx, codes, seen)
        v = df.Response.to_numpy()
        need(np.isin(v, [0, 1]).all(), "Response must be binary and non-null")
        counts += np.bincount(groups, minlength=len(CODE))
        positives += np.bincount(groups, weights=v, minlength=len(CODE)).astype(np.int64)
        for g in LABELED:
            q = groups == CODE[g]
            if q.any():
                p = targets[g].get_indexer(ids[q])
                need((p >= 0).all() and (data[g][p] == -1).all(), "Label alignment error")
                data[g][p] = v[q].astype(np.int8)
    need(seen.all(), "Label scan does not cover frozen labeled Train")
    for g in CODE:
        if g == "test":
            continue
        need(counts[CODE[g]] == info["split"]["split_rows"][g]
             and positives[CODE[g]] == info["split"]["split_defects"][g],
             "Frozen label counts mismatch: " + g)
    for g in LABELED:
        need((data[g] >= 0).all() and data[g].sum() == info["split"]["split_defects"][g],
             "Incomplete aligned labels: " + g)
    return data


def fill_partition(info, selected, target, split, X):
    """Verify hashes and decode only selected source columns, one shard at a time."""
    inventory = info["inventory"]
    shard_count = 0
    for block, chosen in selected.groupby("block", sort=False):
        cat = block == "categorical_encoding"
        whole = inventory[inventory.block.eq(block)]
        if cat:
            meta, base, mf = info["enc_shards"], info["enc_dir"], info["enc_manifest"]
        else:
            meta = info["eng_shards"][info["eng_shards"].block.eq(block)]
            base, mf = info["eng_dir"], info["eng_manifest"]
        seen = np.zeros(len(target), bool)
        values_all = whole[whole.array.isin(["values", "ordinal"])]
        masks_all = whole[whole.array.eq("missing_bits")]
        want_v = chosen[chosen.array.isin(["values", "ordinal"])]
        want_m = chosen[chosen.array.eq("missing_bits")]
        rows = meta[meta.split.eq(split)]
        need(len(rows) > 0 and int(rows.rows.sum()) == len(target), "Missing block rows: " + block)
        for r in rows.itertuples():
            path = verified(base, mf, r.relative_path)
            need(r.sha256 == mf.loc[r.relative_path, "sha256"] and int(r.bytes) == path.stat().st_size,
                 "Inner/outer shard manifest mismatch")
            with np.load(path, allow_pickle=False) as z:
                ids = z["ids"]
                need(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
                     and len(ids) == r.rows and pd.Index(ids).is_unique, "Invalid shard Ids")
                p = target.get_indexer(ids)
                need((p >= 0).all() and not seen[p].any(), "Wrong or repeated Id: " + block + "/" + split)
                seen[p] = True
                if len(want_v):
                    a = z["ordinal" if cat else "values"]
                    need(a.shape == (len(ids), len(values_all)), "Wrong shard value shape")
                    v = a[:, want_v.source_index.to_numpy(dtype=int)]
                    if cat:
                        sizes = np.array([info["cat_sizes"][f] for f in want_v.feature])
                        need(np.issubdtype(a.dtype, np.integer) and (v >= 0).all()
                             and (v < sizes).all(), "Invalid selected ordinal codes")
                        need(split != "fit" or not (v == 1).any(), "Unexpected unseen category on Fit")
                    else:
                        need(a.dtype == np.float32 and not np.isinf(v).any(), "Invalid numerical shard values")
                    X[np.ix_(p, want_v.matrix_index.to_numpy(dtype=int))] = v
                if len(want_m):
                    mask = z["missing_bits"]
                    need(mask.dtype == np.uint8 and mask.shape == (len(ids), (len(masks_all)+7)//8),
                         "Invalid packed missing mask")
                    if len(masks_all) % 8:
                        need(not (mask[:, -1] >> (len(masks_all)%8)).any(), "Invalid mask padding")
                    # Direct bit selection avoids expanding unselected mask columns.
                    k = want_m.source_index.to_numpy(dtype=int)
                    v = (mask[:, k//8] >> (k%8)) & 1
                    X[np.ix_(p, want_m.matrix_index.to_numpy(dtype=int))] = v
            shard_count += 1
        need(seen.all(), "Incomplete Id coverage: " + block + "/" + split)
        log(f"Verified and aligned {split}/{block}: {len(target):,} rows, {len(chosen)} selected columns")
    X.flush()
    return shard_count


ARROW_TYPES = {"int64": pa.int64(), "int8": pa.int8(), "int32": pa.int32(),
               "float32": pa.float32(), "uint8": pa.uint8()}


def arrow_schema(plan, labeled):
    fields = [pa.field("Id", pa.int64(), nullable=False)]
    if labeled:
        fields.append(pa.field("Response", pa.int8(), nullable=False))
    fields += [pa.field(q["model_column"], ARROW_TYPES[q["dtype"]], nullable=q["nullable"]) for q in plan]
    return pa.schema(fields)


def make_batch(X, target, y, plan, info, lo, hi, schema):
    arrays = [pa.array(target.to_numpy()[lo:hi], type=pa.int64())]
    if y is not None:
        arrays.append(pa.array(y[lo:hi], type=pa.int8()))
    for q in plan:
        v = np.asarray(X[lo:hi, q["source_selected_index"]])
        tr = q["transform"]
        if tr == "ordinal":
            a = pa.array(v.astype(np.int32), type=pa.int32())
        elif tr == "frequency":
            a = pa.array(info["cat_freq"][q["source_feature"]][v.astype(np.int32)], type=pa.float32())
        elif tr == "onehot":
            a = pa.array((v == q["onehot_code"]).astype(np.uint8), type=pa.uint8())
        elif tr == "missing_mask":
            need(np.isin(v, [0, 1]).all(), "Nonbinary missing flag")
            a = pa.array(v.astype(np.uint8), type=pa.uint8())
        else:
            need(not np.isinf(v).any(), "Infinite numeric output")
            a = pa.array(v, type=pa.float32(), from_pandas=True)
        arrays.append(a)
    return pa.Table.from_arrays(arrays, schema=schema)


def export_parquet(path, X, target, y, plan, info, split, args):
    schema = arrow_schema(plan, y is not None)
    nulls = np.zeros(len(plan), np.int64)
    rows = len(target)
    offset = 1 + int(y is not None)
    with pq.ParquetWriter(path, schema, compression=args.compression,
                          use_dictionary=True, write_statistics=True) as writer:
        for lo in range(0, rows, args.row_group_rows):
            hi = min(lo + args.row_group_rows, rows)
            table = make_batch(X, target, y, plan, info, lo, hi, schema)
            nulls += np.array([table.column(j + offset).null_count for j in range(len(plan))], dtype=np.int64)
            writer.write_table(table, row_group_size=hi-lo)
            del table
            if lo == 0 or hi == rows or (lo//args.row_group_rows+1)%20 == 0:
                log(f"Parquet {split}: {hi:,}/{rows:,} rows written")
    # Verify actual persisted schema and each row group against the source matrix.
    f = pq.ParquetFile(path)
    try:
        need(f.schema_arrow.equals(schema, check_metadata=False)
             and f.metadata.num_rows == rows, "Parquet schema/row-count mismatch")
        lo = 0
        for k in range(f.num_row_groups):
            result = f.read_row_group(k, use_threads=True)
            hi = lo + len(result)
            expected = make_batch(X, target, y, plan, info, lo, hi, schema)
            need(result.equals(expected, check_metadata=False),
                 f"Parquet read-back differs: {split} row group {k}")
            lo = hi
            del result, expected
        need(lo == rows, "Incomplete Parquet read-back")
        n_groups = f.num_row_groups
    finally:
        f.close()
    stats = [dict(split=split, model_column=q["model_column"], dtype=q["dtype"],
                  rows=rows, physical_nulls=int(nulls[j]), physical_null_pct=100*int(nulls[j])/rows)
             for j, q in enumerate(plan)]
    return stats, n_groups


def source_category_stats(X, selected, split, args):
    """Descriptive only, never used to change the frozen feature set."""
    rows = []
    for r in selected[selected.kind.eq("nominal")].itertuples():
        missing = unseen = 0
        for lo in range(0, len(X), args.row_group_rows):
            v = X[lo:lo+args.row_group_rows, r.matrix_index]
            missing += int((v == 0).sum())
            unseen += int((v == 1).sum())
        rows.append(dict(split=split, source_feature=r.feature, rows=len(X),
                         reserved_missing_code_count=missing, reserved_unseen_code_count=unseen,
                         missing_pct=100*missing/len(X),
                         unseen_among_observed_pct=100*unseen/(len(X)-missing) if len(X)>missing else None))
    return rows


def plots(stage, datasets, plan, quality):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(stage/name, dpi=150, bbox_inches="tight")
        plt.close(fig)
        files.append(name)
    colors = ["#28739C", "#E4943D", "#318E71", "#8C70B0"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars = ax.bar([r["split"] for r in datasets], [r["rows"] for r in datasets], color=colors)
    ax.bar_label(bars, labels=[f'{r["rows"]:,}' for r in datasets], padding=4)
    ax.set_ylim(0, max(r["rows"] for r in datasets)*1.15)
    ax.set_ylabel("Products")
    ax.set_title("Model-ready partitions: original natural row counts")
    save(fig, "P01_model_ready_rows.png")
    f = pd.DataFrame(plan).groupby("family").size().sort_values()
    fig, ax = plt.subplots(figsize=(9, max(3.6, .42*len(f)+1.3)))
    b = ax.barh(f.index, f.values, color=colors[0])
    ax.bar_label(b, padding=4)
    ax.set_xlim(0, max(f)*1.16)
    ax.set_xlabel("Final model columns")
    ax.set_title("Frozen selected model columns by feature family")
    save(fig, "P02_selected_families.png")
    t = pd.DataFrame(quality).groupby("split").agg(nulls=("physical_nulls","sum"), cells=("rows","sum"))
    order = [g for g in ACTIVE if g in t.index]
    fig, ax = plt.subplots(figsize=(9,4.4))
    rates = [100*t.loc[g,"nulls"]/t.loc[g,"cells"] for g in order]
    b = ax.bar(order, rates, color=colors[:len(order)])
    ax.bar_label(b, labels=[f"{v:.2f}%" for v in rates], padding=4)
    ax.set_ylim(0, max(1,max(rates)*1.2))
    ax.set_ylabel("Physical Parquet null cells (%)")
    ax.set_title("Model matrix nulls (categorical missing code is not null)")
    save(fig,"P03_model_ready_numeric_nulls.png")
    return files


def run(args):
    start = time.time()
    root = args.root.resolve()
    prep = root / "results/data_preparation"
    raw = (args.raw_dir or root/"data/raw").resolve()
    split = (args.split_dir or prep/"data_splitting").resolve()
    missing = (args.missing_dir or prep/"missing_value_handling").resolve()
    dedup = (args.duplicate_dir or prep/"duplicate_constant_handling").resolve()
    encoding = (args.encoding_dir or prep/"categorical_encoding").resolve()
    engineering = (args.engineering_dir or prep/"feature_engineering").resolve()
    selection = (args.selection_dir or prep/"feature_selection").resolve()
    out = (args.output_dir or prep/STAGE).resolve()
    for p in (raw, split, missing, dedup, encoding, engineering, selection,
              (root/"results/data_understanding").resolve()):
        need(not (out == p or out.is_relative_to(p) or p.is_relative_to(out)), "Output overlaps source directory")
    log("Verifying upstream manifests and frozen winning Feature Selection configuration")
    info = fs.load_inputs(raw, split, missing, dedup, encoding, engineering)
    ss, chosen, selected, plan = frozen_selection(info, selection)
    targets = split_indices(info)
    config = dict(version=VERSION, source_fingerprints=info["sig"], upstream_file_hashes=info["hashes"],
                  row_group_rows=args.row_group_rows, compression=args.compression, tables_only=args.tables_only)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        need((out/"00_summary.json").is_file() and js(out/"00_summary.json").get("stage")==STAGE,
             "Refusing to overwrite non-model-ready directory")
        if not args.force:
            old = js(out/"00_summary.json")
            if old.get("status") == "DONE" and old.get("configuration") == config:
                om = manifest(out, old, "09_output_manifest.csv")
                for name in om.index:
                    verified(out, om, name)
                log("Existing DONE outputs verified")
                print(json.dumps(old,indent=2,ensure_ascii=False),flush=True)
                return
            raise FileExistsError("Existing output/config differs; use --force to back up and rebuild")
    labels = read_labels(info, targets, args)
    k, width = len(selected), len(plan)
    total = sum(len(targets[g]) for g in ACTIVE)
    # Conservative bound on temporary memmap + uncompressed output + metadata.
    scratch = 4*k*max(map(len, targets.values()))
    raw_estimated = sum(len(targets[g])*(8+int(g in LABELED)
                     +sum(np.dtype(q["dtype"]).itemsize for q in plan)) for g in ACTIVE)
    required = scratch + int(1.15*raw_estimated) + 256*1024**2
    need(shutil.disk_usage(out.parent).free >= required,
         f"Insufficient disk headroom; need about {required/1024**3:.2f} GiB free")
    log(f"Frozen winner: {chosen['winner']}; {k} source features, {width} final model columns")
    log(f"Natural rows: {total:,}; temporary disk upper estimate {required/1024**3:.2f} GiB")
    stage = Path(tempfile.mkdtemp(prefix=".model_ready_dataset_",dir=out.parent))
    (stage/"datasets").mkdir()
    work = stage/"_work"; work.mkdir()
    dataset_meta = []; quality = []; cat_quality = []; checks = []; total_shards = 0
    X = None
    def check(name, ok):
        need(bool(ok), "Verification failed: " + name)
        checks.append(dict(check=name, status="PASS"))
    try:
        check("all_upstream_summary_and_manifest_lineage_verified", True)
        check("frozen_winner_and_feature_order_match_selection", True)
        check("frozen_active_ids_unique_and_disjoint", True)
        check("all_raw_train_label_counts_match_frozen_splits", True)
        check("frozen_model_width", len(plan)==chosen["model_column_count"])
        for g in ACTIVE:
            t = targets[g]; y = labels.get(g)
            path = work/"source_values.bin"
            # Fortran order keeps a selected source column contiguous on disk.
            X = np.memmap(path,mode="w+",dtype=np.float32,shape=(len(t),k),order="F")
            try:
                shard_n = fill_partition(info,selected,t,g,X)
                total_shards += shard_n
                check(f"{g}_selected_shards_valid_and_complete_Id_coverage",True)
                cat_quality.extend(source_category_stats(X, selected, g, args))
                rel = f"datasets/{g}.parquet"
                p = stage/rel
                q, row_groups = export_parquet(p,X,t,y,plan,info,g,args)
                quality.extend(q)
                check(f"{g}_all_parquet_rows_roundtrip_equal",True)
                check(f"{g}_frozen_row_count",len(t)==info["split"]["split_rows"][g])
                check(f"{g}_all_columns_correct_order_and_dtype",True)
                if y is not None:
                    check(f"{g}_natural_binary_label_count",int(y.sum())==info["split"]["split_defects"][g])
                else:
                    check("official_test_schema_has_no_Response", "Response" not in pq.read_schema(p).names)
                dataset_meta.append(dict(split=g,relative_path=rel,rows=len(t),
                                         defects=int(y.sum()) if y is not None else None,
                                         defect_rate_pct=100*float(y.mean()) if y is not None else None,
                                         model_columns=width,physical_columns=width+1+int(y is not None),
                                         has_response=y is not None,row_groups=row_groups,
                                         selected_source_shards=shard_n,bytes=p.stat().st_size,
                                         sha256=sha(p),id_min=int(t[0]),id_max=int(t[-1])))
            finally:
                if X is not None:
                    X._mmap.close(); X=None
                gc.collect()
                if path.exists():path.unlink()
        check("purged_and_undated_rows_excluded_from_model_datasets",
              total==sum(info["split"]["split_rows"][g] for g in ACTIVE))
        check("Id_and_Response_excluded_from_model_columns",
              not {"Id","Response"}.intersection(q["model_column"] for q in plan))
        check("all_active_partitions_exported", [r["split"] for r in dataset_meta]==list(ACTIVE))
        ce.assert_inputs(info)
        check("raw_and_upstream_fingerprints_unchanged", True)
        work.rmdir()
        rows_by_split={r["split"]:r["rows"] for r in dataset_meta}
        defect_by_split={r["split"]:r["defects"] for r in dataset_meta}
        excluded={g:info["split"]["split_rows"][g] for g in CODE if g not in ACTIVE}
        schema=dict(format_version=1,scope="RETROSPECTIVE_END_OF_RECORD_NOT_DEPLOYMENT_READY",
                    selected_trial=chosen["winner"],encoding=chosen["encoding"],
                    source_features=chosen["selected_source_features"],
                    source_feature_count=k,model_column_count=width,
                    model_columns=chosen["model_columns"],
                    feature_specs=plan,
                    categorical_columns=[q["model_column"] for q in plan if q["native_categorical"]],
                    categorical_positions=[q["model_index"] for q in plan if q["native_categorical"]],
                    categorical_reserved_codes={"missing":0,"unseen":1} if chosen["encoding"]=="ordinal" else None,
                    category_sizes={r.feature:info["cat_sizes"][r.feature] for r in selected.itertuples() if r.kind=="nominal"},
                    numeric_missing="Parquet null; restored to NaN for tree models; do NOT globally impute",
                    explicit_mask_one_means="missing", id_column="Id",target_column="Response",
                    id_is_predictor=False,response_is_predictor=False,
                    row_order="ascending Id within each frozen split; not the chronological training order",
                    split_assignment_frozen=True, partitions={r["split"]:r["relative_path"] for r in dataset_meta},
                    split_rows=rows_by_split, split_defects=defect_by_split,
                    excluded_train_rows=excluded,
                    full_natural_fit=True, sampled_fit=False, resampled=False, scaled_again=False,
                    prediction_horizon_verified=False,
                    semantic_leakage_status="NOT_DETERMINED", fit_transforms_refitted=False,
                    diagnostic_selection_scope="Validation-selected; Holdout is internal and prior EDA saw full Train",
                    training_guidance="Use model_columns explicitly. Fit only on fit initially; tune on validation, lock configuration before internal holdout evaluation. Treat ordinal categorical codes as nominal, not continuous ordered measurements. Preserve missing and unknown semantics.",
                    selection_config_sha256=sha(selection/"07_selected_configuration.json"))
        csv(stage/"01_dataset_manifest.csv", dataset_meta)
        csv(stage/"02_model_feature_schema.csv", plan)
        csv(stage/"03_model_feature_quality.csv", quality)
        csv(stage/"04_category_code_diagnostics.csv", cat_quality,
            columns=["split","source_feature","rows","reserved_missing_code_count","reserved_unseen_code_count","missing_pct","unseen_among_observed_pct"])
        csv(stage/"05_validation_checks.csv",checks)
        put_json(stage/"06_model_schema.json",schema)
        put_json(stage/"07_frozen_selection.json",chosen)
        files=[] if args.tables_only else plots(stage,dataset_meta,plan,quality)
        report = f"""# Model-ready Dataset — Bosch V3
**Status:** DONE (retrospective research, not deployment approval)

- Frozen Feature Selection winner: {chosen['winner']}, {k} source features, {width} model columns, {chosen['encoding']} encoding.
- Complete natural partitions, not the diagnostic sampled Fit. No resampling, scaling, imputation, supervised encoding, feature selection, fitting, or model evaluation here.
- Frozen Id alignment, source shard SHA-256 checks, exact selected feature order and typed Parquet row-group read-back verified. Id sorted within each partition, not chronological by Id.
- Train partitions: Fit {rows_by_split['fit']:,}, Validation {rows_by_split['validation']:,}, internal Holdout {rows_by_split['holdout']:,}; official Test {rows_by_split['test']:,} unlabeled.
- Defects: Fit {defect_by_split['fit']:,}, Validation {defect_by_split['validation']:,}, Holdout {defect_by_split['holdout']:,}. Labels kept at natural prevalence.
- Excluded Train partitions: {json.dumps(excluded)}; no reassignment.
- Id and Response are not predictors. Read 06_model_schema.json and select its model_columns in exact order. Ordinal codes are nominal categorical variables; retain 0=missing, 1=unseen. Frequency/one-hot (if selected) use the same frozen Fit vocabulary.
- Numeric NaN represented as Parquet null; no global fill. Native tree handling recommended. Explicit missing masks stored uint8.
- Feature quality and unseen-category statistics are descriptive only. No selection based on Holdout or Test.
- Holdout labels are now exported but not evaluated. Internal Holdout is not pristine external evidence because earlier EDA explored full Train. Tune using Validation only; lock settings before final Holdout evaluation.
- Prediction horizon, semantic leakage and production availability remain NOT verified. This is an end-of-record research artifact; no deployed predictive claim.
- Technical checks: {len(checks)}/{len(checks)} PASS.
"""
        (stage/"MODEL_READY_DATASET_REPORT.md").write_text(report,encoding="utf-8")
        # A manifest is written after every other artifact is complete.
        artifact_rows=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,
                            sha256=next((r["sha256"] for r in dataset_meta
                                         if r["relative_path"]==p.relative_to(stage).as_posix()),None) or sha(p))
                       for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",artifact_rows)
        summary=dict(status="DONE",stage=STAGE,selected_trial=chosen["winner"],
                     selected_encoding=chosen["encoding"],selected_source_features=k,model_columns=width,
                     native_categorical_columns=len(schema["categorical_columns"]),
                     split_rows=rows_by_split,split_defects=defect_by_split,
                     excluded_train_rows=excluded,excluded_train_rows_total=sum(excluded.values()),
                     total_model_ready_rows=total,verified_source_shards=total_shards,
                     parquet_bytes=sum(r["bytes"] for r in dataset_meta),
                     parquet_gib=round(sum(r["bytes"] for r in dataset_meta)/1024**3,4),
                     parquet_roundtrip_verified=True,full_natural_fit=True,
                     no_resampling=True,fit_transforms_refitted=False,models_trained=False,
                     holdout_labels_exported=True,holdout_evaluated=False,
                     official_test_labeled=False,semantic_leakage_status="NOT_DETERMINED",
                     prediction_horizon_verified=False,checks_passed=len(checks),checks_failed=0,
                     plots=files,configuration=config,
                     output_manifest_sha256=sha(stage/"09_output_manifest.csv"),seconds=round(time.time()-start,2))
        put_json(stage/"00_summary.json",summary)
        ce.assert_inputs(info)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup already exists")
            out.rename(backup)
        try:
            stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Prior results kept at "+str(backup))
        log(f"DONE: {len(checks)}/{len(checks)} checks; {out}")
        print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    finally:
        if X is not None:X._mmap.close()
        gc.collect()
        if stage.exists():shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    for name in ("raw-dir","split-dir","missing-dir","duplicate-dir","encoding-dir",
                 "engineering-dir","selection-dir","output-dir"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--label-chunksize",type=int,default=50000)
    p.add_argument("--row-group-rows",type=int,default=10000,
                   help="RAM-bounded Parquet write/readback rows per group")
    p.add_argument("--compression",choices=["zstd","snappy","gzip","none"],default="zstd")
    p.add_argument("--tables-only",action="store_true",help="Skip plots; still export and verify Parquet")
    p.add_argument("--force",action="store_true",help="Back up previous outputs and rebuild")
    a=p.parse_args()
    try:
        need(a.label_chunksize>0 and a.row_group_rows>0,"Chunk sizes must be positive")
        run(a)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as exc:
        log("FAILED: "+str(exc))
        raise SystemExit(2) from exc

def export_balanced_dataset(root, seed=42):
    source = (
        root / "results/data_preparation"
        / "model_ready_dataset/datasets"
    )

    output = (
        root / "results/data_preparation"
        / "balanced_1_1/datasets"
    )

    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    summary = []

    for split in ("fit", "validation", "holdout"):

        path = source / f"{split}.parquet"

        # Chỉ đọc nhãn trước để tiết kiệm RAM
        labels = pq.read_table(
            path, columns=["Response"]
        ).column("Response").to_numpy()

        good = np.flatnonzero(labels == 0)
        defect = np.flatnonzero(labels == 1)

        need(
            0 < len(defect) <= len(good),
            f"Invalid class distribution: {split}"
        )

        indices = ds.sample_good(labels, rng)

        target = output / f"{split}.parquet"

        # Đọc từng batch, không nạp toàn bộ dataset vào RAM
        reader = pq.ParquetFile(path)

        offset = 0

        with pq.ParquetWriter(
            target,
            reader.schema_arrow,
            compression="zstd"
        ) as writer:

            for batch in reader.iter_batches(
                batch_size=10000
            ):
                end = offset + batch.num_rows

                lo = np.searchsorted(indices, offset)
                hi = np.searchsorted(indices, end)

                local = indices[lo:hi] - offset

                if len(local):
                    table = pa.Table.from_batches([batch])

                    writer.write_table(
                        table.take(pa.array(local))
                    )

                offset = end

        reader.close()

        check = pq.read_table(
            target,
            columns=["Response"]
        ).column("Response").to_numpy()

        n_good = int((check == 0).sum())
        n_defect = int((check == 1).sum())

        need(
            n_good == n_defect == len(defect),
            f"Balance failed: {split}"
        )

        log("=" * 60)
        log(f"SPLIT: {split.upper()}")
        log(f"Before: Good={len(good):,}")
        log(f"Before: Defect={len(defect):,}")
        log(f"After: Good={n_good:,}")
        log(f"After: Defect={n_defect:,}")
        log(f"Balanced rows: {len(check):,}")

        summary.append({
            "split": split,
            "original_rows": len(labels),
            "balanced_rows": len(check),
            "good": n_good,
            "defect": n_defect,
            "defect_rate": 0.5
        })

    pd.DataFrame(summary).to_csv(
        output.parent / "balance_summary.csv",
        index=False
    )

    log("ALL LABELED DATASETS BALANCED 1:1")
    
if __name__=="__main__":
    main()
