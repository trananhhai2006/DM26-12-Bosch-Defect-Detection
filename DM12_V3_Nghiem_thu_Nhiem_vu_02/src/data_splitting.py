# -*- coding: utf-8 -*-
"""Bosch V3 - Data Preparation 01: chronological split manifest.

Run from project: python -u src/data_splitting.py
Requires numpy and pandas. matplotlib optional for report plots.
Uses verified EDA cache metadata where available; raw CSV chunk fallback.
No feature transformation, resampling, model fitting, or raw-file changes.

Split: Fit 60%, Validation 20%, internal Holdout 20% of dated labeled Train
before purging. Equal first-Date timestamps remain in the same time cohort.
Purging removes products crossing the next boundary from earlier cohorts.
Official unlabeled Test remains separate. Holdout was previously explored in
EDA; it is NOT an independently untouched final evaluation set.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = 1
MODS = ("numeric", "categorical", "date")
GROUPS = ("fit", "validation", "holdout", "purged_fit",
          "purged_validation", "undated_train", "test")
ACTIVE = ("fit", "validation", "holdout")
DATE_RE = re.compile(r"^L\d+_S\d+_D\d+$")
FEATURE_RE = re.compile(r"^L\d+_S\d+_F\d+$")


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def fingerprint(path):
    s = path.stat()
    return [str(path.resolve()), s.st_size, s.st_mtime_ns]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def csv(path, data, columns=None):
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=columns)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def validate_ids(ids, name):
    require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer),
            f"{name}: Id is not a one-dimensional integer array")
    require(len(ids) > 0 and pd.Index(ids).is_unique,
            f"{name}: empty or duplicate Ids")
    return ids.astype(np.int64, copy=False)


def align(reference, ids, name, *arrays):
    ids = validate_ids(ids, name)
    require(len(ids) == len(reference),
            f"{name}: row count disagrees with Numeric")
    ix = pd.Index(ids).get_indexer(reference)
    require(not (ix < 0).any(), f"{name}: Id set differs from Numeric")
    require(all(v.ndim == 1 and len(v) == len(ids) for v in arrays),
            f"{name}: inconsistent cache array shapes")
    return tuple(v[ix] for v in arrays)


def schema(path, split, mode):
    h = list(pd.read_csv(path, nrows=0).columns)
    required = {"Id", "Response"} if (split, mode) == ("train", "numeric") else {"Id"}
    require(required.issubset(h), f"{path.name}: missing Id/Response")
    features = [f for f in h if f not in required]
    pattern = DATE_RE if mode == "date" else FEATURE_RE
    require(features and all(pattern.fullmatch(f) for f in features)
            and len(h) == len(set(h)),
            f"{path.name}: unexpected, duplicate or label columns")
    return features


def cache_arrays(candidates, keys, refresh):
    """Read only necessary NPZ members; never load feature values/vocab/target encodings."""
    if refresh:
        return None, None
    for path, validate_signature in candidates:
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as z:
                sig = json.loads(str(z["signature"].item()))
                if not validate_signature(sig):
                    log("Ignoring stale cache: " + str(path))
                    continue
                arr = {k: z[k] for k in keys}
            log("Reusing " + str(path))
            return arr, str(path)
        except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
            log(f"Ignoring unreadable cache {path.name}: {exc}")
    return None, None


def raw_ids(path, labeled, chunksize):
    log(f"Scanning {path.name}: Id" + (" + Response" if labeled else ""))
    ids, ys = [], []
    cols = ["Id", "Response"] if labeled else ["Id"]
    dtype = {"Id": "int64"}
    if labeled:
        # Validate in a wide dtype before narrowing, to avoid int8 wrap.
        dtype["Response"] = "float64"
    for i, df in enumerate(pd.read_csv(path, usecols=cols, dtype=dtype,
                                      chunksize=chunksize), 1):
        ids.append(df.Id.to_numpy(copy=True))
        if labeled:
            require(df.Response.isin([0, 1]).all(),
                    f"{path.name}: Response must be exactly 0 or 1")
            ys.append(df.Response.to_numpy(dtype=np.int8))
        if i == 1 or i % 25 == 0:
            log(f"{path.name}: chunk {i}")
    require(bool(ids), f"No rows in {path}")
    z = {"ids": np.concatenate(ids)}
    if labeled:
        z["y"] = np.concatenate(ys)
    return z


def raw_date(path, features, chunksize):
    log(f"Scanning {path.name}: per-product min/max recorded Date (chunked)")
    ids, first, last = [], [], []
    dtype = {"Id": "int64", **dict.fromkeys(features, "float64")}
    for i, df in enumerate(pd.read_csv(path, usecols=["Id", *features],
                                      dtype=dtype, chunksize=chunksize), 1):
        x = df[features].to_numpy(copy=False)
        good = np.isfinite(x)
        lo = np.where(good, x, np.inf).min(axis=1)
        hi = np.where(good, x, -np.inf).max(axis=1)
        lo[~np.isfinite(lo)] = np.nan
        hi[~np.isfinite(hi)] = np.nan
        ids.append(df.Id.to_numpy(copy=True))
        first.append(lo)
        last.append(hi)
        if i == 1 or i % 10 == 0:
            log(f"{path.name}: chunk {i}")
    require(bool(ids), f"No rows in {path}")
    return dict(ids=np.concatenate(ids), first=np.concatenate(first), last=np.concatenate(last))


def load_data(args, sources, headers, fp):
    base = args.root / "results/data_understanding"
    cm = base / "cross_modality_analysis/cache"
    da = base / "date_analysis/cache"
    ca = base / "categorical_analysis_extra/cache"
    provenance = []
    blocks = {}
    for split in ("train", "test"):
        labeled = split == "train"
        key = f"{split}_numeric"
        p = sources[key]
        sig = fp[key]
        candidates = []
        if labeled:
            for cp in (da / "labels.npz", ca / "labels.npz"):
                candidates.append((cp, lambda s: s.get("version") == 1
                                   and s.get("numeric") == sig))
        candidates.append((cm / f"{split}_numeric.npz",
                           lambda s: s.get("version") == 1
                           and s.get("source") == sig
                           and s.get("train") is labeled
                           and bool(s.get("cols"))
                           and set(s["cols"]) <= set(headers[key])))
        n, origin = cache_arrays(candidates, ["ids", "y"] if labeled else ["ids"],
                                 args.refresh_cache)
        if n is None:
            n = raw_ids(p, labeled, args.id_chunksize)
            origin = str(p)
        ids = validate_ids(n["ids"], key)
        if labeled:
            y = n["y"]
            require(y.ndim == 1 and len(y) == len(ids) and np.isin(y, [0, 1]).all(),
                    "Invalid label vector")
            y = y.astype(np.int8, copy=False)
        else:
            y = None
        provenance.append(dict(source=key, path=str(p), method="raw_csv" if origin == str(p) else "verified_cache_metadata",
                               input_used=origin, rows=len(ids), features=len(headers[key]),
                               size_bytes=sig[1], mtime_ns=sig[2]))

        # Confirm Categorical Id coverage without loading any values.
        key = f"{split}_categorical"
        p = sources[key]
        sig = fp[key]
        c, origin = cache_arrays([
            (ca / f"{split}_selected.npz", lambda s: s.get("version") == 1
             and s.get("source") == sig and bool(s.get("features"))
             and set(s["features"]) <= set(headers[key])),
            (cm / f"{split}_categorical.npz", lambda s: s.get("version") == 1
             and s.get("source") == sig and bool(s.get("cols"))
             and set(s["cols"]) <= set(headers[key]))
        ], ["ids"], args.refresh_cache)
        if c is None:
            c = raw_ids(p, False, args.id_chunksize)
            origin = str(p)
        align(ids, c["ids"], key)
        provenance.append(dict(source=key, path=str(p), method="raw_csv" if origin == str(p) else "verified_cache_metadata",
                               input_used=origin, rows=len(ids), features=len(headers[key]),
                               size_bytes=sig[1], mtime_ns=sig[2]))
        del c

        key = f"{split}_date"
        p = sources[key]
        sig = fp[key]
        d, origin = cache_arrays([
            (da / f"{split}_date_aggregates.npz",
             lambda s: s.get("version") == 1 and s.get("date") == sig
             and s.get("features") == headers[key]
             and s.get("labels") == (fp["train_numeric"] if labeled else None))
        ], ["ids", "first", "last"], args.refresh_cache)
        if d is None:
            d = raw_date(p, headers[key], args.date_chunksize)
            origin = str(p)
        first, last = align(ids, d["ids"], key, d["first"], d["last"])
        first, last = first.astype(float, copy=False), last.astype(float, copy=False)
        require(not np.isinf(first).any() and not np.isinf(last).any(),
                f"{key}: infinite cached Date bounds")
        known = np.isfinite(first)
        require(np.array_equal(known, np.isfinite(last))
                and np.all(last[known] >= first[known]),
                f"{key}: inconsistent first/last Date")
        provenance.append(dict(source=key, path=str(p), method="raw_csv" if origin == str(p) else "verified_cache_metadata",
                               input_used=origin, rows=len(ids), features=len(headers[key]),
                               size_bytes=sig[1], mtime_ns=sig[2]))
        blocks[split] = dict(ids=ids, y=y, first=first, last=last)
        del d
    require(not pd.Index(blocks["train"]["ids"]).isin(blocks["test"]["ids"]).any(),
            "Official Train and Test overlap by Id")
    require(all(fingerprint(p) == fp[k] for k, p in sources.items()),
            "Raw sources changed during processing")
    return blocks, provenance


def sample_good(y, rng):
    """Keep all defects and sample good products once, preserving row order."""
    y = np.asarray(y)
    require(y.ndim == 1 and np.isin(y, [0, 1]).all(), "Expected binary labels")
    good, defect = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    require(0 < len(defect) <= len(good), "Insufficient class support for 1:1")
    return np.sort(np.r_[defect, rng.choice(good, len(defect), replace=False)])


def make_splits(train, fit_frac, val_frac, margin):
    first, last = train["first"], train["last"]
    dated = np.isfinite(first)
    require(dated.sum() >= 3, "Too few dated rows")
    # Use observed timestamp quantiles, not labels or official Test.
    # Equal timestamps are never arbitrarily assigned to different base cohorts.
    cut1, cut2 = map(float, np.quantile(first[dated],
                                        [fit_frac, fit_frac + val_frac], method="higher"))
    require(cut1 < cut2, "Boundary timestamps coincide; choose a feasible chronological split")
    before = dated & (first < cut1)
    middle = dated & (first >= cut1) & (first < cut2)
    after = dated & (first >= cut2)
    purge_fit = before & (last >= cut1 - margin)
    purge_val = middle & (last >= cut2 - margin)
    masks = dict(fit=before & ~purge_fit,
                 validation=middle & ~purge_val,
                 holdout=after,
                 purged_fit=purge_fit,
                 purged_validation=purge_val,
                 undated_train=~dated)
    return masks, cut1, cut2


def describe(name, data, mask, denominator, pre_rows=None):
    y = data["y"]
    f, l = data["first"][mask], data["last"][mask]
    n = int(mask.sum())
    dated = np.isfinite(f)
    k = int(y[mask].sum()) if y is not None else None
    return dict(split=name, rows=n, defects=k,
                nondefects=n-k if k is not None else None,
                defect_rate_pct=100*k/n if k is not None and n else None,
                share_of_source_pct=100*n/denominator,
                rows_before_purge=pre_rows,
                dated_rows=int(dated.sum()), undated_rows=n-int(dated.sum()),
                first_min=float(f[dated].min()) if dated.any() else None,
                first_max=float(f[dated].max()) if dated.any() else None,
                last_max=float(l[dated].max()) if dated.any() else None)


def audit_splits(train, test, masks, c1, c2, margin, min_defects):
    y, first, last = train["y"], train["first"], train["last"]
    checks = []
    def add(name, ok, detail=""):
        checks.append(dict(check=name, status="PASS" if ok else "FAIL", details=str(detail)))
    counts = sum(m.astype(np.int8) for m in masks.values())
    add("each_train_id_assigned_once", np.all(counts == 1), f"Train rows={len(y)}")
    add("all_dated_or_undated_preserved",
        sum(int(m.sum()) for m in masks.values()) == len(y))
    add("all_train_labels_accounted_for",
        sum(int(y[m].sum()) for m in masks.values()) == int(y.sum()), f"Defects={int(y.sum())}")
    add("train_test_disjoint", not pd.Index(train["ids"]).isin(test["ids"]).any())
    add("official_test_unlabeled", test["y"] is None, f"Test rows={len(test['ids'])}")
    add("fit_ends_before_validation_boundary", np.all(last[masks["fit"]] < c1-margin),
        f"last < {c1-margin}")
    add("validation_ends_before_holdout_boundary", np.all(last[masks["validation"]] < c2-margin),
        f"last < {c2-margin}")
    add("validation_first_in_own_period", np.all((first[masks["validation"]] >= c1)
                                                  & (first[masks["validation"]] < c2)))
    add("holdout_first_at_or_after_boundary", np.all(first[masks["holdout"]] >= c2))
    add("fit_first_before_boundary", np.all(first[masks["fit"]] < c1))
    add("purged_fit_all_cross_boundary_or_margin",
        np.all(last[masks["purged_fit"]] >= c1-margin))
    add("purged_validation_all_cross_boundary_or_margin",
        np.all(last[masks["purged_validation"]] >= c2-margin))
    add("undated_train_separate", np.array_equal(masks["undated_train"], ~np.isfinite(first)))
    for name in ACTIVE:
        n = int(masks[name].sum()); k = int(y[masks[name]].sum())
        add(f"{name}_class_support", k >= min_defects and n-k >= min_defects,
            f"rows={n}, defects={k}, nondefects={n-k}; minimum per class={min_defects}")
    # Explicitly check retained time-order, avoiding all-true empty-array checks.
    for a,b in (("fit","validation"),("validation","holdout"),("fit","holdout")):
        if masks[a].any() and masks[b].any():
            end = float(last[masks[a]].max()); start = float(first[masks[b]].min())
            add(f"{a}_last_before_{b}_first", end < start, f"{end} < {start}")
        else:
            add(f"{a}_last_before_{b}_first", False, "Empty cohort")
    return checks


def test_time_summary(test, cut1, cut2):
    f = test["first"]
    dated = np.isfinite(f)
    ms = {
        "before_fit_validation_boundary": dated & (f < cut1),
        "validation_period": dated & (f >= cut1) & (f < cut2),
        "at_or_after_holdout_boundary": dated & (f >= cut2),
        "undated": ~dated
    }
    return [dict(period=k, rows=int(m.sum()), share_pct=100*float(m.mean()),
                 note="Official Test only; descriptive, no labels, never sets split thresholds")
            for k,m in ms.items()]


def make_plots(out, rows, train, masks, c1, c2):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib unavailable; CSV/JSON still complete")
        return []
    named = ["fit","validation","holdout"]
    r = {x["split"]: x for x in rows}
    colors = ["#2675a5", "#e5923b", "#31926d"]
    paths = []
    fig, ax = plt.subplots(figsize=(9, 5))
    rates = [r[k]["defect_rate_pct"] for k in named]
    bars = ax.bar(named, rates, color=colors)
    ax.bar_label(bars, fmt="%.3f%%", padding=4)
    ax.axhline(100*train["y"].mean(), color="#ab464a", ls="--", label="Full labeled Train rate")
    ax.set(title="Chronological split: natural defect prevalence", ylabel="Defect rate (%)")
    ax.set_ylim(0, max(rates)*1.25)
    ax.legend()
    fig.tight_layout(); fig.savefig(out/"P01_split_prevalence.png", dpi=150)
    plt.close(fig); paths.append("P01_split_prevalence.png")

    groups = ["fit","validation","holdout","purged_fit","purged_validation","undated_train"]
    fig, ax = plt.subplots(figsize=(10,5))
    bars = ax.barh(groups[::-1], [r[k]["rows"] for k in groups[::-1]],
                   color=["#a0a0a0","#ca6262","#ca6262",*colors[::-1]])
    ax.bar_label(bars, labels=[f"{r[k]['rows']:,}" for k in groups[::-1]], padding=4)
    ax.set_xlim(0,max(r[k]["rows"] for k in groups)*1.22)
    ax.set(title="Labeled Train partition accounting", xlabel="Products")
    fig.tight_layout(); fig.savefig(out/"P02_split_sizes.png", dpi=150)
    plt.close(fig); paths.append("P02_split_sizes.png")

    # Only recorded earliest/latest bounds, not physical production or label times.
    fig, ax = plt.subplots(figsize=(10,4.4))
    for i,k in enumerate(named):
        lo, hi = r[k]["first_min"], r[k]["last_max"]
        ax.hlines(i, lo, hi, lw=8, color=colors[i])
        ax.plot([lo,hi], [i,i], "|", color="#222222", markersize=11)
    ax.axvline(c1, color="#333333", linestyle="--", label="Split boundaries")
    ax.axvline(c2, color="#333333", linestyle="--")
    ax.set(yticks=range(3), yticklabels=named, xlabel="Anonymous Date units",
           title="Retained product time bounds after purging")
    ax.legend();fig.tight_layout();fig.savefig(out/"P03_temporal_boundaries.png", dpi=150)
    plt.close(fig);paths.append("P03_temporal_boundaries.png")
    return paths


def report_text(summary, rows):
    r = ["# Data Splitting — Bosch V3", "", "**Status:** "+summary["status"], "",
         "## Phương pháp", "",
         "- Chia theo earliest recorded Date của labeled Train; không dùng nhãn để cân bằng/chọn mốc.",
         "- Giữ toàn bộ sản phẩm cùng first Date trong cùng nhóm thời gian ban đầu.",
         "- Purge nhóm Fit/Validation khi last recorded Date chạm hoặc vượt mốc kế tiếp (gồm margin nếu đặt).",
         "- Undated và purged là nhóm lưu riêng, không bị xóa trong dữ liệu gốc.",
         "- Official Test không nhãn, giữ nguyên và không xác định mốc chia.",
         "- Holdout nội bộ đã được xem qua trong EDA trước đó; không phải đánh giá độc lập hoàn toàn.",
         "- Last recorded Date không xác minh thời điểm Response đã biết. Prediction horizon vẫn cần xác minh.",
         "", "## Kết quả", "",
         "| Nhóm | Sản phẩm | Lỗi | Tỷ lệ lỗi (%) |",
         "| --- | ---: | ---: | ---: |"]
    for x in rows:
        y = "N/A" if x["defects"] is None else f"{x['defects']:,}"
        rate = "N/A" if x["defect_rate_pct"] is None else f"{x['defect_rate_pct']:.6f}"
        r.append(f"| {x['split']} | {x['rows']:,} | {y} | {rate} |")
    r += ["", "## Mốc chia", "",
          f"- Fit/Validation: {summary['fit_validation_cutoff']}",
          f"- Validation/Holdout: {summary['validation_holdout_cutoff']}",
          f"- Purge margin: {summary['purge_margin_date_units']} (Date units ẩn danh)",
          "", "## Quy ước dùng ở bước sau", "",
          "- Chỉ dùng ids/fit.csv để fit imputation, vocabulary, scaler, selection, resampling và mô hình.",
          "- Dùng ids/validation.csv để đánh giá/chọn cấu hình, giữ ids/holdout.csv để đánh giá cuối quy trình nội bộ.",
          "- Dùng Id làm khóa join, không dùng Id/split/Response làm đặc trưng.",
          "- Không đọc nhãn holdout để tối ưu; không dùng purged hoặc undated trong pipeline mặc định.",
          "- Trước khi dùng manifest, kiểm tra 00_summary.json status DONE và hash các file ở 06_output_manifest.csv.",
          "- Dùng nguồn dữ liệu gốc để fit biến đổi trên fit; cache EDA có thể chứa vocabulary/encoding toàn Train/Test nên không tái sử dụng giá trị đặc trưng.",
          "- Không khẳng định an toàn leakage nghiệp vụ dựa riêng trên purging.", ""]
    return "\n".join(r)


def run(args):
    start = time.time()
    args.root = args.root.resolve()
    raw = args.raw_dir.resolve() if args.raw_dir else args.root/"data/raw"
    out = args.output_dir.resolve() if args.output_dir else args.root/"results/data_preparation/data_splitting"
    eda = args.root/"results/data_understanding/eda_final_conclusion/00_summary.json"
    require(eda.is_file(), "Run eda_final_conclusion.py before data splitting")
    es = read_json(eda)
    require(es.get("status") == "DONE" and not es.get("consistency_warnings"),
            "EDA must be DONE with no consistency warnings")
    require(es.get("stages_with_evidence") == es.get("stages_expected") == 10,
            "Expected 10 EDA stages")
    sources = {f"{s}_{m}": raw/f"{s}_{m}.csv"
               for s in ("train","test") for m in MODS}
    fp = {k:fingerprint(p) for k,p in sources.items()}
    headers = {k:schema(p,*k.split("_",1)) for k,p in sources.items()}
    for m in MODS:
        require(set(headers["train_"+m]) == set(headers["test_"+m]),
                f"Train/Test {m} schema mismatch")
    require(sum(len(headers["train_"+m]) for m in MODS) == es["raw_features"],
            "Raw feature count differs from finalized EDA")
    config = dict(version=VERSION, fit_fraction=args.fit_fraction,
                  validation_fraction=args.validation_fraction, purge_margin=args.purge_margin,
                  min_defects=args.min_defects, tables_only=args.tables_only, source_fingerprints=fp,
                  eda_summary_sha256=sha256(eda))
    # Prevent accidental replacement of raw data or EDA directories.
    eda_base = eda.parent.parent.resolve()
    for protected in (raw.resolve(), eda_base):
        require(not (out == protected or out.is_relative_to(protected)
                     or protected.is_relative_to(out)),
                "Output directory must be separate from raw and EDA data")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and args.force:
        prior=out/"00_summary.json"
        require(prior.is_file() and isinstance(read_json(prior).get("configuration"),dict)
                and "fit_validation_cutoff" in read_json(prior),
                "--force only replaces a previous data_splitting output")
    if out.exists() and not args.force:
        previous = out/"00_summary.json"
        manifest = out/"06_output_manifest.csv"
        if previous.is_file() and manifest.is_file():
            ps = read_json(previous)
            if (ps.get("status") == "DONE" and ps.get("configuration") == config
                    and ps.get("output_manifest_sha256") == sha256(manifest) and not args.refresh_cache):
                m = pd.read_csv(manifest)
                required_files = {"01_split_manifest.csv","02_split_summary.csv","03_boundaries.csv",
                                  "04_validation_checks.csv","05_source_manifest.csv",
                                  "07_test_time_coverage.csv","DATA_SPLITTING_REPORT.md",
                                  *("ids/"+k+".csv" for k in GROUPS)}
                names = set(m.relative_path)
                if required_files <= names and not m.relative_path.duplicated().any() and all(
                    (out/r.relative_path).resolve().is_relative_to(out.resolve())
                    and (out/r.relative_path).is_file()
                    and sha256(out/r.relative_path) == r.sha256 for r in m.itertuples()):
                    log("Existing DONE manifest verified, no changes made")
                    print(json.dumps(ps,indent=2,ensure_ascii=False),flush=True)
                    return
        raise FileExistsError(f"{out} exists with different/unverified output. "
                              "Use --force to preserve a backup and rebuild; downstream outputs must be rebuilt.")
    log("Loading and aligning six source tables by Id")
    blocks, sources_report = load_data(args, sources, headers, fp)
    tr, te = blocks["train"], blocks["test"]
    require(len(tr["ids"]) == es["train_rows"] and len(te["ids"]) == es["test_rows"]
            and int(tr["y"].sum()) == es["train_defects"],
            "Train/Test population or defect count differs from finalized EDA")
    masks,c1,c2 = make_splits(tr,args.fit_fraction,args.validation_fraction,args.purge_margin)
    checks = audit_splits(tr,te,masks,c1,c2,args.purge_margin,args.min_defects)
    failed = [x for x in checks if x["status"] != "PASS"]
    if failed:
        raise ValueError("Split checks failed: " + json.dumps(failed, ensure_ascii=False))
    log(f"Boundaries {c1:g}, {c2:g}; all {len(checks)} split checks PASS")

    rows=[]
    dated_n = int(np.isfinite(tr["first"]).sum())
    for name in GROUPS:
        if name=="test":
            rows.append(describe(name,te,np.ones(len(te["ids"]),bool),len(te["ids"])))
        else:
            pre = int(masks[name].sum())
            if name=="fit": pre+=int(masks["purged_fit"].sum())
            if name=="validation": pre+=int(masks["purged_validation"].sum())
            rows.append(describe(name,tr,masks[name],len(tr["ids"]),
                                 pre if name in ACTIVE else None))
    one = {r["split"]:r for r in rows}
    for k in ACTIVE:
        log(f"{k}: {one[k]['rows']:,} products, {one[k]['defects']:,} defects")

    # Build in a fresh same-volume staging directory. Previous finalized output
    # remains intact if data loading or writing fails.
    stage = Path(tempfile.mkdtemp(prefix=".data_splitting_",dir=out.parent))
    try:
        ids_dir = stage/"ids"; ids_dir.mkdir()
        parts = np.full(len(tr["ids"]), "", dtype="<U20")
        for name, mask in masks.items():
            parts[mask]=name
            csv(ids_dir/(name+".csv"),pd.DataFrame({"Id":np.sort(tr["ids"][mask])}))
        csv(ids_dir/"test.csv",pd.DataFrame({"Id":np.sort(te["ids"])}))
        common = pd.concat([
            pd.DataFrame(dict(Id=tr["ids"],split=parts,source="train")),
            pd.DataFrame(dict(Id=te["ids"],split="test",source="test"))
        ],ignore_index=True)
        require(common.Id.is_unique and len(common)==len(tr["ids"])+len(te["ids"]),
                "Combined split manifest invalid")
        # No per-Id labels, timestamps, feature values or label encodings exported.
        csv(stage/"01_split_manifest.csv",common.sort_values("Id"))
        csv(stage/"02_split_summary.csv",rows)
        boundary_rows=[]
        for name,c,target,earlier,purged in [
            ("fit_to_validation",c1,args.fit_fraction,"fit","purged_fit"),
            ("validation_to_holdout",c2,args.fit_fraction+args.validation_fraction,"validation","purged_validation")]:
            boundary_rows.append(dict(boundary=name,cutoff_date=c,target_cumulative_fraction=target,
                dated_train_first_before=int((tr["first"]<c).sum()),
                first_date_equal_cutoff=int((tr["first"]==c).sum()),
                effective_cumulative_fraction=float((tr["first"]<c).sum()/dated_n),
                earlier_retained_rows=one[earlier]["rows"],earlier_retained_last_max=one[earlier]["last_max"],
                purged_rows=one[purged]["rows"],purged_defects=one[purged]["defects"],
                purge_margin_date_units=args.purge_margin))
        csv(stage/"03_boundaries.csv",boundary_rows)
        csv(stage/"04_validation_checks.csv",checks)
        csv(stage/"05_source_manifest.csv",sources_report)
        csv(stage/"07_test_time_coverage.csv",test_time_summary(te,c1,c2))
        plots = [] if args.tables_only else make_plots(stage,rows,tr,masks,c1,c2)
        result = dict(status="DONE", train_rows=len(tr["ids"]),train_defects=int(tr["y"].sum()),
            test_rows=len(te["ids"]),raw_features=es["raw_features"],dated_train_rows=dated_n,
            fit_validation_cutoff=c1,validation_holdout_cutoff=c2,purge_margin_date_units=args.purge_margin,
            target_fractions_before_purge=dict(fit=args.fit_fraction,
                validation=args.validation_fraction,holdout=1-args.fit_fraction-args.validation_fraction),
            split_rows={k:one[k]["rows"] for k in GROUPS},
            split_defects={k:one[k]["defects"] for k in GROUPS},
            split_defect_rate_pct={k:one[k]["defect_rate_pct"] for k in GROUPS},
            checks_passed=len(checks),checks_failed=0,
            cache_sources=sum(x["method"]=="verified_cache_metadata" for x in sources_report),
            raw_csv_sources=sum(x["method"]=="raw_csv" for x in sources_report),
            semantic_leakage_status="NOT_DETERMINED",
            label_availability_verified=False,holdout_independent_untouched=False,
            official_test_used_to_fit=False,feature_transforms_fitted=False,
            resampling_applied=False,models_trained=False,configuration=config,plots=plots,
            seconds=round(time.time()-start,2),
            notes=["Holdout is internal; prior full-Train EDA has already explored it.",
                   "Cache validation uses original source path, file size and nanosecond mtime, not full raw-content hashes.",
                   "Only raw Id/Response and per-row Date min/max are reused; prior encoded features are not loaded.",
                   "Purging uses last recorded Date as a proxy, not actual label availability.",
                   "Official Test has no labels and was not used for cutoffs.",
                   "Undated and purged rows remain in manifest; no automatic reassignment."])
        (stage/"DATA_SPLITTING_REPORT.md").write_text(report_text(result,rows),encoding="utf-8")
        manifest=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,
                       sha256=sha256(p)) for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"06_output_manifest.csv",manifest)
        result["output_manifest_sha256"]=sha256(stage/"06_output_manifest.csv")
        require(all(fingerprint(p)==fp[k] for k,p in sources.items())
                and sha256(eda)==config["eda_summary_sha256"],
                "Source or EDA summary changed during writing")
        write_json(stage/"00_summary.json",result)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            require(not backup.exists(),"Backup path already exists; retry later")
            out.rename(backup)
        try:
            stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:
            log("Old output preserved at "+str(backup))
        log("DONE: "+str(out))
        print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--raw-dir",type=Path,default=None)
    p.add_argument("--output-dir",type=Path,default=None)
    p.add_argument("--fit-fraction",type=float,default=.60)
    p.add_argument("--validation-fraction",type=float,default=.20)
    p.add_argument("--purge-margin",type=float,default=0.0,
                   help="Additional pre-boundary safety margin in anonymous Date units")
    p.add_argument("--min-defects",type=int,default=10,help="Minimum examples of each class in each active cohort")
    p.add_argument("--date-chunksize",type=int,default=4000)
    p.add_argument("--id-chunksize",type=int,default=30000)
    p.add_argument("--tables-only",action="store_true")
    p.add_argument("--refresh-cache",action="store_true",help="Bypass prior cache; scan CSVs in chunks")
    p.add_argument("--force",action="store_true",help="Back up previous output and rebuild")
    a=p.parse_args()
    if not (math.isfinite(a.fit_fraction) and math.isfinite(a.validation_fraction)
            and 0<a.fit_fraction<1 and 0<a.validation_fraction<1
            and a.fit_fraction+a.validation_fraction<1):
        p.error("Fit and Validation fractions must be positive with sum below 1")
    if not math.isfinite(a.purge_margin) or a.purge_margin < 0:
        p.error("Purge margin must be finite and nonnegative")
    if min(a.min_defects,a.date_chunksize,a.id_chunksize)<1:
        p.error("Positive minimum support and chunk sizes required")
    if a.refresh_cache:
        log("WARNING: --refresh-cache can be slow; scanning all six raw CSVs")
    try:
        run(a)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError) as e:
        log(f"FAILED: {e}")
        raise SystemExit(2)


if __name__=="__main__":
    main()
