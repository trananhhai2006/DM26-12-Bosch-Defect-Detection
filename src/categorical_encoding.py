# -*- coding: utf-8 -*-
"""Bosch V3 - Categorical Encoding (Fit-only, chunked, nominal categories).

Default: frozen ordinal IDs, frequency and sparse one-hot alternatives, plus
explicit categorical missing indicators. One-hot is represented losslessly by
one index per source feature (derive CSR with one_hot_csr); never dense.
Optional --target-encoding: retrospective experiment with purged forward
cross-fitting for Fit; full Fit-only smoothed maps for later cohorts. No
validation/holdout/Test label is used. Label availability is NOT verified.
Run from project root: python -u src/categorical_encoding.py
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

STAGE = "categorical_encoding"
VERSION = 1
GROUPS = ("fit", "validation", "holdout", "purged_fit", "purged_validation", "undated_train", "test")
ACTIVE = ("fit", "validation", "holdout", "test")
CODE = {g: i for i, g in enumerate(GROUPS)}
BITS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def fp(p):
    s = p.stat()
    return [str(p.resolve()), s.st_size, s.st_mtime_ns]


def js(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def put_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def csv(p, obj, columns=None):
    d = obj if isinstance(obj, pd.DataFrame) else pd.DataFrame(obj, columns=columns)
    d.to_csv(p, index=False, encoding="utf-8-sig")


def manifest(base, summary, filename):
    p = base / filename
    need(p.is_file() and sha(p) == summary["output_manifest_sha256"],
         "Invalid upstream output manifest: " + str(p))
    m = pd.read_csv(p, dtype={"relative_path": str, "sha256": str})
    need({"relative_path", "bytes", "sha256"} <= set(m.columns)
         and m.relative_path.is_unique, "Invalid manifest schema")
    return m.set_index("relative_path")


def verified(base, m, name):
    p = (base / name).resolve()
    need(p.is_relative_to(base.resolve()) and name in m.index and p.is_file(),
         "Missing/unsafe input: " + str(p))
    r = m.loc[name]
    need(p.stat().st_size == int(r["bytes"]) and sha(p) == r.sha256,
         "Input hash/size mismatch: " + str(p))
    return p


def read_inputs(raw, split, missing, dedup):
    paths = {k: base / "00_summary.json" for k, base in
             [("split", split), ("missing", missing), ("dedup", dedup)]}
    s, m, d = (js(paths[k]) for k in ("split", "missing", "dedup"))
    need(all(x["status"] == "DONE" and x["checks_failed"] == 0 for x in (s, m, d)),
         "Run and verify all previous preparation stages first")
    need(m["stage"] == "missing_value_handling" and m["masks_written"] is True
         and d["stage"] == "duplicate_constant_handling", "Wrong prerequisite stage")
    sm = manifest(split, s, "06_output_manifest.csv")
    mm = manifest(missing, m, "09_output_manifest.csv")
    dm = manifest(dedup, d, "09_output_manifest.csv")
    assignment = verified(split, sm, "01_split_manifest.csv")
    fitids = verified(split, sm, "ids/fit.csv")
    policy = verified(dedup, dm, "01_feature_policy.csv")
    feature_lists = verified(dedup, dm, "08_model_feature_lists.json")
    mask_schema = verified(missing, mm, "mask_schema.json")
    mask_table = verified(missing, mm, "08_mask_manifest.csv")
    hashes = {
        "split_summary_sha256": sha(paths["split"]),
        "split_assignment_sha256": sha(assignment),
        "fit_ids_sha256": sha(fitids),
        "missing_summary_sha256": sha(paths["missing"]),
        "missing_output_manifest_sha256": sha(missing / "09_output_manifest.csv"),
    }
    for key, h in hashes.items():
        need(d["configuration"][key] == h, "Dedup refers to different prerequisite: " + key)
    need(m["configuration"]["split_summary_sha256"] == hashes["split_summary_sha256"]
         and m["configuration"]["split_assignment_sha256"] == hashes["split_assignment_sha256"],
         "Missing policy refers to different split")
    sources = {f"{src}_{mod}": raw / f"{src}_{mod}.csv"
               for src in ("train", "test") for mod in ("numeric", "categorical", "date")}
    signatures = {k: fp(p) for k, p in sources.items()}
    need(signatures == s["configuration"]["source_fingerprints"]
         == m["configuration"]["source_fingerprints"] == d["configuration"]["source_fingerprints"],
         "Raw data fingerprints changed; rebuild upstream stages")
    nfit = int(s["split_rows"]["fit"])
    need(nfit == m["fit_rows"] == d["fit_rows"]
         and s["raw_features"] == m["raw_features"] == d["raw_features"],
         "Prerequisite row/feature count disagrees")
    a = pd.read_csv(assignment, dtype={"Id": "int64", "split": str, "source": str})
    need(set(a.columns) == {"Id", "split", "source"} and a.Id.is_unique
         and a.split.isin(GROUPS).all() and a.source.isin(["train", "test"]).all()
         and (a.source.eq("test") == a.split.eq("test")).all(), "Invalid frozen split assignment")
    need(all(int(a.split.eq(g).sum()) == s["split_rows"][g] for g in GROUPS),
         "Assignment counts differ from summary")
    ids = np.sort(a.loc[a.split.eq("fit"), "Id"].to_numpy())
    b = pd.read_csv(fitids, dtype={"Id": "int64"})
    need(list(b.columns) == ["Id"] and b.Id.is_unique
         and np.array_equal(ids, np.sort(b.Id.to_numpy())), "Fit Id file mismatch")
    indices = {}
    for src in ("train", "test"):
        q = a[a.source.eq(src)]
        indices[src] = (pd.Index(q.Id.to_numpy()), q.split.map(CODE).to_numpy(dtype=np.uint8))
    del a, b
    schema = js(mask_schema)
    need(schema["format_version"] == 1 and schema["masks_enabled"]
         and schema["one_means"] == "observed" and schema["bitorder"] == "little"
         and schema["partition_codes"] == CODE
         and schema["source_split_assignment_sha256"] == hashes["split_assignment_sha256"],
         "Unsupported/mismatching mask schema")
    p = pd.read_csv(policy)
    need(len(p) == d["raw_features"] and not p.duplicated(["modality", "feature"]).any(),
         "Invalid dedup feature policy")
    p = p[p.modality.eq("categorical")].set_index("feature")
    old = schema["features"]["categorical"]
    need(len(old) == len(set(old)) and set(old) == set(p.index), "Categorical schema mismatch")
    fl = js(feature_lists)
    cat = fl["categorical_raw"]
    masks = [x for x in fl["explicit_masks"] if x["modality"] == "categorical"]
    mc = [x["feature"] for x in masks]
    need(fl["fit_only_policy"] is True and len(cat) == len(set(cat)) == d["categorical_raw_candidates"]
         and len(mc) == len(set(mc)) and len(set(x["output_name"] for x in masks)) == len(mc)
         and set(cat) == set(p.index[p.include_raw_value_default.eq(True)])
         and set(mc) == set(p.index[p.include_explicit_mask_default.eq(True)])
         and all(p.loc[f, "fit_unique_observed"] >= 2 for f in cat),
         "Candidate list is inconsistent with dedup policy")
    need(cat and all(re.fullmatch(r"L\d+_S\d+_F\d+", f) for f in cat + mc),
         "No usable categorical value columns or bad names")
    union = list(dict.fromkeys(cat + mc))
    for src in ("train", "test"):
        h = pd.read_csv(sources[src+"_categorical"], nrows=0).columns.tolist()
        need(set(h) == {"Id", *old} and len(h) == len(old)+1,
             "Raw categorical header changed")
    mt = pd.read_csv(mask_table, dtype={"relative_path": str, "sha256": str})
    need(mt.relative_path.is_unique and len(mt) == m["mask_shards"], "Mask manifest mismatch")
    mt = mt[mt.modality.eq("categorical")]
    for src in ("train", "test"):
        z = mt[mt.source.eq(src)]
        need(len(z)>0 and z.rows.sum() == len(indices[src][0])
             and (z.feature_count == len(old)).all(), "Incomplete categorical masks")
    tracked = [*paths.values(), assignment, fitids, policy, feature_lists,
               mask_schema, mask_table, split/"06_output_manifest.csv",
               missing/"09_output_manifest.csv", dedup/"09_output_manifest.csv"]
    return dict(split=s, missing=m, dedup=d, raw=sources, sig=signatures,
                hashes={str(x): sha(x) for x in tracked}, fit_ids=ids, indices=indices,
                cat=cat, mask_cols=mc, mask_specs=masks, union=union, old=old, policy=p,
                mask_manifest=mt, mm=mm, missing_dir=missing, flags=fl)


def assert_inputs(info):
    need(all(fp(p) == info["sig"][k] for k, p in info["raw"].items()),
         "Raw source changed during run")
    need(all(sha(Path(p)) == h for p, h in info["hashes"].items()),
         "Upstream artifact changed during run")


def load_frozen_masks(info, src):
    """Verify all categorical mask shards, then pack selected columns by Id."""
    idx, codes = info["indices"][src]
    cols = np.array([info["old"].index(f) for f in info["union"]], dtype=int)
    k = len(cols)
    out = np.empty((len(idx), (k+7)//8), dtype=np.uint8)
    seen = np.zeros(len(idx), bool)
    shards = info["mask_manifest"].query("source == @src")
    for r in shards.itertuples():
        p = verified(info["missing_dir"], info["mm"], r.relative_path)
        need(r.sha256 == info["mm"].loc[r.relative_path, "sha256"]
             and r.bytes == p.stat().st_size, "Mask metadata disagreement")
        with np.load(p, allow_pickle=False) as z:
            ids, c, x, counts = (z[q] for q in ("ids", "partition_code", "observed_bits", "observed_count"))
        need(ids.ndim == 1 and len(ids) == r.rows and ids.shape == c.shape == counts.shape
             and x.shape == (len(ids), (len(info["old"])+7)//8) and x.dtype == np.uint8
             and np.issubdtype(ids.dtype, np.integer) and pd.Index(ids).is_unique, "Malformed mask shard")
        pos = idx.get_indexer(ids)
        need(not (pos<0).any() and not seen[pos].any() and np.array_equal(c,codes[pos]),
             "Mask Id or split mismatch")
        need(np.array_equal(BITS[x].sum(axis=1), counts)
             and int(counts.sum(dtype=np.int64)) == r.observed_cells, "Frozen bit-count mismatch")
        if len(info["old"]) % 8:
            need(not (x[:,-1] >> (len(info["old"]) % 8)).any(), "Mask padding mismatch")
        observed = ((x[:, cols//8] >> (cols%8)) & 1).astype(np.uint8)
        out[pos] = np.packbits(observed, axis=1, bitorder="little")
        seen[pos] = True
    need(seen.all(), "Incomplete frozen categorical mask coverage")
    log(f"{src}: {len(shards)} categorical mask shards verified")
    return out


def chunks(info, src, args):
    return pd.read_csv(info["raw"][src+"_categorical"],
                       usecols=["Id", *info["union"]],
                       dtype={"Id": "int64", **dict.fromkeys(info["union"], str)},
                       keep_default_na=False, na_values=[""], chunksize=args.chunksize, low_memory=False)


def locate(df, idx, codes, seen):
    ids = df.Id.to_numpy(dtype=np.int64)
    pos = idx.get_indexer(ids)
    need(pd.Index(ids).is_unique and not (pos<0).any() and not seen[pos].any(),
         "Unknown, duplicate, or repeated raw Id")
    seen[pos] = True
    return ids, pos, codes[pos]


def check_raw_masks(df, pos, frozen, info):
    obs = df[info["union"]].notna().to_numpy(dtype=bool)
    need(np.array_equal(np.packbits(obs, axis=1, bitorder="little"), frozen[pos]),
         "Raw categorical missing masks disagree with frozen masks")


def fit_vocab(info, args, frozen, fit_codes):
    """Only Fit values enter vocabulary/counts; code 0 missing, 1 unseen."""
    cat = info["cat"]
    vocab = [dict() for _ in cat]
    counts = [defaultdict(int) for _ in cat]
    idx, codes = info["indices"]["train"]
    seen = np.zeros(len(idx), bool)
    fi = pd.Index(info["fit_ids"]); n = len(fi)
    fit_seen = np.zeros(n,bool)
    mask_obs = np.zeros(len(info["mask_cols"]), dtype=np.int64)
    for ci, df in enumerate(chunks(info, "train", args), 1):
        ids,pos,g = locate(df, idx, codes, seen)
        t = g == CODE["fit"]
        if t.any():
            check_raw_masks(df.loc[t], pos[t], frozen, info)
            fpos = fi.get_indexer(ids[t])
            need(not (fpos < 0).any() and not fit_seen[fpos].any(), "Fit Id mismatch")
            fit_seen[fpos] = True
            q = df.loc[t]
            if info["mask_cols"]:
                mask_obs += q[info["mask_cols"]].notna().sum().to_numpy(dtype=np.int64)
            for j, f in enumerate(cat):
                a = q[f]
                vals = a.value_counts(dropna=True, sort=False)
                for token, num in vals.items():
                    token = str(token)
                    if token not in vocab[j]:
                        need(len(vocab[j]) < np.iinfo(np.int32).max-2, "Category cardinality exceeds int32")
                        vocab[j][token] = len(vocab[j])+2
                    counts[j][vocab[j][token]] += int(num)
                counts[j][0] += int(a.isna().sum())
                if fit_codes is not None:
                    fit_codes[fpos, j] = encode(a, vocab[j])
        if ci == 1 or ci % args.log_chunks == 0:
            log(f"Fit vocabulary: scanned {int(seen.sum()):,} Train rows; {int(fit_seen.sum()):,}/{n:,} Fit")
    need(seen.all() and fit_seen.all(), "Incomplete Train/Fit vocabulary scan")
    expected = info["policy"]
    arrays = []
    for j, f in enumerate(cat):
        c = np.array([counts[j].get(i, 0) for i in range(len(vocab[j])+2)], dtype=np.int64)
        need(c.sum() == n and c[1] == 0 and c[2:].sum() == int(expected.loc[f, "fit_observed"])
             and len(vocab[j]) == int(expected.loc[f, "fit_unique_observed"]),
             "Fit observed/cardinality differs from previous stage: "+f)
        arrays.append(c)
    need(np.array_equal(mask_obs, expected.loc[info["mask_cols"], "fit_observed"].to_numpy(dtype=np.int64)),
         "Fit missing indicator counts disagree")
    return vocab, arrays


def encode(a, vocab):
    # Mapping preserves literals such as NA, T0, [MISSING], "0".
    x = a.map(vocab).fillna(1).to_numpy(dtype=np.int32, copy=True)
    x[a.isna().to_numpy()] = 0
    return x


def get_fit_time_labels(info, args):
    """Optional TE: label/date scan stores Fit rows only, no non-Fit statistics."""
    fi = pd.Index(info["fit_ids"]); n = len(fi)
    idx, codes = info["indices"]["train"]
    y = np.full(n, -1, dtype=np.int8)
    seen = np.zeros(len(idx),bool)
    for df in pd.read_csv(info["raw"]["train_numeric"], usecols=["Id","Response"],
                          dtype={"Id":"int64","Response":"float64"}, chunksize=max(args.chunksize, 10000)):
        ids,pos,g=locate(df,idx,codes,seen)
        take=g==CODE["fit"]
        if take.any():
            z=df.Response.to_numpy()[take]
            need(np.isin(z,[0,1]).all(),"Invalid Fit response")
            y[fi.get_indexer(ids[take])]=z.astype(np.int8)
    need(seen.all() and (y>=0).all() and int(y.sum())==info["split"]["split_defects"]["fit"],
         "Fit label alignment/count mismatch")
    datecols=info["flags"]["date_sources_for_engineering"]
    first=np.full(n,np.nan);last=np.full(n,np.nan)
    seen[:]=False
    for ci,df in enumerate(pd.read_csv(info["raw"]["train_date"],usecols=["Id",*datecols],
                              dtype={"Id":"int64",**dict.fromkeys(datecols,"float64")},
                              chunksize=args.date_chunksize,low_memory=False,float_precision="round_trip"),1):
        ids,pos,g=locate(df,idx,codes,seen)
        take=g==CODE["fit"]
        if take.any():
            x=df.loc[take,datecols].to_numpy(copy=True)
            finite=np.isfinite(x)
            need(finite.any(axis=1).all(),"Fit Date row missing all timestamps")
            fpos=fi.get_indexer(ids[take])
            first[fpos]=np.where(finite,x,np.inf).min(axis=1)
            last[fpos]=np.where(finite,x,-np.inf).max(axis=1)
        if ci==1 or ci%args.log_chunks==0:
            log(f"Optional TE timestamp scan: {int(seen.sum()):,}/{len(seen):,}")
    margin=float(info["split"]["purge_margin_date_units"])
    need(seen.all() and np.isfinite(first).all() and np.isfinite(last).all()
         and (first<=last).all() and (last+margin < info["split"]["fit_validation_cutoff"]).all(),
         "Fit time bounds disagree with frozen purged split")
    return first,last,y


def te_maps(codes, y, use, sizes, alpha):
    yy=y[use].astype(np.float64)
    prior=float(yy.mean())
    maps=[]
    for j,size in enumerate(sizes):
        c=codes[use,j]
        total=np.bincount(c,minlength=size)
        defects=np.bincount(c,weights=yy,minlength=size)
        v=(defects+alpha*prior)/(total+alpha)
        v[1]=prior
        maps.append(v.astype(np.float32))
    return maps,prior


def fit_te(info, args, fit_codes, sizes):
    """Fit-fold label risk estimates strictly from earlier completed Fit rows."""
    first,last,y=get_fit_time_labels(info,args)
    margin=float(info["split"]["purge_margin_date_units"])
    times=np.sort(first)
    boundaries=np.unique(times[np.minimum((len(times)*np.arange(1,args.te_folds)//args.te_folds).astype(int),len(times)-1)])
    boundaries=boundaries[boundaries>times[0]]
    fold=np.searchsorted(boundaries,first,side="right").astype(np.int16)
    records=[];mapping={};available=np.zeros(len(y),bool)
    for i in range(len(boundaries)+1):
        val=fold==i
        start=float(first[val].min())
        history=(first<start)&(last+margin<start)
        need(not (history & val).any(),"TE temporal fold overlap")
        valid=int(history.sum())>=args.te_min_history and 0<int(y[history].sum())<int(history.sum())
        prior=None
        if valid:
            mapping[i],prior=te_maps(fit_codes,y,history,sizes,args.te_alpha)
            available[val]=True
        records.append(dict(fold=i,rows=int(val.sum()),start_first_date=start,
                            historical_fit_rows=int(history.sum()),
                            historical_defects=int(y[history].sum()),
                            max_history_last_date=float(last[history].max()) if history.any() else None,
                            fit_prior=prior,te_available=valid,
                            note="strict last Date + purge margin < fold start; label availability unverified"))
    full,prior=te_maps(fit_codes,y,np.ones(len(y),bool),sizes,args.te_alpha)
    need(available.any(),"No valid forward TE folds; increase history size/data or run without --target-encoding")
    return dict(full=full,fold_maps=mapping,fold_id=fold,available=available,
                folds=records,prior=prior)


def one_hot_csr(ordinal, offsets):
    """Expand compact integer IDs into sparse CSR. Requires scipy only on demand."""
    from scipy.sparse import csr_matrix
    x=np.asarray(ordinal)
    off=np.asarray(offsets,dtype=np.int64)
    need(x.ndim==2 and len(off)==x.shape[1]+1 and (np.diff(off)>0).all(),
         "Invalid one-hot shape/offsets")
    need((x>=0).all() and (x < np.diff(off)).all(), "Invalid one-hot codes")
    rows,k=x.shape
    indices=(x+off[:-1]).reshape(-1)
    indptr=np.arange(0,(rows+1)*k,k,dtype=np.int64)
    return csr_matrix((np.ones(rows*k,dtype=np.uint8),indices,indptr),shape=(rows,int(off[-1])))


def write_shards(stage, info, src, args, frozen, vocab, counts, offsets, te):
    cat=info["cat"]; masks=info["mask_cols"]; k=len(cat)
    idx,codes=info["indices"][src]
    fi=pd.Index(info["fit_ids"])
    seen=np.zeros(len(idx),bool)
    nfit=len(fi)
    freq=[(c/nfit).astype(np.float32) for c in counts]
    hist={g:[np.zeros(len(c),dtype=np.int64) for c in counts] for g in GROUPS}
    mask_totals={g:np.zeros(len(masks),dtype=np.int64) for g in GROUPS}
    rows_done={g:0 for g in GROUPS}; part=defaultdict(int)
    meta=[]
    for ci,df in enumerate(chunks(info,src,args),1):
        ids,pos,gcodes=locate(df,idx,codes,seen)
        check_raw_masks(df,pos,frozen,info)
        ordinal=np.column_stack([encode(df[f],v) for f,v in zip(cat,vocab)]).astype(np.int32,copy=False)
        missing=df[masks].isna().to_numpy(dtype=np.uint8)
        for code in np.unique(gcodes):
            g=GROUPS[int(code)];t=gcodes==code
            x=ordinal[t]; idg=ids[t]; m=missing[t]
            rows_done[g]+=len(x); mask_totals[g]+=m.sum(axis=0,dtype=np.int64)
            for j,c in enumerate(counts):
                hist[g][j]+=np.bincount(x[:,j],minlength=len(c))
            if g not in ACTIVE:
                continue
            fr=np.column_stack([freq[j][x[:,j]] for j in range(k)]).astype(np.float32,copy=False)
            payload=dict(ids=idg,ordinal=x,frequency=fr,
                         missing_bits=np.packbits(m,axis=1,bitorder="little"))
            if te is not None:
                if g=="fit":
                    pp=fi.get_indexer(idg);need(not (pp<0).any(),"TE Fit Id mismatch")
                    risk=np.full(x.shape,np.nan,dtype=np.float32)
                    for f in np.unique(te["fold_id"][pp]):
                        take=te["fold_id"][pp]==f
                        maps=te["fold_maps"].get(int(f))
                        if maps is not None:
                            risk[take]=np.column_stack([maps[j][x[take,j]] for j in range(k)])
                    avail=te["available"][pp]
                    need(np.array_equal(np.isfinite(risk).all(axis=1),avail),"TE availability mismatch")
                    payload["te_available"]=avail
                    payload["te_fold"]=te["fold_id"][pp]
                else:
                    risk=np.column_stack([te["full"][j][x[:,j]] for j in range(k)])
                    payload["te_available"]=np.ones(len(x),bool)
                payload["target_risk_diagnostic"]=risk
            need((x>=0).all() and (x<np.diff(offsets)).all() and np.isfinite(fr).all()
                 and (fr>=0).all() and (fr<=1).all(), "Invalid encoded values")
            if g=="fit":need(not (x==1).any(),"Fit contains unseen codes")
            folder=stage/"encoded"/g;folder.mkdir(parents=True,exist_ok=True)
            part[g]+=1;p=folder/f"part_{part[g]:04d}.npz"
            np.savez_compressed(p,**payload)
            meta.append(dict(split=g,relative_path=p.relative_to(stage).as_posix(),rows=len(x),
                             ordinal_columns=k,frequency_columns=k,onehot_columns=int(offsets[-1]),
                             missing_mask_columns=len(masks),bytes=p.stat().st_size,sha256=sha(p)))
        if ci==1 or ci%args.log_chunks==0:
            log(f"{src}: encoded/audited {int(seen.sum()):,}/{len(seen):,} rows")
    need(seen.all(),"Incomplete raw categorical transform scan")
    return meta,hist,mask_totals,rows_done


def js_div(n,d):
    return float(n/d) if d else None


def summarize(info,vocab,counts,hist,mask_totals,rows,offsets,te):
    cats=info["cat"];nfit=rows["fit"];k=len(cats)
    policy=[];levels=[];drift=[];maskstats=[]
    for j,f in enumerate(cats):
        c=counts[j]
        policy.append(dict(feature=f,fit_rows=nfit,fit_observed=int(c[2:].sum()),
                           fit_missing=int(c[0]),fit_cardinality=len(vocab[j]),ordinal_columns=1,
                           frequency_columns=1,onehot_columns=len(c),onehot_offset=int(offsets[j]),
                           default_representation="ORDINAL_NOMINAL_ID",target_encoding_default=False,
                           missing_code=0,unknown_code=1))
        reverse={v:t for t,v in vocab[j].items()}
        for i,total in enumerate(c):
            # The kind column separates reserved codes from real literal strings.
            row=dict(feature=f,code=i,kind="MISSING" if i==0 else "UNSEEN" if i==1 else "VALUE",
                     literal=reverse.get(i,""),fit_count=int(total),fit_frequency=float(total/nfit),
                     onehot_index=int(offsets[j]+i))
            if te is not None:row["full_fit_target_risk_diagnostic"]=float(te["full"][j][i])
            levels.append(row)
        for g in GROUPS:
            h=hist[g][j];n=rows[g]
            observed=int(h[1:].sum());missing=int(h[0]);unknown=int(h[1])
            p=c/nfit
            q=h/n if n else np.zeros(len(c))
            jsd=None
            if n:
                mid=(p+q)/2
                aa=p>0;bb=q>0
                jsd=float(.5*(p[aa]*np.log(p[aa]/mid[aa])).sum()+.5*(q[bb]*np.log(q[bb]/mid[bb])).sum())
            drift.append(dict(split=g,feature=f,rows=n,missing=missing,observed=observed,
                              unknown=unknown,unknown_pct_all=None if not n else 100*unknown/n,
                              unknown_pct_observed=None if not observed else 100*unknown/observed,
                              missing_pct=None if not n else 100*missing/n,
                              fit_missing_pct=100*c[0]/nfit,js_full_including_missing_and_unseen=jsd,
                              unseen_literals_collapsed_to_one_bucket=True))
    for g in GROUPS:
        for j,m in enumerate(info["mask_specs"]):
            maskstats.append(dict(split=g,feature=m["feature"],output_name=m["output_name"],rows=rows[g],
                                  missing=int(mask_totals[g][j]),
                                  missing_pct=None if not rows[g] else float(100*mask_totals[g][j]/rows[g])))
    width=int(offsets[-1])
    cmp=[
        dict(encoding="Ordinal (nominal IDs)",columns=k,nonzero_or_stored_per_row=k,estimated_uncompressed_bytes_per_row=4*k,mode="int32",default=True,
             note="Known IDs nominal; tree/linear models may impose arbitrary order"),
        dict(encoding="Frequency",columns=k,nonzero_or_stored_per_row=k,estimated_uncompressed_bytes_per_row=4*k,mode="float32",default=False,
             note="Fit frequency incl. missing; unseen 0; equal frequencies collide"),
        dict(encoding="One-hot (conceptual CSR)",columns=width,nonzero_or_stored_per_row=k,estimated_uncompressed_bytes_per_row=5*k+4,mode="implicit from ordinal + offsets",default=False,
             note="One active level per field, including reserved missing/unseen; CSR estimate int32 indices,uint8 data"),
        dict(encoding="Missing masks",columns=len(info["mask_cols"]),nonzero_or_stored_per_row=len(info["mask_cols"]),
             estimated_uncompressed_bytes_per_row=(len(info["mask_cols"])+7)//8,mode="packed bits",default=True,
             note="One means missing; frozen representative per station, not a second full categorical copy"),
        dict(encoding="Target encoding (diagnostic)",columns=k if te is not None else 0,
             nonzero_or_stored_per_row=k if te is not None else 0,
             estimated_uncompressed_bytes_per_row=4*k if te is not None else 0,
             mode="float32 optional" if te is not None else "NOT_RUN",default=False,
             note="Purged forward Fit folds; full Fit map elsewhere; label availability not verified"),
    ]
    return pd.DataFrame(policy),pd.DataFrame(levels),pd.DataFrame(drift),pd.DataFrame(maskstats),pd.DataFrame(cmp)


def plots(stage,policy,drift,comparison):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib unavailable: skipping plots")
        return []
    files=[]
    x=policy.nlargest(20,"fit_cardinality")
    fig,ax=plt.subplots(figsize=(12, max(5,len(x)*.32)))
    ax.barh(x.feature,x.fit_cardinality,color="#2675a9");ax.invert_yaxis()
    ax.set(xlabel="Observed Fit categories",title="Categorical cardinality (Fit only)")
    fig.tight_layout()
    path=stage/"P01_fit_cardinality.png";fig.savefig(path,dpi=150);plt.close(fig);files.append(path.name)
    z=drift[drift.split.isin(ACTIVE)]
    s=z.groupby("split")[["unknown","observed"]].sum().reindex(ACTIVE)
    rates=100*s.unknown/s.observed.replace(0,np.nan)
    fig,ax=plt.subplots(figsize=(10,4.5))
    bars=ax.bar(rates.index,rates.fillna(0),color=["#2675a9","#e89138","#30926d","#876cae"])
    ax.bar_label(bars,labels=["n/a" if pd.isna(v) else f"{v:.3f}%" for v in rates],padding=3)
    ax.set(ylabel="Unseen among observed cells (%)",title="Unseen categories with frozen Fit vocabulary")
    ax.margins(y=.25);fig.tight_layout()
    path=stage/"P02_unseen_categories.png";fig.savefig(path,dpi=150);plt.close(fig);files.append(path.name)
    b=comparison.iloc[:3]
    fig,ax=plt.subplots(figsize=(10,4.5))
    bars=ax.barh(b.encoding,b["columns"],color=["#2675a9","#e89138","#30926d"]);ax.invert_yaxis()
    ax.bar_label(bars,padding=3);ax.margins(x=.18)
    ax.set(xlabel="Number of encoded columns",title="Encoding alternatives (not concatenated)")
    fig.tight_layout()
    path=stage/"P03_encoding_dimensions.png";fig.savefig(path,dpi=150);plt.close(fig);files.append(path.name)
    return files


def text_report(s):
    return f"""# Categorical Encoding — Bosch V3

**Status:** {s['status']}

- Fit-only: {s['fit_rows']:,} products; {s['categorical_raw_candidates']} nominal source features.
- {s['categorical_mask_candidates']} categorical missing representatives retained.
- Reserved code 0 = missing; 1 = unseen; observed literal codes >=2. No conflation with strings such as NA.
- Frequency uses count in Fit / all Fit rows, including missing; unseen frequency = 0.
- One-hot has {s['onehot_columns']:,} conceptual columns. Ordinal + frozen offsets encode it losslessly. Do not concatenate the alternatives automatically.
- Encoded active rows: {s['encoded_rows']:,}. Purged/undated rows audited, not exported as model input.
- Target Encoding: {s['target_encoding_status']}. Optional retrospective experiment; Fit rows use earlier completed Fit cohorts only, with missing warm-up output where no valid historical fit exists. Label availability NOT verified. External cohorts use full Fit vocabulary/risk, not as-of Test history.
- All missing masks verified against previous stage by Id.
- No model trained, no AP comparison claimed. Compare predictive utility on Validation after building models. Holdout/Test diagnostic drift is not a selection rule.
- Outputs are separate categorical feature blocks; join by Id, never by row position. Numeric/Date blocks will be produced separately.
- Prediction-time feature availability and semantic leakage remain unresolved. Source columns preserved; no automatic selection using Validation/Holdout/Test.
"""


def run(args):
    start=time.time()
    root=args.root.resolve()
    raw=(args.raw_dir or root/"data/raw").resolve()
    prep=root/"results/data_preparation"
    split=(args.split_dir or prep/"data_splitting").resolve()
    missing=(args.missing_dir or prep/"missing_value_handling").resolve()
    dedup=(args.duplicate_dir or prep/"duplicate_constant_handling").resolve()
    out=(args.output_dir or prep/STAGE).resolve()
    for p in (raw,split,missing,dedup,(root/"results/data_understanding").resolve()):
        need(not (out==p or out.is_relative_to(p) or p.is_relative_to(out)),
             "Output must not overlap source/upstream artifacts")
    info=read_inputs(raw,split,missing,dedup)
    cfg=dict(version=VERSION,source_fingerprints=info["sig"],upstream_file_hashes=info["hashes"],
             tables_only=args.tables_only,target_encoding=args.target_encoding,
             te_alpha=args.te_alpha,te_folds=args.te_folds,te_min_history=args.te_min_history,
             chunksize=args.chunksize)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        need((out/"00_summary.json").is_file() and js(out/"00_summary.json").get("stage")==STAGE,
             "Existing output is not this stage; cannot replace")
        if not args.force:
            old=js(out/"00_summary.json")
            if old.get("status")=="DONE" and old.get("configuration")==cfg:
                om=manifest(out,old,"09_output_manifest.csv")
                for name in om.index:verified(out,om,name)
                log("Existing DONE output verified");print(json.dumps(old,indent=2));return
            raise FileExistsError("Existing output/config differs; use --force to back up and rebuild")
    n=len(info["fit_ids"]);k=len(info["cat"]);nmask=len(info["mask_cols"])
    active_rows=sum(int(info["split"]["split_rows"][g]) for g in ACTIVE)
    estimated=active_rows*(8+8*k+(nmask+7)//8+(4*k+4 if args.target_encoding else 0))+n*k*4*int(args.target_encoding)
    need(shutil.disk_usage(out.parent).free>=estimated+256*1024**2,
         f"Insufficient disk; conservative encoded/temp estimate {estimated/1024**3:.2f} GiB + headroom")
    log(f"Fit={n:,}; categorical values={k}; categorical masks={nmask}; optional TE={args.target_encoding}")
    stage=Path(tempfile.mkdtemp(prefix=".categorical_encoding_",dir=out.parent))
    try:
        train_mask=load_frozen_masks(info,"train")
        fit_codes=np.empty((n,k),dtype=np.int32) if args.target_encoding else None
        vocab,counts=fit_vocab(info,args,train_mask,fit_codes)
        sizes=[len(c) for c in counts]
        offsets=np.concatenate(([0],np.cumsum(sizes,dtype=np.int64)))
        te=fit_te(info,args,fit_codes,sizes) if args.target_encoding else None
        del fit_codes
        train=write_shards(stage,info,"train",args,train_mask,vocab,counts,offsets,te)
        del train_mask
        test_mask=load_frozen_masks(info,"test")
        test=write_shards(stage,info,"test",args,test_mask,vocab,counts,offsets,te)
        del test_mask
        metas=train[0]+test[0]
        rows={g:train[3][g]+test[3][g] for g in GROUPS}
        hist={g:[a+b for a,b in zip(train[1][g],test[1][g])] for g in GROUPS}
        mask_totals={g:train[2][g]+test[2][g] for g in GROUPS}
        checks=[]
        def check(name,ok,details=""):
            checks.append(dict(check=name,status="PASS" if ok else "FAIL",details=str(details)))
            need(ok,"Validation failed: "+name)
        check("all_seven_partition_counts_match",rows==info["split"]["split_rows"])
        check("fit_vocab_counts_match_second_scan",all(np.array_equal(a,b) for a,b in zip(hist["fit"],counts)))
        check("all_split_level_counts_match",all(c.sum()==rows[g] for g in GROUPS for c in hist[g]))
        check("fit_has_no_unseen",all(c[1]==0 for c in hist["fit"]))
        check("fit_mask_counts_match_previous",np.array_equal(mask_totals["fit"],n-info["policy"].loc[info["mask_cols"],"fit_observed"].to_numpy(dtype=np.int64)))
        check("onehot_dimension_consistency",int(offsets[-1])==sum(sizes) and (np.diff(offsets)>=3).all())
        check("active_shards_only",all(r["split"] in ACTIVE for r in metas))
        check("all_active_rows_exported",all(sum(r["rows"] for r in metas if r["split"]==g)==rows[g] for g in ACTIVE))
        check("encoded_shard_names_unique",len({r["relative_path"] for r in metas})==len(metas))
        check("output_shard_integrity",all((stage/r["relative_path"]).stat().st_size==r["bytes"] and sha(stage/r["relative_path"])==r["sha256"] for r in metas))
        check("target_encoding_opt_in_only",bool(te is not None)==bool(args.target_encoding))
        if te is not None:
            check("target_encoding_fit_has_forward_history",bool(te["available"].any()) and not te["available"].all())
            check("target_encoding_fold_history_precedes_fold",all(r["max_history_last_date"] is None or
                  r["max_history_last_date"]+info["split"]["purge_margin_date_units"]<r["start_first_date"] for r in te["folds"]))
        assert_inputs(info);check("raw_and_upstream_fingerprints_unchanged",True)
        policy,levels,drift,maskstats,comparison=summarize(info,vocab,counts,hist,mask_totals,rows,offsets,te)
        for name,table in [("01_feature_encoding_policy.csv",policy),("02_fit_vocabulary.csv",levels),
                           ("03_split_category_drift.csv",drift),("04_encoding_comparison.csv",comparison),
                           ("05_missing_mask_by_split.csv",maskstats),("06_validation_checks.csv",checks),
                           ("07_encoded_shard_manifest.csv",metas)]:
            csv(stage/name,table)
        if te is not None:csv(stage/"10_target_forward_folds.csv",te["folds"])
        schema=dict(format_version=1,scope="retrospective_categorical_block_not_deployment_ready",
                    ordinal_features=info["cat"],frequency_features=["freq__"+f for f in info["cat"]],
                    mask_features=info["mask_specs"],onehot_offsets=offsets.tolist(),
                    onehot_columns=int(offsets[-1]),onehot_representation="ordinal + per-feature offset; expand with one_hot_csr",
                    reserved_codes={"missing":0,"unseen":1},mask_bitorder="little",mask_one_means="missing",
                    vocabulary_file="02_fit_vocabulary.csv",shards_manifest="07_encoded_shard_manifest.csv",
                    shard_fields={"ids":"int64 N","ordinal":"int32 N x K","frequency":"float32 N x K",
                                  "missing_bits":"uint8 N x ceil(M/8)"},
                    default_candidate_representation="ordinal + selected missing indicators; compare alternatives on validation",
                    active_splits=list(ACTIVE),excluded_splits=list(g for g in GROUPS if g not in ACTIVE),
                    encoding_alternatives_not_concatenated=True,fit_only=True,
                    target_encoding_diagnostic_only=bool(te is not None),
                    semantic_leakage_status="NOT_DETERMINED",label_availability_verified=False)
        if te is not None:
            schema["shard_fields"].update(target_risk_diagnostic="float32 N x K (warm-up Fit NaN)",
                                          te_available="bool N",te_fold="int16 N (Fit shards only)")
        put_json(stage/"08_encoding_schema.json",schema)
        files=[] if args.tables_only else plots(stage,policy,drift,comparison)
        summary=dict(status="DONE",stage=STAGE,fit_rows=n,split_rows=rows,
                     categorical_raw_candidates=k,categorical_mask_candidates=nmask,
                     total_observed_fit_levels=sum(len(v) for v in vocab),onehot_columns=int(offsets[-1]),
                     ordinal_columns=k,frequency_columns=k,encoded_rows=active_rows,
                     encoded_shards=len(metas),encoded_bytes=sum(r["bytes"] for r in metas),
                     unseen_cells_by_split={g:sum(int(c[1]) for c in hist[g]) for g in GROUPS},
                     observed_cells_by_split={g:sum(int(c[1:].sum()) for c in hist[g]) for g in GROUPS},
                     target_encoding_status="OPTIONAL_FORWARD_DIAGNOSTIC_DONE" if te is not None else "NOT_RUN_DEFAULT_DISABLED",
                     target_fit_rows_available=int(te["available"].sum()) if te is not None else 0,
                     labels_used=bool(te is not None),nonfit_labels_used=False,test_used_to_fit=False,
                     model_trained=False,semantic_leakage_status="NOT_DETERMINED",
                     label_availability_verified=False,checks_passed=len(checks),checks_failed=0,
                     configuration=cfg,plots=files,seconds=round(time.time()-start,2))
        (stage/"CATEGORICAL_ENCODING_REPORT.md").write_text(text_report(summary),encoding="utf-8")
        mf=[dict(relative_path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(stage.rglob("*")) if p.is_file()]
        csv(stage/"09_output_manifest.csv",mf)
        summary["output_manifest_sha256"]=sha(stage/"09_output_manifest.csv")
        put_json(stage/"00_summary.json",summary)
        assert_inputs(info)
        backup=None
        if out.exists():
            backup=out.with_name(out.name+"_backup_"+time.strftime("%Y%m%d_%H%M%S"))
            need(not backup.exists(),"Backup path exists")
            out.rename(backup)
        try:stage.rename(out)
        except OSError:
            if backup is not None and not out.exists():backup.rename(out)
            raise
        if backup is not None:log("Previous output preserved: "+str(backup))
        log(f"DONE: {len(checks)}/{len(checks)} checks; {out}")
        print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    finally:
        if stage.exists():shutil.rmtree(stage)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    for name in ("raw-dir","split-dir","missing-dir","duplicate-dir","output-dir"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--chunksize",type=int,default=10000)
    p.add_argument("--date-chunksize",type=int,default=4000)
    p.add_argument("--log-chunks",type=int,default=20)
    p.add_argument("--tables-only",action="store_true",help="Skip plot rendering, still export encoded shards")
    p.add_argument("--target-encoding",action="store_true",help="Optional temporal TE diagnostic, not deployment-ready")
    p.add_argument("--te-folds",type=int,default=5)
    p.add_argument("--te-alpha",type=float,default=100.)
    p.add_argument("--te-min-history",type=int,default=100)
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    if min(a.chunksize,a.date_chunksize,a.log_chunks,a.te_min_history)<1 or not 2<=a.te_folds<=100 or not math.isfinite(a.te_alpha) or a.te_alpha<=0:
        p.error("Invalid parameter")
    try:run(a)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as e:
        log("FAILED: "+str(e));raise SystemExit(2)


def encoding_retention(literals, fit, val, frozen):
    """Information in observed literals, conditional on nonmissing (natural logs)."""
    def entropy(count):
        p = count[count > 0].astype(float)
        if not len(p):
            return np.nan
        p /= p.sum()
        return float(-p @ np.log(p))
    known = fit > 0
    if frozen is not None:
        book = dict(zip(frozen.literal, frozen.fit_count))
        need(book == {"T"+str(int(k)): int(n) for k, n in zip(literals, fit) if n},
             "Literal/count disagreement with frozen vocabulary")
    # All unknowns share the unseen ordinal. Equal training counts collide in frequency.
    ord_counts = np.r_[val[known], val[~known].sum()]
    _, freq = np.unique(fit, return_inverse=True)
    freq_counts = np.bincount(freq, weights=val)
    return dict(in_encoder=frozen is not None, fit_levels=int(known.sum()),
                val_unseen=int(val[~known].sum()), unseen_levels=int(((val > 0) & ~known).sum()),
                entropy_val=entropy(val), ordinal_loss=entropy(val)-entropy(ord_counts),
                frequency_loss=entropy(val)-entropy(freq_counts),
                distinct_frequency=int(len(np.unique(fit[known]))))



def purged_blocks(rows, window):
    """Inner initializing intervals followed by the unchanged W1,W2,W3,V."""
    start = rows.start.to_numpy()
    cuts = np.r_[np.quantile(start[window==0],[.25,.5,.75],method="higher"),
                 [start[window==j].min() for j in range(1,5)]]
    for j in range(len(cuts)):
        block = (start >= cuts[j])
        if j+1<len(cuts): block &= start < cuts[j+1]
        history = (rows.end.to_numpy()<cuts[j]) & (rows.part.to_numpy()==0)
        need(not (block&history).any(),"Target leakage")
        yield np.flatnonzero(history),np.flatnonzero(block)


def sensor_codes(pair, n, fit):
    """Only history can assign an ordinal. Unknown=1 and missing=0."""
    code=np.zeros(n,np.int16)
    i,v=pair.T
    known=np.unique(v[fit[i]])
    pos=np.searchsorted(known,v)
    seen=np.r_[known,np.int64(2**32)][pos]==v
    need(len(known)<32765,"Vocabulary overflow")
    code[i]=np.where(seen,pos+2,1)
    return code,len(known)+2


def sensor_views(pair,rows,window,train,alpha=100.,blocks=None):
    """Per-sensor WoE includes the missing state, with rare-state shrinkage."""
    fit=np.zeros(len(rows),bool)
    fit[train]=True
    code,size=sensor_codes(pair,len(rows),fit)
    count=np.bincount(code[train],minlength=size)
    y=rows.Response.to_numpy()
    risk=np.full(len(rows),np.nan,np.float32)
    for h,q in (purged_blocks(rows,window) if blocks is None else blocks):
        if not fit[h].all(): continue
        t=np.bincount(code[h],minlength=size)
        maps,p=te_maps(code[:,None],y,h,[size],np.where(t<20,2*alpha,alpha))
        prob=maps[0].astype(float)
        logodds=np.log(prob/(1-prob))-np.log(p/(1-p))
        logodds[t==0]=0.
        risk[q]=logodds[code[q]]
    return dict(native=code,ordinal=code,frequency=count[code]/len(train),
                count=count[code],rare=(count[code]<20)&(count[code]>0),
                unknown=code==1,missing=code==0,woe=risk)


def sensor_risks(rows,ids,window,out,alpha=100.):
    """Collision-free integer addresses for storage, never used as ordinal inputs.
    Only observed tokens contribute to the V4 aggregation. All fitted quantities
    (including cohort support) come from earlier completed products.
    """
    import data_understanding as du
    import v4_features as vf
    fields=du.sparse_columns("categorical",rows,ids)
    with np.load(du.COLUMNS/"active_categorical.npz") as z:
        ptr=np.r_[0,np.cumsum(z["observed"],dtype=np.int64)]
    cursor=ptr[:-1].copy()
    tokens=np.empty(ptr[-1],np.int16)
    cols=np.empty_like(tokens)
    offset=0
    st=[];ln=[]
    for j,(key,pair) in enumerate(fields.items()):
        i,v=pair.T
        keys,ix=np.unique(v,return_inverse=True)
        need(len(keys)+offset<32767,"Token space")
        pos=cursor[i]
        tokens[pos]=offset+ix
        cols[pos]=j
        cursor[i]+=1
        offset+=len(keys)
        st.append(int(key.split("_")[1][1:]))
        ln.append(int(key[1]))
    need(np.array_equal(cursor,ptr[1:]),"CSR address")
    del fields,cursor
    names=[f"{g}_{s}" for g in ("token","station","line","prob") for s in ("min","max","mean","std")]
    names+=["observed","known","p10","median","p90","high","rare","unseen"]
    lookup=np.arange(len(rows),dtype=np.int32)
    y=rows.Response.to_numpy()
    outside=rows.outside.to_numpy()
    values=np.full((len(rows),len(names)+5),np.nan,np.float32)
    audit=[]
    for h,q in purged_blocks(rows,window):
        for cohort in ("all","present","outside"):
            train=h if cohort=="all" else h[outside[h]==(cohort=="outside")]
            test=q if cohort=="all" else q[outside[q]==(cohort=="outside")]
            if y[train].sum()<20 or not len(test): continue
            total=np.zeros(offset);positive=np.zeros(offset)
            vf.count_tokens(train,y,tokens,ptr,lookup,total,positive)
            prior=y[train].mean()
            r=vf.risk_summaries(test,tokens,cols,ptr,lookup,np.asarray(st),np.asarray(ln),
                                52,4,total,positive,prior,alpha,True)
            if cohort=="all": values[test,:24]=r
            else: values[test,24:]=r[:,[0,1,2,3,21]]
            audit.append(dict(cohort=cohort,train_n=len(train),test_n=len(test),prior=prior,
                              max_end=rows.end.to_numpy()[train].max(),min_start=rows.start.to_numpy()[test].min(),
                              seen=(total>0).sum(),rare=((total>0)&(total<20)).sum(),
                              unseen_cells=np.nansum(r[:,23]),alpha=alpha))
        print("WoE",len(h),len(q),flush=True)
    names+=["local_min","local_max","local_mean","local_std","local_high"]
    df=pd.DataFrame(values,columns=["risk_"+x for x in names])
    df.insert(0,"Id",rows.Id)
    pd.DataFrame(audit).to_csv(out/"woe_windows.csv",index=False)
    df.to_parquet(out/"risks.parquet",index=False,compression="zstd")


if __name__=="__main__":
    main()
