# -*- coding: utf-8 -*-
"""Bosch cross-modality EDA: focused Numeric + Categorical + Date.
CSV + NPZ only. Risk tables fitted on early Train, audited on late Train.
The focus features were chosen in prior full-Train EDA: this is exploratory,
not an unbiased model evaluation or a deployment-ready feature pipeline.
"""
import argparse
import itertools as it
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM = ["L1_S24_F1695", "L1_S24_F1604", "L1_S24_F1723",
       "L1_S24_F867", "L1_S24_F839", "L3_S32_F3850"]
CAT = ["L3_S32_F3854", "L3_S32_F3851", "L1_S24_F1530",
       "L1_S24_F1510", "L1_S24_F1525", "L1_S24_F1537", "L1_S24_F1585"]
D32, D24 = "L3_S32_D3852", "L1_S24_D1674"
REL32 = D32 + "_since_product_first"
REL24 = D24 + "_since_station_first"
GAP24 = "L1_S24_max_event_gap"
GAP25 = "L1_S25_max_event_gap"
DATES = [REL32, REL24, GAP24, GAP25]
STATIONS = ["L1_S24", "L3_S32"]
MISSING, UNKNOWN = "[MISSING]", "[UNKNOWN_OR_RARE]"
# Fixed anonymous Date units, with a separate exact-zero bin.
DELAY = np.array([0, .01, .05, .1, .5, 1, 5, 10, 50, 100, 500], float)
MAX_GROUPS = 100_000
VERSION = 1


def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)


def fp(p):
    s = p.stat()
    return [str(p.resolve()), s.st_size, s.st_mtime_ns]


def unique_ids(ids):
    if not pd.Index(ids).is_unique:
        raise ValueError("Duplicate Id found")


def align(ids, source, x):
    unique_ids(source)
    pos = pd.Index(source).get_indexer(ids)
    if len(ids) != len(source) or np.any(pos < 0):
        raise ValueError("Id sets differ across modalities")
    return x[pos]


def read_npz(p):
    with np.load(p, allow_pickle=False) as z:
        sig = json.loads(str(z["signature"].item()))
        return sig, {k: z[k] for k in z.files if k != "signature"}


def cached(p, sig, refresh):
    if p.exists() and not refresh:
        try:
            s, z = read_npz(p)
            if s == sig:
                log("Reusing " + p.name)
                return z
        except (ValueError, OSError, KeyError) as e:
            log(f"Rebuilding invalid cache {p.name}: {e}")
    return None


def write_npz(p, sig, **z):
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, signature=json.dumps(sig, sort_keys=True), **z)
    tmp.replace(p)


def header(p):
    return list(pd.read_csv(p, nrows=0).columns)


def read_numeric(p, cols, train, cache, args):
    sig = dict(version=VERSION, source=fp(p), cols=cols, train=train)
    z = cached(cache, sig, args.refresh_cache)
    if z is None:
        keys = ["Id"] + cols + (["Response"] if train else [])
        chunks = []
        for k, ch in enumerate(pd.read_csv(p, usecols=keys,
                dtype={"Id": "int64", **dict.fromkeys(cols, "float64")},
                chunksize=args.chunksize), 1):
            chunks.append(ch[keys])
            if k == 1 or k % 25 == 0:
                log(f"{p.name}: chunk {k}")
        d = pd.concat(chunks, ignore_index=True)
        z = {"ids": d.Id.to_numpy(), "x": d[cols].to_numpy(copy=True)}
        z["x"][~np.isfinite(z["x"])] = np.nan
        if train:
            if not d.Response.isin([0, 1]).all():
                raise ValueError("Response must be 0 or 1")
            z["y"] = d.Response.to_numpy(dtype=np.int8)
        if fp(p) != sig["source"]:
            raise RuntimeError("Numeric CSV changed during scan")
        write_npz(cache, sig, **z)
    unique_ids(z["ids"])
    if z["x"].shape != (len(z["ids"]), len(cols)):
        raise ValueError("Invalid Numeric cache shape")
    return z


def read_cat(p, cols, previous, own, args):
    # Previous cache may include a larger feature list: select only needed rows.
    if previous.exists():
        try:
            s, z = read_npz(previous)
            if (s["version"] == 1 and s["source"] == fp(p)
                    and set(cols) <= set(s["features"])):
                ix = [s["features"].index(c) for c in cols]
                if z["x"].shape != (len(s["features"]), len(z["ids"])):
                    raise ValueError("Invalid previous categorical cache shape")
                voc = [s["vocab"][i] for i in ix]
                x = z["x"][ix].T.copy()
                for j, v in enumerate(voc):
                    if (x[:, j] < 0).any() or (x[:, j] > len(v)).any():
                        raise ValueError("Invalid categorical cache codes")
                unique_ids(z["ids"])
                log("Reusing " + str(previous))
                return z["ids"], x, voc
        except (OSError, ValueError, KeyError) as e:
            log(f"Previous categorical cache not usable: {e}")
    sig = dict(version=VERSION, source=fp(p), cols=cols)
    z = cached(own, sig, args.refresh_cache)
    if z is None:
        maps = [{} for _ in cols]
        ids, xs = [], []
        for k, ch in enumerate(pd.read_csv(p, usecols=["Id"] + cols,
                dtype={"Id": "int64", **dict.fromkeys(cols, str)},
                keep_default_na=False, na_values=[""], chunksize=args.chunksize), 1):
            x = np.zeros((len(ch), len(cols)), np.int32)
            for j, f in enumerate(cols):
                c, tokens = pd.factorize(ch[f], sort=False)
                m = maps[j]
                lut = np.array([m.setdefault(str(v), len(m)+1) for v in tokens],
                               dtype=np.int32)
                ok = c >= 0
                x[ok, j] = lut[c[ok]]
            ids.append(ch.Id.to_numpy(copy=True))
            xs.append(x)
            if k == 1 or k % 25 == 0:
                log(f"{p.name}: chunk {k}")
        z = {"ids": np.concatenate(ids), "x": np.concatenate(xs),
             "vocab_json": np.array(json.dumps([list(m) for m in maps]))}
        if fp(p) != sig["source"]:
            raise RuntimeError("Categorical CSV changed during scan")
        write_npz(own, sig, **z)
    unique_ids(z["ids"])
    return z["ids"], z["x"], json.loads(str(z["vocab_json"].item()))


def load_first(p, date_cache, num_path, train):
    if not date_cache.exists():
        raise FileNotFoundError(f"Missing {date_cache}. Run python -u src/date_analysis.py first.")
    # Load only per-product arrays, not the large histogram tables.
    with np.load(date_cache, allow_pickle=False) as z:
        s = json.loads(str(z["signature"].item()))
        if (s.get("version") != 1 or s.get("date") != fp(p)
                or (train and s.get("labels") != fp(num_path))):
            raise RuntimeError("Date cache stale: rerun src/date_analysis.py")
        ids, first = z["ids"], z["first"]
    unique_ids(ids)
    return ids, first


def station_info(x):
    """First event, presence, maximum successive gap; 0 != not enough events."""
    ok = np.isfinite(x)
    n = ok.sum(axis=1)
    v = np.sort(np.where(ok, x, np.inf), axis=1)
    first = v[:, 0].copy()
    first[n == 0] = np.nan
    g = np.full(len(x), np.nan)
    if x.shape[1] >= 2:
        valid = np.arange(x.shape[1]-1)[None, :] < (n-1)[:, None]
        diff = np.zeros_like(v[:, :-1])
        np.subtract(v[:, 1:], v[:, :-1], out=diff, where=valid)
        g[n >= 2] = diff.max(axis=1)[n >= 2]
    return first, n > 0, g


def read_date(p, date_cache, num_path, train, own, args):
    first_ids, first = load_first(p, date_cache, num_path, train)
    h = header(p)
    g = {s: [f for f in h if re.fullmatch(s + r"_D\d+", f)]
         for s in ["L1_S24", "L1_S25", "L3_S32"]}
    if not all(g.values()) or D32 not in h or D24 not in h:
        raise ValueError("Required S24/S25/S32 Date columns absent")
    cols = sum(g.values(), [])
    sig = dict(version=VERSION, source=fp(p), cols=cols, aggregate=fp(date_cache))
    z = cached(own, sig, args.refresh_cache)
    if z is None:
        idx = pd.Index(first_ids)
        rows, vals, pres = [], [], []
        for k, ch in enumerate(pd.read_csv(p, usecols=["Id"] + cols,
                dtype={"Id": "int64", **dict.fromkeys(cols, "float64")},
                chunksize=args.chunksize), 1):
            ids = ch.Id.to_numpy(copy=True)
            pos = idx.get_indexer(ids)
            if np.any(pos < 0):
                raise ValueError("Date Id not in aggregate cache")
            f24, p24, g24 = station_info(ch[g["L1_S24"]].to_numpy())
            _, _, g25 = station_info(ch[g["L1_S25"]].to_numpy())
            p32 = np.isfinite(ch[g["L3_S32"]].to_numpy()).any(1)
            d32 = ch[D32].to_numpy() - first[pos]
            d24 = ch[D24].to_numpy() - f24
            v = np.round(np.column_stack([d32, d24, g24, g25]), 8)
            v[~np.isfinite(v)] = np.nan
            if np.any(v < 0):
                raise ValueError("Negative relative Date; verify cache and data")
            rows.append(ids)
            vals.append(v)
            pres.append(np.column_stack([p24, p32]))
            if k == 1 or k % 25 == 0:
                log(f"{p.name}: selected stations, chunk {k}")
        z = dict(ids=np.concatenate(rows), x=np.concatenate(vals),
                 presence=np.concatenate(pres))
        if fp(p) != sig["source"]:
            raise RuntimeError("Date CSV changed during scan")
        write_npz(own, sig, **z)
    z["first"] = align(z["ids"], first_ids, first)
    return z, {s: len(v) for s, v in g.items()}


def rate(d, n):
    return d/n if n else np.nan


def wilson(d, n):
    if not n:
        return np.nan, np.nan
    p = d/n
    z = 1.95996398454
    c = (p + z*z/(2*n))/(1+z*z/n)
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return 100*max(0, c-h), 100*min(1, c+h)


def mi(t):
    p = t/t.sum()
    q = p.sum(1)[:, None]*p.sum(0)[None, :]
    ok = p > 0
    return float((p[ok]*np.log(p[ok]/q[ok])).sum())


def js(a, b):
    if not a.sum() or not b.sum():
        return np.nan
    a, b = a/a.sum(), b/b.sum()
    m = (a+b)/2
    return float(sum((p[p>0]*np.log(p[p>0]/m[p>0])).sum() for p in [a,b])/2)


def grouped_scores(t, score):
    # Exact AP and tie-aware ROC-AUC for discrete risk scores.
    order = np.argsort(-score, kind="stable")
    s, t = score[order], t[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = t[:, 1].cumsum()[ends]
    fp_ = t[:, 0].cumsum()[ends]
    if tp[-1] == 0 or fp_[-1] == 0:
        return np.nan, np.nan
    ap = np.sum(np.diff(np.r_[0, tp])/tp[-1] *
                np.divide(tp, tp+fp_, out=np.zeros(len(tp), float), where=tp+fp_>0))
    auc = np.trapz(np.r_[0, tp/tp[-1]], np.r_[0, fp_/fp_[-1]]) if not hasattr(np, "trapezoid") else np.trapezoid(np.r_[0, tp/tp[-1]], np.r_[0, fp_/fp_[-1]])
    return float(ap), float(auc)


def cat_encoding(a, b, va, vb, dev, min_count, max_levels):
    # Raw vocab may contain Test tokens; only DEVELOPMENT counts decide retained levels.
    count = np.bincount(a[dev], minlength=len(va)+1)
    order = sorted(range(1, len(va)+1), key=lambda i: (-count[i], va[i-1]))
    keep = [i for i in order if count[i] >= min_count][:max_levels]
    names = [MISSING, UNKNOWN] + [va[i-1] for i in keep]
    mapping = {va[i-1]: j+2 for j, i in enumerate(keep)}
    def recode(x, vocab):
        lut = np.array([0]+[mapping.get(v, 1) for v in vocab], np.int32)
        return lut[x]
    return recode(a, va), recode(b, vb), names, []


def num_encoding(a, b, dev, date, bins):
    d = a[dev & np.isfinite(a)]
    if date:
        cuts = DELAY
        def apply(x):
            result = np.zeros(len(x), np.int32)
            ok = np.isfinite(x)
            result[ok] = 1 + np.searchsorted(cuts, x[ok], side="left")
            return result
        names = [MISSING, "0"]+[f"({l:g}, {r:g}]" for l,r in zip(cuts[:-1],cuts[1:])]+[f">{cuts[-1]:g}"]
    else:
        cuts = np.unique(np.quantile(d, np.arange(1,bins)/bins)) if len(d) else np.array([])
        if len(d):
            cuts = cuts[(cuts >= d.min()) & (cuts < d.max())]
        # Keep ties in one bin; labels explicitly show right-closed boundaries.
        e = [-np.inf, *cuts, np.inf]
        names = [MISSING]+[f"({l:.10g}, {r:.10g}]" for l,r in zip(e[:-1], e[1:])]
        def apply(x):
            result = np.zeros(len(x), np.int32)
            ok = np.isfinite(x)
            result[ok] = 1 + np.searchsorted(cuts, x[ok], side="left")
            return result
    return apply(a), apply(b), names, cuts.tolist()


def combine(cols, widths):
    total = int(np.prod(widths, dtype=np.int64))
    if total > MAX_GROUPS:
        raise ValueError(f"Too many joint groups: {total}")
    c = np.zeros(len(cols[0]), np.int32)
    for x, w in zip(cols, widths):
        c = c*w+x
    return c, total


def cont(x, y, n):
    return np.bincount(x*2+y, minlength=2*n).reshape(n, 2)


def summarize_groups(t, risk, mask, te, widths, names, key, args):
    rows = []
    dev, val = t
    for i in np.flatnonzero((dev.sum(1) >= args.min_support) &
                           (dev[:, 1] >= args.min_defects)):
        code = np.unravel_index(int(i), widths)
        n, d = int(dev[i].sum()), int(dev[i,1])
        nv, dv = int(val[i].sum()), int(val[i,1])
        lo, hi = wilson(d, n)
        lv, hv = wilson(dv, nv)
        rows.append(dict(combination=key,
            group=" & ".join(f"{f}={names[f][j]}" for f,j in zip(mask,code)),
            dev_count=n, dev_defects=d, dev_rate_pct=100*rate(d,n),
            dev_ci_low=lo, dev_ci_high=hi, fitted_risk_pct=100*risk[i],
            late_count=nv, late_defects=dv, late_rate_pct=100*rate(dv,nv),
            late_ci_low=lv, late_ci_high=hv, late_supported=nv>=args.min_support,
            test_count=int(te[i])))
    return rows


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out/(name+".csv"), index=False, encoding="utf-8-sig")


def bar(out, filename, df, col, title, label="combination", top=18):
    if df.empty or col not in df:
        return
    t = df.dropna(subset=[col]).nlargest(top,col).iloc[::-1]
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(13,max(4,.37*len(t)+1)))
    ax.barh(t[label],t[col],color=np.where(t[col]>=0,"#2878a9","#c44e52"))
    ax.axvline(0, color="black", lw=.7)
    ax.set_title(title); ax.set_xlabel(col); ax.grid(axis="x",alpha=.2)
    fig.tight_layout()
    fig.savefig(out/(filename+".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--chunksize", type=int, default=8000)
    p.add_argument("--early-fraction", type=float, default=.8)
    p.add_argument("--num-bins", type=int, default=5)
    p.add_argument("--min-support", type=int, default=100)
    p.add_argument("--min-defects", type=int, default=10)
    p.add_argument("--min-cat-count", type=int, default=20)
    p.add_argument("--max-cat-levels", type=int, default=30)
    p.add_argument("--alpha", type=float, default=50.)
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()
    if (not 0 < args.early_fraction < 1 or args.alpha <= 0 or
        min(args.chunksize,args.num_bins,args.min_support,args.min_defects,
            args.min_cat_count,args.max_cat_levels) < 1 or args.num_bins>20 or args.max_cat_levels>50):
        p.error("Invalid arguments")
    start = time.time()
    raw = args.root/"data/raw"
    base = args.root/"results/data_understanding"
    out = base/"cross_modality_analysis"
    cache = out/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    src = {s: {m: raw/f"{s}_{m}.csv" for m in ["numeric","categorical","date"]}
           for s in ["train","test"]}
    nh = set(header(src["train"]["numeric"])) & set(header(src["test"]["numeric"]))
    ch = set(header(src["train"]["categorical"])) & set(header(src["test"]["categorical"]))
    nf, cf = [f for f in NUM if f in nh], [f for f in CAT if f in ch]
    if not nf or not cf:
        raise ValueError("No matching focus Numeric or Categorical columns")
    skipped = [f for f in NUM+CAT if f not in nf+cf]
    blocks = {}
    for s in ["train","test"]:
        paths = src[s]
        n = read_numeric(paths["numeric"], nf, s=="train", cache/f"{s}_numeric.npz", args)
        ci,c,voc = read_cat(paths["categorical"], cf,
            base/"categorical_analysis_extra/cache"/f"{s}_selected.npz",
            cache/f"{s}_categorical.npz", args)
        d, station_cols = read_date(paths["date"],
            base/"date_analysis/cache"/f"{s}_date_aggregates.npz",
            src["train"]["numeric"], s=="train", cache/f"{s}_date.npz", args)
        ids = n["ids"]
        blocks[s] = dict(ids=ids, y=n.get("y"), n=n["x"],
            c=align(ids,ci,c), voc=voc, d=align(ids,d["ids"],d["x"]),
            first=align(ids,d["ids"],d["first"]),
            presence=align(ids,d["ids"],d["presence"]), station_cols=station_cols)
        del n,c,d
    tr,te = blocks["train"],blocks["test"]
    if pd.Index(tr["ids"]).isin(te["ids"]).any():
        raise ValueError("Train/Test Id overlap")
    y, first = tr["y"], tr["first"]
    if len(y)!=len(first) or not np.isin(y,[0,1]).all():
        raise ValueError("Invalid labels")
    dated = np.isfinite(first)
    if dated.sum() < 2:
        raise ValueError("Too few dated Train rows")
    cutoff = float(np.quantile(first[dated], args.early_fraction))
    dev = dated & (first < cutoff)
    late = dated & (first >= cutoff)
    if any(np.unique(y[m]).size!=2 for m in [dev,late]):
        raise ValueError("Each chronological partition needs both classes")
    prior = float(y[dev].mean())
    late_prior = float(y[late].mean())
    log(f"Early: {dev.sum():,}; Late: {late.sum():,}; undated: {(~dated).sum():,}")
    a,b,names,kind,enc = {},{},{},{},[]
    for typ, cols, key in [("numeric",nf,"n"),("categorical",cf,"c"),("date",DATES,"d")]:
        for j,f in enumerate(cols):
            if typ=="categorical":
                x,z,lab,cuts = cat_encoding(tr[key][:,j],te[key][:,j],
                    tr["voc"][j],te["voc"][j],dev,args.min_cat_count,args.max_cat_levels)
            else:
                x,z,lab,cuts = num_encoding(tr[key][:,j],te[key][:,j],dev,typ=="date",args.num_bins)
            a[f],b[f],names[f],kind[f]=x,z,lab,typ
            enc.append(dict(feature=f,modality=typ,bins=json.dumps(lab),
                cuts=json.dumps(cuts),dev_observed=int((x[dev]>0).sum()),
                late_observed=int((x[late]>0).sum()),test_observed=int((z>0).sum()),
                dev_unknown_or_rare=int((x[dev]==1).sum()) if typ=="categorical" else 0,
                late_unknown_or_rare=int((x[late]==1).sum()) if typ=="categorical" else 0,
                test_unknown_or_rare=int((z==1).sum()) if typ=="categorical" else 0))
    save(out,"01_feature_encoding",enc)
    features=list(a)
    metrics, groups = {}, []
    def evaluate(fs):
        fs=tuple(sorted(fs, key=features.index))
        if fs in metrics:
            return metrics[fs]
        w=[len(names[f]) for f in fs]
        x,k=combine([a[f] for f in fs],w)
        z,_=combine([b[f] for f in fs],w)
        d=cont(x[dev],y[dev],k); v=cont(x[late],y[late],k)
        t=np.bincount(z,minlength=k)
        n=d.sum(1)
        score=(d[:,1]+args.alpha*prior)/(n+args.alpha)
        dap,dauc=grouped_scores(d,score); vap,vauc=grouped_scores(v,score)
        mx,km=combine([(a[f]>0).astype(np.int32) for f in fs],[2]*len(fs))
        md=cont(mx[dev],y[dev],km); mv=cont(mx[late],y[late],km)
        ms=(md[:,1]+args.alpha*prior)/(md.sum(1)+args.alpha)
        map_,mauc=grouped_scores(mv,ms)
        key=" + ".join(fs)
        r=dict(combination=key,size=len(fs),modalities="+".join(kind[f] for f in fs),
               dev_ap=dap,dev_auc=dauc,late_ap=vap,late_auc=vauc,
               late_ap_over_baseline=vap-late_prior,late_missing_ap=map_,late_missing_auc=mauc,
               late_ap_gain_over_missing=vap-map_,dev_mi=mi(d),late_mi=mi(v),
               dev_value_mi_over_missing=max(0.,mi(d)-mi(md)),
               js_early_late=js(n,v.sum(1)),js_early_test=js(n,t),
               js_full_train_test=js(np.bincount(x,minlength=k),t),
               late_unseen_group_count=int(v[n==0].sum()),test_unseen_group_count=int(t[n==0].sum()),
               late_unseen_group_pct=100*v[n==0].sum()/v.sum(),
               test_unseen_group_pct=100*t[n==0].sum()/t.sum())
        if len(fs)>1:
            sub=[evaluate(q) for q in it.combinations(fs,len(fs)-1)]
            best=max(sub,key=lambda q:q["dev_ap"])
            r.update(reference=best["combination"],reference_dev_ap=best["dev_ap"],
                     reference_late_ap=best["late_ap"],
                     late_ap_gain_over_reference=vap-best["late_ap"],
                     late_ap_gain_over_best_late_subset=vap-max(q["late_ap"] for q in sub),
                     dev_mi_gain_over_reference=mi(d)-best["dev_mi"])
        metrics[fs]=r
        if len(fs)>1 and len(set(kind[f] for f in fs))==len(fs):
            groups.extend(summarize_groups((d,v),score,fs,t,w,names,key,args))
        return r
    for f in features:
        evaluate((f,))
    for f,g in it.combinations(features,2):
        if kind[f]!=kind[g]:
            evaluate((f,g))
    # Targeted triplets rather than a huge all-column interaction search.
    triples=[]
    for f in nf:
        for c in [cf[0], "L1_S24_F1530"]:
            for d in ([REL32] if c==cf[0] else [GAP24,REL24]):
                if c in cf:
                    triples.append((f,c,d))
    for f in nf:
        if "L3_S32_F3851" in cf:
            triples.append((f,"L3_S32_F3851",REL32))
    for fs in triples:
        evaluate(fs)
    df=pd.DataFrame(metrics.values())
    singles=df[df["size"]==1].copy()
    pairs=df[df["size"]==2].copy()
    triples_df=df[df["size"]==3].copy()
    save(out,"02_single_signals",singles)
    save(out,"03_pair_interactions",pairs.sort_values("late_ap",ascending=False))
    save(out,"04_triple_interactions",triples_df.sort_values("late_ap",ascending=False))
    gdf=pd.DataFrame(groups)
    if not gdf.empty:
        gdf=gdf.sort_values(["fitted_risk_pct","dev_count"],ascending=False)
        gdf["dev_lift"]=gdf.dev_rate_pct/(100*prior)
        gdf["late_lift"]=gdf.late_rate_pct/(100*late_prior)
        gdf["late_minus_dev_pp"]=gdf.late_rate_pct-gdf.dev_rate_pct
    save(out,"05_supported_dev_risk_groups",gdf)

    # Cross-modality presence: selected N/C columns vs all Date columns in station.
    presence, assoc, definitions = [],[],[]
    for i,st in enumerate(STATIONS):
        ncols=[j for j,f in enumerate(nf) if f.startswith(st+"_")]
        ccols=[j for j,f in enumerate(cf) if f.startswith(st+"_")]
        if not ncols or not ccols:
            log(f"Skipping presence review {st}: no selected N/C features")
            continue
        definitions.append(dict(station=st,numeric_features=[nf[j] for j in ncols],
             categorical_features=[cf[j] for j in ccols],
             date_columns_train=tr["station_cols"][st],date_columns_test=te["station_cols"][st]))
        def flags(data):
            return np.column_stack([np.isfinite(data["n"][:,ncols]).any(1),
                (data["c"][:,ccols]>0).any(1),data["presence"][:,i]])
        f,g=flags(tr),flags(te)
        u,_=combine([f[:,j].astype(np.int32) for j in range(3)],[2]*3)
        w,_=combine([g[:,j].astype(np.int32) for j in range(3)],[2]*3)
        c=cont(u,y,8); cd=cont(u[dev],y[dev],8); cl=cont(u[late],y[late],8)
        tt=np.bincount(w,minlength=8)
        for k in range(8):
            n,d=int(c[k].sum()),int(c[k,1])
            lo,hi=wilson(d,n)
            presence.append(dict(station=st,pattern=f"N{(k>>2)&1} C{(k>>1)&1} D{k&1}",
                train_count=n,train_defects=d,train_pct=100*n/len(y),
                defect_rate_pct=100*rate(d,n),ci_low=lo,ci_high=hi,
                early_count=int(cd[k].sum()),early_defects=int(cd[k,1]),
                late_count=int(cl[k].sum()),late_defects=int(cl[k,1]),
                test_count=int(tt[k]),test_pct=100*tt[k]/len(g)))
        for split,ff in [("train",f),("test",g)]:
            for j,k in it.combinations(range(3),2):
                x,z=ff[:,j],ff[:,k]
                both=int((x&z).sum()); union=int((x|z).sum())
                assoc.append(dict(station=st,split=split,modalities="NCD"[j]+"+"+"NCD"[k],
                    both_observed=both,only_first=int((x&~z).sum()),
                    only_second=int((~x&z).sum()),both_missing=int((~x&~z).sum()),
                    observed_jaccard=rate(both,union),agreement_pct=100*(x==z).mean()))
    pdf=pd.DataFrame(presence)
    save(out,"06_cross_modality_presence",pdf)
    save(out,"07_presence_association",assoc)
    split_rows=[]
    for label,m in [("early",dev),("late",late),("undated",~dated)]:
        v=first[m & dated]
        split_rows.append(dict(split=label,rows=int(m.sum()),defects=int(y[m].sum()),
            defect_rate_pct=100*rate(y[m].sum(),m.sum()),
            first_min=float(v.min()) if len(v) else np.nan,
            first_max=float(v.max()) if len(v) else np.nan))
    save(out,"08_temporal_split",split_rows)
    if not args.tables_only:
        bar(out,"P01_single_late_AP",singles,"late_ap","Single features: late Train AP")
        bar(out,"P02_pair_late_AP_gain",pairs,"late_ap_gain_over_reference","Pairs: late AP gain over early-selected single")
        bar(out,"P03_triple_late_AP_gain",triples_df,"late_ap_gain_over_reference","Triples: late AP gain over early-selected pair")
        bar(out,"P04_value_over_missing",df,"late_ap_gain_over_missing","Late AP gain over missing flags")
        bar(out,"P05_joint_drift",pairs,"js_full_train_test","Joint train/test JS (including missing)")
        if not gdf.empty:
            top=gdf.head(15).iloc[::-1]
            fig,ax=plt.subplots(figsize=(15,max(5,.45*len(top))))
            pos=np.arange(len(top))
            ax.barh(pos-.17,top.dev_rate_pct,height=.32,label="Early observed rate",color="#2878a9")
            ok=top.late_supported.to_numpy()
            ax.barh(pos[ok]+.17,top.late_rate_pct[ok],height=.32,label="Late supported rate",color="#e28a36")
            ax.set_yticks(pos,top.group); ax.axvline(100*late_prior,color="red",ls="--",label="Late baseline")
            ax.set_xlabel("Defect rate (%)"); ax.set_title("High fitted-risk groups selected on early Train")
            ax.legend(); fig.tight_layout(); fig.savefig(out/"P06_early_late_risk.png",dpi=150,bbox_inches="tight");plt.close(fig)
        if not pdf.empty:
            pdf["label"]=pdf.station+" / "+pdf.pattern
            bar(out,"P07_presence_risk",pdf,"defect_rate_pct","Selected modality presence: descriptive full Train risk","label",16)
    summary=dict(status="DONE",train_rows=len(y),train_defects=int(y.sum()),test_rows=len(te["ids"]),
        baseline_pct=100*float(y.mean()),early_rows=int(dev.sum()),late_rows=int(late.sum()),
        excluded_undated=int((~dated).sum()),early_defects=int(y[dev].sum()),late_defects=int(y[late].sum()),
        early_baseline_pct=100*prior,late_baseline_pct=100*late_prior,chronological_cutoff=cutoff,
        numeric_features=nf,categorical_features=cf,date_features=DATES,skipped_features=skipped,
        singles=len(singles),pairs=len(pairs),triples=len(triples_df),supported_dev_groups=len(gdf),
        presence_definitions=definitions,min_support=args.min_support,min_defects=args.min_defects,
        smoothing_alpha=args.alpha,min_cat_count=args.min_cat_count,max_cat_levels=args.max_cat_levels,
        tables_only=args.tables_only,seconds=round(time.time()-start,2),
        notes=["Prior full-Train EDA selected the focus features: late Train audit is exploratory, not independent validation.",
               "Risk tables, numeric quantiles, category retention and comparison references use early Train only.",
               "Test has no labels; JS includes missing and uses early-fitted bins. Rare and novel categories share a fallback bin.",
               "Presence measures selected N/C columns and all Date columns per station, not verified physical visits.",
               "Event gaps use ordered observed timestamps within a station, not confirmed waiting time.",
               "Full-product and station summaries may only be available after processing; check prediction horizon and leakage next.",
               "No automatic feature removal or deployable model fitted."])
    temp=out/"00_summary.tmp.json"
    temp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(out/"00_summary.json")
    log(f"DONE. {out} ({summary['seconds']} seconds)")


def _local_code(pair, kind, rows, review):
    """Discretize only against W0. Zero always means no measurement."""
    i = np.asarray(pair[:, 0])
    x = np.asarray(pair[:, 1])
    if kind == "D":
        x = x-rows.start.to_numpy()[i]
    early = review.window[i] == 0
    train = x[early]
    if kind == "C":
        values, count = np.unique(train, return_counts=True)
        # Unknown and rare are distinct, with unpooled literals retained in categorical EDA.
        top = values[np.argsort(-count, kind="stable")[:6]]
        code = np.where(np.isin(x, values), 2, 1).astype(np.int32)
        for k, token in enumerate(top, 3):
            code[x == token] = k
        return i, code, len(top)+3
    cuts = np.unique(np.quantile(train, [.05,.25,.5,.75,.95])) if len(train) else []
    return i, np.searchsorted(cuts, x, "right").astype(np.int32)+1, len(cuts)+2


def _anchor(review, column):
    i, code, width = column
    dense = np.zeros(len(review.window), np.int32)
    dense[i] = code
    return dense, width, review.table(i, code, width)


def _sparse_pair(review, left, anchor):
    """Only visit rows observed in the left field. Recover the rest by subtraction."""
    i, code, width = left
    dense, w, totals = anchor
    joint, n = combine([code, dense[i]], [width, w])
    t = review.table(i, joint, n)
    t[:, :, :w] = totals - t[:, :, w:].reshape(6, 2, width-1, w, 7).sum(axis=2)
    if t.min() < 0:
        raise ValueError("Invalid joint marginal")
    return t


def station_interactions():
    """One W0-ranked local anchor per field, plus station triples and distinct masks."""
    import data_understanding as du
    import advanced_feature_engineering as af
    rows, train, review = du.review_context()
    blocks, scores = {}, []
    for mod, k in zip(("numeric", "categorical", "date"), "NCD"):
        blocks[k] = du.sparse_columns(mod, rows, train)
        f = pd.read_parquet(du.EDA / f"{mod}_analysis/temporal_signals.parquet")
        f = f[(f.family == mod) & (f.cohort == "outside")]
        scores.append(f[["signal","station","w0_ap_ratio"]].assign(mod=k))
    raw = pd.concat(scores).merge(pd.read_csv(du.PREP / "duplicate_constant_handling/01_feature_policy.csv"),
                                  left_on=["signal","station"], right_on=["feature","station"],
                                  validate="one_to_one")
    raw = raw.sort_values(["w0_ap_ratio", "fit_observed", "signal"], ascending=[False,False,True])
    routes = pd.read_parquet(af.RESEARCH_DIR / "active_routes.parquet", columns=["Id","lines","stations"])
    if not np.array_equal(routes.Id, rows.Id):
        raise ValueError("Route keys changed")
    route = routes.lines.to_numpy().astype(np.int32)
    relations, seen, covered = [], set(), set()
    for st, pool in raw.groupby("station", sort=False):
        anchors, labels = {}, {}
        for k, group in pool.groupby("mod"):
            key = group.signal.iloc[0]
            labels[k] = key
            anchors[k] = _anchor(review, _local_code(blocks[k][key], k, rows, review))
        for rec in pool.itertuples():
            name, k = rec.signal, rec.mod
            left = _local_code(blocks[k][name], k, rows, review)
            order = {"N":"CDN", "C":"DNC", "D":"NCD"}[k]
            # Every column gets a partner even if W0 support is zero.
            target = next((a for a in order if a in labels and labels[a] != name), None)
            if target is None:
                continue
            candidates = {target}
            if name == labels[k] or (pool[pool["mod"] == k].signal.iloc[:2] == name).any():
                candidates.update(labels)
            for a in sorted(candidates):
                key = labels[a]
                pair = tuple(sorted((name, key)))
                if name == key or pair in seen:
                    continue
                seen.add(pair)
                covered.update(pair)
                t = _sparse_pair(review, left, anchors[a])
                family = "x".join(sorted([k, a], key="NCD".index))
                review.evaluate(name+"*"+key, family, st, t)
                # Conditional correlation is on jointly observed ordinal bins only.
                idx, code, width = left
                partner = anchors[a][0][idx]
                both = review.fit[idx] & (partner > 0)
                x, y = code[both], partner[both]
                corr = np.nan
                if len(x) > 1 and x.min() != x.max() and y.min() != y.max() and "C" not in (k, a):
                    corr = np.corrcoef(x, y)[0, 1]
                mat = t[[0, 1, 2, 3, 5], :, :, 0].sum(axis=(0,1)).reshape(width, -1)
                relations.append(dict(signal=name+"*"+key, left=name, right=key, station=st,
                                      family=family, joint_fit=int(both.sum()), bin_corr=corr,
                                      shared_mi=mi(mat), left_width=width, right_width=mat.shape[1]))
        for rec in pool.drop_duplicates("mask_group").itertuples():
            i = blocks[rec.mod][rec.signal][:, 0]
            for k, anchor in anchors.items():
                t = _sparse_pair(review, (i, np.ones(len(i), np.int32), 2), anchor)
                review.evaluate("mask/"+rec.signal+"*"+labels[k], "Mx"+k, st, t)
        if len(anchors) == 3:
            code, width = combine([anchors[k][0] for k in "NCD"], [anchors[k][1] for k in "NCD"])
            review.evaluate("*".join(labels[k] for k in "NCD"), "NxCxD", st,
                            review.table(review.all_rows, code, width))
        a = "N" if "N" in anchors else "C"
        station = ((routes.stations.to_numpy() >> int(st.split("_S")[1])) & 1).astype(np.int32)
        code, width = combine([station, route, anchors[a][0]], [2, 16, anchors[a][1]])
        review.evaluate("route/"+st+"*"+labels[a], "station_route_sensor", st,
                        review.table(review.all_rows, code, width), "RETROSPECTIVE_ONLY")
        if len(pool) > 100:
            log(f"Joint states {st} ({len(pool)} fields)")
    if covered != set(raw.signal):
        raise ValueError("Unpaired fields "+str(set(raw.signal)-covered))
    out = du.EDA / "cross_modality_analysis"
    pd.DataFrame(relations).to_parquet(out / "station_associations.parquet", index=False)
    review.save(out / "joint_signals.parquet")


if __name__=="__main__":
    main()
