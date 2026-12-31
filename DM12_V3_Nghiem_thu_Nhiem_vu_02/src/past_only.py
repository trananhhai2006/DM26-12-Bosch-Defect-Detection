"""Stage 3. Fixed, label-free transformations on natural dated Bosch Train."""
import numpy as np
import pandas as pd

from stage3_source import CACHE, OUT, SENSORS, sample, sha

ROUTE = "fe__date__L3_S33__start_since_product_first"
HISTORY = [(SENSORS[0],1),(SENSORS[1],1),(SENSORS[2],1),(SENSORS[1],5)]
INPUT = ["Id","start","end","s33",*SENSORS]
WINDOW = 100  # 1 Date unit, integer hundredths
MIN_COUNT = 5


def prior_mean(time, values, width):
    """Sorted completion ticks. Left-inclusive window, excluding the entire current tick."""
    ok = np.isfinite(values)
    t = time[ok]
    prefix = np.r_[0., np.cumsum(values[ok],dtype=np.float64)]
    lo = np.searchsorted(t,t-width,side="left")
    hi = np.searchsorted(t,t,side="left")
    valid = hi-lo >= MIN_COUNT
    means = np.full(len(time),np.nan)
    means[np.flatnonzero(ok)[valid]] = (prefix[hi[valid]]-prefix[lo[valid]])/(hi-lo)[valid]
    return means


def transform(rows):
    """No fitted parameters. Input is the complete natural stream, never a RUS subset."""
    if not rows.Id.is_unique or rows.Id.isna().any():
        raise ValueError("Expected one row per product")
    r = rows.loc[:,INPUT].dropna(subset=["start","end"]).set_index("Id").sort_values("end",kind="stable")
    if not np.isfinite(r[["start","end"]]).all().all() or (r.start>r.end).any():
        raise ValueError("Invalid dates")
    seen = r.s33.notna()
    if not r.loc[seen,"s33"].between(r.start[seen],r.end[seen]).all():
        raise ValueError("S33 outside product interval")
    t = np.rint(r.end.to_numpy()*100).astype(np.int64)
    start = np.rint(r.start.to_numpy()*100).astype(np.int64)
    duration = t-start
    out = {ROUTE:(r.s33-r.start).to_numpy()}
    # Integer micro-units prevent tie order from changing floating-point prefix sums.
    for sensor in SENSORS:
        values = np.rint(r[sensor].to_numpy(float)*1e6)
        values[~np.isfinite(values)] = np.nan
        mean = prior_mean(t,values,WINDOW)
        out[f"past__{sensor}__delta_w1"] = (values-mean)/1e6
        for name,w in HISTORY:
            if sensor==name:
                v = mean if w==1 else prior_mean(t,values,w*WINDOW)
                out[f"hist__{name}__mean_w{w}"] = v/1e6

    # rank(method=min) gives the same number of strictly earlier completions to all ties.
    out["past__completed_same_start"] = pd.Series(t).groupby(start).rank(method="min").to_numpy()-1
    at = seen.to_numpy()
    prev = np.searchsorted(t[at],t[at],side="left")-1
    gap = np.full(len(t),np.nan)
    valid = prev>=0
    gap[np.flatnonzero(at)[valid]] = (t[at][valid]-t[at][prev[valid]])/100
    out["past__S33_completion_gap"] = gap
    typical = prior_mean(t,duration,WINDOW)
    out["past__duration_mean_w1"] = typical/100
    out["past__duration_delta_w1"] = (duration-typical)/100
    return pd.DataFrame(out,index=r.index,dtype=np.float32)


def main():
    rows = pd.read_parquet(CACHE/"train.parquet",columns=INPUT+["split","Response"])
    x = transform(rows)
    assert x.shape==(1183165,17) and np.isfinite(x.fillna(0)).all().all()
    x.to_parquet(CACHE/"past_natural.parquet")
    # Labels are used only for sampling after the complete transform.
    balanced = sample(rows)
    x.loc[balanced.Id].to_parquet(CACHE/"past_rus42.parquet")
    reports = []
    for part in ("fit","validation"):
        z = x.loc[rows.Id[rows.split==part]]
        reports.append(pd.DataFrame(dict(split=part, rows=len(z), observed=z.count(),
                                         distinct=z.nunique(),missing=z.isna().mean())))
    pd.concat(reports).rename_axis("feature").to_csv(OUT/"past_quality.csv")
    print("Natural",x.shape,"RUS",len(balanced),"source",sha(CACHE/"train.parquet"))


if __name__=="__main__":
    main()
