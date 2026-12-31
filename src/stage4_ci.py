"""Paired block bootstrap. Count score ranks only at positives for exact AUC/AP with ties."""
import numpy as np
import pandas as pd
from stage4 import OUT, rates, ratio, require
from stage4_evaluate import load, rules


def replicates(y,p,tie,b,w,cuts,budgets):
    # w[draw,block] contains the multiplicity of each entire Date block.
    counts = lambda ix: np.bincount(b[ix],minlength=w.shape[1])
    positive = y==1
    pos = w @ counts(positive)
    neg = w @ counts(~positive)
    invalid = (pos==0)|(neg==0)
    order = np.lexsort((tie,-p))
    s = -p[order]
    ip = np.flatnonzero(positive[order])
    wp = w[:,b[order[ip]]]
    left,right = np.searchsorted(s,s[ip],"left"),np.searchsorted(s,s[ip],"right")
    def prefix(mask,at):
        c = np.stack([np.searchsorted(np.flatnonzero(mask & (b[order]==j)),at)
                      for j in range(w.shape[1])])
        return w@c
    flags = positive[order]
    before = prefix(~flags,left)
    through = prefix(~flags,right)
    tp = prefix(flags,right)
    common = dict(auc=ratio(np.sum(wp*(neg[:,None]-.5*(before+through)),axis=1),pos*neg),
                  ap=ratio(np.sum(wp*ratio(tp,tp+through),axis=1),pos))
    if budgets:
        pre = prefix(np.ones(len(y),bool),ip)
        for f in budgets:
            k = np.floor((pos+neg)*f)
            hits = np.minimum(wp,np.maximum(k[:,None]-pre,0)).sum(axis=1)
            common["precision@"+str(f)] = ratio(hits,k)
            common["recall@"+str(f)] = ratio(hits,pos)
    for rule,t in cuts:
        pred = p>=t
        tp = w @ counts(pred & positive)
        fp = w @ counts(pred & ~positive)
        yield rule,pd.DataFrame({**rates(neg-fp,fp,pos-tp,tp),**common}).loc[~invalid]


def main():
    lock,df = load()
    b = np.floor((df.end.to_numpy()-df.end.min())/lock["block_date"]).astype(int)
    n = b.max()+1
    draws = lock["replicates"]
    # Row zero is the original sample, excluded from percentiles.
    w = np.vstack([np.ones(n),np.random.default_rng(lock["bootstrap_seed"]).multinomial(n,[1/n]*n,draws)])
    ties = np.random.default_rng(lock["tie_seed"]).permutation(len(df))
    rows = []
    def emit(name,rule,metric,frame):
        z = frame.iloc[1:]
        quant = z.quantile([.025,.975])
        for c in z:
            rows.append(dict(protocol=protocol,model=name,rule=rule,comparison=metric,
                             statistic=c,estimate=frame[c].iloc[0],low=quant.at[.025,c],
                             high=quant.at[.975,c],blocks=n,excluded=draws-len(z)))
    for protocol,mask in [("natural",np.ones(len(df),bool)),("balanced",df.balanced.to_numpy())]:
        groups = {}
        y = df.Response.to_numpy()[mask]
        for key in ["final",*lock["models"]]:
            p = df[key].to_numpy()[mask]
            for rule,frame in replicates(y,p,ties[mask],b[mask],w,rules(lock,key),
                                          lock["budgets"] if protocol=="natural" else []):
                require(frame.index[0]==0,"Missing class in original sample")
                emit(key,rule,"absolute",frame)
                if key=="final":
                    ref = frame
                else:
                    group = lock["models"][key]["group"]
                    groups.setdefault((group,rule),[]).append(frame)
                    emit(key,rule,"minus_final",frame-ref)
        means = {k:sum(v)/len(v) for k,v in groups.items()}
        for (name,rule),frame in means.items():
            emit(name+"_mean",rule,"absolute",frame)
            emit(name+"_mean",rule,"minus_final",frame-ref)
            if name!="full":
                emit(name+"_mean",rule,"minus_full",frame-means["full",rule])
        pd.DataFrame(rows).to_csv(OUT/"intervals.csv",index=False)
        print(protocol,n,"blocks",draws,"replicates",len(rows),"rows",flush=True)


if __name__=="__main__":
    main()
