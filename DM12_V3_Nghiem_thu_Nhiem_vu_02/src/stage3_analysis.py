"""Descriptive Fit/Validation mining and separate frozen-model error analysis."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from stage3_source import OUT, CACHE, sha
from stage3_replay import locked

NAVY, TEAL, RED = "#16324a","#007f79","#b84d29"
plt.rcParams.update({"text.color":NAVY,"axes.labelcolor":NAVY,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#cbd6de","font.size":10})


def family(c):
    return "History" if c.startswith("hist") else "Route" if c.startswith("fe__") else "Inter"


def describe(train,x):
    meta = pd.read_parquet(CACHE/"membership.parquet").query("split != 'holdout'").set_index("Id")
    meta = meta.join(train[["end","Response"]])
    x = x.loc[meta.index]
    availability = pd.read_parquet(CACHE/"availability.parquet").loc[meta.index]
    fit = meta.split.eq("fit")
    val = meta.split.eq("validation")
    cuts = np.quantile(meta.end[fit],[.25,.50,.75],method="higher")
    block = np.searchsorted(cuts,meta.end,side="right")
    ref = fit & (block==0)
    results, pairs = [], []
    for split,mask in [("fit",fit),("validation",val)]:
        corr = x[mask].corr(method="spearman",min_periods=30)
        for j,c in enumerate(x):
            for other in x.columns[:j]:
                pairs.append(dict(split=split,feature=c,other=other,rho=corr.loc[c,other],
                                  n=(mask & x[c].notna() & x[other].notna()).sum()))
            v = x[c].astype(float)
            row = dict(split=split,order=j+1,feature=c,group=family(c),n=mask.sum(),
                       missing=v[mask].isna().mean())
            for y in (0,1):
                a = v[mask & meta.Response.eq(y)]
                row[f"missing_{y}"] = a.isna().mean()
                for p in [25,50,75]:
                    row[f"q{p}_{y}"] = a.quantile(p/100)
            if c in availability:
                for mode in ["later","tie","unknown"]:
                    row[mode] = availability.loc[mask,c].eq(mode).mean()
            # Diagnostic non-monotone association. Fit bins and risks only in first quarter.
            edges = np.unique(v[ref].dropna().quantile(np.arange(1,10)/10))
            codes = np.where(v.isna(),0,np.searchsorted(edges,v,side="right")+1)
            stats = meta.Response[ref].groupby(codes[ref]).agg(["sum","size"])
            prior = meta.Response[ref].mean()
            risk = (stats["sum"]+20*prior)/(stats["size"]+20)
            scores = pd.Series(codes,index=v.index).map(risk).fillna(prior)
            windows = [(f"W{k}",fit & (block==k)) for k in (1,2,3)] if split=="fit" else [("validation",val)]
            for key,idx in windows:
                row["auc_"+key] = roc_auc_score(meta.Response[idx],scores[idx])
            row["auc"] = np.mean([row["auc_"+k] for k,_ in windows])
            results.append(row)
    print("Fit completion cuts",cuts,"W0",ref.sum())
    stats = pd.DataFrame(results)
    stats.to_csv(OUT/"final_profile.csv",index=False)
    pd.DataFrame(pairs).to_csv(OUT/"correlation.csv",index=False)
    plot_profile(stats)


def plot_profile(stats):
    fit,val = [stats[stats.split==k].set_index("feature") for k in ["fit","validation"]]
    names = [f"{j:02}   "+c.replace("R3neighbor","N").replace("R3sort2","Sort").replace("fe__date__","")
             for j,c in enumerate(fit.index,1)]
    auc = fit[["auc_W1","auc_W2","auc_W3"]].assign(V=val.auc).values
    miss = np.column_stack([fit.missing,val.missing,val.later])*100
    fig,(a,b) = plt.subplots(1,2,figsize=(12,12),gridspec_kw={"width_ratios":[4,3]})
    fig.subplots_adjust(left=.39,right=.98,top=.865,bottom=.095,wspace=.15)
    for ax,values,labels,cmap,lo,hi in [(a,auc,["W1","W2","W3","Val"],"PuBuGn",.45,.88),
                                         (b,miss,["Thiếu Fit","Thiếu Val","Eⱼ > Eᵢ"],"Oranges",0,100)]:
        ax.imshow(np.ma.masked_invalid(values),aspect="auto",cmap=cmap,vmin=lo,vmax=hi)
        ax.set_xticks(range(len(labels)),labels)
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=6)
        ax.set_yticks(range(len(names)),names if ax==a else [],fontsize=9)
        ax.spines[["left","bottom"]].set_visible(False)
        for (i,j),v in np.ndenumerate(values):
            label = "—" if np.isnan(v) or (ax==b and j==2 and i==3) else (f"{v:.3f}" if ax==a else f"{v:.1f}%")
            ax.text(j,i,label,ha="center",va="center",fontsize=9,color="white" if v>lo+.6*(hi-lo) else NAVY)
    fig.text(.035,.958,"Khả năng phân biệt và thời điểm hoàn tất của hàng kế tiếp",weight="bold",fontsize=18)
    fig.text(.035,.925,"30 biến Final theo thứ tự mô hình  /  Fit và Validation 1:1",fontsize=12)
    a.set_title("AUC đơn biến",pad=15,weight="bold")
    b.set_title("Thiếu và hàng sau hoàn tất muộn",pad=15,weight="bold")
    fig.text(.035,.047,"Học điểm rủi ro trên 25% đầu của Fit theo Date cuối. W1–W3 là ba phần tư sau. Val là Validation.")
    fig.text(.035,.023,"Cột cuối tính trên Validation. Dấu — chỉ biến không có một hàng kế tiếp duy nhất. N là R3neighbor, Sort là R3sort2.")
    fig.savefig(OUT/"profile.png",dpi=145)
    plt.close(fig)


def retained(x):
    past = pd.read_parquet(CACHE/"past_rus42.parquet")
    shared = x.columns.intersection(past.columns)
    assert len(shared)==5 and past.index.equals(x.index)
    members = pd.read_parquet(CACHE/"membership.parquet").set_index("Id")
    results = []
    for split in ("fit","validation"):
        ids = members.index[members.split==split]
        for c in shared:
            a,b = x.loc[ids,c],past.loc[ids,c]
            results.append(dict(split=split,feature=c,missing_changed=(a.isna()!=b.isna()).sum(),
                                different=(~(a.eq(b)|(a.isna() & b.isna()))).sum(),
                                max_abs_difference=(a-b).abs().max(),
                                beyond_1e_7=(~np.isclose(a,b,atol=1e-7,rtol=0,equal_nan=True)).sum()))
    pd.DataFrame(results).to_csv(OUT/"retained.csv",index=False)


def errors(train,x):
    lock = json.loads((OUT/"past_lock.json").read_text())
    for path,digest in lock["sha256_lf"].items():
        assert hashlib.sha256(Path(path).read_text(encoding="utf-8-sig").encode()).hexdigest()==digest
    pred = pd.read_parquet(CACHE/"holdout_predictions.parquet").set_index("Id")
    model = locked()
    subset = x.loc[pred.index]
    shap = model.predict(subset,pred_contrib=True,validate_features=True,num_threads=3)
    np.testing.assert_allclose(shap.sum(axis=1),np.log(pred.probability/(1-pred.probability)),atol=1e-10,rtol=0)
    pred["case"] = np.select([(pred.Response==1)&(pred.prediction==0),(pred.Response==0)&(pred.prediction==1),
                              pred.Response==1],["FN","FP","TP"],default="TN")
    pred["missing_F3850"] = train.loc[pred.index,"L3_S32_F3850"].isna()
    pred["base"] = shap[:,-1]
    groups = ["Inter","History","Route"]
    for g in groups:
        pred[g] = shap[:,[j for j,c in enumerate(x) if family(c)==g]].sum(axis=1)
    pred["start_next"] = shap[:,0]
    pred["series_single"] = subset.R1__SeriesLen.eq(1)
    pred.to_parquet(CACHE/"case_shap.parquet")
    parts = []
    for key in ["all","missing_F3850","series_single"]:
        for flag,sub in ([("all",pred)] if key=="all" else pred.groupby(key)):
            for case,block in sub.groupby("case"):
                item = dict(cohort=key,value=flag,case=case,n=len(block),median_p=block.probability.median())
                for name in ["base",*groups,"start_next"]:
                    item[name] = block[name].mean()
                    item["abs_"+name] = block[name].abs().mean()
                parts.append(item)
    summary = pd.DataFrame(parts)
    summary.to_csv(OUT/"errors.csv",index=False)
    print(summary.iloc[:8,:].round(4).to_string(index=False))
    fig,axes = plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    fig.subplots_adjust(top=.72,left=.11,right=.96,bottom=.22,wspace=.15)
    overall = summary[summary.cohort=="all"].set_index("case")
    for ax,cases,title in zip(axes,[["TP","FN"],["TN","FP"]],["Sản phẩm lỗi","Sản phẩm tốt"]):
        for delta,case,color in zip([-.17,.17],cases,[TEAL,RED]):
            values = overall.loc[case,groups].astype(float)
            bars = ax.barh(np.arange(3)+delta,values,height=.29,color=color,label=f"{case}   n = {overall.at[case,'n']}")
            ax.bar_label(bars,fmt="%+.2f",padding=4,fontsize=9)
        ax.axvline(0,color=NAVY,lw=.8)
        ax.set_xlim(-5,5)
        ax.set_yticks(range(3),["Liên sản phẩm","History","Route"])
        ax.legend(loc="upper center",bbox_to_anchor=(.5,1.2),ncol=2,frameon=False)
        ax.set_title(title,pad=37,weight="bold")
        ax.set_xlabel("Đóng góp trung bình vào log-odds lỗi")
    axes[0].invert_yaxis()
    fig.text(.04,.92,"Vai trò từng nhóm biến trong dự đoán đúng và sai",fontsize=17,weight="bold")
    fig.text(.04,.045,"TreeSHAP  /  Final 30 biến  /  Test 1:1. Cộng SHAP trong nhóm trước khi lấy trung bình. Giá trị dương đẩy điểm về lớp lỗi.")
    fig.savefig(OUT/"errors.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    train = pd.read_parquet(CACHE/"train.parquet",columns=["Id","end","Response","L3_S32_F3850"]).set_index("Id")
    x = pd.read_parquet(CACHE/"final30.parquet")
    describe(train,x)
    retained(x)
    errors(train,x)
    log = []
    for path in sorted(CACHE.glob("*.parquet")):
        f = pq.ParquetFile(path)
        ids = f.read(columns=["Id"])["Id"].to_numpy()
        assert len(np.unique(ids))==len(ids)==f.metadata.num_rows
        log.append(dict(file=path.name,rows=len(ids),columns=len(f.schema.names),bytes=path.stat().st_size,
                        sha256=sha(path),schema="|".join(f.schema.names)))
    pd.DataFrame(log).to_csv(OUT/"cache_manifest.csv",index=False)
