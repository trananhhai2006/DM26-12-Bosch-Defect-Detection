"""Matched threshold comparison and course figures from frozen outputs only."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from t04_fit import OUT,SEEDS,report,ranking
from stage4_evaluate import load
from stage4_ci import replicates

def matched():
    _,b=load()
    a=pd.read_parquet(OUT/"scores.parquet")
    assert a.index.equals(b.index)
    ctrl=json.loads((OUT/"control.json").read_text())
    start=json.loads((OUT/"test_start.json").read_text())
    assert ctrl["utc"]<start["utc"]
    lock=json.loads((OUT/"lock.json").read_text())
    mask=b.balanced.values
    y=b.Response.values[mask]
    block=np.floor((b.end.to_numpy()-b.end.min())/30).astype(int)
    n=block.max()+1
    w=np.vstack([np.ones(n),np.random.default_rng(26012).multinomial(n,[1/n]*n,2000)])
    tie=np.random.default_rng(2026).permutation(len(b))
    vals={}
    rows=[]
    for seed in SEEDS:
        for df,g in [(a,"upgrade"),(b,"full")]:
            key=f"{g}_{seed}"
            t=ctrl["cuts"][key] if g=="full" else lock["models"][key]["cuts"]["equal"]
            p=df[key].values[mask]
            rows.append(dict(model=key,group=g,t=t,**report(y,p,t),**ranking(y,p)))
            z=next(replicates(y,p,tie[mask],block[mask],w,[("equal",t)],[]))[1]
            vals.setdefault(g,[]).append(z)
    pd.DataFrame(rows).to_csv(OUT/"matched.csv",index=False)
    diff=(sum(vals["upgrade"])-sum(vals["full"]))/5
    result=pd.DataFrame(dict(estimate=diff.iloc[0],low=diff.iloc[1:].quantile(.025),high=diff.iloc[1:].quantile(.975)))
    result.to_csv(OUT/"matched_ci.csv")
    print(pd.DataFrame(rows).groupby("group")[["precision","recall","f1","mcc"]].mean())
    print(result.loc["f1"])

def charts():
    navy,teal,red="#173657","#00796E","#B55422"
    plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
        "text.color":navy,"axes.labelcolor":navy,"axes.titleweight":"bold"})
    def fig():
        return plt.subplots(figsize=(7.5,3.55),layout="constrained")
    def save(name):
        plt.savefig(OUT/(name+".png"),dpi=155)
        plt.close()
    def bars(name,x,y,label,fmt="%.2f",colors=None):
        f,ax=fig()
        artists=ax.barh(x,y,height=.57,color=colors or teal)
        ax.bar_label(artists,fmt=fmt,padding=4)
        ax.set(xlabel=label,xlim=(0,max(y)*1.23))
        ax.invert_yaxis()
        save(name)
    base="results/data_understanding/"
    a=pd.read_csv(base+"20261226_211436/dataset_summary.csv").iloc[:3]
    bars("missing",["Cảm biến","Thời gian","Phân loại"],a.missing_rate*100,"Ô thiếu trong dữ liệu huấn luyện (%)")
    station=pd.read_csv(base+"station_analysis/03_station_summary.csv").nlargest(6,"DefectRate")
    bars("station",station.Station,station.DefectRate,"Tỷ lệ lỗi tại sáu trạm cao nhất (%)")
    pr=pd.read_csv(base+"station_analysis/02_station_missing_summary.csv")
    p=pr.query("DataType=='Numeric'").sort_values("MissingRate")
    bars("coverage",pd.concat([p.head(3),p.tail(3)]).Station,pd.concat([p.head(3),p.tail(3)]).MissingRate,
         "Tỷ lệ ô thiếu Numeric theo trạm (%)")
    bars("prevalence",["Train gốc","Fit","Validation","Holdout"],np.array([6879/1183747,5091/690157,712/234178,964/236634])*100,
         "Tỷ lệ lỗi trước khi lấy mẫu (%)","%.3f")
    d=pd.read_csv("results/course/routes.csv")
    bars("routes",["R"+str(i) for i in range(1,6)],d.head().rate*100,"Tỷ lệ lỗi Fit của năm tập trạm đứng đầu (%)")
    bars("cohort",["Có F3850","Thiếu F3850"],[122,842],"Số sản phẩm lỗi trong Holdout tự nhiên","%g",[teal,red])
    budget=pd.read_csv("results/course/budget.csv")
    f,ax=fig()
    for r,c in zip([.005,.01,.02],[navy,teal,red]):
        y=budget[(budget.budget==r)&budget.model.str.startswith("GB")].hits
        ax.plot([10,25,50,100],y,"o-",label=f"{r*100:g}%",color=c,lw=2)
    ax.set(xticks=[10,25,50,100],ylim=(0,135),xlabel="Tỷ lệ nhãn lỗi dùng khi fit (%)",ylabel="Số lỗi bắt được")
    ax.legend(ncol=3,loc="lower right",frameon=False)
    save("labels")
    bars("methods",["Isolation Forest","LOF","GB 10%","GB 25%","GB 50%","GB 100%"],budget[budget.budget==.01].hits,
         "Số lỗi bắt được trong 2.366 lượt kiểm tra","%g",[red,red,navy,navy,teal,teal])
    m=pd.read_csv(OUT/"metrics_summary.csv")
    sub=m.query("protocol=='natural' and cohort=='all' and (group=='final' or (group in ['full','upgrade'] and rule=='val_mcc'))")
    bars("mcc",["Final hồi cứu","Past-only 17","Mở rộng 99"],sub.mcc_mean,"MCC trên Holdout tự nhiên","%.4f",[red,navy,teal])
    print(station[["Station","Products","DefectRate"]])
    print(p.iloc[[0,-1]][["Station","MissingRate"]])
    print(sub.group.values)
if __name__=="__main__":
    matched()
    charts()
