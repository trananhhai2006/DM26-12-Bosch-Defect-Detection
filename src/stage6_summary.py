"""Render only from frozen scores. Positive examples are post-hoc diagnostics."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("results/stage6")
out.mkdir(exist_ok=True)
course = Path("results/course")
stage = Path("results/stage4")
cases = pd.read_csv(course/"cases.csv")
cases["interpretation"] = [
    f"Tập trạm {'chưa gặp' if n==0 else 'hiếm'} ở Fit ({n} mẫu). {v} lệch {z:+.2f} σ so với nhóm tốt. Cảnh báo giả theo Response."
    for n,v,z in zip(cases.fit_support,cases.largest_z,cases.z)]
assert cases.Response.eq(0).all()
cases.to_csv(out/"interpretation.csv",index=False)
scores = pd.read_parquet(course/"scores.parquet")
tie = np.random.default_rng(2026).permutation(len(scores))
contrast = []
for name in ["IF","LOF"]:
    ordered = scores.iloc[np.lexsort((tie,-scores[name].values))]
    idx = np.flatnonzero(ordered.Response.values)
    for i in [idx[0],idx[-1]]:
        contrast.append(dict(model=name,rank=i+1,Id=ordered.index[i],score=ordered[name].iloc[i],
                             Response=1,within_one_percent=i<2366))
pd.DataFrame(contrast).to_csv(out/"positive_examples.csv",index=False)
print(contrast)
ci = pd.read_csv(stage/"intervals.csv").query("protocol=='natural' and comparison=='absolute'")
colors = ["#193450","#008578"]
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold",
                     "text.color":"#193450","font.size":11})
fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
for ax,key,title in zip(axes,["f1","mcc","recall@0.01"],["F1","MCC","Recall tại ngân sách 1%"]):
    for i,(model,rule) in enumerate([("final","fixed"),("full_mean","val_mcc")]):
        r = ci[(ci.model==model)&(ci.statistic==key)]
        if len(r)>1:
            r = r[r.rule==rule]
        assert len(r)==1
        y,l,h = r.iloc[0][["estimate","low","high"]]
        ax.bar(i,y,width=.56,yerr=[[y-l],[h-y]],capsize=5,color=colors[i])
        ax.text(i,h+.008,f"{y:.3f}",ha="center")
    ax.set(xticks=[0,1],xticklabels=["Final 30","Past-only 17"],ylim=(0,.35),title=title)
fig.suptitle("Test tự nhiên  •  Final tại 0,5 và trung bình 5 seed Past-only tại ngưỡng Validation\nKhoảng 95% theo khối Date  |  Recall@1% dùng xếp hạng cả lô",fontsize=13)
fig.savefig(out/"paired.png",dpi=155)
fig,axs = plt.subplots(1,2,figsize=(11,4),layout="constrained")
d = pd.read_csv(stage/"budget_summary.csv")
for i,(key,label) in enumerate([("final","Final 30"),("full","Past-only 17")]):
    ax=axs[0]
    bars=ax.bar(np.arange(3)+i*.38,d[d.group==key].hits_mean,.38,color=colors[i],label=label)
    ax.bar_label(bars,fmt="%g")
ax.set(xticks=np.arange(3)+.19,xticklabels=["0,5%","1%","2%"],ylim=(0,420),title="Số lỗi phát hiện trên 964 lỗi",xlabel="Ngân sách kiểm tra")
ax.legend(frameon=False)
b=pd.read_csv(course/"budget.csv").query("budget==0.01")
ax=axs[1]
bars=ax.bar(np.arange(6),b.hits,color=["#C46022"]*2+[colors[1]]*4)
ax.bar_label(bars)
ax.set(xticks=np.arange(6),xticklabels=["IF","LOF","509","1.273","2.546","5.091"],ylim=(0,130),
       title="Đối chứng học phần tại 1% • số lỗi bắt được",xlabel="Hai mô hình bất thường và số nhãn lỗi Fit của LightGBM")
fig.savefig(out/"budget.png",dpi=155)
