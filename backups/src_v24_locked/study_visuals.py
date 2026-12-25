"""Biểu đồ với dữ liệu và nhận xét đi cùng của từng hình."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def figures(root,out):
    mine=root/"mining"
    final=root/"final"
    notes={}
    def save(name,title,xlabel,ylabel,note):
        ax=plt.gca()
        ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
        plt.tight_layout()
        plt.savefig(out/(name+".png"),dpi=145,bbox_inches="tight")
        plt.close()
        notes[name]=note
    stations=pd.read_csv(mine/"train_stations.csv").set_index("station")
    val=pd.read_csv(mine/"validation_stations.csv").set_index("station")
    cols=pd.read_csv(mine/"descriptive.csv")
    cols.missing.hist(bins=20)
    save("missing","Tỷ lệ thiếu của các cột đo trên Train","Phần ô thiếu","Số cột",f"Trung vị tỷ lệ thiếu là {cols.missing.median():.2%}. Có {(cols.missing>.95).sum()} cột vượt 95% trên Train lấy mẫu. Bộ lọc mô hình tính lại trên Train đạt.")
    for col,title,x,detail in [
        ("missing_cells","Tỷ lệ ô đo trống theo trạm","Tỷ lệ thiếu","Ưu tiên giữ cờ hiện diện trước khi điền khuyết."),
        ("observed","Số sản phẩm có phép đo theo trạm","Sản phẩm Train","Số đếm giữa các trạm có thể chồng lên nhau."),
        ("features","Số đặc trưng được định nghĩa tại trạm","Cột đo","Nhiều cột đo thể hiện mức chi tiết ghi nhận.")]:
        top=stations[col].nlargest(10)
        top.sort_values().plot.barh(color="#187e80")
        save(col,title,x,"Trạm",f"{top.index[0]} đứng đầu ({top.iloc[0]:.4g}). {detail}")
    line=stations.groupby(stations.index.str.split("_").str[0]).features.sum()
    line.plot.bar(color="#306998",rot=0)
    save("lines","Số phép đo theo dây chuyền","Dây chuyền","Cột đo",f"{line.idxmax()} có {line.max()} cột đo trong {line.sum()} cột. Dữ liệu thể hiện cấu trúc ghi nhận chứ chưa cho biết sản lượng từng dây chuyền.")
    rate=val[val.observed>=100].nlargest(10,"rate")
    (100*rate.rate.sort_values()).plot.barh(color="#a44831")
    r=rate.iloc[0]
    save("stations","Tỷ lệ lỗi tại trạm trên Validation (ít nhất 100 sản phẩm)","Tỷ lệ lỗi (%)","Trạm",f"{rate.index[0]} có {int(r.hits)}/{int(r.observed)} sản phẩm lỗi ({r.rate:.2%}). Một sản phẩm góp vào nhiều trạm; kiểm chứng theo lô trước khi khoanh vùng nguyên nhân.")
    for col,title in [("station_count","Số trạm có phép đo"),("measurement_count","Số phép đo mỗi sản phẩm")]:
        t=pd.read_csv(mine/(col+".csv"))
        means=[]
        hist=[]
        for y,g in t.groupby("Response"):
            vals=np.repeat(g[col].to_numpy(),g.products.to_numpy())
            hist.append(vals)
            means.append(vals.mean())
        bins=np.linspace(t[col].min()-.5,t[col].max()+.5,32)
        for vals,label in zip(hist,["Đạt","Lỗi"]):
            plt.hist(vals,bins=bins,density=True,histtype="step",label=label)
        plt.legend()
        note=f"Trung bình ở nhóm đạt là {means[0]:.2f}, nhóm lỗi là {means[1]:.2f}. Hai phân phối chồng lấn; số đếm riêng lẻ chưa đủ làm quy tắc loại hàng."
        save(col,title+" theo nhãn trên Train",title,"Mật độ",note)
        if col=="measurement_count":
            plt.boxplot(hist,tick_labels=["Đạt","Lỗi"])
            save("box","Độ phân tán số phép đo","Nhãn","Số phép đo",f"Trung vị đạt và lỗi lần lượt là {np.median(hist[0]):.0f} và {np.median(hist[1]):.0f} phép đo. Các điểm ngoài râu 1,5 IQR được giữ vì tuyến hiếm vẫn có thể hợp lệ.")
    corr=pd.read_csv(mine/"correlation.csv",index_col=0)
    plt.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    plt.xticks(range(len(corr)),corr.index,rotation=90,fontsize=7)
    plt.yticks(range(len(corr)),corr.index,fontsize=7)
    plt.colorbar(label="Hệ số Pearson")
    pairs=corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool)).stack()
    pair=pairs.abs().idxmax() if len(pairs) else None
    note=f"{pair[0]} và {pair[1]} có r={pairs[pair]:.3f}." if pair else "Thiếu cặp đủ quan sát."
    save("correlation","Tương quan giữa tám cột ít thiếu trên Train","Phép đo","Phép đo",note+" Tính trên dòng cùng có số đo, ít nhất 30 cặp. Quan hệ tuyến tính có thể phụ thuộc tuyến.")
    results=pd.read_csv(final/"budgets.csv")
    main=results[results.model.isin(["Random","IF","LOF","RF100"])]
    pivot=main.pivot(index="budget",columns="model",values="hits")
    pivot.plot.bar(rot=0)
    save("budgets","Số lỗi thu hồi khi tăng ngân sách Test","Ngân sách (%)","Lỗi thật",f"RF100 tăng từ {pivot.RF100.iloc[0]} lên {pivot.RF100.iloc[-1]} lỗi khi tăng 0,5% lên 2%. Chi phí tăng cùng số lượt kiểm tra.")
    label=results[(results.budget==1)&results.model.str.startswith("RF")].sort_values("labels_used")
    plt.plot(label.labels_used,label.recall*100,marker="o")
    save("labels","Giá trị của nhãn lỗi đối với Random Forest","Số nhãn lỗi huấn luyện","Recall tại 1% (%)",f"Từ {label.labels_used.iloc[0]} lên {label.labels_used.iloc[-1]} nhãn, recall thay đổi từ {label.recall.iloc[0]:.2%} đến {label.recall.iloc[-1]:.2%}. Đây là một lần lấy mẫu lồng nhau, seed 42.")
    imp=pd.read_csv(root/"models/importance.csv").head(10)
    imp.set_index("feature").importance.sort_values().plot.barh()
    save("importance","Mười biến giảm độ hỗn tạp nhiều nhất trong RF100","Tầm quan trọng Gini","Đặc trưng",f"{imp.feature.iloc[0]} đứng đầu ({imp.importance.iloc[0]:.3f}). Các cột tương quan có thể chia sẻ mức quan trọng; thứ hạng chưa xác định nguyên nhân vật lý.")
    scores=pd.read_parquet(final/"scores.parquet")
    for name in pivot.columns:
        p,r,_=precision_recall_curve(scores.Response,scores[name])
        plt.plot(r,p,label=name)
    plt.axhline(scores.Response.mean(),linestyle=":",color="black")
    plt.legend()
    rf=label.iloc[-1]
    save("pr","Độ chính xác và độ bao phủ trên Test","Recall (độ bao phủ)","Precision (tỷ lệ đúng)",f"RF100 có AP={rf.ap:.4f} và diện tích hình thang={rf.pr_auc:.4f}. Đường nền là tỷ lệ lỗi {scores.Response.mean():.3%}.")
    for name in ("IF","LOF"):
        cap=scores[name].quantile(.99)
        for y,g in scores.groupby("Response"):
            plt.hist(g[name].clip(upper=cap),bins=np.linspace(scores[name].min(),cap,41),density=True,histtype="step",label=["Đạt","Lỗi"][y])
        plt.legend()
        med=scores.groupby("Response")[name].median()
        save("score_"+name,"Phân phối điểm "+name+" trên Test","Điểm (gộp đuôi trên phân vị 99%)","Mật độ",f"Trung vị nhóm đạt {med[0]:.4g}, nhóm lỗi {med[1]:.4g}. Quyết định top-k dùng điểm gốc trước khi gộp đuôi cho biểu đồ.")
    (out/"captions.json").write_text(json.dumps(notes,ensure_ascii=False,indent=2),encoding="utf8")
