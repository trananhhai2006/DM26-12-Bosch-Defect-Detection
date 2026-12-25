"""Nội dung dùng chung cho bản Word, PDF và bản trình bày."""
import json
import pandas as pd


def chapters(study,data):
    read=lambda path:pd.read_csv(study/(path+".csv"))
    summary=json.loads((data/"summary.json").read_text())
    schema=read("prepare/schema").iloc[0]
    result=read("final/budgets")
    main=result[result.model.isin(["Random","IF","LOF","RF100"])]
    one=main[main.budget==1].set_index("model")
    rf=one.loc["RF100"]
    label=result[(result.budget==1)&result.model.str.startswith("RF")]
    stability=read("sensitivity/validation_seeds")
    small=stability.loc[stability.level==10,"hits"]
    rules=read("mining/rules")
    rule=rules.iloc[0]
    cases=read("final/cases")
    imp=read("models/importance")
    val=read("models/validation")
    trials=read("models/trials")
    def table(headers,rows):
        return [headers,*[list(map(str,row)) for row in rows]]
    def page(ch,title,paragraphs,source,figure=None,tbl=None):
        return dict(ch=ch,title=title,paragraphs=paragraphs,source=source,figure=figure,table=tbl)
    return [
    page(1,"Quyết định kiểm tra trên dây chuyền",[
        "Một xưởng có giới hạn nhân sự kiểm tra cuối chuyền. Nếu mỗi ca chỉ kiểm tra được một phần sản lượng, đầu ra hữu ích là danh sách các sản phẩm cần kiểm tra trước. Một hàng được gọi kiểm tra vẫn cần xác minh thực tế. Mỗi lỗi phát hiện và mỗi lượt kiểm tra dư đều có chi phí khác nhau.",
        "Đồ án đặt bốn câu hỏi. Nếu chỉ học mẫu đạt, tìm được bao nhiêu lỗi? Nếu có nhãn, mức nhãn nhỏ nhất đã thử nào làm phân lớp vượt phát hiện bất thường? Trạm hay mẫu tuyến nào có tỷ lệ lỗi cao? Khi nào ngoại lệ có thể là sản phẩm đạt và lỗi có thể trông bình thường?",
        "Đơn vị phân tích là sản phẩm. Kết quả kiểm tra cuối là nhãn nhị phân. Ba ngân sách 0,5%, 1% và 2% được định trước. Mục tiêu vận hành chính là tối đa số lỗi trong 1% đầu bảng. Việc mở rộng ngân sách được đánh giá bằng số lỗi tìm thêm trên mỗi lượt kiểm tra tăng thêm.",
        "Hai cách học trả lời hai hoàn cảnh vận hành khác nhau. Khi ít nhãn, có thể xây dựng vùng tham chiếu từ hàng đạt. Khi có kết quả kiểm tra được liên kết đúng Id, có thể học trực tiếp dấu hiệu phân biệt lỗi."],"01_load_data; 07_evaluation"),
    page(2,"Dữ liệu Bosch và từ điển trường",[
        f"Tệp train_numeric.csv có {summary['rows']:,} dòng, {summary['columns']} cột và {summary['csv_bytes']:,} byte. Nguồn là cuộc thi Bosch Production Line Performance trên Kaggle [1]. Chỉ dùng tệp số có nhãn. Tập Test của đồ án được giữ lại từ tệp này.",
        "Các phép đo đã ẩn danh. Sự vắng mặt của một phép đo có thể phù hợp với tuyến sản xuất khác, với phép đo không được ghi, hoặc với lý do khác chưa biết. CSV số không cung cấp nhật ký thời gian, đơn vị đo hoặc nguyên nhân hỏng.",
        "Khi sử dụng hoặc phân phối lại phải tra điều khoản của cuộc thi [1]. Nội dung giấy phép tái phân phối cụ thể chưa được xác minh. Bộ bàn giao dẫn nguồn, hướng dẫn người có quyền truy cập tải dữ liệu và giữ CSV ở máy cá nhân."],"01_load_data","lines",tbl=table(["Tên trường / thuật ngữ","Nghĩa và vai trò"],[["Id","Mã sản phẩm duy nhất, dùng đối chiếu"],["Response","Nhãn cuối, 0 đạt và 1 lỗi"],["Line / Lx","Dây chuyền được định danh x"],["Station / Sy","Trạm được định danh y"],["Feature / Fz","Phép đo đã ẩn danh z"],["NaN / missing","Ô thiếu, lưu riêng mặt nạ quan sát"]])),
    page(2,"Ba phương pháp dưới góc nhìn sản xuất",[
        "Liu, Ting và Zhou [2] dùng độ dài đường đi qua các cây phân hoạch ngẫu nhiên để đo mức dễ cô lập. Cách này không đòi nhãn lỗi khi học. Nếu tuyến ít gặp nhưng hoàn toàn hợp lệ bị tách sớm, sản phẩm đạt vẫn có thể đứng đầu bảng.",
        "Breunig và cộng sự [3] xét mật độ cục bộ. Một sản phẩm có mật độ thấp hơn các điểm lân cận có thể là ngoại lệ ngay cả khi không xa tâm toàn bộ dữ liệu. Việc chọn thước đo khoảng cách và biểu diễn đặc trưng trở nên quan trọng.",
        "Breiman [4] kết hợp nhiều cây phân lớp có yếu tố ngẫu nhiên. Trong đồ án, cây học trên dữ liệu có nhãn và trọng số lớp. Để so sánh công bằng, RF nhận đúng cùng các cột đo đã lọc và cùng các biến lộ trình như đầu vào của hai bộ phát hiện.",
        "Tài liệu gốc mô tả cơ chế học. Hiệu quả tại nhà máy phải được đo trên phân bố sản phẩm thực tế. Đồ án vì thế đối chiếu ba phương pháp với mốc xếp hạng ngẫu nhiên trên cùng sản phẩm và cùng ngân sách."],"05_isolation_forest; 06_lof; 08_random_forest"),
    page(3,"Lấy mẫu, kiểm tra dữ liệu và mẫu số",[
        "CSV được đọc hai lượt theo khối 5.000 dòng. Lượt đầu xác minh Id, nhãn rồi gán tập độc lập theo từng lớp với seed 42. Lượt sau tính thống kê và ghi ba Parquet. Trước lấy mẫu, Train chiếm 60%, hai tập còn lại mỗi tập khoảng 20%.",
        "Mỗi sản phẩm lỗi đã gán Train được giữ lại. Mẫu đạt Train giữ 10% để giảm chi phí. Khi ấy tỷ lệ lỗi tăng từ 0,581% lên 5,522%. Precision phụ thuộc tỷ lệ nền nên đánh giá trực tiếp trên Train lấy mẫu dễ tạo ấn tượng lạc quan.",
        "Đã đối chiếu từng Id và nhãn trong ba Parquet. Số Id trùng và số Id giao tập đều bằng 0. Có 25.458 dòng lặp dấu vân tay véc-tơ đo 64 bit trên CSV. Hai Id khác nhau vẫn có thể có cùng phép đo; dấu vân tay chỉ sàng lọc, chưa chứng minh hai dòng thuộc cùng sản phẩm."],"01_week1_bosch",tbl=table(["Tập","Đạt","Lỗi"],[[k,*v] for k,v in summary["splits"].items()])),
    page(3,"Độ thiếu và cấu trúc đo",[
        "Độ thiếu của cột j bằng số ô trống chia số sản phẩm. Độ thiếu của trạm dùng tổng số ô trống trên tất cả các cột thuộc trạm chia tổng số ô tương ứng. Độ phủ trạm lại đếm mỗi sản phẩm một lần khi có ít nhất một phép đo. Hai chỉ số trả lời hai câu hỏi khác nhau.",
        "Dây chuyền L1 có 513 trong 968 cột đo. Riêng L1_S25 có 284 cột. Số cột lớn cho biết phạm vi ghi nhận rộng; nó không đo thời gian gia công hoặc sản lượng. Trên Train, L2_S28 trống khoảng 99,22% số ô.",
        "Từ đặc điểm này, tạo cờ trạm trước bước điền. Nếu điền trung vị trước rồi mới đếm, mọi ô sẽ có giá trị và mặt nạ tuyến bị phá hủy. Chỉ lọc cột đo sau khi đã trích các thông tin tuyến từ toàn bộ cột gốc."],"01_week1_bosch; 03_feature_engineering","missing"),
    page(3,"Khác biệt giữa hai nhóm sản phẩm",[
        "Trên Train đã lấy mẫu, sản phẩm đạt có trung bình 182,98 phép đo, sản phẩm lỗi 181,95. Trung vị cả hai nhóm là 190. Số trạm có phép đo trung bình lần lượt là 12,16 và 11,76. Các đại lượng tổng hợp hữu ích cho mô hình nhưng chưa cho một ngưỡng tách lớp rõ ràng.",
        "Boxplot dùng ngưỡng Tukey 1,5 khoảng tứ phân vị. Ví dụ cột L0_S0_F0 có 446 quan sát phía ngoài râu trong Train. Giữ các quan sát này để so sánh theo tuyến và nhãn; loại bỏ cơ học có thể làm mất tín hiệu lỗi hiếm.",
        "Trong tám cột ít thiếu có độ lệch chuẩn dương, tính tương quan Pearson trên từng cặp có ít nhất 30 sản phẩm cùng được đo. Hệ số gần 1 cần xem cùng số cặp quan sát, độ chính xác lưu trữ và khả năng các biến ghi nhận hiện tượng tương tự. Chưa có cơ sở để gán ý nghĩa vật lý."],"01_week1_bosch","correlation"),
    page(3,"Từ lộ trình đến ma trận học",[
        f"Bộ xử lý học từ {schema.normal_rows:,} sản phẩm đạt của Train. Giữ {schema.retained} phép đo có tỷ lệ quan sát ít nhất 5%. Trung vị từng cột được tính chính xác theo nhóm 32 cột để giới hạn RAM. Dữ liệu điền thiếu giữ kiểu float32.",
        f"Cờ hiện diện của 50 trạm và 4 dây chuyền cho biết vị trí quan sát. Các biến tổng hợp mô tả số trạm, số chuyền, số phép đo, số và tỷ lệ thiếu. Tần suất tập trạm được tra trong {schema.routes:,} mẫu học trên Train đạt. Mẫu chưa gặp có tần suất 0.",
        f"Ma trận chung có {schema.features} cột. Id và Response được giữ riêng. Khi xử lý dữ liệu mới, thứ tự biến, trung vị và tần suất đều lấy từ bộ xử lý đã lưu. LOF bổ sung chuẩn hóa và PCA chỉ học trên mẫu tham chiếu đạt. RF và IF chia từng trục nên không cần phép chuẩn hóa để cân bằng khoảng cách.",
        "Ví dụ hai sản phẩm cùng xuất hiện ở S29 và S32 có thể còn khác nhau ở S30. Luật kết hợp dùng sự hiện diện của tập con, còn tần suất tuyến đầy đủ phân biệt hai mẫu trạm. Chưa suy ra được trạm nào được đi qua trước."],"02_preprocessing; 03_feature_engineering","station_count"),
    page(4,"Phát hiện bất thường toàn cục và cục bộ",[
        "IF lấy tối đa 16.384 sản phẩm đạt làm tham chiếu, xây dựng 64 cây. Điểm lý thuyết s = 2 mũ (−E[h]/c(n)), với E[h] là độ dài đường đi trung bình, c(n) là chuẩn độ dài cho n mẫu. Đường đi càng ngắn thì mẫu càng dễ cô lập.",
        "LOF dùng khoảng cách tiếp cận lớn hơn trong hai giá trị, khoảng cách thật tới hàng xóm và khoảng cách k của chính hàng xóm đó. Nghịch đảo khoảng cách tiếp cận trung bình là mật độ cục bộ. Tỷ số mật độ hàng xóm trên mật độ điểm đang xét cho điểm ngoại lệ.",
        "Để vừa máy RAM 8 GB, giữ 2.048 sản phẩm đạt, chuẩn hóa rồi chiếu PCA xuống 8 chiều. Dùng novelty=True để chấm sản phẩm mới. Mỗi mô hình thử hai cấu hình trên cùng Validation; chọn nhiều lỗi nhất tại 1% rồi phá hòa bằng AP. Đây là lựa chọn tham số có sử dụng nhãn Validation.",
        "Validation chọn IF 512 mẫu/cây và LOF 35 láng giềng. Điểm score_samples của cả hai được đổi dấu để thang xếp hạng thống nhất. Nồng độ lỗi ở đầu bảng có thể thấp dù điểm trung bình của hai nhóm hơi khác nhau."],"05_isolation_forest; 06_lof"),
    page(4,"Phân lớp có trọng số và kiểm soát quá khớp",[
        "Cây phân lớp chọn phép chia giảm Gini, G = 1 − tổng bình phương tỷ lệ lớp tại nút. Các tỷ lệ và kích thước nút có trọng số. Rừng dùng lấy mẫu có hoàn lại và xét ngẫu nhiên các cột ở mỗi nút để giảm phụ thuộc giữa cây.",
        "Tỷ lệ lớp đạt cao ngay cả trong Train lấy mẫu. Dùng trọng số N/(2N_c) cho lớp c. Hai cấu hình thử đồng thời số cây, độ sâu, kích thước lá và cách đặt trọng số. Việc thử theo hai nhóm tham số tiết kiệm CPU, nhưng chưa tách riêng tác động của từng tham số.",
        "Ở 412 nhãn lỗi, cấu hình sâu 16 đạt AP Train 0,973 nhưng AP Validation 0,035. Cấu hình sâu 10 đạt tương ứng 0,689 và 0,060. Chọn 48 cây sâu 10, lá tối thiểu 6, trọng số cân bằng; giữ cấu hình cho các mức nhãn lớn hơn.",
        "Mức quan trọng Gini cộng độ giảm hỗn tạp trên các nút dùng biến. Nó phụ thuộc các biến đồng thời có mặt và cấu trúc rừng. Biến quan trọng nên dẫn tới câu hỏi kiểm chứng bằng hồ sơ công nghệ."],"08_random_forest","importance"),
    page(5,"Giao thức đánh giá và cách đếm",[
        "Sắp điểm giảm dần, khi bằng điểm giữ thứ tự dòng. Với ngân sách b và N sản phẩm, lấy k là phần nguyên của bN. Gọi TP là lỗi tìm thấy, FP là hàng đạt gọi kiểm tra, FN là lỗi bỏ sót, TN là đạt được bỏ qua. Precision=TP/k; recall=TP/(TP+FN).",
        "Lift = precision chia tỷ lệ nền. Với xếp hạng ngẫu nhiên, E[TP]=kD/N và E[lift]=1. MCC là (TP·TN−FP·FN) chia căn bậc hai của (TP+FP)(TP+FN)(TN+FP)(TN+FN). MCC dùng quyết định nhị phân ở ngân sách đã chốt.",
        "AP cộng precision theo bước tăng recall. PR-AUC hình thang dùng trung bình precision hai đầu của mỗi khoảng recall. ROC-AUC đánh giá khả năng xếp lỗi lên trên hàng đạt qua toàn dải; ít trực tiếp hơn câu hỏi kiểm tra trong 1% đầu.",
        "Cấu hình và mô hình được lưu trước bước Test. Các notebook đánh giá đọc lại điểm và bảng đã khóa. Test đã từng được dùng trong nghiên cứu tuần 2; đây là cùng tập kiểm tra lịch sử, không phải một đợt sản xuất mới hoàn toàn độc lập."],"04_baseline; 07_evaluation","pr"),
    page(5,"Hiệu quả tại ngân sách 1%",[
        f"Q1. IF tìm được {one.loc['IF','hits']:.0f} lỗi, LOF tìm được {one.loc['LOF','hits']:.0f} lỗi trong {rf.k:.0f} lượt kiểm tra. Mốc ngẫu nhiên seed 42 tìm được 15 lỗi, kỳ vọng 13,76. Chênh lệch vài sản phẩm của nhóm bất thường cần được kiểm chứng qua lô độc lập.",
        f"RF100 đưa {rf.hits:.0f} lỗi vào danh sách, tương ứng {rf.precision:.2%} số lượt kiểm tra và {rf.recall:.2%} tổng số lỗi Test. Còn {rf.missed:.0f} lỗi ngoài danh sách. Độ chính xác cao hơn ngẫu nhiên vẫn để lại lượng lỗi bỏ sót đáng kể.",
        "Đọc từng số liệu theo câu hỏi vận hành. Precision cho biết tần suất gặp lỗi trong hàng chờ kiểm tra, recall cho biết phần thu hồi của toàn bộ lỗi. MCC gần 0 ở IF và LOF cho thấy phân loại theo top 1% còn yếu."],"07_evaluation",tbl=table(["Mô hình","Lỗi","Precision","Recall","MCC","PR-AUC"],[[k,int(r.hits),f"{r.precision:.2%}",f"{r.recall:.2%}",f"{r.mcc:.4f}",f"{r.pr_auc:.4f}"] for k,r in one.iterrows()])),
    page(5,"Ngân sách nhãn và ngân sách kiểm tra",[
        "Q2. Giữ nguyên 70.612 sản phẩm đạt, rút tiền tố từ cùng hoán vị các lỗi Train. Bỏ các lỗi chưa chọn khỏi huấn luyện. Validation giữ đủ nhãn cho mục đích đánh giá, gồm 1.376 lỗi; chi phí đó nằm ngoài ngân sách nhãn Train.",
        "Ở mức nhỏ nhất đã thử, 412 lỗi được gắn nhãn cho RF giúp phát hiện 238 lỗi Test, vượt cả IF và LOF. Không thể suy ra 412 là mức tối thiểu tuyệt đối. Chưa thử mức nhãn thấp hơn trên Test.",
        f"Kiểm tra bổ sung trên Validation, giữ nguyên RF và chỉ đổi seed lấy nhãn (42, 43, 44): ở 10% nhãn, số lỗi thu hồi nằm trong [{small.min()}, {small.max()}]. Trên Test, tăng từ 10% lên 25% nhãn cho thêm 61 lỗi ở đầu bảng. Từ 50% lên 100% chỉ cho thêm 6. Hiệu quả biên của thu thập nhãn giảm trong lần chia này. Giá trị bổ sung còn phụ thuộc chi phí chuyên gia và phân bố các lỗi hiếm."],"09_label_budget","labels",table(["Nhãn lỗi","Lỗi tìm thấy","Recall","PR-AUC"],[[r.labels_used,r.hits,f"{r.recall:.2%}",f"{r.pr_auc:.4f}"] for r in label.itertuples()])),
    page(6,"Chi phí biên của việc tăng kiểm tra",[
        "Khi mở rộng từ 0,5% lên 1%, RF gọi thêm 1.184 sản phẩm và tìm thêm 68 lỗi. Từ 1% lên 2%, thêm 2.367 lượt chỉ tìm thêm 33 lỗi. Tỷ lệ thu hồi biên tương ứng khoảng 5,74% và 1,39%. Các lượt kiểm tra sau có lợi suất thấp hơn.",
        "Quản lý có thể nhân chi phí một lượt với số lượt tăng thêm và so với chi phí tránh được trên một lỗi thực. Dữ liệu cuộc thi không có chi phí hoặc mức độ nặng của từng lỗi, nên chưa thể quy đổi thành tiền hoặc tuyên bố 1% là tối ưu kinh tế.",
        "Kỹ sư chất lượng có thể dùng danh sách để sắp lịch xác minh. Một quy trình thử nghiệm cần giữ một phần kiểm tra ngẫu nhiên ngoài top-k để đo lỗi lọt và phát hiện thay đổi phân bố theo lô."],"07_evaluation","budgets"),
    page(6,"Trạm, tuyến và luật kết hợp",[
        f"Q3. Luật đứng đầu theo lift Train là {rule.stations}. Trên Validation có tỷ lệ tự nhiên, {int(rule.val_hits)} trong {int(rule.val_n)} sản phẩm có tập trạm này bị lỗi, tương ứng {rule.val_conf:.2%} và lift {rule.val_lift:.2f}.",
        "Apriori dùng tính đóng xuống của tập phổ biến, xét tập con từ một đến ba trạm với hậu đề lỗi. Support là xác suất đồng thời có trạm và lỗi. Confidence là tỷ lệ lỗi trong các sản phẩm có trạm. Leverage là chênh lệch giữa xác suất đồng thời và tích hai xác suất biên.",
        "Ở ba ngưỡng support 0,1%, 0,2% và 0,5% trên Train lấy mẫu có 2.701, 1.973 và 995 tập đủ ngưỡng trước lọc. Loại tiền đề dưới 100 sản phẩm và yêu cầu cải thiện confidence so với mọi tiền đề con. Chọn tối đa 15 luật theo Train rồi đánh giá nguyên bộ trên Validation.",
        "Mẫu Train đã lấy bớt hàng đạt nên confidence Train có thể cao hơn tỷ lệ nhà máy nhiều lần. Luật có lift lớn nhưng tiền đề hiếm chỉ bao phủ một phần nhỏ lỗi. Điều tra điều kiện sản xuất chung của các nhóm này trước khi can thiệp thiết bị."],"11_rules","stations"),
    page(6,"Đối chiếu bốn nhóm sản phẩm cụ thể",[
        "Q4. Điểm ngoại lệ mô tả mức khác thường so với tập tham chiếu đạt. Nhãn cuối dây chuyền đo một thuộc tính khác. Id 2169985 đứng hạng 1 IF, có 175/968 phép đo, qua dấu vết của cả bốn dây chuyền và vẫn đạt. Khả năng đây là một tuyến ít gặp cần xác minh bằng hồ sơ lô.",
        "Id 601871 là lỗi và đứng hạng 555. Hai phép đo ở S30 lệch mạnh so với trung vị Train theo đơn vị IQR; IQR rất nhỏ cũng có thể làm tỷ số lớn. Id 608285 lại là lỗi ở hạng 236.740. Tín hiệu lỗi của sản phẩm này có thể không được phân cách trong không gian số đã quan sát.",
        "Chọn năm vị trí cách đều theo hạng trong từng nhóm TP, FP, FN, TN, tổng cộng 20 mẫu. Bảng đầy đủ ghi Id, nhãn, điểm, quyết định, trạm, tuyến, số thiếu và hai phép đo lệch nổi bật. Mẫu đại diện cho dải hạng trong nhóm, không dùng để ước lượng tỷ lệ lỗi.",
        "Cần đối chiếu phiếu kiểm tra cuối, mã lô và thông tin vận hành nếu muốn phân biệt lỗi do quá trình, lỗi do phép đo hay biến thiên cho phép. Dữ liệu ẩn danh hiện tại không đủ cho kết luận nguyên nhân."],"10_cases",tbl=table(["Nhóm","Id ví dụ","Hạng IF","Số phép đo"],[[r.group,r.Id,r.rank,r.measurements] for r in cases.groupby("group").first().reset_index().itertuples()])),
    page(7,"Kết luận, giới hạn và hướng phát triển",[
        "Bằng chứng mạnh nhất của đồ án nằm ở phép so sánh cùng ngân sách. RF có trọng số khai thác nhãn lỗi và vượt cả hai bộ phát hiện ngay ở mức nhãn thấp nhất đã thử. Khi đã có dữ liệu kiểm tra cuối đủ tin cậy, phân lớp là ứng viên ưu tiên để xếp hàng chờ kiểm tra.",
        "IF và LOF vẫn có vai trò mô tả tuyến hiếm hoặc sai khác mới. Chỉ nên dùng kết quả như chỉ báo thăm dò kèm bằng chứng đo, vì lượng ngoại lệ đạt còn lớn. Các luật trạm giúp chọn nhóm điều tra và đặt câu hỏi cho kỹ sư công nghệ.",
        "Phép chia ngẫu nhiên chưa kiểm tra dịch chuyển thời gian hoặc chuyển máy. Thí nghiệm Test chính dùng một seed, Validation có nhãn và có nhiều phương án được so sánh. Chưa có xác nhận độc lập trên sản lượng mới, phân tích nguyên nhân vật lý hoặc chi phí thực tế.",
        "Bước kiểm chứng tiếp theo là giữ lô tương lai độc lập, ghi lại năng lực kiểm tra, chi phí báo giả và chi phí bỏ lọt. Đánh giá song song RF, lấy mẫu ngẫu nhiên và quy trình hiện hành trước khi quyết định thay đổi vận hành."],"07_evaluation; 09_label_budget; 10_cases; 11_rules")
    ]
