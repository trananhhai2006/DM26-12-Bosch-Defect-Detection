import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import { Presentation, PresentationFile } from '@oai/artifact-tool';
const {SKILL_DIR,RUNTIME_PYTHON}=process.env;
const work=path.resolve('data/build04'),out=path.resolve('results/task04');
const deck=Presentation.create({slideSize:{width:1280,height:720}});
const navy='#163659',teal='#00796E',white='#FFFFFF';
const slides=[
['Phát hiện lỗi trên dây chuyền Bosch','Kiểm tra 1% sản phẩm','Trần Anh Hải và Lê Trung Hiếu\nNhóm 2 • Khai phá dữ liệu\n\nSo sánh phát hiện bất thường với phân lớp có giám sát.',null,'Đặt câu hỏi nếu chỉ được kiểm tra 2.366 sản phẩm thì chọn những sản phẩm nào. Nguồn đề cương DM26-12 và results/course/budget.csv.'],
['Lô kiểm tra có 964 lỗi trong 236.634 sản phẩm','2.366 lượt','Với ngân sách 1%, chọn ngẫu nhiên sẽ tìm được trung bình 9,64 lỗi.\n\nChia theo Date trước khi giảm mẫu âm để giữ tỷ lệ lỗi thật.','prevalence','Tập có nhãn lấy từ train Bosch. Không dùng Test Kaggle để đánh giá. Nguồn results/data_preparation/balanced_1_1/balance_summary.csv và báo cáo §22.'],
['Một ô trống có thể cho biết sản phẩm đã đi qua đâu','81,08%','Tỷ lệ ô Numeric bị thiếu.\n\nTừ 428 cột đủ độ phủ, nhóm tạo 35 cờ trạm và 12 thống kê theo dây chuyền.','missing','Dữ liệu ẩn danh. Có phép đo ở một trạm là tín hiệu gián tiếp về lộ trình. Nguồn results/course/fields.csv và dataset_summary.csv.'],
['Ba phương pháp cùng dùng 10 thành phần PCA','50.000 mẫu đạt','Chuẩn hóa và PCA chỉ học trên mẫu đạt của Fit.\n\nMười thành phần giữ 71,23% phương sai.',null,'Isolation Forest và LOF chỉ học trên mẫu đạt. GB dùng trọng số lớp và 4 mức nhãn lỗi. Nguồn src/course_benchmark.py và results/course/lock.json.'],
['Có 509 nhãn lỗi, LightGBM bắt được 93 lỗi ở mức 1%','93 trên 964','Cùng số lượt kiểm tra, LOF tìm được 30 lỗi và Isolation Forest tìm được 5.\n\nĐây là mức nhãn thấp nhất đã thử.','methods','Q1 và Q2. Chi phí nhãn chỉ tính số lỗi Fit. Ngưỡng MCC vẫn dùng nhãn Validation. Nguồn results/course/budget.csv.'],
['Thêm nhãn mang lại lợi ích khác nhau theo ngân sách','Thêm 14 lỗi','Ở mức kiểm tra 1%, tăng từ 509 lên 5.091 nhãn lỗi giúp số lỗi phát hiện tăng từ 93 lên 107.\n\nỞ mức 0,5%, kết quả dao động.','labels','GB dùng 10%, 25%, 50% và 100% nhãn. Một seed chưa đủ để kết luận mức nhãn tối ưu. Nguồn results/course/budget.csv.'],
['Các tập trạm giúp khoanh vùng điều tra','72 trên 4.466','Tập R1 có tỷ lệ lỗi 1,61%, gấp 2,19 lần mức chung trên Fit.\n\nR1 gồm L1_S24 và các trạm S29, S30, S33, S34, S35, S37 của L3.','routes','Q3. R1 đến R5 theo thứ tự bảng routes.csv, mỗi nhóm có ít nhất 1.000 sản phẩm Fit. Đây là đồng xuất hiện. Chưa thể quy nguyên nhân cho trạm.'],
['Cả 20 cảnh báo nổi bật đều mang nhãn đạt','11 tuyến chưa gặp','Chín tuyến còn lại có dưới 1.000 mẫu trong Fit.\n\nCác sản phẩm ít gặp vẫn có thể đạt tiêu chuẩn.',null,'Q4. Dùng 10 IF rồi 10 LOF không trùng. Id 1253637 có trung bình L2 lệch 6,28 độ lệch chuẩn. LOF xếp hai lỗi ở hạng 71 và 236.446. Nguồn results/stage6/interpretation.csv và positive_examples.csv.'],
['Nhánh 99 biến chưa cải thiện nhất quán','112 lỗi ở mức 1%','Past-only 17 bắt trung bình 111,4 lỗi. Khoảng tin cậy của chênh lệch chứa 0.\n\nFinal dùng thông tin cả lô nên chỉ có giá trị hồi cứu.','mcc','18 lượt cuốn chiếu, 5 seed và 2.000 lượt bootstrap. F1 cân bằng cùng quy tắc là 42,51% so với 50,10%. Nguồn results/task04/matched.csv, intervals.csv và budget_summary.csv.'],
['Phần lớn lỗi nằm ở nhóm thiếu F3850','842 lỗi bị bỏ sót','Trên nhóm thiếu F3850, mô hình 99 biến không bắt được lỗi nào tại ngưỡng MCC chọn từ Validation.\n\nĐây là điểm cần điều tra trước tiên.','cohort','Kiểm tra xem L3_S32 có liên quan quy trình tái kiểm hay không. Kết luận chỉ áp dụng cho ngưỡng đã nêu. Nguồn results/task04/metrics.csv.'],
['Cần đánh giá trên lô mới trước khi triển khai','Bước tiếp theo','Khóa mô hình trước khi nhận lô mới. Ghi giờ phép đo đến, giờ kết thúc và thời điểm có nhãn QA.\n\nGiữ ngân sách kiểm tra 1% để so sánh.',null,'Kết luận trong phạm vi nội bộ. Chưa đủ cơ sở triển khai. AI hỗ trợ mã, kiểm toán, tài liệu và slide. Nguồn báo cáo nghiệm thu §25.']];
function box(s,t,x,y,w,h,size,bold,color){
 const q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 q.text=t;q.text.style={typeface:'Arial',fontSize:size,bold,color,verticalAlignment:'middle',wrap:'square',insets:{left:0,right:0,top:0,bottom:0}};
}
const side={3:['Isolation Forest','Đo mức dễ tách mẫu bằng cây ngẫu nhiên.','LOF','So mật độ cục bộ với 20 láng giềng.','LightGBM','Học từ mẫu đạt và bốn mức nhãn lỗi.'],7:['Hạng 71','LOF phát hiện lỗi ở sản phẩm 628130.','Hạng 236.446','LOF bỏ sót lỗi ở sản phẩm 1028354.'],10:['Chưa đạt mục tiêu 70%','F1 trên mẫu 1:1 theo cùng quy tắc ngưỡng là 50,10% với 17 biến và 42,51% với 99 biến.','Chưa có lô độc lập','Holdout đã được dùng lại trong kiểm định nội bộ.']};
for(const [i,[title,stat,desc,img,note]] of slides.entries()){
 const s=deck.slides.add(),dark=i===0||i===10;
 s.background.fill=dark?navy:white;
 const ink=dark?white:navy,accent=dark?'#7EE5CF':teal;
 box(s,'DM26-12     /     BOSCH',64,32,600,30,18,true,accent);
 box(s,('0'+(i+1)).slice(-2)+'   /   11',1092,32,125,30,18,true,accent);
 box(s,title,64,i?84:124,1150,i?110:160,i?42:60,true,ink);
 box(s,stat,64,i?208:308,i?496:1140,86,i?43:52,true,accent);
 box(s,desc,64,i?305:420,i?448:1120,i?320:212,26,false,ink);
 if(img)s.images.add({blob:await fs.readFile(path.join(out,img+'.png')),contentType:'image/png',alt:title,fit:'contain',position:{left:530,top:220,width:704,height:364}});
 if(side[i]){
 const a=side[i],gap=i===3?138:192;
 for(let j=0;j<a.length;j+=2){
 let y=220+(j/2)*gap;
 box(s,a[j],580,y,620,44,30,true,accent);
 box(s,a[j+1],580,y+50,620,gap-52,24,false,ink);
 }}
 s.speakerNotes.textFrame.setText(note);
 const png=await deck.export({slide:s,format:'png',scale:.5});
 await fs.writeFile(path.join(work,'s'+i+'.png'),new Uint8Array(await png.arrayBuffer()));
}
const candidatePath=path.join(work,"candidate.pptx");
await(await PresentationFile.exportPptx(deck)).save(candidatePath);
const {finalizePresentation}=await import(pathToFileURL(path.join(SKILL_DIR,"container_tools/artifact_tool_utils.mjs")).href);
await finalizePresentation({workspaceDir:path.resolve('.'),candidatePath,finalPath:path.join(out,'Thuyet_trinh_DM26_12.pptx'),
 pythonExecutable:RUNTIME_PYTHON,explicitTotalSlideCount:11,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
 integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
 fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:path.join(work,'receipt.json')});
console.log('PASS 11 slides');
