# DM12 V3 · Nhiệm vụ 04 · 31/12/2026

Gói gồm 360 tệp. Bắt đầu ở [báo cáo §25](BAO_CAO_NGHIEM_THU_DM12_V3.md#task04) và [hướng dẫn](results/task04/REPRODUCE.md).
PASS xác nhận chức năng hoặc kết quả kiểm tra của tệp. Mục tiêu 70% FAIL. Tám ca cũ và lô độc lập BLOCKED. Đóng góp cá nhân và tài liệu ngoài PARTIAL. Hai ma trận dẫn xuất là minh chứng hồi cứu. Không có sáu CSV thô, môi trường ảo hoặc cache chạy máy.

| Tệp | Chức năng | Trạng thái | Hạn chế hoặc phạm vi |
|---|---|---|---|
| `BAO_CAO_NGHIEM_THU_DM12_V3.md` | Báo cáo và trả lời PLAN tại §24.4 | PARTIAL | Còn thiếu bằng chứng nêu tại §24 và chưa chạy lại từ đầu |
| `MANIFEST.md` | Danh mục từng tệp | PASS | Trạng thái kỹ thuật theo phạm vi |
| `PLAN.MD` | Yêu cầu kiểm toán gốc | PASS | Đối chứng nội bộ theo Date |
| `README.md` | Tóm tắt và phân công đề xuất | PARTIAL | Còn thiếu bằng chứng nêu tại §24 và chưa chạy lại từ đầu |
| `RUNBOOK.md` | Hướng dẫn xem lại và tái lập | PASS | V3 đã chạy từ sáu nguồn. Đọc bổ sung hướng dẫn 04 |
| `SHA256SUMS.txt` | Băm mọi tệp khác | PASS | Không tự băm |
| `data/task04/audit/mixed_candidates.parquet` | Ma trận dẫn xuất 2875 biến Fit và Validation | PASS | Tái tạo, chưa có checksum của ma trận nguyên bản |
| `data/task04/audit/mixed_retained.parquet` | Ma trận dẫn xuất 2315 biến Fit và Validation | PASS | Tái tạo, chưa có checksum của ma trận nguyên bản |
| `notebooks/DM12_V3_FINAL.ipynb` | 91 ô mã đã chạy, gồm EDA và kết quả mới | PASS | Đối chứng nội bộ theo Date |
| `notebooks/DM12_V3_NV04.ipynb` | Notebook tổng hợp 95 ô chạy đạt | PASS | Nội bộ theo Date |
| `results/acceptance/training.json` | Đầu vào đối chiếu acceptance / training | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/course/budget.csv` | Hiệu quả theo ngân sách | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/cases.csv` | 20 trường hợp theo quy tắc khóa | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/completed.json` | Băm điểm học phần | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/fields.csv` | Kiểm kê cột được giữ | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/lock.json` | Khóa giao thức và mô hình | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/metrics.csv` | Bảng điểm từng cấu hình | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/project.log` | Nhật ký project | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/routes.csv` | Tập trạm phổ biến trên Fit | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/rules.csv` | Luật kết hợp trạm và lỗi | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/run.log` | Nhật ký run | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/scores.parquet` | Điểm dự đoán ghép theo Id | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/course/validation.csv` | Điểm và ngưỡng Validation | PASS | Một seed, thiếu mô hình học phần tuần tự hóa |
| `results/data_preparation/balanced_1_1/balance_summary.csv` | Bảng balance summary | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/categorical_encoding/02_fit_vocabulary.csv` | Đầu vào đối chiếu categorical_encoding / 02_fit_vocabulary | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/data_preparation/categorical_encoding/P01_fit_cardinality.png` | Biểu đồ P01 fit cardinality | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/categorical_encoding/P02_unseen_categories.png` | Biểu đồ P02 unseen categories | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/data_splitting/01_split_manifest.csv` | Đối chiếu phân tập theo Id | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/data_splitting/05_source_manifest.csv` | Kích thước nguồn | PASS | Đã thay đường dẫn bằng đường dẫn tương đối và bỏ input_used |
| `results/data_preparation/data_splitting/P01_split_prevalence.png` | Biểu đồ P01 split prevalence | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/data_splitting/P02_split_sizes.png` | Biểu đồ P02 split sizes | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/data_splitting/P03_temporal_boundaries.png` | Biểu đồ P03 temporal boundaries | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/duplicate_constant_handling/P01_fit_value_quality.png` | Biểu đồ P01 fit value quality | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/duplicate_constant_handling/P02_default_feature_policy.png` | Biểu đồ P02 default feature policy | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/feature_engineering/02_numeric_fit_scales.csv` | Đầu vào đối chiếu feature_engineering / 02_numeric_fit_scales | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/data_preparation/feature_engineering/P01_feature_families.png` | Biểu đồ P01 feature families | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/feature_engineering/P02_unseen_routes.png` | Biểu đồ P02 unseen routes | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/feature_engineering/P03_fit_engineered_quality.png` | Biểu đồ P03 fit engineered quality | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/missing_value_handling/03_fit_missing_policy.csv` | Lọc thiếu theo Fit | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/missing_value_handling/P01_missing_by_split.png` | Biểu đồ P01 missing by split | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/missing_value_handling/P02_fit_missing_distribution.png` | Biểu đồ P02 fit missing distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/missing_value_handling/P03_all_missing_products.png` | Biểu đồ P03 all missing products | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/model_ready_dataset/P01_model_ready_rows.png` | Biểu đồ P01 model ready rows | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/v4_history_1_1/00_summary.json` | Đầu vào đối chiếu v4_history_1_1 / 00_summary | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/data_preparation/v4_history_1_1/competition_fixed/competition_ranking.csv` | Đối chiếu thứ hạng | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/v4_history_1_1/competition_fixed/feature_quality_audit.csv` | Kiểm kê sàng lọc cũ | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_preparation/v4_history_1_1/history.json` | Đầu vào đối chiếu v4_history_1_1 / history | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/data_preparation/v4_history_1_1/mining.json` | Đầu vào đối chiếu v4_history_1_1 / mining | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/data_preparation/v4_history_1_1/source.json` | Băm membership lịch sử | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/class_distribution.csv` | Bảng class distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/dataset_summary.csv` | Bảng dataset summary | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/figures/01_class_distribution.png` | Biểu đồ 01 class distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/figures/defect_rate_by_id.png` | Biểu đồ defect rate by id | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/figures/defect_rate_over_time.png` | Biểu đồ defect rate over time | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/figures/missing_by_modality.png` | Biểu đồ missing by modality | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/figures/missing_comparison_by_class.png` | Biểu đồ missing comparison by class | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/figures/missing_total_row_coverage.png` | Biểu đồ missing total row coverage | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/20261226_211436/missing_summary_by_class.csv` | Bảng missing summary by class | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/categorical_analysis/02_cardinality.png` | Biểu đồ 02 cardinality | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/categorical_analysis/06_unseen.png` | Biểu đồ 06 unseen | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/categorical_analysis/07_mi.png` | Biểu đồ 07 mi | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/categorical_analysis_extra/04_S32_risk.png` | Biểu đồ 04 S32 risk | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/cross_modality_analysis/P02_pair_late_AP_gain.png` | Biểu đồ P02 pair late AP gain | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/cross_modality_analysis/P04_value_over_missing.png` | Biểu đồ P04 value over missing | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/data_leakage_analysis/P05_prediction_horizon.png` | Biểu đồ P05 prediction horizon | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/data_leakage_analysis/P06_split_ablation_AP.png` | Biểu đồ P06 split ablation AP | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/date_analysis/01_product_relative_mi.png` | Biểu đồ 01 product relative mi | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/date_analysis/05_relative_date_risk.png` | Biểu đồ 05 relative date risk | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/date_analysis/08_product_max_gap_risk.png` | Biểu đồ 08 product max gap risk | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/02_line_summary.csv` | Bảng 02 line summary | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/01_station_count.png` | Biểu đồ 01 station count | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/02_feature_structure.png` | Biểu đồ 02 feature structure | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/03_line_products.png` | Biểu đồ 03 line products | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/07_line_defect_rate.png` | Biểu đồ 07 line defect rate | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/13_top_line_routes.png` | Biểu đồ 13 top line routes | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/16_production_flow_sankey.png` | Biểu đồ 16 production flow sankey | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/line_analysis/figures/24_line_co_occurrence.png` | Biểu đồ 24 line co occurrence | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/09_numeric_feature_ranking.csv` | Bảng 09 numeric feature ranking | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/extra/01_pearson.png` | Biểu đồ 01 pearson | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/extra/04_missing_phi.png` | Biểu đồ 04 missing phi | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/extra/04_top_correlation.png` | Biểu đồ 04 top correlation | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/figures/06_skewness_distribution.png` | Biểu đồ 06 skewness distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/figures/09_outlier_distribution.png` | Biểu đồ 09 outlier distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/figures/13_top_cohens_d.png` | Biểu đồ 13 top cohens d | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/numeric_analysis/figures/15_effect_size_distribution.png` | Biểu đồ 15 effect size distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/02_station_missing_summary.csv` | Đầu vào đối chiếu station_analysis / 02_station_missing_summary | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/data_understanding/station_analysis/03_station_summary.csv` | Bảng 03 station summary | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/extra/figures/21_s32_groups.png` | Biểu đồ 21 s32 groups | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/figures/02_station_coverage.png` | Biểu đồ 02 station coverage | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/figures/07_station_defect_rate.png` | Biểu đồ 07 station defect rate | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/figures/08_station_defect_lift.png` | Biểu đồ 08 station defect lift | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/figures/09_station_wilson_ci.png` | Biểu đồ 09 station wilson ci | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/figures/12_station_co_occurrence.png` | Biểu đồ 12 station co occurrence | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/figures/18_station_ranking.png` | Biểu đồ 18 station ranking | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/flow_extra/figures/01_combination_risk.png` | Biểu đồ 01 combination risk | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_analysis/flow_extra/figures/17_s32_sankey.png` | Biểu đồ 17 s32 sankey | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/01_station_precedence.png` | Biểu đồ 01 station precedence | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/03_transition_probability.png` | Biểu đồ 03 transition probability | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/04_transition_defect_rate.png` | Biểu đồ 04 transition defect rate | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/09_top_routes.png` | Biểu đồ 09 top routes | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/10_high_risk_routes.png` | Biểu đồ 10 high risk routes | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/12_timestamp_ties.png` | Biểu đồ 12 timestamp ties | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/data_understanding/station_production_flow/figures/13_overlapping_station_spans.png` | Biểu đồ 13 overlapping station spans | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/P00_feature_quality_audit.png` | Biểu đồ P00 feature quality audit | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/P01_feature_ranking_top30.png` | Biểu đồ P01 feature ranking top30 | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/P02_feature_set_comparison.png` | Biểu đồ P02 feature set comparison | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/P03_validation_confusion_matrix.png` | Biểu đồ P03 validation confusion matrix | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/P04_baseline_vs_official_validation.png` | Biểu đồ P04 baseline vs official validation | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/improved_full.txt` | Mô hình tham chiếu improved_full | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top10.txt` | Mô hình tham chiếu improved_top10 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top100.txt` | Mô hình tham chiếu improved_top100 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top1000.txt` | Mô hình tham chiếu improved_top1000 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top1500.txt` | Mô hình tham chiếu improved_top1500 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top200.txt` | Mô hình tham chiếu improved_top200 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top30.txt` | Mô hình tham chiếu improved_top30 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top400.txt` | Mô hình tham chiếu improved_top400 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top50.txt` | Mô hình tham chiếu improved_top50 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/improved_top700.txt` | Mô hình tham chiếu improved_top700 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/model_comparison.csv` | Bảng model comparison | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_fixed/new_features_only.txt` | Mô hình tham chiếu new_features_only | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/no_membership_full.txt` | Mô hình tham chiếu no_membership_full | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/no_membership_top100.txt` | Mô hình tham chiếu no_membership_top100 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/no_membership_top30.txt` | Mô hình tham chiếu no_membership_top30 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/no_membership_top400.txt` | Mô hình tham chiếu no_membership_top400 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/no_membership_top700.txt` | Mô hình tham chiếu no_membership_top700 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/old_features_only.txt` | Mô hình tham chiếu old_features_only | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/original_top100.txt` | Mô hình tham chiếu original_top100 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/original_top1000.txt` | Mô hình tham chiếu original_top1000 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/original_top30.txt` | Mô hình tham chiếu original_top30 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/original_top400.txt` | Mô hình tham chiếu original_top400 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/original_top700.txt` | Mô hình tham chiếu original_top700 | PASS | Hồi cứu, chỉ tái chấm Validation |
| `results/modeling/competition_fixed/sets.json` | Thứ tự biến Final | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/00_summary.json` | Bảng 00 summary | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P01_test_confusion_matrix.png` | Biểu đồ P01 test confusion matrix | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P02_test_roc_curve.png` | Biểu đồ P02 test roc curve | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P03_test_pr_curve.png` | Biểu đồ P03 test pr curve | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P04_test_score_distribution.png` | Biểu đồ P04 test score distribution | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P05_test_feature_importance.png` | Biểu đồ P05 test feature importance | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P06_val_vs_test_comparison.png` | Biểu đồ P06 val vs test comparison | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/P07_fp_fn_error_analysis.png` | Biểu đồ P07 fp fn error analysis | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/competition_holdout/test_metrics.csv` | Bảng test metrics | PASS | Minh chứng lịch sử, chưa tái kiểm toàn pipeline cũ |
| `results/modeling/kaggle_reproduction/splits.csv` | Đầu vào đối chiếu kaggle_reproduction / splits | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/modeling/mv_20261228_01/legacy/Legacy_E00.json` | Đầu vào đối chiếu legacy / Legacy_E00 | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/modeling/v4_history_1_1/00_summary.json` | Đầu vào đối chiếu v4_history_1_1 / 00_summary | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/modeling/v5_history_1_1/00_summary.json` | Đầu vào đối chiếu v5_history_1_1 / 00_summary | PASS | Trích kho gốc, không kèm toàn bộ cache |
| `results/stage3/cache_manifest.csv` | Băm cache §21 | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/correlation.csv` | Tương quan | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/duplicates.csv` | Trùng lặp | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/errors.csv` | Phân tích sai số | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/errors.png` | Phân tích sai số | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/filter_probe.csv` | Đối chiếu sàng lọc | PASS | Kiểm tra lịch sử giới hạn. Đã đối chiếu toàn bộ ở §25 |
| `results/stage3/final_profile.csv` | Thống kê 30 biến | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/past_lock.json` | Khóa 17 cột | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/past_quality.csv` | Chất lượng 17 biến | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/profile.png` | Phân bố đặc trưng | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/pytest_results.txt` | 21 kiểm thử §21 | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/replay.csv` | Tái lập baseline | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/retained.csv` | So sánh biến giữ lại | PASS | Đối chứng nội bộ theo Date |
| `results/stage3/sources.csv` | Băm CSV gốc | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/budget.csv` | Hiệu quả theo ngân sách | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/budget_summary.csv` | Trung bình và SD ngân sách | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/ci.log` | Nhật ký ci | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/evaluate.log` | Nhật ký evaluate | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/fit.log` | Nhật ký fit | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/fit_cost.csv` | Thời gian và RSS fit | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/intervals.csv` | Khoảng 95% ghép cặp | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/lock.json` | Khóa giao thức và mô hình | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/lock.sha256` | Khóa giao thức và mô hình | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/metrics.csv` | Bảng điểm từng cấu hình | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/metrics_summary.csv` | Trung bình và SD chỉ số | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/full_101.txt` | LightGBM full_101 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/full_137.txt` | LightGBM full_137 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/full_211.txt` | LightGBM full_211 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/full_42.txt` | LightGBM full_42 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/full_73.txt` | LightGBM full_73 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/inter_only_101.txt` | LightGBM inter_only_101 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/inter_only_137.txt` | LightGBM inter_only_137 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/inter_only_211.txt` | LightGBM inter_only_211 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/inter_only_42.txt` | LightGBM inter_only_42 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/inter_only_73.txt` | LightGBM inter_only_73 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_history_101.txt` | LightGBM no_history_101 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_history_137.txt` | LightGBM no_history_137 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_history_211.txt` | LightGBM no_history_211 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_history_42.txt` | LightGBM no_history_42 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_history_73.txt` | LightGBM no_history_73 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_inter_101.txt` | LightGBM no_inter_101 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_inter_137.txt` | LightGBM no_inter_137 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_inter_211.txt` | LightGBM no_inter_211 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_inter_42.txt` | LightGBM no_inter_42 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_inter_73.txt` | LightGBM no_inter_73 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_route_101.txt` | LightGBM no_route_101 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_route_137.txt` | LightGBM no_route_137 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_route_211.txt` | LightGBM no_route_211 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_route_42.txt` | LightGBM no_route_42 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/models/no_route_73.txt` | LightGBM no_route_73 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/scores.parquet` | Điểm dự đoán ghép theo Id | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/sensitivity.csv` | Đổi mẫu âm 1:1 | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/sensitivity_summary.csv` | Độ nhạy mẫu âm | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/test_cost.csv` | Chi phí dựng biến và chấm | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/test_end.json` | Băm điểm Test | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/test_start.json` | Mốc mở Test | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/tests.log` | Nhật ký tests | PASS | Đối chứng nội bộ theo Date |
| `results/stage4/validation.csv` | Điểm và ngưỡng Validation | PASS | Đối chứng nội bộ theo Date |
| `results/stage5/comparison.md` | Ma trận công trình và nguồn | PARTIAL | Thiếu thông tin nguồn hoặc ma trận gốc |
| `results/stage6/budget.png` | So sánh số lỗi bắt được | PASS | Đối chứng nội bộ theo Date |
| `results/stage6/delivery.log` | Nhật ký delivery | PASS | Đối chứng nội bộ theo Date |
| `results/stage6/interpretation.csv` | Giải thích từng trường hợp | PASS | Đối chứng nội bộ theo Date |
| `results/stage6/paired.png` | Biểu đồ CI ghép cặp | PASS | Đối chứng nội bộ theo Date |
| `results/stage6/positive_examples.csv` | Ví dụ lỗi được bắt và bỏ sót | PASS | Đối chứng nội bộ theo Date |
| `results/task04/Bao_cao_DM26_12.docx` | Báo cáo học phần | PASS | Bản học phần chờ xác nhận cá nhân |
| `results/task04/Bao_cao_DM26_12.pdf` | Báo cáo học phần | PASS | Bản học phần chờ xác nhận cá nhân |
| `results/task04/REPRODUCE.md` | Cách chạy và giới hạn | PASS | Đối chứng nội bộ |
| `results/task04/Thuyet_trinh_DM26_12.pptx` | Bài trình bày 11 slide | PASS | Bản học phần chờ xác nhận cá nhân |
| `results/task04/alignment30.csv` | So 30 biến với replay trước | PASS | Đối chứng nội bộ |
| `results/task04/archive.log` | Nhật ký archive | BLOCKED | Thiếu sáu tệp lưu trữ |
| `results/task04/assemble.log` | Nhật ký assemble | PASS | Đối chứng nội bộ |
| `results/task04/audit.csv` | Đối chiếu 1.831 cột | PASS | Bước trung gian, dùng precision_audit.csv để kết luận |
| `results/task04/audit.log` | Nhật ký audit | PASS | Bước trung gian, dùng precision_audit.csv để kết luận |
| `results/task04/audit_complete.csv` | Đối chứng 2.875 cột khi ép float32 | PASS | Bước trung gian, dùng precision_audit.csv để kết luận |
| `results/task04/audit_extended.csv` | Đối chiếu 2.145 cột | PASS | Bước trung gian, dùng precision_audit.csv để kết luận |
| `results/task04/budget.csv` | 102 dòng ngân sách | PASS | Đối chứng nội bộ |
| `results/task04/budget_summary.csv` | Trung bình và SD theo ngân sách | PASS | Đối chứng nội bộ |
| `results/task04/cohort.png` | Số lỗi theo trạng thái F3850 | PASS | Đối chứng nội bộ |
| `results/task04/control.json` | Ngưỡng bổ sung 17 biến | PASS | Đối chứng nội bộ |
| `results/task04/course_check.md` | Đối chiếu đề cương và đóng góp | PARTIAL | Còn thiếu chứng cứ đã ghi trong tệp |
| `results/task04/coverage.png` | Độ thưa theo trạm | PASS | Đối chứng nội bộ |
| `results/task04/document_check.json` | Kiểm tra định dạng bàn giao | PASS | Đối chứng nội bộ |
| `results/task04/eval.log` | Nhật ký eval | PASS | Đối chứng nội bộ |
| `results/task04/fig.log` | Nhật ký fig | PASS | Đối chứng nội bộ |
| `results/task04/filter_1.csv` | Lọc trên phần học cửa sổ 1 | PASS | Đối chứng nội bộ |
| `results/task04/filter_2.csv` | Lọc trên phần học cửa sổ 2 | PASS | Đối chứng nội bộ |
| `results/task04/filter_3.csv` | Lọc trên phần học cửa sổ 3 | PASS | Đối chứng nội bộ |
| `results/task04/fit.log` | Nhật ký fit | PASS | Đối chứng nội bộ |
| `results/task04/fixture.log` | Nhật ký fixture | PARTIAL | Xem verified_artifacts.csv và §25.5 |
| `results/task04/fixture_inventory.csv` | Kiểm kê trước phục hồi CRLF | PARTIAL | Xem verified_artifacts.csv và §25.5 |
| `results/task04/historical_hashes.csv` | Băm các bảng đầu tiên | PARTIAL | Xem verified_artifacts.csv và §25.5 |
| `results/task04/history.log` | Nhật ký history | PASS | Đối chứng nội bộ |
| `results/task04/intervals.csv` | 1.288 khoảng bootstrap | PASS | Đối chứng nội bộ |
| `results/task04/isolation.log` | Nhật ký isolation | PASS | Đối chứng nội bộ |
| `results/task04/labels.png` | Đường hiệu năng theo lượng nhãn | PASS | Đối chứng nội bộ |
| `results/task04/legacy.log` | Nhật ký legacy | PARTIAL | Xem verified_artifacts.csv và §25.5 |
| `results/task04/lock.json` | Khóa hoặc băm cấu hình 99 | PASS | Đối chứng nội bộ |
| `results/task04/lock.sha256` | Khóa hoặc băm cấu hình 99 | PASS | Đối chứng nội bộ |
| `results/task04/matched.csv` | Cùng ngưỡng theo quy tắc 1:1 | PASS | Đối chứng nội bộ |
| `results/task04/matched_ci.csv` | Chênh lệch ghép cặp 1:1 | PASS | Đối chứng nội bộ |
| `results/task04/matrices.csv` | Băm đối chứng float32 | PASS | Bước trung gian, dùng precision_audit.csv để kết luận |
| `results/task04/mcc.png` | MCC ba nhánh | PASS | Đối chứng nội bộ |
| `results/task04/methods.png` | Lỗi tìm được theo phương pháp | PASS | Đối chứng nội bộ |
| `results/task04/metrics.csv` | 192 hàng kết quả | PASS | Đối chứng nội bộ |
| `results/task04/metrics_summary.csv` | Trung bình và SD | PASS | Đối chứng nội bộ |
| `results/task04/missing.png` | Độ thưa ba loại dữ liệu | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_101.joblib` | Isolation Forest upgrade_101 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_101.txt` | LightGBM upgrade_101 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_137.joblib` | Isolation Forest upgrade_137 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_137.txt` | LightGBM upgrade_137 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_211.joblib` | Isolation Forest upgrade_211 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_211.txt` | LightGBM upgrade_211 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_42.joblib` | Isolation Forest upgrade_42 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_42.txt` | LightGBM upgrade_42 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_73.joblib` | Isolation Forest upgrade_73 | PASS | Đối chứng nội bộ |
| `results/task04/models/upgrade_73.txt` | LightGBM upgrade_73 | PASS | Đối chứng nội bộ |
| `results/task04/notebook.log` | Nhật ký notebook | PASS | Đối chứng nội bộ |
| `results/task04/precision.log` | Nhật ký precision | PASS | Đối chứng nội bộ |
| `results/task04/precision_audit.csv` | Kiểm tra lọc đúng kiểu số | PASS | Đối chứng nội bộ |
| `results/task04/precision_matrices.csv` | Băm ma trận hỗn hợp | PASS | Đối chứng nội bộ |
| `results/task04/prevalence.png` | Tỷ lệ lỗi theo tập | PASS | Đối chứng nội bộ |
| `results/task04/project.log` | Nhật ký project | PASS | Đối chứng nội bộ |
| `results/task04/projection_cost.csv` | Chi phí đọc Numeric | PASS | Đối chứng nội bộ |
| `results/task04/pytest_full.log` | Nhật ký pytest_full | PARTIAL | Xem verified_artifacts.csv và §25.5 |
| `results/task04/rank.log` | Nhật ký rank | PASS | Đối chứng nội bộ |
| `results/task04/ranking_checks.csv` | Đối soát 22 trường theo từng biến | PASS | Đối chứng nội bộ |
| `results/task04/ranking_rebuilt.csv` | Điểm Fit tái dựng | PASS | Đối chứng nội bộ |
| `results/task04/rebuild.log` | Nhật ký rebuild | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/course_benchmark.log` | Nhật ký hoặc khóa dựng lại course_benchmark | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/course_completed.json` | Nhật ký hoặc khóa dựng lại course_completed | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/course_data.log` | Nhật ký hoặc khóa dựng lại course_data | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/past_only.log` | Nhật ký hoặc khóa dựng lại past_only | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage3_replay.log` | Nhật ký hoặc khóa dựng lại stage3_replay | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage3_source.log` | Nhật ký hoặc khóa dựng lại stage3_source | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage4.log` | Nhật ký hoặc khóa dựng lại stage4 | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage4_ci.log` | Nhật ký hoặc khóa dựng lại stage4_ci | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage4_evaluate.log` | Nhật ký hoặc khóa dựng lại stage4_evaluate | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage4_lock.json` | Nhật ký hoặc khóa dựng lại stage4_lock | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage4_test_end.json` | Nhật ký hoặc khóa dựng lại stage4_test_end | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage4_test_start.json` | Nhật ký hoặc khóa dựng lại stage4_test_start | PASS | Đối chứng nội bộ |
| `results/task04/rebuild/stage6_summary.log` | Nhật ký hoặc khóa dựng lại stage6_summary | PASS | Đối chứng nội bộ |
| `results/task04/reference.log` | Nhật ký reference | PASS | Bước trung gian, dùng precision_audit.csv để kết luận |
| `results/task04/reference_splits.csv` | Chín phần chia tái dựng | PASS | Đối chứng nội bộ |
| `results/task04/remain.log` | Nhật ký remain | PASS | Đối chứng nội bộ |
| `results/task04/replay.log` | Nhật ký replay | PASS | Đối chứng nội bộ |
| `results/task04/replay22.csv` | Sai số Validation trên 22 mô hình | PASS | Đối chứng nội bộ |
| `results/task04/reproducibility.csv` | Kiểm SHA 37 tệp | PASS | Đối chứng nội bộ |
| `results/task04/requirements.txt` | Phiên bản môi trường | PASS | Đối chứng nội bộ |
| `results/task04/research.md` | Đối chiếu nguồn bổ sung | PARTIAL | Còn thiếu chứng cứ đã ghi trong tệp |
| `results/task04/retro.log` | Nhật ký retro | PASS | Đối chứng nội bộ |
| `results/task04/retrospective_validation.parquet` | Dự đoán 22 mô hình dựng lại | PASS | Đối chứng nội bộ |
| `results/task04/rolling.csv` | 18 lượt kiểm định cuốn chiếu | PASS | Đối chứng nội bộ |
| `results/task04/routes.png` | Năm tập trạm đầu | PASS | Đối chứng nội bộ |
| `results/task04/scores.parquet` | Điểm 5 seed trên cùng Id | PASS | Đối chứng nội bộ |
| `results/task04/selection.csv` | Tiêu chí chọn sáu phương án | PASS | Đối chứng nội bộ |
| `results/task04/station.png` | Tỷ lệ lỗi theo trạm | PASS | Đối chứng nội bộ |
| `results/task04/test_cost.csv` | Chi phí Test | PASS | Đối chứng nội bộ |
| `results/task04/test_end.json` | Giờ kết thúc và băm dự đoán | PASS | Đối chứng nội bộ |
| `results/task04/test_start.json` | Giờ mở Test | PASS | Đối chứng nội bộ |
| `results/task04/train_cost.csv` | Thời gian và RAM tìm kiếm và fit | PASS | Đối chứng nội bộ |
| `results/task04/validation.parquet` | Điểm Validation trước khóa | PASS | Đối chứng nội bộ |
| `results/task04/verified_artifacts.csv` | Danh sách 58 tệp và trạng thái hiện hành | PARTIAL | Xem verified_artifacts.csv và §25.5 |
| `results/task04/woe_check.csv` | Kiểm thời gian và nhãn mã hóa | PASS | Đối chứng nội bộ |
| `src/acceptance.py` | Hàm gốc acceptance dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `src/advanced_feature_engineering.py` | Hàm xử lý lịch sử, lân cận và chuỗi | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/baseline_modeling.py` | Phụ thuộc mã mô hình lịch sử | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/categorical_encoding.py` | Hàm gốc categorical_encoding dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `src/course_benchmark.py` | M1–M7, ngân sách và luật | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/course_data.py` | Đọc khối numeric và gộp trạm | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/data_splitting.py` | Chia Date và lấy mẫu | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/data_understanding.py` | Phụ thuộc đọc dữ liệu | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/feature_engineering.py` | Hàm gốc feature_engineering dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `src/feature_selection.py` | Hàm gốc feature_selection dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `src/package_final.py` | Đóng gói theo danh sách cho phép | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/past_only.py` | 17 cột Past-only đã khóa | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/rebuild_final.py` | Điều phối tái lập ở đích mới | PASS | V3 đã chạy từ sáu nguồn. Đọc bổ sung hướng dẫn 04 |
| `src/stage3_analysis.py` | Thống kê và khóa §21 | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/stage3_filter.py` | Đối chiếu một phần sàng lọc cũ | PASS | Kiểm tra lịch sử giới hạn. Đã đối chiếu toàn bộ ở §25 |
| `src/stage3_replay.py` | Nạp Final và dựng 30 biến | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/stage3_source.py` | Chiếu CSV và tái lập phân tập | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/stage4.py` | Chọn ngưỡng Validation, khóa và đo fit | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/stage4_ci.py` | Bootstrap ghép cặp theo Date | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/stage4_evaluate.py` | Chấm và đo Test hai giao thức | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/stage6_summary.py` | Vẽ hình và phân tích ví dụ | PASS | Cần CSV hoặc cache cho tác vụ dữ liệu |
| `src/t04_assemble.py` | Ghép 2.875 biến và đối chứng float32 | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_audit.py` | Phục hồi mẫu và 126 biến khai phá | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_control.py` | Ngưỡng phụ trên Validation cho 17 biến | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_data.py` | Gộp Numeric theo từng sản phẩm | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_deck.mjs` | Mã tạo 11 slide | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_evaluate.py` | Chấm sau khóa, ma trận và bootstrap | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_fit.py` | Cuốn chiếu, lọc, huấn luyện và khóa | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_fixture.py` | Phục hồi quần thể và kiểm tra fixture biệt lập | PARTIAL | Chưa đủ fixture gốc |
| `src/t04_history.py` | Tái lập 318 biến ở hai chế độ | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_legacy.py` | Khôi phục CRLF và bảng prior160 | PARTIAL | Chưa đủ fixture gốc |
| `src/t04_notebook.py` | Tạo và thực thi notebook mới | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_package.py` | Đóng gói và kiểm tra giải nén | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_pdf.py` | Dàn trang PDF từ Word | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_pipeline.py` | Điều phối toàn chuỗi 04 | PARTIAL | Chưa chạy gộp một lệnh cho 04 |
| `src/t04_precision.py` | Lọc với kiểu số gốc | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_rank.py` | Gọi lại hàm xếp hạng Fit | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_reference.py` | Công thức R1 đến R6 chuyển nguồn | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_replay.py` | Tái chấm 22 mô hình và dựng active | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_results.py` | Đối chiếu ngưỡng và vẽ hình | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_retro.py` | Chuẩn bị ngữ cảnh hồi cứu | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_verify.py` | Đối soát tệp V3 vừa dựng | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/t04_word.py` | Tạo bản thảo Word | PASS | Cần runtime hoặc dữ liệu theo REPRODUCE.md |
| `src/v4_features.py` | Hàm gốc v4_features dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `src/v4_modeling.py` | Hàm gốc v4_modeling dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `src/v5_modeling.py` | Hàm gốc v5_modeling dùng trong kiểm toán và kiểm thử | PASS | Giữ nguyên mã cũ, thiếu một phần fixture |
| `tests/test_acceptance.py` | Kiểm thử gốc test_acceptance | BLOCKED | 8 lỗi kho V4/V5 |
| `tests/test_delivery.py` | Kiểm tra notebook, Id, 108 ma trận và 96 dòng ngân sách | PASS | Đối chứng nội bộ theo Date |
| `tests/test_past_only.py` | Kiểm thử thời gian đã nghiệm thu ở §21 | PASS | Ca Bosch cần cache §21 |
| `tests/test_stage4.py` | Sáu kiểm thử khóa, điểm, bootstrap và học phần | PASS | Đối chứng nội bộ theo Date |
| `tests/test_task04.py` | 6 kiểm thử hồi quy và tính nhất quán của bản 04 | PASS | Nội bộ theo Date |
| `tests/test_thresholds.py` | Kiểm thử gốc test_thresholds | PASS | Ca cách ly đã chạy riêng với population tái dựng |
