# TỔNG KẾT EDA — BOSCH PRODUCTION LINE

**Trạng thái tổng hợp:** DONE
**Snapshot EDA nền:** `20261226_211436`

> Báo cáo đọc từ các CSV/JSON kết quả đã có. Không đọc dữ liệu thô, không huấn luyện lại, không xóa cột. Các kết quả thống kê toàn Train và mô hình kiểm chứng đã dùng EDA chọn đặc trưng trước đó; chưa phải kiểm định độc lập. Không khẳng định nguyên nhân lỗi hoặc kết luận leakage nghiệp vụ chỉ từ liên hệ thống kê.

## 1. Tổng quan và tình trạng dữ liệu
- Train: 1,183,747 sản phẩm, 6,879 lỗi.
- Test không nhãn: 1,183,748 sản phẩm.
- Baseline lỗi Train: 0.581121%.

| Tập | Loại | Số_cột | Missing_pct | ID_trùng |
| --- | --- | --- | --- | --- |
| train | numeric | 968 | 81.0849 | 0 |
| train | date | 1,156 | 82.2436 | 0 |
| train | categorical | 2,140 | 97.3294 | 0 |
| test | numeric | 968 | 81.0891 | 0 |
| test | date | 1,156 | 82.2487 | 0 |
| test | categorical | 2,140 | 97.3308 | 0 |

Missing rate là phần trăm ô thiếu; không được đánh đồng với số sản phẩm thiếu. Không thay NaN bằng 0 mặc định.

### Missing theo nhãn (mô tả)
| Loại | Response | Missing_pct |
| --- | --- | --- |
| numeric | 0 | 81.0843 |
| numeric | 1 | 81.1850 |
| date | 0 | 82.2439 |
| date | 1 | 82.2030 |
| categorical | 0 | 97.3307 |
| categorical | 1 | 97.1237 |
| total | 0 | 89.5523 |
| total | 1 | 89.4602 |

## 2. Line, Station và Production Flow
| Line | Sản_phẩm | Lỗi | Tỷ_lệ_lỗi_pct |
| --- | --- | --- | --- |
| L0 | 916,029 | 4,924 | 0.5375 |
| L1 | 267,273 | 1,940 | 0.7258 |
| L2 | 357,019 | 2,575 | 0.7213 |
| L3 | 1,183,158 | 6,875 | 0.5811 |

| Station | Sản_phẩm | Lỗi | Tỷ_lệ_lỗi_pct |
| --- | --- | --- | --- |
| L1_S24 | 183,727 | 1,521 | 0.8279 |
| L1_S25 | 83,658 | 424 | 0.5068 |
| L3_S32 | 24,543 | 1,106 | 4.5064 |
| L3_S33 | 1,114,695 | 5,546 | 0.4975 |
| L3_S34 | 1,115,118 | 5,718 | 0.5128 |

### Route theo độ phủ
| Route | Sản_phẩm | Lỗi | Tỷ_lệ_lỗi_pct |
| --- | --- | --- | --- |
| L0>L3 | 800,949 | 4,066 | 0.5076 |
| L1>L2>L3 | 242,408 | 1,724 | 0.7112 |
| L0>L2>L3 | 111,617 | 836 | 0.7490 |
| L1>L3 | 21,397 | 195 | 0.9113 |
| L3 | 2,529 | 30 | 1.1862 |

### Route rủi ro cao có hỗ trợ (mô tả toàn Train; n≥100 và lỗi≥10)
| Route | Sản_phẩm | Lỗi | Tỷ_lệ_lỗi_pct |
| --- | --- | --- | --- |
| L1_S24 > L3_S29+L3_S30 > L3_S33+L3_S34 > L3_S35+L3_S37 | 967 | 16 | 1.6546 |
| L1_S24 > L3_S29+L3_S30 > L3_S33+L3_S34+L3_S35+L3_S37 | 809 | 13 | 1.6069 |
| L1_S24 > L3_S29+L3_S30 > L3_S33+L3_S34 > L3_S36+L3_S37 | 1,369 | 16 | 1.1687 |
| L1_S24 > L2_S26 > L3_S29 > L3_S30 > L3_S33+L3_S34+L3_S36 > L3_S37 | 2,406 | 27 | 1.1222 |
| L1_S24 > L2_S26 > L3_S29 > L3_S30 > L3_S33 > L3_S34+L3_S35+L3_S37 | 2,758 | 27 | 0.9790 |

Trạm và line có thể chồng lấn. Timestamp đồng thời là nhóm tie, không tự ép thứ tự vật lý. Route/last station toàn hành trình chưa được phép dùng để dự đoán sớm.

## 3. Numeric, Categorical và Date
### Numeric
| Chỉ_số | Giá_trị | Đơn_vị |
| --- | --- | --- |
| exact_duplicate_pairs_train | 43 | pairs |
| pairs_verified | 50 | pairs |

### Categorical
| Chỉ_số | Giá_trị | Đơn_vị |
| --- | --- | --- |
| features | 2140 | count |
| all_missing_train | 163 | count |
| one_value_train | 1549 | count |
| multiple_values_train | 428 | count |
| unseen_feature_category_pairs | 737 | count |

### Date
| Chỉ_số | Giá_trị | Đơn_vị |
| --- | --- | --- |
| date_features | 1156 | count |
| date_stations | 52 | count |
| train_no_finite_date | 582 | count |
| actual_time_bins | 10 | count |

### Nhóm categorical S32 (giá trị quan sát) — mô tả, n≥100 và lỗi≥10
| Feature | Mode | Nhóm | Sản_phẩm | Lỗi | Tỷ_lệ_lỗi_pct |
| --- | --- | --- | --- | --- | --- |
| L3_S32_F3854 | category | T4 | 672 | 156 | 23.2143 |
| L3_S32_F3854 | category | T2 | 4,136 | 667 | 16.1267 |
| L3_S32_F3854 | category | T48 | 556 | 35 | 6.2950 |
| L3_S32_F3851 | category | T1 | 21,582 | 1,087 | 5.0366 |
| L3_S32_F3854 | category | T16 | 3,509 | 159 | 4.5312 |

### Nhóm relative Date — mô tả, n≥100 và lỗi≥10
| Feature | Mode | Nhóm | Sản_phẩm | Lỗi | Tỷ_lệ_lỗi_pct |
| --- | --- | --- | --- | --- | --- |
| L3_S32_D3852 | since_product_first | (50, 100] | 554 | 49 | 8.8448 |
| L3_S32_D3852 | since_product_first | (10, 50] | 5,431 | 366 | 6.7391 |
| L3_S32_D3852 | since_station_first | 0 | 24,543 | 1,106 | 4.5064 |
| L3_S32_D3852 | since_product_first | (5, 10] | 4,417 | 180 | 4.0752 |
| L3_S32_D3852 | since_product_first | (0.5, 1] | 2,015 | 76 | 3.7717 |

### Mốc thời gian — độ phủ S32 D3852
| Date_units | S32_còn_ở_tương_lai_pct |
| --- | --- |
| 0.00 | 100.000 |
| 0.01 | 100.000 |
| 0.05 | 99.955 |
| 0.10 | 99.914 |
| 0.50 | 97.364 |
| 1.00 | 89.154 |
| 5.00 | 42.542 |
| 10.00 | 24.545 |
| 50.00 | 2.416 |
| 100.00 | 0.159 |
| 500.00 | 0.000 |
Mẫu số: sản phẩm có D3852 quan sát được. Đây là độ phủ hồi cứu, không xác nhận thời điểm biết F3854/F3850.

- Numeric: kiểm tra cột hằng trên phần quan sát, độ thưa, tương quan và trùng giá trị/mask; mọi loại bỏ phải tái kiểm chứng trong fit fold.
- Categorical: mã là nominal; xử lý missing/unknown/rare bằng vocab fit-only; cột một giá trị quan sát vẫn có thể mang tín hiệu presence.
- Date: timestamp ẩn danh; khoảng giữa các bản ghi không chắc là thời gian chờ. Chỉ dùng các sự kiện đã có ở thời điểm dự đoán.

## 4. Cross-Modality và Data Leakage
- Focus: 17 thuộc tính, 94 cặp, 24 bộ ba. Nhóm đủ support Early: 1,187.
- Early baseline 0.624702%; Late baseline 0.407380%.
- Mốc Date: 1,356.560000; sản phẩm giao thoa: 2,479, lỗi trong nhóm: 16.
- Early sau purge: 944,052; Late: 236,634; không Date: 582 sản phẩm / 2 lỗi.
- Số lượt model kiểm chứng: 24; xác nhận leakage nghiệp vụ: NOT_DETERMINED.

### Đơn nổi bật (khám phá)
| Đặc_trưng | Late_AP | Chỉ_số_xếp_hạng |
| --- | --- | --- |
| L3_S32_F3854 | 0.0121308 | 0.0121308 |
| L3_S32_F3851 | 0.0067979 | 0.0067979 |
| L3_S32_F3850 | 0.0066769 | 0.0066769 |
| L3_S32_D3852_since_product_first | 0.0064567 | 0.0064567 |
| L1_S24_F1525 | 0.0041219 | 0.0041219 |

### Cặp nổi bật (khám phá)
| Đặc_trưng | Late_AP | Chỉ_số_xếp_hạng |
| --- | --- | --- |
| L3_S32_F3850 + L3_S32_F3854 | 0.0140677 | 0.0019369 |
| L3_S32_F3854 + L3_S32_D3852_since_product_first | 0.0139633 | 0.0018324 |
| L3_S32_F3854 + L1_S24_max_event_gap | 0.0125707 | 0.0004399 |
| L3_S32_F3850 + L3_S32_D3852_since_product_first | 0.0068830 | 0.0004263 |
| L3_S32_F3851 + L3_S32_D3852_since_product_first | 0.0067630 | 0.0003063 |

### Bộ ba nổi bật (khám phá)
| Đặc_trưng | Late_AP | Chỉ_số_xếp_hạng |
| --- | --- | --- |
| L3_S32_F3850 + L3_S32_F3854 + L3_S32_D3852_since_product_first | 0.0158581 | 0.0018948 |
| L1_S24_F1604 + L3_S32_F3854 + L3_S32_D3852_since_product_first | 0.0146484 | 0.0006851 |
| L1_S24_F1723 + L3_S32_F3854 + L3_S32_D3852_since_product_first | 0.0146454 | 0.0006821 |
| L1_S24_F1695 + L3_S32_F3854 + L3_S32_D3852_since_product_first | 0.0145964 | 0.0006332 |
| L1_S24_F1723 + L3_S32_F3851 + L3_S32_D3852_since_product_first | 0.0067979 | 0.0003103 |

### Mô hình kiểm chứng — ngân sách kiểm tra 1.00%
| Split | Scenario | AP | AP_lift | Precision_pct | Recall_pct | Lỗi |
| --- | --- | --- | --- | --- | --- | --- |
| random | full_focus | 0.058913 | 10.139 | 11.069 | 19.055 | 262 |
| random | without_S32 | 0.029614 | 5.097 | 3.549 | 6.109 | 84 |
| random | S32_only | 0.031518 | 5.424 | 8.281 | 14.255 | 196 |
| random | missing_only | 0.016429 | 2.827 | 5.661 | 9.745 | 134 |
| random | missing_without_S32 | 0.007432 | 1.279 | 1.225 | 2.109 | 29 |
| random | without_Date | 0.057806 | 9.948 | 10.984 | 18.909 | 260 |
| random | Id_only | 0.005615 | 0.966 | 0.549 | 0.945 | 13 |
| random | first_Date_only | 0.010249 | 1.764 | 1.521 | 2.618 | 36 |
| temporal | full_focus | 0.015400 | 3.780 | 3.422 | 8.402 | 81 |
| temporal | without_S32 | 0.004064 | 0.998 | 0.380 | 0.934 | 9 |
| temporal | S32_only | 0.014524 | 3.565 | 3.464 | 8.506 | 82 |
| temporal | missing_only | 0.007082 | 1.738 | 2.915 | 7.158 | 69 |
| temporal | missing_without_S32 | 0.004095 | 1.005 | 0.507 | 1.245 | 12 |
| temporal | without_Date | 0.012603 | 3.094 | 3.380 | 8.299 | 80 |
| temporal | Id_only | 0.004147 | 1.018 | 0.380 | 0.934 | 9 |
| temporal | first_Date_only | 0.004074 | 1.000 | 0.591 | 1.452 | 14 |
| temporal_purged | full_focus | 0.014718 | 3.613 | 3.338 | 8.195 | 79 |
| temporal_purged | without_S32 | 0.004062 | 0.997 | 0.380 | 0.934 | 9 |
| temporal_purged | S32_only | 0.016212 | 3.980 | 3.549 | 8.714 | 84 |
| temporal_purged | missing_only | 0.007082 | 1.738 | 2.915 | 7.158 | 69 |
| temporal_purged | missing_without_S32 | 0.004095 | 1.005 | 0.507 | 1.245 | 12 |
| temporal_purged | without_Date | 0.012000 | 2.946 | 3.295 | 8.091 | 78 |
| temporal_purged | Id_only | 0.004055 | 0.995 | 0.465 | 1.141 | 11 |
| temporal_purged | first_Date_only | 0.004074 | 1.000 | 0.591 | 1.452 | 14 |

Random Split và Temporal Split khác cohort và prevalence; AP Lift giúp tham chiếu prevalence nhưng không chứng minh leakage. So sánh S32/full/no-S32 trên cùng Late cohort là ablation mô tả, không chứng minh nguyên nhân. Purging dùng last recorded Date làm proxy; thời điểm biết Response vẫn chưa xác minh.

## 5. Feature decision queue (KHÔNG phải danh sách tự động giữ/xóa)
- Tổng dòng danh sách: 4,275 (raw, derived focus và control).
- Quan hệ cặp cần rà soát: 236. Cùng mask không đồng nghĩa trùng giá trị.

| Nhóm | Hành_động | Số_lượng |
| --- | --- | --- |
| CONTROL | DO_NOT_USE_FOR_EARLY_PREDICTION | 1 |
| CONTROL | EXCLUDE_FROM_EARLY_PREDICTION | 2 |
| CONTROL | FIT_WITHIN_TRAIN_FOLDS_ONLY | 1 |
| CONTROL | JOIN_ONLY_BY_DEFAULT | 1 |
| CONTROL | LABEL_ONLY_NEVER_INPUT | 1 |
| CONTROL | SPLIT_AND_AS_OF_ANCHOR; VERIFY_AVAILABILITY | 1 |
| DERIVED_FOCUS | VERIFY_AS_OF_AVAILABLE_BEFORE_USE | 4 |
| RAW | CANDIDATE_KEEP; FIT_FOLD_VALIDATION_REQUIRED | 700 |
| RAW | DERIVE_AS_OF_DATE_FEATURES; REVIEW_RAW_TIME | 1155 |
| RAW | QUARANTINE_UNTIL_PREDICTION_HORIZON_VERIFIED | 5 |
| RAW | RECHECK_EMPTY_ON_FIT; NO_VALUE_SIGNAL_IN_FULL_TRAIN | 163 |
| RAW | REVERIFY_DUPLICATE_ON_FIT_FOLD | 53 |
| RAW | REVIEW_VALUE_CONSTANT; PRESERVE_MISSING_MASK | 1547 |
| RAW | SPARSE_REVIEW; PRESERVE_PRESENCE_IF_AVAILABLE | 641 |

Đề xuất giữ S32 trong nhóm thử nghiệm ngoại tuyến và tạo biến thể không S32; chưa cho phép sử dụng trong dự đoán thực khi chưa xác minh thời điểm có thông tin. Id là khóa ghép, Response là nhãn. Thống kê Test chỉ mô tả drift/unknown, không dùng chọn cột.

## 6. Kế hoạch Data Preparation & Feature Engineering
| Bước | Tác_vụ | Thực_hiện | Nghiệm_thu |
| --- | --- | --- | --- |
| 1 | Freeze prediction definition | Define scoring point and label-available event. Candidate offline final inspection; no assumed F3854 semantics. | Process metadata or explicit documented limitation |
| 2 | Split before transformations | Order by earliest Date. Reserve late validation and later untouched final labeled holdout if possible; purge fit rows whose last recorded Date reaches boundary; check actual label arrival separately. | Id-disjoint split manifest; label availability check |
| 3 | Handle missing dates | Keep undated products in separate review cohort. Do not silently label as normal or delete from source. | Report undated row/defect counts |
| 4 | Missing handling | Distinguish zero and NaN; preserve fit-available missing masks; use tree-native missing support or fold-fitted imputation; no global mean fill. | Missing masks before imputation; fold-only statistics |
| 5 | Numeric preprocessing | Check empty/constant/low support within fit fold; do not auto-drop sparse informative features. Reverify exact duplicates per fit fold. Use robust scaling only for models that need it. | Audit before/after feature counts and duplicate decisions |
| 6 | Categorical encoding | Separate missing and unknown; code nominal categories; fit rare grouping/vocab on fit fold only. No arbitrary ordinal assumptions or label self-inclusion. | Unknown-rate audit; fold-safe encoder |
| 7 | Target encoding (optional) | For chronological evaluation use expanding/purged earlier-fold labels, smoothing, global-prior fallback. Never fit on validation/test; avoid unique Id encoding. | Unit test for own-label and future-label exclusion |
| 8 | Date and flow engineering | Create as-of event counts, presence, elapsed times, supported station gaps, route prefixes. No full-route summaries at earlier horizons; simultaneous timestamps treated as tied groups. | Synthetic as-of tests; process availability metadata |
| 9 | S32 ablation and quarantine | Compare all-feature vs no-S32 and S32-only. Do not automatically retain/drop F3854/F3851/F3850/D3852 until prediction-time availability is reviewed. | Same validation rows and same budget in ablation |
| 10 | Class imbalance | Measure fold prevalence; compare class weights and unweighted baseline; resampling only inside fit fold (if used). Do not balance validation/test. | Natural validation prevalence preserved |
| 11 | Evaluation protocol | Use AP, AP lift, precision/recall/F1 at fixed inspection budget, number of true defects captured; report uncertainty and time-window stability. | Threshold/budget chosen before final evaluation |
| 12 | Reproducibility and memory | Record source fingerprints, split IDs, fit-only transformations and seeds. CSV/NPZ or available safe storage; chunk reads. | Deterministic tests, no full raw CSV load required for review |

## 7. Trạng thái minh chứng
| Bước | Nội_dung | Trạng_thái | Thiếu |
| --- | --- | --- | --- |
| 1 | Dataset Overview | EVIDENCE_PRESENT |  |
| 2 | Missing Analysis | EVIDENCE_PRESENT |  |
| 3 | Line Analysis | EVIDENCE_PRESENT |  |
| 4 | Station Analysis | EVIDENCE_PRESENT |  |
| 5 | Production Flow Analysis | EVIDENCE_PRESENT |  |
| 6 | Numeric Analysis | EVIDENCE_PRESENT |  |
| 7 | Categorical Analysis | EVIDENCE_PRESENT |  |
| 8 | Date Analysis | EVIDENCE_PRESENT |  |
| 9 | Cross-Modality Analysis | EVIDENCE_PRESENT |  |
| 10 | Data Leakage Analysis | EVIDENCE_PRESENT |  |

## 8. Kết luận và giới hạn
Có thể chuyển sang xây dựng pipeline tiền xử lý thử nghiệm sau khi báo cáo minh chứng đầy đủ. Chưa có tuyên bố production-ready: prediction horizon, label availability, chronology-aware transforms và tập đánh giá độc lập vẫn phải được chốt. Không sử dụng trực tiếp tập Late đã được xem nhiều lần làm final test độc lập; cần giữ mốc đánh giá mới hoặc báo rõ giới hạn.

Chi tiết nguồn, SHA-256, trạng thái và các bảng quyết định nằm trong các CSV cùng thư mục.
