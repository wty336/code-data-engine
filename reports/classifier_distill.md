# Stage 1 无泄漏轻量质量分类器蒸馏报告

> 注：2,000 条已标注样本严格使用 5 折 OOF 预测分，仅未标注样本使用全量拟合模型预测分，杜绝 in-sample 泄漏。

- **labeled_count**: `2000`
- **unlabeled_count**: `16957`
- **backend**: `LightGBM+TFIDF_SVD`
- **spearman**: `0.4054`
- **expected_real_spearman_range**: `0.45~0.65 (discrete 0-5 teacher labels)`
- **mae**: `1.0504`
- **binary_f1**: `0.5023`
- **threshold_used**: `2.5`
- **kept_count**: `12281`
- **dropped_count**: `6676`
