# 数据分析方法 · 四次实验代码仓库

本仓库为《数据分析方法》课程四次课堂实验的统一代码与结果存档，对应期末报告《数据分析方法四次实验报告》第一至第四章。

## 仓库结构

```
├── 01_titanic_logistic_regression/
│   ├── outputs/
│   │   ├── figures/
│   │   │   ├── fig_confusion_matrix.png
│   │   │   ├── fig_l2_sweep.png
│   │   │   ├── fig_loss_curves.png
│   │   │   ├── fig_roc_threshold.png
│   │   │   └── fig_version_comparison.png
│   │   ├── submissions/
│   │   │   ├── submission_v1.txt
│   │   │   ├── submission_v3_bgd.txt
│   │   │   └── submission_v_final.txt
│   │   ├── metrics.json
│   │   └── train_clean_same_format.csv
│   ├── exp1_pipeline.py
│   └── README.md
├── 02_titanic_knn_ann/
│   ├── outputs/
│   │   ├── figures/
│   │   │   ├── fig_ann_lr_loss_curves.png
│   │   │   ├── fig_cleaning_summary.png
│   │   │   ├── fig_confusion_matrices.png
│   │   │   ├── fig_knn_k_compare.png
│   │   │   └── fig_knn_k_diagnostic.png
│   │   └── metrics.json
│   ├── exp2_pipeline.py
│   └── README.md
├── 03_longtail_image_classification/
│   ├── outputs/
│   │   ├── figures/
│   │   │   ├── fig_class_distribution.png
│   │   │   ├── fig_class_samples.png
│   │   │   ├── fig_confusion_matrix_best.png
│   │   │   ├── fig_confusion_matrix_v2.png
│   │   │   ├── fig_per_class_f1.png
│   │   │   ├── fig_posthoc_tta_logit_adjust.png
│   │   │   ├── fig_training_curves.png
│   │   │   └── fig_version_comparison.png
│   │   ├── submissions/
│   │   │   ├── submission_final_ensemble.csv
│   │   │   ├── submission_v1_logreg_baseline.csv
│   │   │   └── submission_v2_cnn_basic.csv
│   │   └── metrics.json
│   ├── exp3_train.py
│   └── README.md
├── 04_oil_temperature_forecasting/
│   ├── outputs/
│   │   ├── figures/
│   │   │   ├── fig_exp4_examples.png
│   │   │   ├── fig_exp4_mae_by_horizon.png
│   │   │   ├── fig_exp4_target_distribution.png
│   │   │   ├── fig_exp4_training_curves.png
│   │   │   └── fig_exp4_version_comparison.png
│   │   ├── metrics_exp4.json
│   │   ├── report_notes_exp4.md
│   │   ├── submission_blend4_noheader.csv
│   │   └── submission_blend_gru_tcn_noheader.csv
│   ├── eval_val.py
│   ├── exp4_report_metrics.py
│   ├── make_submission.py
│   ├── nn_exp.py
│   ├── plot_results.py
│   ├── README.md
│   └── validate_submission.py
└── requirements.txt
```

## 四次实验概览

| 目录 | 实验 | 方法 | 主要结果 |
|---|---|---|---|
| `01_titanic_logistic_regression` | 实验一 Titanic 数据处理与逻辑回归 | 手写 numpy 逻辑回归（BGD / SGD / mini-batch），污染清洗 + 32 维特征工程 | 5 折 CV 0.8157；教师测试真值准确率 **0.8386**（374/446） |
| `02_titanic_knn_ann` | 实验二 Titanic 的 KNN 与神经网络 | 9 维清洗特征 + KNN(k=3/5/7/11) + 手写 numpy 神经网络（9-16-8-1，四学习率） | KNN(k=7) test 0.8139；ANN(lr=0.01) test 0.8274（McNemar p=0.362 不显著，综合推荐 KNN） |
| `03_longtail_image_classification` | 实验三 长尾图像分类 | 小型 CNN（约 14.1 万参数）+ 类别加权 + 强增强 + TTA + 多 seed 加权集成 | 5 折 OOF Macro-F1 **0.4705**（5 折均值 0.4576±0.0460，OOF 准确率 57.94%；测试标签由教师保管，本地无 test 分数） |
| `04_oil_temperature_forecasting` | 实验四 油温时序序列预测 | 特征工程 + 因果扩张 TCN / GRU（含 EWMA 多尺度特征）+ 四模型加权集成 | 验证 MAE 0.6451 ℃；平台第 1 次提交（TCN v1+GRU v1）测试 MAE **0.6512 ℃** |

## 运行环境

- Windows 10，Intel i7-9750H（6 核 12 线程），16 GB 内存，无 CUDA
- Python 3.14.4，numpy 2.5.4，pandas 3.0.6，matplotlib 3.11.2，scikit-learn 1.9.1，scipy 1.18.1，torch 2.15.0+cpu，torchvision 0.29.2+cpu，Pillow 12.3.0
- `requirements.txt` 列出了主要依赖

## 数据说明

老师发放的原始数据与测试真值**不在本仓库内**（课程数据请从课程平台获取）。各实验脚本按以下相对路径读取数据（把对应数据文件夹放到仓库根目录或相应位置即可；也可修改脚本开头的路径常量）：

- 实验一/二：`titanic_student_train_polluted.csv`、`titanic_student_test_polluted.csv`、`titanic_teacher_test_ground_truth.csv`（实验二）
- 实验三：`student_package/`（train.csv、train/、test/、sample_submission.csv、classes.csv）
- 实验四：`学生包/`（train_x.npy、train_y.npy、test_x.npy、sample_submission.csv）

> 说明：为便于公开托管，脚本中的默认路径若指向本地作业目录，可按需改为仓库内相对路径；核心代码与结果均完整保留。

## 复现方式（概述）

```bash
# 实验一（约 72 秒）
python 01_titanic_logistic_regression/exp1_pipeline.py

# 实验二（约 91 秒）
python 02_titanic_knn_ann/exp2_pipeline.py

# 实验三（CPU；完整训练约 30 分钟，支持 --resume 复用缓存）
python 03_longtail_image_classification/exp3_train.py --resume --threads 4

# 实验四（见 04 目录 README 的完整命令）
python 04_oil_temperature_forecasting/exp4_report_metrics.py
```

各实验的随机种子、超参数、全部指标与图表详见各子目录 README.md 与 `outputs/`。

## 备注

- 所有结果均来自本人实际运行；随机种子、依赖版本与指标定义写在各实验 README 中。
- 实验四平台提交需使用**无表头** CSV（3389 行 × 97 列），带表头会被平台误当作数据行；详见 `04_oil_temperature_forecasting/README.md`。
