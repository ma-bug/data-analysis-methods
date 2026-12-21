# 实验四：根据调度计划预测变压器油温（长时依赖仿真版）

## 1. 任务与数据

- 数据位置（只读）：`../学生包/`
  - `train_x.npy` (13673, 168, 6)、`train_y.npy` (13673, 96)、`test_x.npy` (3389, 168, 6)
  - `sample_submission.csv`：3390 行（表头 + 编号 0～3388）× 97 列
- 输入 6 列：v1 负荷水平、v2 冷却强度、v3 负荷扰动、v4 环境温度预报、v5 运行模式指令（首行给初始模式 ±1，其后 0 表示沿用原模式）、v6 辅助热负荷。
- 对齐关系：第 72+j 行计划在未来第 j 小时生效，对应 `y_step_j`；第 1～72 行已生效。
- 评价指标：MAE（`1/(3389×96) × Σ|预测−真实|`）。
- 合规：预测样本 i 只能使用 `test_x[i]`；特征逐样本计算；标准化统计量只来自训练集；未使用其他测试样本、测试集整体统计量、外部数据或编号。

## 2. 方法概览

| 版本 | 方法 | 验证 MAE（℃） |
|---|---|---|
| v0 | 每步训练集均值基线 | 6.153 |
| v1 | 岭回归（展平 168×6 → 96，alpha=1） | 3.115 |
| v2 | 逐小时岭回归 + 特征（对齐计划行、当前状态行、历史均值、有效模式） | 1.940 |
| v3 | 物理递推模型（非线性转移方程 + 72 步历史滚动，尝试，未超过 v2） | 2.108 |
| v4 | MLP（1512→512→512→96，60 轮） | 1.298 |
| v5 | TCN v1（因果扩张卷积，11 通道，通道 64，膨胀 1..32，30 轮） | 0.6825 |
| v6 | GRU v1（11 通道，hidden 160，45 轮） | 0.6651 |
| v7 | TCN v2（33 通道：+ EWMA 多尺度特征，30 轮） | 0.6637 |
| v8 | GRU v2（33 通道：+ EWMA 多尺度特征，hidden 160，45 轮） | 0.6551 |
| v9 | 四模型加权集成（0.30 TCN v2 / 0.40 GRU v2 / 0.20 GRU v1 / 0.10 TCN v1） | **0.6451** |

- 固定划分：随机种子 42，13673 条中前 11000 条训练、后 2673 条验证；测试集 3389 条仅用于推理。
- 特征：原始 6 列 + 有效模式（前向填充）+ 距上次切换时长 + 模式×负荷 + 位置/是否未来；增强版再加 7 个信号在 α=0.8/0.95/0.99 下的因果 EWMA 及模式加权 EWMA（共 33 通道）。
- 训练：PyTorch 2.15.0+cpu，AdamW，余弦退火，L1 损失（标准化后的目标上），权重衰减 1e-4，梯度裁剪 5.0，种子 42；验证集 MAE 选最优轮次。

## 3. 提交结果

- 第 1 次提交（平台有效记录）：TCN v1 + GRU v1 等权集成，验证 MAE 0.6568，**平台测试 MAE 0.6512**，分天误差 0.6518 / 0.6466 / 0.6531 / 0.6533。
  - 平台上传文件：`../submission_blend_gru_tcn_noheader.csv`
  - 注意：按 README 保留表头时平台入库报 `invalid input syntax for type numeric: "y_step_1"`（平台把表头行当数据），因此最终提交使用 **无表头** CSV（3389 行，每行 `sample_id, 96 个预测值`）。
- 待提交候选：四模型集成，验证 MAE 0.6451，文件 `../submission_blend4_noheader.csv`（剩余 2 次提交机会）。

## 4. 文件清单

- 代码
  - `nn_exp.py`：特征构造与 MLP / TCN / GRU / GRU-EncDec 模型训练脚本
  - `make_submission.py`：加载检查点，生成并校验提交 CSV（支持多模型加权）
  - `validate_submission.py`：按 `sample_submission.csv` 校验提交文件格式
  - `eval_val.py`：验证预测评估与多模型加权集成
  - `exp4_report_metrics.py`：汇总报告用指标、版本对比与 5 张图
  - `plot_results.py`：绘制训练曲线 / 分步长 MAE 图
  - `eda1.py` ~ `eda10.py`：数据探索脚本（扰动/模式/转移方程/误差分析）
- 产出（`outputs/`）
  - `metrics_exp4.json`、`report_notes_exp4.md`：所有指标与报告要点
  - 训练日志：`mlp512_e60.log`、`tcn_e30.log`、`gru_h160_e45.log`、`tcn_v2_e30.log`、`gru_v2_h160_e45.log`
  - 检查点：`ckpt_*.pt`；验证预测：`pred_*.npy`
  - 图表：`fig_exp4_target_distribution.png`、`fig_exp4_version_comparison.png`、`fig_exp4_training_curves.png`、`fig_exp4_mae_by_horizon.png`、`fig_exp4_examples.png`

## 5. 复现示例

```bash
# 训练四个深度模型（GPU 非必需，CPU 即可）
python nn_exp.py --model tcn --feats v1 --channels 64 --epochs 30 --batch 512 --lr 3e-3 --cosine --threads 12 --tag tcn_e30 --out outputs/tcn_e30.log --save-pred outputs/pred_tcn_e30.npy
python nn_exp.py --model gru --feats v1 --hidden 160 --layers 1 --epochs 45 --batch 256 --lr 2e-3 --cosine --threads 12 --tag gru_h160_e45 --out outputs/gru_h160_e45.log --save-pred outputs/pred_gru_h160_e45.npy
python nn_exp.py --model tcn --feats v2 --channels 64 --epochs 30 --batch 256 --lr 2e-3 --cosine --threads 12 --tag tcn_v2_e30 --out outputs/tcn_v2_e30.log --save-pred outputs/pred_tcn_v2_e30.npy
python nn_exp.py --model gru --feats v2 --hidden 160 --layers 1 --epochs 45 --batch 256 --lr 2e-3 --cosine --threads 12 --tag gru_v2_h160_e45 --out outputs/gru_v2_h160_e45.log --save-pred outputs/pred_gru_v2_h160_e45.npy

# 评估 / 汇总报告指标与图
python eval_val.py outputs/pred_tcn_v2_e30.npy outputs/pred_gru_v2_h160_e45.npy outputs/pred_gru_h160_e45.npy outputs/pred_tcn_e30.npy
python exp4_report_metrics.py

# 生成四模型集成提交文件（先带表头输出，再转无表头）
python make_submission.py --ckpts outputs/ckpt_tcn_tcn_v2_e30.pt outputs/ckpt_gru_gru_v2_h160_e45.pt outputs/ckpt_gru_gru_h160_e45.pt outputs/ckpt_tcn_tcn_e30.pt --weights 0.30 0.40 0.20 0.10 --out ../submission_blend4_headed.csv
python validate_submission.py ../submission_blend4_headed.csv
```

## 6. 环境与随机种子

- Windows 10；Python 3.14.4；numpy 2.5.4；pandas 3.0.6；matplotlib 3.11.2；scikit-learn 1.9.1；torch 2.15.0+cpu；torchvision 0.29.2+cpu；Pillow 12.3.0；scipy 1.18.1
- CPU：Intel i7-9750H（6 核 12 线程），16 GB 内存，无 CUDA
- 种子：数据划分 42、模型初始化 42
