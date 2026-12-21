"""Compile Experiment 4 report-ready metrics, figures and notes from saved logs/preds."""
import os, re, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = r"C:\Users\10649\Desktop\期末\数据分析\实验4\学生包"
sys.stdout.reconfigure(encoding="utf-8")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

Y = np.load(os.path.join(DATA, "train_y.npy")).astype(np.float64)
X = np.load(os.path.join(DATA, "train_x.npy")).astype(np.float32)
N = len(Y)
perm = np.random.RandomState(42).permutation(N)
tr_idx, va_idx = perm[:11000], perm[11000:]
Yva = Y[va_idx]

def load_pred(name):
    return np.load(os.path.join(OUT, name)).astype(np.float64)

P = {
    "tcn_v1": load_pred("pred_tcn_e30.npy"),
    "gru_v1": load_pred("pred_gru_h160_e45.npy"),
    "tcn_v2": load_pred("pred_tcn_v2_e30.npy"),
    "gru_v2": load_pred("pred_gru_v2_h160_e45.npy"),
    "mlp": load_pred("pred_mlp512.npy"),
}
P["blend2"] = 0.5 * P["gru_v1"] + 0.5 * P["tcn_v1"]
P["blend3"] = 0.40 * P["tcn_v2"] + 0.45 * P["gru_v1"] + 0.15 * P["tcn_v1"]
P["blend4"] = 0.30 * P["tcn_v2"] + 0.40 * P["gru_v2"] + 0.20 * P["gru_v1"] + 0.10 * P["tcn_v1"]

def mae(a, b):
    return float(np.abs(a - b).mean())

def day_mae(pred):
    e = np.abs(pred - Yva)
    return [float(e[:, 0:24].mean()), float(e[:, 24:48].mean()), float(e[:, 48:72].mean()), float(e[:, 72:96].mean())]

Ytr_per_step_mean = Y[tr_idx].mean(axis=0)
v0 = float(np.abs(Yva - Ytr_per_step_mean).mean())

models = {}
for k, p in P.items():
    models[k] = {"val_mae": round(mae(p, Yva), 4), "day_mae": [round(x, 4) for x in day_mae(p)]}
print(json.dumps(models, indent=2, ensure_ascii=False))

# ---------------- parse training logs ----------------
def parse_log(fn):
    eps, tl, vm = [], [], []
    for line in open(os.path.join(OUT, fn), encoding="utf-8"):
        m = re.search(r"ep\s+(\d+)/\d+ train_loss=([-\d.]+)", line)
        if not m:
            continue
        eps.append(int(m.group(1))); tl.append(float(m.group(2)))
        mv = re.search(r"val_MAE=([\d.]+)", line)
        vm.append(float(mv.group(1)) if mv else np.nan)
    return np.array(eps), np.array(tl), np.array(vm)

logs = {
    "mlp": "mlp512_e60.log",
    "tcn_v1": "tcn_e30.log",
    "gru_v1": "gru_h160_e45.log",
    "tcn_v2": "tcn_v2_e30.log",
    "gru_v2": "gru_v2_h160_e45.log",
}
hist = {k: parse_log(v) for k, v in logs.items()}
for k, (e, tl, vm) in hist.items():
    ok = np.where(~np.isnan(vm))[0]
    print(k, "epochs", len(e), "best val", float(np.nanmin(vm)), "at epoch", int(e[np.nanargmin(vm)]))

# ---------------- figures ----------------
# 1) training curves (val MAE vs epoch)
plt.figure(figsize=(8.6, 4.6))
for k, (e, tl, vm) in hist.items():
    if k == "mlp":
        continue
    ok = ~np.isnan(vm)
    plt.plot(e[ok], vm[ok], marker="o", markersize=3, linewidth=1.6, label=k)
plt.xlabel("训练轮次 (epoch)"); plt.ylabel("验证集 MAE (°C)"); plt.title("各神经网络模型验证集 MAE 随训练轮次变化")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_exp4_training_curves.png"), dpi=150); plt.close()

# 2) per-horizon MAE
plt.figure(figsize=(8.6, 4.4))
for k in ["tcn_v1", "tcn_v2", "gru_v2", "blend4"]:
    err = np.abs(P[k] - Yva).mean(axis=0)
    plt.plot(np.arange(1, 97), err, linewidth=1.6, label=f"{k} (MAE {err.mean():.4f})")
plt.xlabel("预测步长 j（未来第 j 小时）"); plt.ylabel("验证集 MAE (°C)")
plt.title("验证集 MAE 随预测步长的变化"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_exp4_mae_by_horizon.png"), dpi=150); plt.close()

# 3) version comparison (log scale bar)
version_names = [
    ("v0 均值基线", v0), ("v1 岭回归(展平)", 3.1147),
    ("v2 逐小时岭回归+特征", 1.9395), ("v3 非线性递推(尝试)", 2.1077),
    ("v4 MLP", models["mlp"]["val_mae"]), ("v5 TCN v1", models["tcn_v1"]["val_mae"]),
    ("v6 GRU v1", models["gru_v1"]["val_mae"]), ("v7 TCN v2", models["tcn_v2"]["val_mae"]),
    ("v8 GRU v2", models["gru_v2"]["val_mae"]), ("v9 四模型集成", models["blend4"]["val_mae"]),
]
plt.figure(figsize=(9.2, 4.8))
xs = np.arange(len(version_names))
vals = [v for _, v in version_names]
colors = ["#9e9e9e", "#8d9db6", "#5b8db8", "#c9a227", "#5b8db8", "#2e7d5b", "#2e7d5b", "#1f5f99", "#1f5f99", "#b23a48"]
bars = plt.bar(xs, vals, color=colors)
plt.yscale("log")
plt.xticks(xs, [n for n, _ in version_names], rotation=28, ha="right", fontsize=8.5)
plt.ylabel("验证集 MAE (°C，对数坐标)")
plt.title("第四章各版本模型验证集 MAE 对比")
for b, v in zip(bars, vals):
    plt.text(b.get_x() + b.get_width() / 2, v * 1.07, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
plt.grid(axis="y", alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_exp4_version_comparison.png"), dpi=150); plt.close()

# 4) example trajectories
plt.figure(figsize=(9.2, 6.0))
pick = [0, 5, 11]
for i, idx in enumerate(pick):
    plt.subplot(3, 1, i + 1)
    plt.plot(np.arange(1, 97), Yva[idx], label="真实油温", linewidth=1.8)
    plt.plot(np.arange(1, 97), P["blend4"][idx], label="集成预测", linewidth=1.4, linestyle="--")
    plt.ylabel("油温 (°C)"); plt.legend(loc="upper right", fontsize=8); plt.grid(alpha=0.3)
    if i == 0:
        plt.title("验证集样本预测示例（真实值 vs 四模型集成预测）")
plt.xlabel("未来第 j 小时"); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_exp4_examples.png"), dpi=150); plt.close()

# 5) target distribution
plt.figure(figsize=(8.0, 3.8))
plt.hist(Y.ravel(), bins=80, color="#5b8db8", alpha=0.85)
plt.xlabel("油温 (°C)"); plt.ylabel("频数"); plt.title(f"训练集油温标签分布（合并 13673×96 个输出点，均值 {Y.mean():.2f}，标准差 {Y.std():.2f}）")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_exp4_target_distribution.png"), dpi=150); plt.close()

# ---------------- metrics json / notes ----------------
metrics = {
    "task": "实验四 变压器油温预测（长时依赖仿真版）",
    "data": {
        "train_x_shape": list(X.shape), "train_y_shape": list(Y.shape), "test_x_shape": [3389, 168, 6],
        "val_size": 2673, "train_size": 11000, "split_seed": 42,
        "y_min": round(float(Y.min()), 3), "y_max": round(float(Y.max()), 3),
        "y_mean": round(float(Y.mean()), 3), "y_std": round(float(Y.std()), 3),
        "sample_submission_rows": 3389,
    },
    "metric": "MAE(°C)，对 3389×96 个位置等权平均（验证集为 2673×96）",
    "versions_val_mae": [
        {"version": "v0", "name": "逐小时训练集均值基线", "val_mae": round(v0, 4), "note": "不利用输入"},
        {"version": "v1", "name": "岭回归（展平 168×6 → 96）", "val_mae": 3.1147, "note": "alpha=1，线性模型"},
        {"version": "v2", "name": "逐小时岭回归 + 特征工程", "val_mae": 1.9395, "note": "对齐计划行 + 当前状态行 + 历史均值 + 有效模式"},
        {"version": "v3", "name": "物理递推模型（尝试）", "val_mae": 2.1077, "note": "非线性基函数 T_t=a*T_{t-1}+g(u_t,m_t)，从历史滚动估计初值；单步 MAE 0.445 但滚动 96 步误差累积，未超过 v2"},
        {"version": "v4", "name": "MLP（展平输入）", "val_mae": models["mlp"]["val_mae"], "note": "60 轮，隐层 512"},
        {"version": "v5", "name": "TCN v1（因果扩张卷积）", "val_mae": models["tcn_v1"]["val_mae"], "note": "通道 64，膨胀 1,2,4,8,16,32，30 轮"},
        {"version": "v6", "name": "GRU v1", "val_mae": models["gru_v1"]["val_mae"], "note": "hidden 160，45 轮"},
        {"version": "v7", "name": "TCN v2（+EWMA 多尺度特征）", "val_mae": models["tcn_v2"]["val_mae"], "note": "输入通道 11→33，30 轮"},
        {"version": "v8", "name": "GRU v2（+EWMA 多尺度特征）", "val_mae": models["gru_v2"]["val_mae"], "note": "hidden 160，45 轮"},
        {"version": "v9", "name": "四模型加权集成", "val_mae": models["blend4"]["val_mae"], "note": "权重 0.30 TCN v2 + 0.40 GRU v2 + 0.20 GRU v1 + 0.10 TCN v1"},
    ],
    "model_details": models,
    "submission_history": [
        {"attempt": 1, "file": "submission_blend_gru_tcn_noheader.csv", "models": "TCN v1 0.5 + GRU v1 0.5", "val_mae": 0.6568, "test_mae": 0.6512,
         "test_day_mae": [0.6518, 0.6466, 0.6531, 0.6533], "status": "accepted (第1次提交，已记入排行榜)"},
        {"attempt": "candidate", "file": "submission_blend4_noheader.csv", "models": "0.30 TCN v2 + 0.40 GRU v2 + 0.20 GRU v1 + 0.10 TCN v1", "val_mae": models["blend4"]["val_mae"], "test_mae": None, "status": "未提交（剩余2次机会）"},
    ],
    "training_histories": {k: {"epochs": len(e), "best_val_mae": round(float(np.nanmin(vm)), 4), "best_epoch": int(e[np.nanargmin(vm)]), "final_train_loss": round(float(tl[-1]), 4)} for k, (e, tl, vm) in hist.items()},
    "environment": {
        "python": "3.14.4", "numpy": "2.5.4", "pandas": "3.0.6", "matplotlib": "3.11.2", "scikit-learn": "1.9.1",
        "torch": "2.15.0+cpu", "torchvision": "0.29.2+cpu", "os": "Windows 10, Intel i7-9750H (6核12线程), 16GB RAM, 无 CUDA",
    },
    "seeds": {"split_seed": 42, "model_seed": 42},
    "figures": ["fig_exp4_training_curves.png", "fig_exp4_mae_by_horizon.png", "fig_exp4_version_comparison.png", "fig_exp4_examples.png", "fig_exp4_target_distribution.png"],
}
with open(os.path.join(OUT, "metrics_exp4.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print("saved metrics_exp4.json")

notes = f"""# 实验四 报告用要点（自动汇总）
- 数据：train_x (13673,168,6), train_y (13673,96), test_x (3389,168,6)；y 范围 {Y.min():.2f}~{Y.max():.2f}°C，均值 {Y.mean():.2f}，标准差 {Y.std():.2f}；无缺失/无穷；v5 首行∈{{-1,+1}}，其余行为 -1/0/+1（0=沿用），有效模式需前向填充；v1~v4、v6 近似标准化（均值≈0、std≈1）。
- 对齐：第 72+j 行计划在未来第 j 小时生效 → 输出 y_step_j 对应输入行 72+j（0 基下标 72+j-1）；第 1~72 行已生效。
- 验证集：固定随机种子 42，从 13673 条中留出最后 2673 条（11000 训练）。
- 版本与验证 MAE：v0 均值基线 {v0:.4f}；v1 岭回归 {3.1147:.4f}；v2 逐小时岭回归+特征 {1.9395:.4f}；v3 非线性物理递推（未超过 v2 的尝试） {2.1077:.4f}；v4 MLP {models['mlp']['val_mae']:.4f}；v5 TCN v1 {models['tcn_v1']['val_mae']:.4f}；v6 GRU v1 {models['gru_v1']['val_mae']:.4f}；v7 TCN v2(+EWMA) {models['tcn_v2']['val_mae']:.4f}；v8 GRU v2(+EWMA) {models['gru_v2']['val_mae']:.4f}；v9 四模型集成 {models['blend4']['val_mae']:.4f}。
- 分天误差（验证，四模型集成）：{models['blend4']['day_mae']}；已提交版本（TCN v1+GRU v1）平台分天误差：0.6518/0.6466/0.6531/0.6533，测试 MAE 0.6512。
- 提交：第 1 次已提交无表头版 `submission_blend_gru_tcn_noheader.csv`（测试 MAE 0.6512，平台要求无表头，带表头会报 numeric 类型错误）；候选改进版 `submission_blend4_noheader.csv`（验证 0.6451，未提交，剩余 2 次机会）。
- 随机种子：数据划分 42，模型初始化 42；环境：Python 3.14.4 / numpy 2.5.4 / pandas 3.0.6 / matplotlib 3.11.2 / scikit-learn 1.9.1 / torch 2.15.0+cpu / Windows 10, i7-9750H, 16GB, 无 CUDA。
- 图表文件：fig_exp4_training_curves.png、fig_exp4_mae_by_horizon.png、fig_exp4_version_comparison.png、fig_exp4_examples.png、fig_exp4_target_distribution.png。
- 关键实现说明：
  * 特征：原始 6 列 + 有效模式（前向填充）+ 距上次切换的时长 + 模式×负荷 + 位置/是否未来 + 3 个衰减率(0.8,0.95,0.99)的因果 EWMA 及模式加权 EWMA（v2 特征共 33 通道）。
  * TCN：因果扩张卷积残差块，通道 64，dilation 1/2/4/8/16/32，卷积核 3，LayerNorm+GELU+Dropout，共享输出头取位置 72..167 → 96 个预测；MAE 损失，AdamW，余弦学习率。
  * GRU：输入 168 步，hidden 160，取 72..167 步隐状态经 LayerNorm+MLP 输出 96 值。
  * 集成：四模型按验证集权重 0.30/0.40/0.20/0.10 加权平均（误差相关系数 0.90~0.95，集成收益有限但稳定）。
  * 合规：预测样本 i 仅使用 test_x[i]；特征与标准化仅用训练集统计量；未使用测试集整体统计量、其他测试样本或外部数据。
"""
with open(os.path.join(OUT, "report_notes_exp4.md"), "w", encoding="utf-8") as f:
    f.write(notes)
print("saved report_notes_exp4.md")
