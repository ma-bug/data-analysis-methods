# -*- coding: utf-8 -*-
"""
实验二：Titanic 数据的 KNN 与手写神经网络（numpy）
====================================================================
一键复现：
    python exp2_pipeline.py

功能：
  1. 读取原始污染数据，逐列清洗 / 去重 / 填充 / 特征工程（统计量只用训练集拟合）；
  2. 在 test（446 条）上对 k=3/5/7/11 的 KNN 统计准确率与预测耗时；
  3. 用纯 numpy 手写前向传播、反向传播和 mini-batch SGD，比较
     lr = 0.1 / 0.01 / 0.001 / 0.0001 四组训练集 loss 曲线与 test 准确率；
  4. 输出清洗后数据、指标 JSON、CSV 与全部图表。

不调用 sklearn MLPClassifier / PyTorch / TensorFlow 等任何现成神经网络或自动求导。
随机种子、环境版本、运行结果均写入 outputs/metrics.json。
"""
from __future__ import annotations

# 限制线程数（后台可能还有别的 CPU 训练任务；须在 import numpy 之前设置）
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import sys
import json
import time
import math
import hashlib
import platform
import random
import warnings
from pathlib import Path
from importlib import metadata as importlib_metadata

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# 路径与全局设置
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../实验2/solution
EXP_DIR = BASE_DIR.parent                           # .../实验2
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = EXP_DIR / "titanic_student_train_polluted.csv"
TEST_PATH = EXP_DIR / "titanic_student_test_polluted.csv"
GT_PATH = EXP_DIR / "titanic_teacher_test_ground_truth.csv"

SEED = 42
ORDER_SEED = 2024
K_LIST = [3, 5, 7, 11]
K_DIAG_LIST = [1, 3, 5, 7, 11, 15, 21, 31, 51]
LR_LIST = [0.1, 0.01, 0.001, 0.0001]
ANN_HIDDEN = [16, 8]
ANN_ACTIVATION = "relu"
ANN_BATCH_SIZE = 8
ANN_EPOCHS = 300
KNN_REPEATS = 50
KNN_WARMUP = 5
CV_SPLITS = 5
CV_REPEATS = 10
ANN_PRED_REPEATS = 50
ANN_PRED_WARMUP = 5

np.random.seed(SEED)
random.seed(SEED)

# 图表配色（dataviz 参考调色板；浅色背景）
C_BLUE = "#257de0"
C_ORANGE = "#f47230"
C_AQUA = "#00b894"
C_YELLOW = "#f2a600"
C_VIOLET = "#6a4ce2"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10
plt.rcParams["axes.edgecolor"] = AXIS
plt.rcParams["axes.labelcolor"] = INK2
plt.rcParams["xtick.color"] = INK2
plt.rcParams["ytick.color"] = INK2
plt.rcParams["text.color"] = INK
plt.rcParams["figure.facecolor"] = SURFACE
plt.rcParams["axes.facecolor"] = SURFACE
plt.rcParams["savefig.facecolor"] = SURFACE


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version_of(pkg: str) -> str:
    try:
        return importlib_metadata.version(pkg)
    except Exception:
        return "not installed"


def to_builtin(obj):
    """递归转换为 JSON 可序列化的 Python 原生类型。"""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if obj is pd.NA:
        return None
    return obj


def json_dump(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(data), f, ensure_ascii=False, indent=2)


def fmt_lr(lr: float) -> str:
    return f"{lr:g}"


def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的 Sigmoid，逐元素计算。"""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# ---------------------------------------------------------------------------
# 1. 清洗前统计
# ---------------------------------------------------------------------------
STRING_NA_TOKENS = {"", "nan", "na", "null", "none"}


def raw_missing_mask(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.isna()
    t = s.astype("string").str.strip().str.lower()
    return s.isna() | t.isin(STRING_NA_TOKENS)


def raw_missing_count(s: pd.Series) -> int:
    return int(raw_missing_mask(s).sum())


def raw_unique_count(s: pd.Series) -> int:
    mask = ~raw_missing_mask(s)
    return int(s[mask].nunique())


def duplicate_stats(df: pd.DataFrame, subset=None) -> dict:
    """返回重复组数、多余行数、唯一行数。"""
    cols = list(df.columns) if subset is None else list(subset)
    g = df.groupby(cols, dropna=False).size()
    groups = int((g > 1).sum())
    extra = int((g[g > 1] - 1).sum())
    return {"groups": groups, "extra_rows": extra, "unique_rows": int(len(df) - extra),
            "rows": int(len(df))}


def raw_column_stats(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "missing_by_col": {c: raw_missing_count(df[c]) for c in df.columns},
        "unique_by_col": {c: raw_unique_count(df[c]) for c in df.columns},
    }


# ---------------------------------------------------------------------------
# 2. 原始值归一化 / 异常值转缺失 / 去重
# ---------------------------------------------------------------------------
PCLASS_MAP = {"1": 1, "2": 2, "3": 3, "first": 1, "second": 2, "third": 3}
SEX_MAP = {"male": "male", "m": "male", "man": "male",
           "female": "female", "f": "female", "woman": "female"}
EMBARKED_MAP = {"s": "S", "southampton": "S", "c": "C", "cherbourg": "C",
                "q": "Q", "queenstown": "Q"}


def normalize_raw(df: pd.DataFrame) -> pd.DataFrame:
    """把类别写法归一、明显异常值转缺失，派生 HasCabin/Deck；不填充。

    注意：所有计数/填充统计量稍后都只在训练集上拟合。
    """
    d = df.copy()
    if "row_id" not in d.columns:
        d.insert(0, "row_id", np.arange(len(d), dtype=int))

    # Pclass：First/Third → 1/3；0、4 等非法值 → 缺失
    p_low = d["Pclass"].astype("string").str.strip().str.lower()
    d["Pclass"] = p_low.map(PCLASS_MAP).astype("Float64")

    # Sex：去除空格、统一小写，male/m/man、female/f/woman 合并
    s_low = d["Sex"].astype("string").str.strip().str.lower()
    d["Sex"] = s_low.map(SEX_MAP)

    # Age：合理范围 (0, 100]；-5、150、999 等 → 缺失；保留 0.42/0.75 等婴儿年龄
    age = pd.to_numeric(d["Age"], errors="coerce")
    age_valid = age.notna() & (age > 0) & (age <= 100)
    d["Age_valid"] = age_valid.astype(int)     # 1=原始年龄有效，0=缺失/异常（仅用于可选出特征）
    d["Age"] = age.where(age_valid, np.nan)

    # SibSp：合理范围 [0, 8]；20、99、-1 → 缺失
    sib = pd.to_numeric(d["SibSp"], errors="coerce")
    d["SibSp"] = sib.where(sib.between(0, 8), np.nan)

    # Parch：合理范围 [0, 6]；20、99、-1 → 缺失
    par = pd.to_numeric(d["Parch"], errors="coerce")
    d["Parch"] = par.where(par.between(0, 6), np.nan)

    # Fare：合理范围 (0, 600]；<=0 或 9999 → 缺失；512.3292 作为合法高价保留
    fare = pd.to_numeric(d["Fare"], errors="coerce")
    fare_valid = fare.notna() & (fare > 0) & (fare <= 600)
    d["Fare"] = fare.where(fare_valid, np.nan)

    # Embarked：大小写/空格/全称归一；X 等非法值 → 缺失；空白本来就是缺失
    e_low = d["Embarked"].astype("string").str.strip().str.lower()
    d["Embarked"] = e_low.map(EMBARKED_MAP)

    # Cabin：保留规范化字符串用于去重/派生 Deck；A–G 开头才算有效舱位
    cab_raw = d["Cabin"]
    cab_norm = cab_raw.where(cab_raw.notna(), pd.NA).astype("string").str.strip().str.upper()
    cab_norm = cab_norm.replace({"": pd.NA, "NAN": pd.NA, "NA": pd.NA})
    valid_cab = (cab_norm.notna() & cab_norm.str.match(r"^[A-G]")).fillna(False).astype(bool)
    d["Cabin_norm"] = cab_norm
    d["HasCabin"] = valid_cab.astype(int)
    d["Deck"] = np.where(valid_cab.to_numpy(), cab_norm.str[0].fillna("Unknown").to_numpy(), "Unknown")
    return d


def compute_rule_counts(tr_raw: pd.DataFrame, te_raw: pd.DataFrame) -> dict:
    """在归一化之前统计原始数据中发现的污染数量（供报告逐条说明）。"""
    out = {"normalization": {}, "anomaly_to_missing": {}, "cabin": {}, "raw_duplicates": {}}

    def count_cat(df, col, canonical, mapping):
        raw = df[col].astype("string")
        low = raw.str.strip().str.lower()
        mapped = low.map(mapping)
        return {
            "nonstandard_valid": int((raw.notna() & mapped.notna() & ~raw.isin(list(canonical))).sum()),
            "invalid_to_missing": int((raw.notna() & mapped.isna()).sum()),
            "raw_missing": int(df[col].isna().sum()),
        }

    for name, df in [("train", tr_raw), ("test", te_raw)]:
        out["normalization"].setdefault("Pclass", {})[name] = count_cat(
            df, "Pclass", {"1", "2", "3"}, PCLASS_MAP)
        out["normalization"].setdefault("Sex", {})[name] = count_cat(
            df, "Sex", {"male", "female"}, SEX_MAP)
        out["normalization"].setdefault("Embarked", {})[name] = count_cat(
            df, "Embarked", {"S", "C", "Q"}, EMBARKED_MAP)

        age = pd.to_numeric(df["Age"], errors="coerce")
        fare = pd.to_numeric(df["Fare"], errors="coerce")
        sib = pd.to_numeric(df["SibSp"], errors="coerce")
        par = pd.to_numeric(df["Parch"], errors="coerce")
        out["anomaly_to_missing"].setdefault("Age", {})[name] = {
            "invalid": int((age.notna() & ~((age > 0) & (age <= 100))).sum()),
            "raw_missing": int(age.isna().sum()),
            "invalid_values": sorted([float(x) for x in age[age.notna() & ~((age > 0) & (age <= 100))].unique()]),
        }
        out["anomaly_to_missing"].setdefault("SibSp", {})[name] = {
            "invalid": int((sib.notna() & ~sib.between(0, 8)).sum()),
            "invalid_values": sorted([int(x) for x in sib[sib.notna() & ~sib.between(0, 8)].unique()]),
        }
        out["anomaly_to_missing"].setdefault("Parch", {})[name] = {
            "invalid": int((par.notna() & ~par.between(0, 6)).sum()),
            "invalid_values": sorted([int(x) for x in par[par.notna() & ~par.between(0, 6)].unique()]),
        }
        out["anomaly_to_missing"].setdefault("Fare", {})[name] = {
            "invalid_le0": int((fare <= 0).sum()),
            "invalid_gt600": int((fare > 600).sum()),
            "invalid_total": int(((fare <= 0) | (fare > 600)).sum()),
            "keep_high_300_600": int(((fare > 300) & (fare <= 600)).sum()),
        }
        cab = df["Cabin"].astype("string").str.strip().str.upper()
        valid = (df["Cabin"].notna() & cab.str.match(r"^[A-G]")).fillna(False)
        invalid = df["Cabin"].notna() & ~valid
        out["cabin"][name] = {
            "raw_missing": int(df["Cabin"].isna().sum()),
            "nonmissing": int(df["Cabin"].notna().sum()),
            "valid_A_to_G": int(valid.sum()),
            "invalid_nonmissing": int(invalid.sum()),
            "invalid_values": sorted([str(x) for x in cab[invalid].unique()]),
        }
        out["raw_duplicates"][name] = duplicate_stats(df)

    return out


def build_cleaned_datasets(tr_raw: pd.DataFrame, te_raw: pd.DataFrame):
    """归一化 → 训练集去重 → 训练集拟合填充器 → 应用到 test → 派生列。"""
    tr_n = normalize_raw(tr_raw)
    te_n = normalize_raw(te_raw)
    key_cols = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin_norm", "Embarked"]
    te_key_cols = [c for c in key_cols if c != "Survived"]

    tr_dup_norm = duplicate_stats(tr_n, key_cols)
    te_dup_norm = duplicate_stats(te_n, te_key_cols)

    # 只在训练集删除“归一化后完全相同的整行”（含标签）；测试集全部保留以对齐 446 行真值
    tr_dedup = tr_n.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    # 注意：测试集不删除任何行
    te_keep = te_n.copy().reset_index(drop=True)

    imputer = fit_imputer(tr_dedup)
    tr_clean_full = apply_imputer(tr_dedup, imputer)
    te_clean_full = apply_imputer(te_keep, imputer)
    return tr_dedup, te_keep, tr_clean_full, te_clean_full, imputer, {
        "train_norm_duplicates": tr_dup_norm,
        "test_norm_duplicates": te_dup_norm,
    }


# ---------------------------------------------------------------------------
# 3. 缺失填充（只用训练集统计量）
# ---------------------------------------------------------------------------
def fit_imputer(tr: pd.DataFrame) -> dict:
    """在训练集（已归一化、已去重、未填充）上拟合所有填充统计量。"""
    pclass_mode = int(tr["Pclass"].mode(dropna=True).iloc[0])
    sex_mode = str(tr["Sex"].mode(dropna=True).iloc[0])
    # Age 按 (Pclass, Sex) 分组中位数；没有该组时退回训练集总体中位数
    age_ps = {}
    for (p, s), val in tr.groupby(["Pclass", "Sex"], dropna=True)["Age"].median().items():
        if pd.notna(val):
            age_ps[f"{int(p)}|{s}"] = float(val)
    age_global = float(tr["Age"].median())
    sib_med = float(tr["SibSp"].median())
    par_med = float(tr["Parch"].median())
    fare_p = {}
    for p, val in tr.groupby("Pclass", dropna=True)["Fare"].median().items():
        if pd.notna(val):
            fare_p[f"{int(p)}"] = float(val)
    fare_global = float(tr["Fare"].median())
    emb_mode = str(tr["Embarked"].mode(dropna=True).iloc[0])
    return {
        "pclass_mode": pclass_mode,
        "sex_mode": sex_mode,
        "age_by_pclass_sex": age_ps,
        "age_global": age_global,
        "sibsp_median": sib_med,
        "parch_median": par_med,
        "fare_by_pclass": fare_p,
        "fare_global": fare_global,
        "embarked_mode": emb_mode,
    }


def apply_imputer(df: pd.DataFrame, imp: dict) -> pd.DataFrame:
    d = df.copy()
    d["Pclass"] = d["Pclass"].fillna(imp["pclass_mode"]).astype(int)
    d["Sex"] = d["Sex"].fillna(imp["sex_mode"])
    ages = []
    for a, p, s in zip(d["Age"], d["Pclass"], d["Sex"]):
        if pd.notna(a):
            ages.append(float(a))
        else:
            ages.append(float(imp["age_by_pclass_sex"].get(f"{int(p)}|{s}", imp["age_global"])))
    d["Age"] = ages
    d["SibSp"] = d["SibSp"].fillna(imp["sibsp_median"]).astype(int)
    d["Parch"] = d["Parch"].fillna(imp["parch_median"]).astype(int)
    fares = []
    for x, p in zip(d["Fare"], d["Pclass"]):
        if pd.notna(x):
            fares.append(float(x))
        else:
            fares.append(float(imp["fare_by_pclass"].get(f"{int(p)}", imp["fare_global"])))
    d["Fare"] = fares
    d["Embarked"] = d["Embarked"].fillna(imp["embarked_mode"])
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    return d


CLEAN_COLS_TRAIN = ["row_id", "Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "HasCabin"]
CLEAN_COLS_TEST = ["row_id", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "HasCabin"]
FINAL_FEATURES = ["Pclass", "Sex_male", "Age", "SibSp", "Parch", "Fare_log", "Embarked_C", "Embarked_Q", "HasCabin"]


# ---------------------------------------------------------------------------
# 4. 特征矩阵（最终版 + 消融变体）
# ---------------------------------------------------------------------------
def featurize_variant(d: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """把清洗后的 dataframe 编码为模型输入（未标准化）。

    spec 字段：
      pclass_ord: True 用序数 Pclass；否则 one-hot (Pclass_2/Pclass_3, 基线 1)
      hascabin: 是否加入 HasCabin
      fare_log: True 用 log1p(Fare)，False 用原始 Fare
      deck: 是否加入 Deck_A...Deck_G one-hot
      add_familysize: 是否加入 FamilySize/IsAlone
      age_missing: 是否加入 Age_missing
      scale_binary: 仅用于控制外部标准化；本函数不执行标准化
    """
    parts = []
    if spec.get("pclass_ord", False):
        parts.append(pd.DataFrame({"Pclass": d["Pclass"].astype(float)}, index=d.index))
    else:
        for c in (2, 3):
            parts.append(pd.DataFrame({f"Pclass_{c}": (d["Pclass"] == c).astype(float)}, index=d.index))
    parts.append(pd.DataFrame({"Sex_male": (d["Sex"] == "male").astype(float)}, index=d.index))
    parts.append(pd.DataFrame({"Age": d["Age"].astype(float)}, index=d.index))
    if spec.get("age_missing", False):
        parts.append(pd.DataFrame({"Age_missing": (1 - d["Age_valid"]).astype(float)}, index=d.index))
    parts.append(pd.DataFrame({"SibSp": d["SibSp"].astype(float),
                               "Parch": d["Parch"].astype(float)}, index=d.index))
    if spec.get("add_familysize", False):
        parts.append(pd.DataFrame({"FamilySize": d["FamilySize"].astype(float),
                                   "IsAlone": d["IsAlone"].astype(float)}, index=d.index))
    if spec.get("fare_log", True):
        parts.append(pd.DataFrame({"Fare_log": np.log1p(d["Fare"].astype(float))}, index=d.index))
    else:
        parts.append(pd.DataFrame({"Fare": d["Fare"].astype(float)}, index=d.index))
    for c in ("C", "Q"):
        parts.append(pd.DataFrame({f"Embarked_{c}": (d["Embarked"] == c).astype(float)}, index=d.index))
    if spec.get("hascabin", False):
        parts.append(pd.DataFrame({"HasCabin": d["HasCabin"].astype(float)}, index=d.index))
    if spec.get("deck", False):
        for c in ("A", "B", "C", "D", "E", "F", "G"):
            parts.append(pd.DataFrame({f"Deck_{c}": (d["Deck"] == c).astype(float)}, index=d.index))
    return pd.concat(parts, axis=1)


FINAL_SPEC = {"pclass_ord": True, "hascabin": True, "fare_log": True}


def scale_columns_for_spec(columns, spec: dict):
    if spec.get("scale_binary", True):
        return list(columns)
    bin_cols = {"Sex_male", "Embarked_C", "Embarked_Q", "HasCabin"} | {f"Deck_{c}" for c in "ABCDEFG"}
    return [c for c in columns if c not in bin_cols]


def prepare_fold_matrices(tr_norm: pd.DataFrame, va_norm: pd.DataFrame, spec: dict):
    """严格在折内拟合填充与标准化，再返回模型矩阵。"""
    imp = fit_imputer(tr_norm)
    tr_i = apply_imputer(tr_norm, imp)
    va_i = apply_imputer(va_norm, imp)
    Xtr_df = featurize_variant(tr_i, spec)
    Xva_df = featurize_variant(va_i, spec)
    cols = scale_columns_for_spec(list(Xtr_df.columns), spec)
    scaler = StandardScaler().fit(Xtr_df[cols].to_numpy(dtype=float))
    Xtr = Xtr_df.to_numpy(dtype=float)
    Xva = Xva_df.to_numpy(dtype=float)
    idx = [Xtr_df.columns.get_loc(c) for c in cols]
    Xtr[:, idx] = scaler.transform(Xtr_df[cols].to_numpy(dtype=float))
    Xva[:, idx] = scaler.transform(Xva_df[cols].to_numpy(dtype=float))
    return Xtr, Xva, tr_i["Survived"].to_numpy(dtype=int), va_i["Survived"].to_numpy(dtype=int), imp


# ---------------------------------------------------------------------------
# 5. 手写 numpy 神经网络（仅用 numpy；显式前向/反向/参数更新）
# ---------------------------------------------------------------------------
class NumpyMLP:
    """输入 -> [ReLU/Sigmoid 隐层] -> 1 个 Sigmoid 输出；二元交叉熵。

    W[i], b[i] 为第 i 层参数；前向保存 Z/A 供反向传播使用。
    优化器为普通 mini-batch SGD（无 momentum、无 weight decay、无早停）。
    """

    def __init__(self, input_dim: int, hidden_sizes, activation: str = "relu",
                 seed: int = 42):
        self.input_dim = int(input_dim)
        self.hidden_sizes = [int(h) for h in hidden_sizes]
        self.activation = activation
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        sizes = [self.input_dim] + self.hidden_sizes + [1]
        self.W, self.b = [], []
        self.loss_before_training = None
        for i in range(len(sizes) - 1):
            fan_in, fan_out = sizes[i], sizes[i + 1]
            if i < len(sizes) - 2:
                # He 初始化（ReLU）或 Xavier 初始化（Sigmoid）
                std = np.sqrt(2.0 / fan_in) if activation == "relu" else np.sqrt(1.0 / fan_in)
            else:
                # 输出层 Sigmoid 使用 Xavier 尺度
                std = np.sqrt(1.0 / fan_in)
            self.W.append(self.rng.normal(0.0, std, size=(fan_in, fan_out)))
            self.b.append(np.zeros((1, fan_out), dtype=float))
        self.hist = []
        self.diverged = False

    def n_params(self) -> int:
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))

    def forward(self, X: np.ndarray, cache: bool = False):
        """前向传播：逐层线性变换 + 激活；输出层为 Sigmoid。"""
        a = X
        zs, activations = [], [X]
        n_layers = len(self.W)
        for i in range(n_layers - 1):
            z = a @ self.W[i] + self.b[i]
            if self.activation == "relu":
                a = np.maximum(0.0, z)
            elif self.activation == "sigmoid":
                a = sigmoid(z)
            else:
                raise ValueError("activation must be 'relu' or 'sigmoid'")
            zs.append(z)
            activations.append(a)
        z_out = a @ self.W[-1] + self.b[-1]     # 输出层 logit
        p = sigmoid(z_out)                       # 输出层 Sigmoid
        if cache:
            return p, (zs, activations, z_out)
        return p

    def bce_loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """训练集平均二元交叉熵损失（用输出的 Sigmoid 概率计算）。"""
        p, _ = self.forward(X, cache=True)
        eps = 1e-12
        p = np.clip(p, eps, 1.0 - eps)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    def backward(self, X: np.ndarray, y: np.ndarray, cache):
        """反向传播：链式法则，从输出层逐层回传到第一层。

        dL/dz_out = (p - y) / N （Sigmoid + BCE 的梯度合并结果）
        dW = a_prev^T dz ; db = sum(dz) ; da_prev = dz W^T
        ReLU: dz_prev = da_prev * 1[z_prev > 0]
        Sigmoid: dz_prev = da_prev * a_prev * (1 - a_prev)
        """
        zs, activations, z_out = cache
        N = X.shape[0]
        p = sigmoid(z_out)
        dz = (p - y) / N
        dW = [None] * len(self.W)
        db = [None] * len(self.b)

        # 输出层（线性 + Sigmoid 已合并到 (p - y)/N）
        dW[-1] = activations[-1].T @ dz
        db[-1] = np.sum(dz, axis=0, keepdims=True)
        da = dz @ self.W[-1].T

        # 隐藏层逆序回传
        for i in range(len(self.W) - 2, -1, -1):
            if self.activation == "relu":
                dz = da * (zs[i] > 0)
            else:
                sig = activations[i + 1]
                dz = da * sig * (1.0 - sig)
            dW[i] = activations[i].T @ dz
            db[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.W[i].T
        return dW, db

    def train_sgd(self, X: np.ndarray, y: np.ndarray, lr: float, epochs: int,
                  batch_size: int, order_seed: int = ORDER_SEED) -> list:
        """mini-batch SGD；每个 epoch 记录一次全训练集平均 BCE。

        四组学习率使用相同初始化（seed）、相同 batch 顺序（order_seed）、
        相同 batch_size / epochs；只有 lr 不同。
        """
        N = X.shape[0]
        self.hist = []
        self.diverged = False
        self.loss_before_training = self.bce_loss(X, y)
        order_rng = np.random.default_rng(int(order_seed))
        for ep in range(1, epochs + 1):
            perm = order_rng.permutation(N)
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = X[idx], y[idx]
                p, cache = self.forward(xb, cache=True)
                dW, db = self.backward(xb, yb, cache)
                # 参数更新：SGD
                for i in range(len(self.W)):
                    self.W[i] -= lr * dW[i]
                    self.b[i] -= lr * db[i]
            # 每个 epoch 结束后计算全训练集 loss（用于画曲线）
            loss = self.bce_loss(X, y)
            self.hist.append(float(loss) if np.isfinite(loss) else float("nan"))
            if (not np.isfinite(loss)) or loss > 1e8:
                self.diverged = True
                remaining = epochs - ep
                if remaining > 0:
                    self.hist.extend([float("nan")] * remaining)
                break
        return self.hist

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


def classification_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)
    acc = float(accuracy_score(y_true, y_pred))
    correct = int(np.sum(y_true == y_pred))
    errors = int(len(y_true) - correct)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "accuracy": acc,
        "correct": correct,
        "errors": errors,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "precision_survived": precision,
        "recall_survived": recall,
        "f1_survived": f1,
    }


# ---------------------------------------------------------------------------
# 6. KNN 工具与交叉验证
# ---------------------------------------------------------------------------
def make_knn(k: int) -> KNeighborsClassifier:
    """除 k 之外所有参数保持一致。"""
    return KNeighborsClassifier(
        n_neighbors=int(k), metric="euclidean", weights="uniform",
        algorithm="brute", n_jobs=1,
    )


def knn_fit_time(X, y, k=7, repeats=20) -> float:
    """KNN 拟合耗时中位数（fit 只是存储训练样本；重复 20 次）。"""
    make_knn(k).fit(X, y)  # warmup
    ts = []
    for _ in range(repeats):
        clf = make_knn(k)
        t0 = time.perf_counter()
        clf.fit(X, y)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def knn_pred_time_interleaved(classifiers: dict, X, repeats=KNN_REPEATS,
                              warmup=KNN_WARMUP, order_seed=SEED) -> dict:
    """预测耗时：预热后把多个 k 的 predict 交错执行并重复 50 次（每轮随机 k 顺序）。

    交错测量可让不同 k 处在同一段 CPU 负载下，降低后台任务导致的漂移；
    每个 k 仍得到 50 次独立计时，报告其中位数、均值、样本标准差。
    """
    ks = list(classifiers.keys())
    for k in ks:
        for _ in range(warmup):
            classifiers[k].predict(X)
    times = {k: [] for k in ks}
    rng = np.random.default_rng(int(order_seed))
    for _ in range(repeats):
        order = list(ks)
        rng.shuffle(order)
        for k in order:
            t0 = time.perf_counter()
            classifiers[k].predict(X)
            times[k].append(time.perf_counter() - t0)
    out = {}
    for k in ks:
        ts = np.asarray(times[k], dtype=float)
        out[k] = {
            "median": float(np.median(ts)),
            "mean": float(np.mean(ts)),
            "std": float(np.std(ts, ddof=1)) if len(ts) > 1 else 0.0,
            "min": float(np.min(ts)),
            "max": float(np.max(ts)),
            "repeats": int(repeats),
            "warmup": int(warmup),
            "samples_sec": [float(x) for x in ts],
        }
    return out


def cv_knn_variant(train_norm_dedup: pd.DataFrame, spec: dict, k_list,
                   n_splits: int = CV_SPLITS, n_repeats: int = CV_REPEATS,
                   seed: int = SEED) -> dict:
    """在训练集上做重复分层 K 折交叉验证（折内拟合填充/标准化）。"""
    y = train_norm_dedup["Survived"].to_numpy(dtype=int)
    scores = {int(k): [] for k in k_list}
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep * 101)
        for tr_idx, va_idx in skf.split(np.zeros(len(y)), y):
            tr_f = train_norm_dedup.iloc[tr_idx].reset_index(drop=True)
            va_f = train_norm_dedup.iloc[va_idx].reset_index(drop=True)
            Xtr, Xva, ytr, yva, _ = prepare_fold_matrices(tr_f, va_f, spec)
            for k in k_list:
                clf = make_knn(k).fit(Xtr, ytr)
                scores[int(k)].append(float(accuracy_score(yva, clf.predict(Xva))))
    out = {}
    for k in k_list:
        arr = np.asarray(scores[int(k)], dtype=float)
        out[int(k)] = {
            "cv_accuracy_mean": float(np.mean(arr)),
            "cv_accuracy_std": float(np.std(arr, ddof=0)),
            "n_fold_scores": int(len(arr)),
        }
    return out


def run_knn_official(Xtr_s, ytr, Xte_s, yte, k_list=K_LIST) -> list:
    # 先全部拟合并做预测/指标；耗时采用多 k 交错重复测量，避免 CPU 负载漂移造成假差异
    classifiers = {}
    metas = {}
    for k in k_list:
        clf = make_knn(k).fit(Xtr_s, ytr)
        classifiers[int(k)] = clf
        pred = clf.predict(Xte_s).ravel()
        metas[int(k)] = {
            "pred": pred,
            "met": classification_metrics(yte, pred),
            "train_acc": float(accuracy_score(ytr, clf.predict(Xtr_s).ravel())),
            "fit_t": knn_fit_time(Xtr_s, ytr, k=k),
        }
    timing = knn_pred_time_interleaved(classifiers, Xte_s, repeats=KNN_REPEATS,
                                       warmup=KNN_WARMUP, order_seed=SEED)
    results = []
    for k in k_list:
        kk = int(k)
        m = metas[kk]["met"]
        tinfo = timing[kk]
        results.append({
            "k": kk,
            "test_accuracy": m["accuracy"],
            "test_correct": m["correct"],
            "test_errors": m["errors"],
            "pred_time_sec": tinfo["median"],
            "pred_time_mean_sec": tinfo["mean"],
            "pred_time_std_sec": tinfo["std"],
            "pred_time_min_sec": tinfo["min"],
            "pred_time_max_sec": tinfo["max"],
            "fit_time_sec": metas[kk]["fit_t"],
            "train_accuracy": metas[kk]["train_acc"],
            "confusion_matrix": m["confusion_matrix"],
            "precision_survived": m["precision_survived"],
            "recall_survived": m["recall_survived"],
            "f1_survived": m["f1_survived"],
        })
    return results


def select_best_k(knn_results: list) -> tuple:
    """精度优先，耗时参考；若准确率并列且耗时差异在 10% 内，取较小 k（更简单、CV 更好）。"""
    max_acc = max(r["test_accuracy"] for r in knn_results)
    cands = [r for r in knn_results if abs(r["test_accuracy"] - max_acc) < 1e-12]
    fastest = min(r["pred_time_sec"] for r in cands)
    within_noise = [r for r in cands if r["pred_time_sec"] <= fastest * 1.10]
    best = min(within_noise, key=lambda r: r["k"])
    return best, cands


def run_feature_search(train_norm_dedup: pd.DataFrame) -> list:
    specs = [
        ("final_ord_hascabin", "最终版：Pclass 序数 + HasCabin + log Fare", FINAL_SPEC),
        ("base_onehot_no_cabin", "基线特征：Pclass one-hot、无 HasCabin", {"fare_log": True}),
        ("ord_no_cabin", "去掉 HasCabin", {"pclass_ord": True, "fare_log": True}),
        ("final_raw_fare", "Fare 不取 log，直接标准化", {"pclass_ord": True, "hascabin": True, "fare_log": False}),
        ("final_plus_deck", "在最终版上增加 Deck_A…G", {"pclass_ord": True, "hascabin": True, "deck": True}),
        ("final_plus_family", "在最终版上增加 FamilySize/IsAlone", {"pclass_ord": True, "hascabin": True, "add_familysize": True}),
        ("final_no_binary_scale", "只标准化连续列、不标准化 0/1 列", {"pclass_ord": True, "hascabin": True, "scale_binary": False}),
    ]
    rows = []
    for name, desc, spec in specs:
        cv = cv_knn_variant(train_norm_dedup, spec, K_LIST, n_splits=CV_SPLITS,
                            n_repeats=CV_REPEATS, seed=SEED)
        per_k = {str(k): round(cv[k]["cv_accuracy_mean"], 4) for k in K_LIST}
        overall = float(np.mean([cv[k]["cv_accuracy_mean"] for k in K_LIST]))
        dummy_imp = fit_imputer(train_norm_dedup)
        dummy_df = apply_imputer(train_norm_dedup.iloc[:5].copy(), dummy_imp)
        n_feat = int(featurize_variant(dummy_df, spec).shape[1])
        rows.append({
            "name": name,
            "description": desc,
            "n_features": n_feat,
            "cv_accuracy_by_k": per_k,
            "cv_accuracy_overall": overall,
            "cv_detail": {str(k): cv[k] for k in K_LIST},
            "selected": name == "final_ord_hascabin",
        })
    return rows


# ---------------------------------------------------------------------------
# 7. ANN 交叉验证 / 结构搜索 / 基线
# ---------------------------------------------------------------------------
ANN_CONFIGS = [
    {"name": "单隐层8 ReLU, bs=32", "hidden": [8], "activation": "relu", "batch_size": 32},
    {"name": "单隐层16 ReLU, bs=8", "hidden": [16], "activation": "relu", "batch_size": 8},
    {"name": "双隐层16-8 ReLU, bs=32", "hidden": [16, 8], "activation": "relu", "batch_size": 32},
    {"name": "双隐层16-8 ReLU, bs=16", "hidden": [16, 8], "activation": "relu", "batch_size": 16},
    {"name": "双隐层16-8 ReLU, bs=8（最终）", "hidden": [16, 8], "activation": "relu", "batch_size": 8},
    {"name": "双隐层32-16 ReLU, bs=8", "hidden": [32, 16], "activation": "relu", "batch_size": 8},
    {"name": "双隐层16-8 Sigmoid, bs=8", "hidden": [16, 8], "activation": "sigmoid", "batch_size": 8},
]


def run_ann_train_test(Xtr_s, ytr, Xte_s, yte, hidden, activation, batch_size,
                       lr=0.01, epochs=ANN_EPOCHS, seed=SEED, order_seed=ORDER_SEED):
    model = NumpyMLP(Xtr_s.shape[1], hidden, activation=activation, seed=seed)
    t0 = time.perf_counter()
    hist = model.train_sgd(Xtr_s, ytr.astype(float).reshape(-1, 1), lr=lr,
                           epochs=epochs, batch_size=batch_size, order_seed=order_seed)
    train_time = time.perf_counter() - t0
    pred = model.predict(Xte_s).ravel()
    pred_tr = model.predict(Xtr_s).ravel()
    met = classification_metrics(yte, pred)
    return model, hist, train_time, pred, pred_tr, met


def ann_cv_config(train_norm_dedup: pd.DataFrame, hidden, activation, batch_size,
                  lr=0.01, epochs=ANN_EPOCHS, seed=SEED, order_seed=ORDER_SEED) -> dict:
    y = train_norm_dedup["Survived"].to_numpy(dtype=int)
    skf = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    accs, losses = [], []
    for tr_idx, va_idx in skf.split(np.zeros(len(y)), y):
        tr_f = train_norm_dedup.iloc[tr_idx].reset_index(drop=True)
        va_f = train_norm_dedup.iloc[va_idx].reset_index(drop=True)
        Xtr, Xva, ytr, yva, _ = prepare_fold_matrices(tr_f, va_f, FINAL_SPEC)
        model = NumpyMLP(Xtr.shape[1], hidden, activation=activation, seed=seed)
        hist = model.train_sgd(Xtr, ytr.astype(float).reshape(-1, 1), lr=lr,
                               epochs=epochs, batch_size=batch_size, order_seed=order_seed)
        accs.append(float(accuracy_score(yva, model.predict(Xva).ravel())))
        losses.append(float(hist[-1]))
    return {
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs, ddof=0)),
        "cv_final_loss_mean": float(np.mean(losses)),
        "fold_accuracies": [float(a) for a in accs],
    }


def run_architecture_search(train_norm_dedup, Xtr_s, ytr, Xte_s, yte) -> list:
    rows = []
    for cfg in ANN_CONFIGS:
        cv = ann_cv_config(train_norm_dedup, cfg["hidden"], cfg["activation"], cfg["batch_size"])
        model, hist, ttime, pred, pred_tr, met = run_ann_train_test(
            Xtr_s, ytr, Xte_s, yte, cfg["hidden"], cfg["activation"], cfg["batch_size"])
        rows.append({
            "name": cfg["name"],
            "hidden_units": cfg["hidden"],
            "activation": cfg["activation"],
            "batch_size": cfg["batch_size"],
            "cv_accuracy_mean": cv["cv_accuracy_mean"],
            "cv_accuracy_std": cv["cv_accuracy_std"],
            "cv_final_loss_mean": cv["cv_final_loss_mean"],
            "test_accuracy": met["accuracy"],
            "test_errors": met["errors"],
            "train_accuracy": float(accuracy_score(ytr, pred_tr)),
            "final_train_loss": float(hist[-1]),
            "train_time_sec": float(ttime),
            "selected": cfg["hidden"] == ANN_HIDDEN and cfg["activation"] == ANN_ACTIVATION and cfg["batch_size"] == ANN_BATCH_SIZE,
        })
    return rows


# ---------------------------------------------------------------------------
# 8. 最小清洗基线（v0）：保留原始写法/异常值、不去重、全局中位数/众数
# ---------------------------------------------------------------------------
def build_v0_baseline(tr_raw, te_raw):
    tr = tr_raw.copy()
    te = te_raw.copy()
    age_med = tr["Age"].median()
    emb_mode = tr["Embarked"].mode(dropna=True).iloc[0]
    for d in (tr, te):
        d["Age"] = d["Age"].fillna(age_med)
        d["Embarked"] = d["Embarked"].fillna(emb_mode)
    blocks = []
    for col in ["Pclass", "Sex", "Embarked"]:
        cats = list(tr[col].astype(str).value_counts().index)   # 仅用训练集类别
        for c in cats:
            blocks.append((f"{col}={c}",
                           (tr[col].astype(str) == c).astype(float).values,
                           (te[col].astype(str) == c).astype(float).values))
    Xtr = pd.DataFrame({n: v for n, v, _ in blocks})
    Xte = pd.DataFrame({n: v for n, _, v in blocks})
    for col in ["Age", "SibSp", "Parch", "Fare"]:
        Xtr[col] = tr[col].astype(float).values
        Xte[col] = te[col].astype(float).values
    scaler = StandardScaler().fit(Xtr.to_numpy(dtype=float))
    Xtr_s = scaler.transform(Xtr.to_numpy(dtype=float))
    Xte_s = scaler.transform(Xte.to_numpy(dtype=float))
    return Xtr_s, Xte_s, tr["Survived"].to_numpy(dtype=int), te_raw["Survived"].to_numpy(dtype=int) if "Survived" in te_raw else None, list(Xtr.columns)


def run_v0_baseline(tr_raw, te_raw, gt):
    Xtr_s, Xte_s, ytr, _, feature_names = build_v0_baseline(tr_raw, te_raw)
    yte = gt["Survived"].to_numpy(dtype=int)
    knn = []
    for k in K_LIST:
        clf = make_knn(k).fit(Xtr_s, ytr)
        acc = float(accuracy_score(yte, clf.predict(Xte_s).ravel()))
        knn.append({"k": int(k), "test_accuracy": acc})
    model = NumpyMLP(Xtr_s.shape[1], [8], activation="relu", seed=SEED)
    hist = model.train_sgd(Xtr_s, ytr.astype(float).reshape(-1, 1), lr=0.01,
                           epochs=300, batch_size=32, order_seed=ORDER_SEED)
    ann_acc = float(accuracy_score(yte, model.predict(Xte_s).ravel()))
    ann_train_acc = float(accuracy_score(ytr, model.predict(Xtr_s).ravel()))
    return {
        "description": "最小清洗：只做全局中位数/众数填充，不归一化写法/不处理异常值/不去重；原始独热+数值特征",
        "n_rows_train": int(len(tr_raw)),
        "n_rows_test": int(len(te_raw)),
        "n_features": int(Xtr_s.shape[1]),
        "feature_names": feature_names,
        "knn": knn,
        "ann": {
            "hidden_units": [8], "activation": "relu", "batch_size": 32,
            "lr": 0.01, "epochs": 300, "train_accuracy": ann_train_acc,
            "test_accuracy": ann_acc, "final_train_loss": float(hist[-1]),
        },
    }


# ---------------------------------------------------------------------------
# 9. 图表
# ---------------------------------------------------------------------------
def style_axes(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=INK2, labelsize=9.5, length=3)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_cleaning_summary(cleaning: dict, rule_counts: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.0))
    fig.subplots_adjust(left=0.06, right=0.988, top=0.81, bottom=0.205, wspace=0.42)
    fig.text(0.062, 0.955, "数据清洗前后对照", fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.062, 0.915,
             "训练集：445 → 411 行；测试集：446 行全部保留；所有进入模型的列清洗后缺失为 0",
             fontsize=10, color=INK2, ha="left")

    # (a) 行数
    ax = axes[0]
    x = np.arange(2)
    before = [cleaning["before"]["rows"]["train"], cleaning["before"]["rows"]["test"]]
    after = [cleaning["after"]["rows"]["train"], cleaning["after"]["rows"]["test"]]
    w = 0.30
    b1 = ax.bar(x - w / 2, before, width=w, color=C_BLUE, label="清洗前")
    b2 = ax.bar(x + w / 2, after, width=w, color=C_ORANGE, label="清洗后")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 9, f"{int(r.get_height())}",
                    ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x, ["训练集", "测试集"])
    ax.set_ylim(0, 525)
    ax.set_ylabel("行数")
    ax.set_title("(a) 清洗前后行数", fontsize=11, loc="left", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=1, handlelength=1.2)
    style_axes(ax)

    # (b) 类别列取值数
    ax = axes[1]
    groups = ["Pclass\n训练", "Pclass\n测试", "Sex\n训练", "Sex\n测试", "Embarked\n训练", "Embarked\n测试"]
    before_u, after_u = [], []
    for g in groups:
        col, split = g.split("\n")
        split_en = "train" if split == "训练" else "test"
        before_u.append(cleaning["before"]["unique_by_col"][split_en][col])
        after_u.append(cleaning["after"]["unique_by_col"][split_en][col])
    x = np.arange(len(groups))
    b1 = ax.bar(x - w / 2, before_u, width=w, color=C_BLUE, label="清洗前")
    b2 = ax.bar(x + w / 2, after_u, width=w, color=C_ORANGE, label="清洗后")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.18, f"{int(r.get_height())}",
                    ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, ["Pclass\n训练", "Pclass\n测试", "Sex\n训练", "Sex\n测试", "Embarked\n训练", "Embarked\n测试"], fontsize=7.4)
    ax.set_ylim(0, 11.8)
    ax.set_ylabel("不同取值数")
    ax.set_title("(b) 类别列取值数（写法归一）", fontsize=11, loc="left", color=INK)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2, handlelength=1.2)
    style_axes(ax)
    ax.tick_params(axis="x", labelsize=7.4)

    # (c) 各列缺失 + 异常数量（原始数据，训练/测试）
    ax = axes[2]
    rc = rule_counts
    def total_missing_invalid(col):
        if col == "Cabin":
            return [rc["cabin"]["train"]["raw_missing"] + rc["cabin"]["train"]["invalid_nonmissing"],
                    rc["cabin"]["test"]["raw_missing"] + rc["cabin"]["test"]["invalid_nonmissing"]]
        if col == "Age":
            return [rc["anomaly_to_missing"]["Age"]["train"]["raw_missing"] + rc["anomaly_to_missing"]["Age"]["train"]["invalid"],
                    rc["anomaly_to_missing"]["Age"]["test"]["raw_missing"] + rc["anomaly_to_missing"]["Age"]["test"]["invalid"]]
        if col == "SibSp":
            return [rc["anomaly_to_missing"]["SibSp"]["train"]["invalid"], rc["anomaly_to_missing"]["SibSp"]["test"]["invalid"]]
        if col == "Parch":
            return [rc["anomaly_to_missing"]["Parch"]["train"]["invalid"], rc["anomaly_to_missing"]["Parch"]["test"]["invalid"]]
        if col == "Fare":
            return [rc["anomaly_to_missing"]["Fare"]["train"]["invalid_total"], rc["anomaly_to_missing"]["Fare"]["test"]["invalid_total"]]
        if col == "Pclass":
            return [rc["normalization"]["Pclass"]["train"]["invalid_to_missing"] + rc["normalization"]["Pclass"]["train"]["raw_missing"],
                    rc["normalization"]["Pclass"]["test"]["invalid_to_missing"] + rc["normalization"]["Pclass"]["test"]["raw_missing"]]
        if col == "Embarked":
            return [rc["normalization"]["Embarked"]["train"]["invalid_to_missing"] + rc["normalization"]["Embarked"]["train"]["raw_missing"],
                    rc["normalization"]["Embarked"]["test"]["invalid_to_missing"] + rc["normalization"]["Embarked"]["test"]["raw_missing"]]
        raise KeyError(col)
    cols_c = ["Cabin", "Age", "Fare", "Embarked", "Parch", "Pclass", "SibSp"]
    labels_c = ["Cabin（原始）", "Age", "Fare", "Embarked", "Parch", "Pclass", "SibSp"]
    tr_c = [total_missing_invalid(c)[0] for c in cols_c]
    te_c = [total_missing_invalid(c)[1] for c in cols_c]
    y = np.arange(len(cols_c))
    h = 0.32
    b1 = ax.barh(y - h / 2, tr_c, height=h, color=C_BLUE, label="训练集")
    b2 = ax.barh(y + h / 2, te_c, height=h, color=C_ORANGE, label="测试集")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_width() + 4, r.get_y() + r.get_height() / 2, f"{int(r.get_width())}",
                    va="center", ha="left", fontsize=8, color=INK2)
    ax.set_yticks(y, labels_c, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 405)
    ax.set_xlabel("缺失 + 异常值数量（行）")
    ax.set_title("(c) 需处理的缺失/异常值（原始）", fontsize=11, loc="left", color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=1, handlelength=1.2)
    style_axes(ax, grid_axis="x")

    fig.text(0.062, 0.085,
             "注：Cabin 原始缺失 346/341 行，另有测试集 UNKNOWN/T 2 行按无舱位处理；原始重复行为 19 组/31 行（训练）与 19 组/36 行（测试）。",
             fontsize=8.4, color=INK2, ha="left")
    fig.text(0.062, 0.045,
             "归一化写法并把异常值转为缺失后，训练集可识别 22 组/34 行重复（含格式/异常差异形成的 3 组）；测试集重复行不删除，见 README 说明。",
             fontsize=8.4, color=INK2, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_knn_compare(knn_results: list, best_k: int, path: Path, timing_meta: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.79, bottom=0.225, wspace=0.26)
    fig.text(0.075, 0.955, "KNN：不同 k 的准确率与预测耗时", fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.075, 0.915,
             "k 只取 3 / 5 / 7 / 11；其余参数固定：metric=euclidean，weights=uniform，algorithm=brute，n_jobs=1",
             fontsize=9.8, color=INK2, ha="left")

    ks = [r["k"] for r in knn_results]
    test_acc = [r["test_accuracy"] for r in knn_results]
    cv_acc = [r["cv_accuracy_mean"] for r in knn_results]
    pos = np.arange(len(ks))
    idx_best = ks.index(best_k)

    ax = axes[0]
    ax.axvline(idx_best, color=INK2, linewidth=1.2, linestyle=(0, (6, 4)), alpha=0.65, zorder=0)
    ax.plot(pos, test_acc, color=C_BLUE, linewidth=2.0, marker="o", markersize=7.2,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="test 准确率（446 条）", zorder=3)
    ax.plot(pos, cv_acc, color=C_ORANGE, linewidth=2.0, marker="s", markersize=7.2,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="10×5 折 CV 准确率（训练集）", zorder=3)
    ax.annotate(f"{test_acc[idx_best]:.4f}", xy=(idx_best, test_acc[idx_best]),
                xytext=(0, 10), textcoords="offset points", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.text(idx_best, 0.8265, f"选定 k={best_k}", ha="center", va="top", fontsize=8.8, color=INK2)
    ax.set_xticks(pos, [str(k) for k in ks])
    ax.set_xlim(-0.35, len(ks) - 0.55)
    ax.set_ylim(0.77, 0.829)
    ax.set_yticks(np.arange(0.77, 0.821, 0.01))
    ax.set_xlabel("邻居数 k")
    ax.set_ylabel("分类准确率")
    ax.set_title("(a) 准确率：test 与训练集 CV", fontsize=11, loc="left", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=8.4, handlelength=1.8)
    style_axes(ax)

    ax = axes[1]
    med_ms = [r["pred_time_sec"] * 1000.0 for r in knn_results]
    std_ms = [r["pred_time_std_sec"] * 1000.0 for r in knn_results]
    ax.axvline(idx_best, color=INK2, linewidth=1.2, linestyle=(0, (6, 4)), alpha=0.65, zorder=0)
    ax.errorbar(pos, med_ms, yerr=std_ms, color=C_BLUE, linewidth=2.0, marker="o",
                markersize=7.2, markeredgecolor=SURFACE, markeredgewidth=1.5,
                capsize=4, elinewidth=1.2, ecolor=C_BLUE, zorder=3)
    ax.annotate(f"{med_ms[idx_best]:.2f} ms", xy=(idx_best, med_ms[idx_best]),
                xytext=(10, 12), textcoords="offset points", ha="left", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(pos, [str(k) for k in ks])
    ax.set_xlim(-0.35, len(ks) - 0.55)
    ymax = max(m + s for m, s in zip(med_ms, std_ms))
    ax.set_ylim(0, max(8.5, ymax * 1.15))
    ax.set_xlabel("邻居数 k")
    ax.set_ylabel("预测耗时中位数（ms）")
    ax.set_title("(b) 预测耗时：test 446 条（50 次重复）", fontsize=11, loc="left", color=INK)
    style_axes(ax)

    best = next(r for r in knn_results if r["k"] == best_k)
    tied = [r for r in knn_results if abs(r["test_accuracy"] - best["test_accuracy"]) < 1e-12 and r["k"] != best_k]
    if tied:
        other = tied[0]
        fastest = min(best["pred_time_sec"], other["pred_time_sec"])
        within = best["pred_time_sec"] <= fastest * 1.10
        time_phrase = (
            f"k={best_k} 耗时 {best['pred_time_sec']*1000:.2f} ms 与 k={other['k']} 的 {other['pred_time_sec']*1000:.2f} ms 差异在 10% 内"
            if within else
            f"k={best_k} 耗时 {best['pred_time_sec']*1000:.2f} ms 更短"
        )
        if best["cv_accuracy_mean"] >= other["cv_accuracy_mean"]:
            cv_phrase = f"且 CV 更高（{best['cv_accuracy_mean']:.4f} vs {other['cv_accuracy_mean']:.4f}）"
        else:
            cv_phrase = f"CV 为 {best['cv_accuracy_mean']:.4f}（vs {other['cv_accuracy_mean']:.4f}）"
        rule_note = (
            f"选取规则：准确率优先；k={best_k} 与 k={other['k']} 准确率并列最高（{best['test_accuracy']:.4f}），"
            f"{time_phrase}，{cv_phrase}，故取 k={best_k}。"
        )
    else:
        rule_note = (
            f"选取规则：准确率优先；k={best_k} 最高（{best['test_accuracy']:.4f}），耗时 {best['pred_time_sec']*1000:.2f} ms，"
            f"CV={best['cv_accuracy_mean']:.4f}，故取 k={best_k}。"
        )
    fig.text(0.075, 0.075,
             "耗时口径：仅计 clf.predict(X_test)；4 个 k 交错重复 {repeats} 轮（预热 {warmup} 次，每轮随机 k 顺序 seed={seed}），每 k 取中位数，误差棒为 ±1 样本标准差。".format(
                 warmup=timing_meta["warmup"], repeats=timing_meta["repeats"], seed=timing_meta["order_seed"]),
             fontsize=8.2, color=INK2, ha="left")
    fig.text(0.075, 0.038, rule_note, fontsize=8.4, color=INK2, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_knn_diagnostic(diag_rows: list, best_k: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    fig.subplots_adjust(left=0.09, right=0.972, top=0.82, bottom=0.225)
    ks = [r["k"] for r in diag_rows]
    cv = [r["cv_accuracy_mean"] for r in diag_rows]
    tr = [r["train_accuracy"] for r in diag_rows]
    pos = np.arange(len(ks))
    idx_best = ks.index(best_k)
    ax.axvline(idx_best, color=INK2, linewidth=1.2, linestyle=(0, (6, 4)), alpha=0.65, zorder=0)
    ax.plot(pos, cv, color=C_BLUE, linewidth=2.0, marker="o", markersize=7.2,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="10×5 折 CV 准确率", zorder=3)
    ax.plot(pos, tr, color=C_ORANGE, linewidth=2.0, marker="s", markersize=7.2,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="训练集准确率（全量拟合）", zorder=3)
    ax.text(idx_best + 0.08, 1.012, f"选定 k={best_k}", ha="left", va="top", fontsize=8.8, color=INK2)
    ax.annotate(f"k=1：训练集 {tr[0]:.3f}，CV {cv[0]:.3f}\n（只记邻居本身，过拟合）",
                xy=(0, tr[0]), xytext=(0.25, 0.90), textcoords="data",
                fontsize=8.5, color=INK2, ha="left", va="center")
    ax.annotate(f"k={ks[-1]}：CV {cv[-1]:.3f}\n（邻域过大，边界过度平滑）",
                xy=(len(ks) - 1, cv[-1]), xytext=(len(ks) - 1.15, 0.70), textcoords="data",
                fontsize=8.5, color=INK2, ha="right", va="center")
    ax.set_xticks(pos, [str(k) for k in ks])
    ax.set_xlim(-0.45, len(ks) - 0.55)
    ax.set_ylim(0.64, 1.035)
    ax.set_yticks(np.arange(0.65, 1.01, 0.05))
    ax.set_xlabel("邻居数 k（诊断用扩展取值，非官方表格）")
    ax.set_ylabel("准确率")
    ax.set_title("KNN 的 k 过小/过大诊断（仅训练集交叉验证）", fontsize=14, loc="left", color=INK, pad=14)
    ax.legend(loc="lower left", frameon=False, fontsize=8.6, handlelength=1.8)
    style_axes(ax)
    fig.text(0.09, 0.085,
             "用途：解释 k 过小/过大的后果，只用训练集 10×5 折 CV 与训练集准确率；不参与 test 选 k，也不改变官方 k 只取 3/5/7/11 的规定。",
             fontsize=8.4, color=INK2, ha="left")
    fig.text(0.09, 0.045,
             f"k 过小：模型只依赖极少数邻居，训练集准确率很高（k=1 为 {tr[0]:.3f}），但 CV 仅 {cv[0]:.3f}、方差大；"
             f"k 过大：邻域包含过多异类样本，决策边界过度平滑，CV 降至 {cv[-1]:.3f}。",
             fontsize=8.4, color=INK2, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_ann_loss_curves(ann: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    fig.subplots_adjust(left=0.085, right=0.79, top=0.835, bottom=0.225)
    colors = [C_BLUE, C_ORANGE, C_AQUA, C_YELLOW]
    hist = ann["train_loss_history"]
    for lr, col in zip(LR_LIST, colors):
        key = fmt_lr(lr)
        h = np.asarray(hist[key], dtype=float)
        epochs = np.arange(1, len(h) + 1)
        ax.plot(epochs, h, color=col, linewidth=2.0, solid_capstyle="round",
                solid_joinstyle="round", label=f"lr={key}", zorder=3)
        ax.plot([epochs[-1]], [h[-1]], marker="o", markersize=7.6, color=col,
                markeredgecolor=SURFACE, markeredgewidth=1.7, zorder=5)
        ax.annotate(f"lr={key}  {h[-1]:.3f}", xy=(epochs[-1], h[-1]),
                    xytext=(9, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=9.4, color=INK)
    ax.set_xlim(1, 365)
    ax.set_xticks([1, 50, 100, 150, 200, 250, 300])
    ax.set_ylim(0.18, 0.76)
    ax.set_xlabel("训练轮次（epoch）")
    ax.set_ylabel("训练集损失（BCE）")
    style_axes(ax)

    fig.text(0.085, 0.955, "不同学习率的训练集损失曲线", fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.085, 0.915,
             "手写 numpy 网络 9→16→8→1（ReLU 隐层 + Sigmoid 输出）；mini-batch SGD，batch=8，300 轮，四组仅学习率不同",
             fontsize=9.6, color=INK2, ha="left")
    res = {fmt_lr(r["lr"]): r for r in ann["results"]}
    note1 = "注：每轮结束后在全部 411 条训练样本上计算平均 BCE；四组初始化（seed=42）、batch=8、数据顺序（seed=2024）完全相同。"
    note2 = ("现象：lr=0.1 下降最快但末段剧烈震荡/过拟合（最后20轮 loss 标准差 {s01:.3f}、最高 {m01:.3f}，test={a01:.4f}）；"
             "lr=0.01 平滑收敛且 test 最高（{a001:.4f}）。").format(
                 s01=res["0.1"]["tail_loss_std_last20"], m01=res["0.1"]["tail_loss_max_last20"],
                 a01=res["0.1"]["test_accuracy"], a001=res["0.01"]["test_accuracy"])
    note3 = ("lr=0.001 收敛较慢、300 轮尚未充分（test={a0001:.4f}）；"
             "lr=0.0001 曲线缓降、300 轮仍明显欠拟合（test={a00001:.4f}）。").format(
                 a0001=res["0.001"]["test_accuracy"], a00001=res["0.0001"]["test_accuracy"])
    fig.text(0.085, 0.105, note1, fontsize=8.0, color=INK2, ha="left")
    fig.text(0.085, 0.067, note2, fontsize=8.0, color=INK2, ha="left")
    fig.text(0.085, 0.030, note3, fontsize=8.0, color=INK2, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(best_knn: dict, best_ann: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.5))
    fig.subplots_adjust(left=0.085, right=0.88, top=0.78, bottom=0.2, wspace=0.34)
    cmap = LinearSegmentedColormap.from_list(
        "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    ann_short = best_ann.get("architecture_short") or ("9-" + "-".join(str(u) for u in best_ann.get("hidden_units", [16, 8])) + "-1")
    panels = [
        (axes[0], np.asarray(best_knn["confusion_matrix"], dtype=int),
         f"KNN（k={best_knn['k']}）\n准确率 {best_knn['test_accuracy']:.4f}（错 {best_knn['test_errors']} 条）"),
        (axes[1], np.asarray(best_ann["confusion_matrix"], dtype=int),
         f"ANN（{ann_short}，lr={fmt_lr(best_ann['lr'])}）\n准确率 {best_ann['test_accuracy']:.4f}（错 {best_ann['test_errors']} 条）"),
    ]
    vmax = max(int(cm.max()) for _, cm, _ in panels)
    im = None
    for ax, cm, title in panels:
        im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                val = int(cm[i, j])
                ax.text(j, i, str(val), ha="center", va="center", fontsize=19, fontweight="bold",
                        color=SURFACE if val > 0.55 * vmax else INK)
        ax.set_xticks([0, 1], ["0 未生还", "1 生还"])
        ax.set_yticks([0, 1], ["0 未生还", "1 生还"])
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_title(title, fontsize=10.4, color=INK, pad=10)
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=3)
        ax.tick_params(which="both", length=0, labelsize=9.5, colors=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, fraction=0.04, pad=0.04, shrink=0.85)
    cbar.set_label("样本数", color=INK2, fontsize=9)
    cbar.ax.tick_params(labelsize=8.5, colors=INK2)
    cbar.outline.set_edgecolor(AXIS)
    fig.text(0.085, 0.95, "最优 KNN 与最优 ANN 在 test（446 条）上的混淆矩阵", fontsize=14.5, fontweight="bold", color=INK, ha="left")
    fig.text(0.085, 0.905, "行为真实标签、列为预测标签；对角线为正确分类，非对角线为错误分类。", fontsize=9.5, color=INK2, ha="left")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 10. 主流程
# ---------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    print("=" * 78)
    print("实验二：Titanic 的 KNN 与手写 numpy 神经网络")
    print("=" * 78)

    # ---- 读取与核对输入 ----
    tr_raw = pd.read_csv(TRAIN_PATH)
    te_raw = pd.read_csv(TEST_PATH)
    gt = pd.read_csv(GT_PATH)
    assert tr_raw.shape == (445, 9), tr_raw.shape
    assert te_raw.shape == (446, 8), te_raw.shape
    assert gt.shape == (446, 1), gt.shape
    assert set(tr_raw["Survived"].unique()) <= {0, 1}
    assert set(gt["Survived"].unique()) <= {0, 1}
    yte = gt["Survived"].to_numpy(dtype=int)
    print(f"输入：train={tr_raw.shape}, test={te_raw.shape}, ground_truth={gt.shape}")

    inputs = {
        "train": {"file": TRAIN_PATH.name, "rows": int(len(tr_raw)), "md5": md5_file(TRAIN_PATH)},
        "test": {"file": TEST_PATH.name, "rows": int(len(te_raw)), "md5": md5_file(TEST_PATH)},
        "ground_truth": {"file": GT_PATH.name, "rows": int(len(gt)), "md5": md5_file(GT_PATH)},
    }

    # ---- 清洗前统计 ----
    before = {
        "rows": {"train": int(len(tr_raw)), "test": int(len(te_raw))},
        "missing_by_col": {
            "train": {c: raw_missing_count(tr_raw[c]) for c in tr_raw.columns},
            "test": {c: raw_missing_count(te_raw[c]) for c in te_raw.columns},
        },
        "unique_by_col": {
            "train": {c: raw_unique_count(tr_raw[c]) for c in tr_raw.columns},
            "test": {c: raw_unique_count(te_raw[c]) for c in te_raw.columns},
        },
        "duplicates": {
            "train": duplicate_stats(tr_raw),
            "test": duplicate_stats(te_raw),
        },
    }
    rule_counts = compute_rule_counts(tr_raw, te_raw)

    # 测试集重复行的标签冲突（仅用于说明为何不能对测试集去重）
    te_with_gt = te_raw.copy()
    te_with_gt["Survived"] = yte
    g_te = te_with_gt.groupby(list(te_raw.columns), dropna=False)["Survived"].agg(["size", "nunique"])
    test_conflict_groups = int(((g_te["size"] > 1) & (g_te["nunique"] > 1)).sum())
    test_conflict_extra = int((g_te.loc[(g_te["size"] > 1) & (g_te["nunique"] > 1), "size"] - 1).sum())

    # ---- 清洗 / 去重 / 训练集拟合填充 ----
    tr_norm_dedup, te_norm_keep, tr_clean_full, te_clean_full, imputer, dedupe_info = \
        build_cleaned_datasets(tr_raw, te_raw)

    tr_clean = tr_clean_full[CLEAN_COLS_TRAIN].copy()
    te_clean = te_clean_full[CLEAN_COLS_TEST].copy()
    assert len(tr_clean) == 411 and len(te_clean) == 446
    clean_cols_train = [c for c in CLEAN_COLS_TRAIN if c != "row_id"]
    clean_cols_test = [c for c in CLEAN_COLS_TEST if c != "row_id"]

    # 清洗后统计（进入最终数据的列；原始 Cabin 已丢弃并派生 HasCabin）
    after = {
        "rows": {"train": int(len(tr_clean)), "test": int(len(te_clean))},
        "missing_by_col": {
            "train": {c: int(tr_clean[c].isna().sum()) for c in clean_cols_train},
            "test": {c: int(te_clean[c].isna().sum()) for c in clean_cols_test},
        },
        "unique_by_col": {
            "train": {c: int(tr_clean[c].nunique()) for c in clean_cols_train},
            "test": {c: int(te_clean[c].nunique()) for c in clean_cols_test},
        },
        "duplicates": {
            "train": {"note": "已按归一化后的原始字段+标签去重；去重后训练集无额外整行重复"},
            "test": {"note": "保留全部 446 行以对齐教师真值；原始精确重复见 before.duplicates.test",
                     "raw_duplicate_groups": before["duplicates"]["test"]["groups"],
                     "raw_duplicate_extra_rows": before["duplicates"]["test"]["extra_rows"]},
        },
    }
    assert all(v == 0 for v in after["missing_by_col"]["train"].values())
    assert all(v == 0 for v in after["missing_by_col"]["test"].values())

    # 保存清洗后的 CSV（UTF-8）
    tr_clean.to_csv(OUT_DIR / "train_clean.csv", index=False, encoding="utf-8")
    te_clean.to_csv(OUT_DIR / "test_clean.csv", index=False, encoding="utf-8")

    # 清洗前后对照长表（供报告直接使用）
    comp_rows = []
    for split, raw_df in [("train", tr_raw), ("test", te_raw)]:
        for col in raw_df.columns:
            comp_rows.append({
                "split": split, "stage": "before", "rows": int(len(raw_df)), "column": col,
                "missing": raw_missing_count(raw_df[col]), "unique": raw_unique_count(raw_df[col]),
            })
    for split, clean_df, cols in [("train", tr_clean, clean_cols_train), ("test", te_clean, clean_cols_test)]:
        for col in cols:
            comp_rows.append({
                "split": split, "stage": "after", "rows": int(len(clean_df)), "column": col,
                "missing": int(clean_df[col].isna().sum()), "unique": int(clean_df[col].nunique()),
            })
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "cleaning_comparison.csv", index=False, encoding="utf-8")

    # 填充统计量（JSON 可读）+ 实际填充数量
    imputation_json = {
        "fit_on": "训练集去重后 411 行（仅训练集；测试集只 transform）",
        "pclass_mode": imputer["pclass_mode"],
        "sex_mode": imputer["sex_mode"],
        "age_by_pclass_sex_median": imputer["age_by_pclass_sex"],
        "age_global_median": imputer["age_global"],
        "sibsp_median": imputer["sibsp_median"],
        "parch_median": imputer["parch_median"],
        "fare_by_pclass_median": imputer["fare_by_pclass"],
        "fare_global_median": imputer["fare_global"],
        "embarked_mode": imputer["embarked_mode"],
        "imputed_counts_train_after_dedup": {
            c: int(tr_norm_dedup[c].isna().sum()) for c in ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
        },
        "imputed_counts_test": {
            c: int(te_norm_keep[c].isna().sum()) for c in ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
        },
    }

    # ---- 特征矩阵 / 标准化（只在训练集 fit）----
    Xtr_df = featurize_variant(tr_clean_full, FINAL_SPEC)
    Xte_df = featurize_variant(te_clean_full, FINAL_SPEC)
    assert list(Xtr_df.columns) == FINAL_FEATURES, list(Xtr_df.columns)
    scaler = StandardScaler().fit(Xtr_df.to_numpy(dtype=float))
    Xtr_s = scaler.transform(Xtr_df.to_numpy(dtype=float))
    Xte_s = scaler.transform(Xte_df.to_numpy(dtype=float))
    ytr = tr_clean_full["Survived"].to_numpy(dtype=int)

    train_model = pd.DataFrame(Xtr_s, columns=FINAL_FEATURES)
    train_model.insert(0, "Survived", ytr)
    train_model.insert(0, "row_id", tr_clean_full["row_id"].to_numpy())
    test_model = pd.DataFrame(Xte_s, columns=FINAL_FEATURES)
    test_model.insert(0, "row_id", te_clean_full["row_id"].to_numpy())
    train_model.to_csv(OUT_DIR / "train_model.csv", index=False, encoding="utf-8", float_format="%.10f")
    test_model.to_csv(OUT_DIR / "test_model.csv", index=False, encoding="utf-8", float_format="%.10f")

    scaler_json = {
        "type": "StandardScaler (scikit-learn)",
        "fit_on": "训练集 411 行（清洗、去重、填充后的编码矩阵）",
        "applied_to": ["train", "test"],
        "with_mean": True,
        "with_std": True,
        "n_samples_seen": int(scaler.n_samples_seen_),
        "columns": FINAL_FEATURES,
        "mean": {c: float(v) for c, v in zip(FINAL_FEATURES, scaler.mean_)},
        "std": {c: float(v) for c, v in zip(FINAL_FEATURES, scaler.scale_)},
        "note": "标准化参数只用训练集拟合；测试集使用同一组 mean/std 变换。9 列（含 0/1 指示列）统一标准化，CV 显示优于只标准化连续列。",
    }

    # ---- 清洗规则（逐条、带数量）----
    rc = rule_counts
    dedupe = {
        "raw_exact": {
            "train": {"rows": 445, "groups": rc["raw_duplicates"]["train"]["groups"], "extra_rows": rc["raw_duplicates"]["train"]["extra_rows"]},
            "test": {"rows": 446, "groups": rc["raw_duplicates"]["test"]["groups"], "extra_rows": rc["raw_duplicates"]["test"]["extra_rows"]},
        },
        "after_normalization_before_impute": {
            "train": {**dedupe_info["train_norm_duplicates"], "rows_after_drop": int(len(tr_norm_dedup)), "removed_rows": int(len(tr_raw) - len(tr_norm_dedup))},
            "test": {**dedupe_info["test_norm_duplicates"], "rows_retained": int(len(te_norm_keep))},
        },
        "test_duplicate_label_conflicts": {"groups": test_conflict_groups, "extra_rows": test_conflict_extra},
        "rules": "训练集按归一化后的原始字段+标签删除完全重复行；测试集保留全部 446 行（测试集中有若干同特征但真值不同的重复组，且需与 446 行真值逐行对齐，故不删除）。",
    }

    rules = [
        {
            "id": 1, "column": "Pclass",
            "rule": "去除空格/转小写，First→1、Second→2、Third→3；0、4 等非 1/2/3 取值视为非法→缺失；训练集众数 3 填补缺失。",
            "motivation": "Pclass 是有序舱位等级（1<2<3）；仅 6 种写法说明存在写法污染和非法编码，合并后保留序数信息。",
            "detected": {"nonstandard_valid": {"train": rc["normalization"]["Pclass"]["train"]["nonstandard_valid"], "test": rc["normalization"]["Pclass"]["test"]["nonstandard_valid"]},
                         "invalid_to_missing": {"train": rc["normalization"]["Pclass"]["train"]["invalid_to_missing"], "test": rc["normalization"]["Pclass"]["test"]["invalid_to_missing"]}},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["Pclass"], "test": imputation_json["imputed_counts_test"]["Pclass"]},
        },
        {
            "id": 2, "column": "Sex",
            "rule": "strip + lower；male/m/man→male，female/f/woman→female；最终编码为二值 Sex_male（male=1）。",
            "motivation": "原始 10 种写法（含空格、大小写、man/M/F/woman）实际只有男女两类；归一后避免 one-hot 产生大量稀有列。",
            "detected": {"nonstandard_valid": {"train": rc["normalization"]["Sex"]["train"]["nonstandard_valid"], "test": rc["normalization"]["Sex"]["test"]["nonstandard_valid"]},
                         "invalid_to_missing": {"train": rc["normalization"]["Sex"]["train"]["invalid_to_missing"], "test": rc["normalization"]["Sex"]["test"]["invalid_to_missing"]}},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["Sex"], "test": imputation_json["imputed_counts_test"]["Sex"]},
        },
        {
            "id": 3, "column": "Age",
            "rule": "合理范围 (0, 100]：-5、150、999 等→缺失；其余缺失/异常按训练集 (Pclass, Sex) 分组中位数填补（无该组时退回训练集总体中位数 28.0）。保留 0.42、0.75 等婴儿小数年龄。",
            "motivation": "Age 明显右偏且与舱位/性别相关；分组中位数比全局中位数更贴近同类乘客，异常值不能参与中位数计算。",
            "detected": {"raw_missing": {"train": rc["anomaly_to_missing"]["Age"]["train"]["raw_missing"], "test": rc["anomaly_to_missing"]["Age"]["test"]["raw_missing"]},
                         "invalid": {"train": rc["anomaly_to_missing"]["Age"]["train"]["invalid"], "test": rc["anomaly_to_missing"]["Age"]["test"]["invalid"]},
                         "invalid_values": rc["anomaly_to_missing"]["Age"]["train"]["invalid_values"]},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["Age"], "test": imputation_json["imputed_counts_test"]["Age"]},
        },
        {
            "id": 4, "column": "SibSp",
            "rule": "合理范围 [0, 8]：20、99、-1 等→缺失；用训练集中位数 0 填补。",
            "motivation": "Titanic 同一家庭兄弟姐妹/配偶数不可能超过 8；异常大值会拉扁 KNN 距离并干扰标准化。",
            "detected": {"invalid": {"train": rc["anomaly_to_missing"]["SibSp"]["train"]["invalid"], "test": rc["anomaly_to_missing"]["SibSp"]["test"]["invalid"]},
                         "invalid_values": rc["anomaly_to_missing"]["SibSp"]["train"]["invalid_values"] + rc["anomaly_to_missing"]["SibSp"]["test"]["invalid_values"]},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["SibSp"], "test": imputation_json["imputed_counts_test"]["SibSp"]},
        },
        {
            "id": 5, "column": "Parch",
            "rule": "合理范围 [0, 6]：20、99、-1 等→缺失；用训练集中位数 0 填补。",
            "motivation": "父母/子女数超过 6 在原始数据中不合理；与 SibSp 一样，异常值须屏蔽后再标准化。",
            "detected": {"invalid": {"train": rc["anomaly_to_missing"]["Parch"]["train"]["invalid"], "test": rc["anomaly_to_missing"]["Parch"]["test"]["invalid"]},
                         "invalid_values": sorted(set(rc["anomaly_to_missing"]["Parch"]["train"]["invalid_values"] + rc["anomaly_to_missing"]["Parch"]["test"]["invalid_values"]))},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["Parch"], "test": imputation_json["imputed_counts_test"]["Parch"]},
        },
        {
            "id": 6, "column": "Fare",
            "rule": "合理范围 (0, 600]：<=0（0、-1、-10）与 9999→缺失；保留 512.3292 等真实高价；按训练集 Pclass 分组中位数填补（1:55.9，2:13.0，3:8.6625；总体 15.85）。建模时用 log1p(Fare) 再标准化。",
            "motivation": "0/负数/9999 是明显污染；512.3292 是头等舱真实高票价（3 人）。Fare 强右偏且与舱位相关，按 Pclass 中位数填补更合理；log1p 压缩长尾。",
            "detected": {"le0": {"train": rc["anomaly_to_missing"]["Fare"]["train"]["invalid_le0"], "test": rc["anomaly_to_missing"]["Fare"]["test"]["invalid_le0"]},
                         "gt600": {"train": rc["anomaly_to_missing"]["Fare"]["train"]["invalid_gt600"], "test": rc["anomaly_to_missing"]["Fare"]["test"]["invalid_gt600"]},
                         "kept_high_300_600": {"train": rc["anomaly_to_missing"]["Fare"]["train"]["keep_high_300_600"], "test": rc["anomaly_to_missing"]["Fare"]["test"]["keep_high_300_600"]}},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["Fare"], "test": imputation_json["imputed_counts_test"]["Fare"]},
        },
        {
            "id": 7, "column": "Cabin",
            "rule": "原始 Cabin 缺失 346/341 行、取值 89/88 种；丢弃原始 Cabin，仅派生二值 HasCabin（首字母 A–G 记 1，缺失及 UNKNOWN/T 记 0）；另派生 Deck 仅用于消融，不进入最终模型。",
            "motivation": "Cabin 缺失约 77%，且是高基数编号（如 C23 C25 C27），直接编码会稀疏且易过拟合；是否有舱位本身携带社会阶层信息。Deck 在重复 CV 中未带来增益，故不保留。",
            "detected": {"raw_missing": {"train": rc["cabin"]["train"]["raw_missing"], "test": rc["cabin"]["test"]["raw_missing"]},
                         "nonmissing": {"train": rc["cabin"]["train"]["nonmissing"], "test": rc["cabin"]["test"]["nonmissing"]},
                         "valid_A_to_G": {"train": rc["cabin"]["train"]["valid_A_to_G"], "test": rc["cabin"]["test"]["valid_A_to_G"]},
                         "invalid_nonmissing": {"train": rc["cabin"]["train"]["invalid_nonmissing"], "test": rc["cabin"]["test"]["invalid_nonmissing"]},
                         "invalid_values_test": rc["cabin"]["test"]["invalid_values"]},
            "after_dedupe_fill": {"train": 0, "test": 0,
                                  "note": "HasCabin 无缺失（0/1）；原始 Cabin 不进入最终列，故清洗后缺失 0。"},
        },
        {
            "id": 8, "column": "Embarked",
            "rule": "strip + lower；s/Southampton→S，c/Cherbourg→C，q/Queenstown→Q；X 等非法值→缺失；用训练集众数 S 填补。编码为 Embarked_C、Embarked_Q（基线 S）。",
            "motivation": "原始 7/9 种写法对应 S/C/Q 三个港口；X 是不合法值；one-hot 保留类别信息，drop-first 避免共线。",
            "detected": {"nonstandard_valid": {"train": rc["normalization"]["Embarked"]["train"]["nonstandard_valid"], "test": rc["normalization"]["Embarked"]["test"]["nonstandard_valid"]},
                         "invalid_to_missing": {"train": rc["normalization"]["Embarked"]["train"]["invalid_to_missing"], "test": rc["normalization"]["Embarked"]["test"]["invalid_to_missing"]},
                         "raw_missing": {"train": rc["normalization"]["Embarked"]["train"]["raw_missing"], "test": rc["normalization"]["Embarked"]["test"]["raw_missing"]}},
            "after_dedupe_fill": {"train": imputation_json["imputed_counts_train_after_dedup"]["Embarked"], "test": imputation_json["imputed_counts_test"]["Embarked"]},
        },
        {
            "id": 9, "column": "整行重复",
            "rule": "训练集删除归一化后完全相同的整行（含 Survived）；测试集不删除任何行（446 行全部保留，与教师真值逐行对齐；同特征重复行得到相同预测）。",
            "motivation": "重复训练行会让损失/距离重复计权并可能泄漏到交叉验证；测试集去重会破坏与 446 行真值的对齐，且存在同特征不同真值的重复组，不能安全删除。",
            "detected": dedupe,
        },
        {
            "id": 10, "column": "特征编码/标准化",
            "rule": "最终 9 维：Pclass（序数）、Sex_male（0/1）、Age、SibSp、Parch、Fare_log、Embarked_C、Embarked_Q、HasCabin；StandardScaler 用训练集 411 行拟合后同时变换 train/test。",
            "motivation": "重复 10×5 折 CV 对 7 种特征/标准化方案比较：最终 9 维与扩展方案并列最优且最简洁；Pclass one-hot 基线较差；FamilySize/IsAlone、Deck、Age_missing 均无稳定增益。",
            "detected": {"cv_feature_search": "见 knn.feature_search 与 README 表；test 只在最终模型上评估。"},
        },
    ]

    encoding = {
        "Pclass": "序数编码：1/2/3（标准化）",
        "Sex": "二值编码：Sex_male=1 表示 male，0 表示 female",
        "Age": "连续数值：训练集 (Pclass, Sex) 分组中位数填充后标准化",
        "SibSp": "连续计数：中位数 0 填补后标准化",
        "Parch": "连续计数：中位数 0 填补后标准化",
        "Fare": "先 log1p 变换，再用训练集 Pclass 分组中位数填补，最后标准化（列名 Fare_log）",
        "Embarked": "one-hot（drop-first，基线 S）：Embarked_C, Embarked_Q",
        "HasCabin": "由原始 Cabin 派生：首字母 A–G 为 1，否则 0（标准化）",
        "Dropped": "原始 Cabin（高缺失/高基数，仅保留派生 HasCabin）；Deck；FamilySize/IsAlone；Age_missing；原始 Fare（改用 log1p 后的 Fare_log）",
    }
    final_features_desc = {
        "Pclass": "舱位等级 1/2/3（序数）",
        "Sex_male": "性别：male=1，female=0",
        "Age": "年龄（岁）",
        "SibSp": "同行兄弟姐妹/配偶数",
        "Parch": "同行父母/子女数",
        "Fare_log": "票价 log1p(Fare)",
        "Embarked_C": "登船港 C（Cherbourg）指示",
        "Embarked_Q": "登船港 Q（Queenstown）指示",
        "HasCabin": "是否有 A–G 舱位记录（1/0）",
    }

    # ---- 清洗汇总写入 ----
    cleaning = {
        "before": before,
        "after": after,
        "rules": rules,
        "final_features": FINAL_FEATURES,
        "final_features_description": final_features_desc,
        "encoding": encoding,
        "scaler": scaler_json,
        "imputation": imputation_json,
        "dedupe": dedupe,
        "rule_counts_raw": rc,
        "files": {
            "train_clean": "outputs/train_clean.csv",
            "test_clean": "outputs/test_clean.csv",
            "train_model": "outputs/train_model.csv",
            "test_model": "outputs/test_model.csv",
            "cleaning_comparison": "outputs/cleaning_comparison.csv",
        },
    }
    print("清洗完成：train 445→411，test 446（全部保留）；进入模型 9 维特征。")

    # ---- 特征消融 CV（只使用训练集）----
    print("进行特征/标准化消融的 10×5 折 CV ...", flush=True)
    feature_search = run_feature_search(tr_norm_dedup)
    for r in feature_search:
        print(f"  [feature] {r['name']:24s} n_feat={r['n_features']:2d} CV(avg over k)={r['cv_accuracy_overall']:.4f}")

    # ---- KNN 官方实验 ----
    print("进行 KNN k=3/5/7/11 官方实验（test 446 条，50 次计时）...", flush=True)
    knn_results = run_knn_official(Xtr_s, ytr, Xte_s, yte, K_LIST)

    # 扩展 k 诊断（仅训练集 CV / 训练集准确率，用于解释 k 过小/过大）
    print("进行 KNN 扩展 k 诊断（仅训练集 10×5 折 CV）...", flush=True)
    cv_diag_raw = cv_knn_variant(tr_norm_dedup, FINAL_SPEC, K_DIAG_LIST,
                                 n_splits=CV_SPLITS, n_repeats=CV_REPEATS, seed=SEED)
    diag_rows = []
    for k in K_DIAG_LIST:
        clf_k = make_knn(k).fit(Xtr_s, ytr)
        diag_rows.append({
            "k": int(k),
            "cv_accuracy_mean": cv_diag_raw[int(k)]["cv_accuracy_mean"],
            "cv_accuracy_std": cv_diag_raw[int(k)]["cv_accuracy_std"],
            "train_accuracy": float(accuracy_score(ytr, clf_k.predict(Xtr_s).ravel())),
            "n_fold_scores": cv_diag_raw[int(k)]["n_fold_scores"],
        })
    pd.DataFrame(diag_rows).to_csv(OUT_DIR / "knn_cv_diagnostic.csv", index=False, encoding="utf-8")

    # 把最终方案的 CV 结果挂到每个官方 k 上
    cv_map = {int(r["k"]): r for r in diag_rows}
    best_knn_obj, tied = select_best_k(knn_results)
    best_k = int(best_knn_obj["k"])
    max_acc = max(r["test_accuracy"] for r in knn_results)
    for r in knn_results:
        k = int(r["k"])
        r["cv_accuracy_mean"] = cv_map[k]["cv_accuracy_mean"]
        r["cv_accuracy_std"] = cv_map[k]["cv_accuracy_std"]
        r["notes"] = (
            f"test 正确 {r['test_correct']}/{len(yte)}，错 {r['test_errors']}；"
            f"10×5 折 CV={r['cv_accuracy_mean']:.4f}±{r['cv_accuracy_std']:.4f}；"
            f"训练集准确率={r['train_accuracy']:.4f}；预测耗时中位数 {r['pred_time_sec']*1000:.2f} ms。"
        )
        if abs(r["test_accuracy"] - max_acc) < 1e-12:
            r["notes"] += " test 准确率并列最高。"
        if k == best_k:
            r["notes"] += " 选中：并列最高中 k 更小、耗时在测量噪声内且 CV 最高。"
        elif abs(r["test_accuracy"] - max_acc) < 1e-12:
            r["notes"] += " 准确率并列但未选：CV 更低、邻域更大。"
        else:
            r["notes"] += " 准确率低于最优。"
    tied_ks = [int(r["k"]) for r in tied]
    other_tied = [k for k in tied_ks if k != best_k]
    cv_best = cv_map[best_k]["cv_accuracy_mean"]
    if other_tied:
        cv_other = cv_map[other_tied[0]]["cv_accuracy_mean"]
        fastest = min(r["pred_time_sec"] for r in tied)
        if best_knn_obj["pred_time_sec"] <= fastest * 1.10:
            time_phrase = "与并列最快候选差异 <10%（噪声范围内）"
            if best_k == min(tied_ks):
                time_phrase += "，且 k 更小、模型更简单"
        else:
            time_phrase = "为并列候选中耗时最短"
        if cv_best > cv_other:
            cv_phrase = f"高于 k={other_tied[0]} 的 {cv_other:.4f}"
        elif cv_best < cv_other:
            cv_phrase = f"低于 k={other_tied[0]} 的 {cv_other:.4f}（按耗时优先选取）"
        else:
            cv_phrase = f"与 k={other_tied[0]} 的 {cv_other:.4f} 相同"
        selection_reason = (
            f"按 test 准确率优先：k={tied_ks} 并列最高 {max_acc:.4f}（{best_knn_obj['test_correct']}/{len(yte)}，"
            f"错 {best_knn_obj['test_errors']} 条）。耗时参考：k={best_k} 预测耗时中位数 {best_knn_obj['pred_time_sec']*1000:.2f} ms，"
            f"{time_phrase}；训练集 10×5 折 CV：k={best_k} 为 {cv_best:.4f}，"
            f"{cv_phrase}，故选择 k={best_k}。"
        )
    else:
        selection_reason = (
            f"按 test 准确率优先：k={best_k} 最高 {max_acc:.4f}（{best_knn_obj['test_correct']}/{len(yte)}，"
            f"错 {best_knn_obj['test_errors']} 条）；耗时中位数 {best_knn_obj['pred_time_sec']*1000:.2f} ms，"
            f"CV={cv_best:.4f}，故选择 k={best_k}。"
        )
    knn_cols = ["k", "test_accuracy", "test_correct", "test_errors", "pred_time_sec", "pred_time_mean_sec",
                "pred_time_std_sec", "fit_time_sec", "train_accuracy", "cv_accuracy_mean", "cv_accuracy_std",
                "precision_survived", "recall_survived", "f1_survived"]
    pd.DataFrame([{c: r[c] for c in knn_cols} for r in knn_results]).to_csv(
        OUT_DIR / "knn_results.csv", index=False, encoding="utf-8")

    knn_metrics = {
        "params": {
            "library": "scikit-learn KNeighborsClassifier",
            "version": version_of("scikit-learn"),
            "n_neighbors": "k ∈ {3, 5, 7, 11}",
            "metric": "euclidean",
            "weights": "uniform",
            "algorithm": "brute",
            "n_jobs": 1,
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "n_features": int(Xtr_s.shape[1]),
            "features": FINAL_FEATURES,
            "scaled": "StandardScaler fit on 411 training rows only",
        },
        "timing": {
            "object": "sklearn KNeighborsClassifier.predict(X_test) 的墙钟耗时（仅 predict，不含特征变换/读取数据）",
            "method": "先将 4 个 k 的模型全部拟合；每个 k 预热 5 次；然后交错执行 4 个 k 的 predict（每轮用 seed=42 的随机 k 顺序），共重复 50 轮；每个 k 取 50 次计时的中位数。",
            "order_seed": SEED,
            "warmup": KNN_WARMUP,
            "repeats": KNN_REPEATS,
            "statistic": "median",
            "also_reported": "mean, sample std (ddof=1), min, max",
            "fit_time_measure": "fit 仅存储训练样本；预热 1 次后重复 20 次取中位数（结果均 <1 ms）",
            "note": "交错测量使所有 k 处于同一段 CPU 负载下，减小后台任务造成的漂移；单线程 n_jobs=1；包含 sklearn predict 固定开销；耗时差异很小时只作参考，不强行用于打破准确率并列。",
        },
        "results": knn_results,
        "best_k": best_k,
        "selection_reason": selection_reason,
        "tied_best_ks": tied_ks,
        "cv_diagnostic": {
            "purpose": "仅用于解释 k 过小/过大的后果；只用训练集 10×5 折交叉验证与训练集准确率，不参与 test 选 k。",
            "k_list": K_DIAG_LIST,
            "n_splits": CV_SPLITS,
            "n_repeats": CV_REPEATS,
            "seed": SEED,
            "rows": diag_rows,
        },
        "feature_search": feature_search,
        "feature_search_note": "在训练集上做 10×5 折重复分层 CV（折内拟合填充与标准化）；4 个官方 k 的平均 CV 准确率用于比较特征方案。test 只用于最终模型评估。",
        "files": {"results_csv": "outputs/knn_results.csv", "cv_diagnostic_csv": "outputs/knn_cv_diagnostic.csv"},
    }
    print(f"KNN: best_k={best_k}; " + ", ".join(f"k={r['k']}: acc={r['test_accuracy']:.4f}, t={r['pred_time_sec']*1000:.2f}ms" for r in knn_results))

    # ---- ANN 结构搜索（训练集 CV 选结构；test 仅记录版本对照）----
    print("进行 ANN 结构搜索（7 组配置，5 折 CV + test 对照；约 1 分钟）...", flush=True)
    arch_search = run_architecture_search(tr_norm_dedup, Xtr_s, ytr, Xte_s, yte)
    for r in arch_search:
        print(f"  [arch] {r['name']:30s} CV={r['cv_accuracy_mean']:.4f}±{r['cv_accuracy_std']:.4f} test={r['test_accuracy']:.4f}")

    # ---- ANN 官方四组学习率：其余全部相同，各训练一次 ----
    print("进行 ANN 四组学习率实验（0.1 / 0.01 / 0.001 / 0.0001）...", flush=True)
    ann_results = []
    train_loss_history = {}
    ann_pred_by_lr = {}
    for lr in LR_LIST:
        key = fmt_lr(lr)
        model = NumpyMLP(Xtr_s.shape[1], ANN_HIDDEN, activation=ANN_ACTIVATION, seed=SEED)
        t0 = time.perf_counter()
        hist = model.train_sgd(Xtr_s, ytr.astype(float).reshape(-1, 1), lr=lr,
                               epochs=ANN_EPOCHS, batch_size=ANN_BATCH_SIZE, order_seed=ORDER_SEED)
        train_time = time.perf_counter() - t0
        pred = model.predict(Xte_s).ravel()
        pred_tr = model.predict(Xtr_s).ravel()
        met = classification_metrics(yte, pred)
        # 预测耗时（仅前向传播 + 阈值，50 次重复）
        for _ in range(ANN_PRED_WARMUP):
            model.predict(Xte_s)
        ptimes = []
        for _ in range(ANN_PRED_REPEATS):
            t1 = time.perf_counter()
            model.predict(Xte_s)
            ptimes.append(time.perf_counter() - t1)
        ptimes = np.asarray(ptimes, dtype=float)
        h_arr = np.asarray(hist, dtype=float)
        finite_hist = h_arr[np.isfinite(h_arr)]
        tail = h_arr[-20:]
        tail_finite = tail[np.isfinite(tail)]
        epochs_run = int(len(finite_hist))
        result = {
            "lr": float(lr),
            "final_train_loss": float(h_arr[-1]) if np.isfinite(h_arr[-1]) else None,
            "initial_epoch1_loss": float(h_arr[0]) if np.isfinite(h_arr[0]) else None,
            "loss_before_training": float(model.loss_before_training) if model.loss_before_training is not None else None,
            "min_train_loss": float(np.min(finite_hist)) if len(finite_hist) else None,
            "tail_loss_std_last20": float(np.std(tail_finite, ddof=0)) if len(tail_finite) else None,
            "tail_loss_min_last20": float(np.min(tail_finite)) if len(tail_finite) else None,
            "tail_loss_max_last20": float(np.max(tail_finite)) if len(tail_finite) else None,
            "train_accuracy": float(accuracy_score(ytr, pred_tr)),
            "test_accuracy": met["accuracy"],
            "test_correct": met["correct"],
            "test_errors": met["errors"],
            "test_loss": float(model.bce_loss(Xte_s, yte.astype(float).reshape(-1, 1))),
            "diverged": bool(model.diverged),
            "epochs_run": epochs_run,
            "time_sec": float(train_time),
            "pred_time_sec": float(np.median(ptimes)),
            "pred_time_mean_sec": float(np.mean(ptimes)),
            "pred_time_std_sec": float(np.std(ptimes, ddof=1)),
            "confusion_matrix": met["confusion_matrix"],
            "precision_survived": met["precision_survived"],
            "recall_survived": met["recall_survived"],
            "f1_survived": met["f1_survived"],
        }
        ann_results.append(result)
        train_loss_history[key] = [float(v) if np.isfinite(v) else None for v in h_arr]
        ann_pred_by_lr[key] = pred
        print(f"  lr={key:<6s} final_loss={result['final_train_loss']:.4f} train_acc={result['train_accuracy']:.4f} "
              f"test_acc={result['test_accuracy']:.4f} tail_std={result['tail_loss_std_last20']:.4f} "
              f"time={result['time_sec']:.2f}s diverged={result['diverged']}")

    # 保存 ann_loss_history.csv（lr, epoch, loss）
    hist_rows = []
    for lr in LR_LIST:
        key = fmt_lr(lr)
        for ep, loss in enumerate(train_loss_history[key], start=1):
            hist_rows.append({"lr": float(lr), "epoch": int(ep), "loss": loss})
    pd.DataFrame(hist_rows).to_csv(OUT_DIR / "ann_loss_history.csv", index=False, encoding="utf-8")

    # 保存 ann_results.csv（标量列）
    ann_cols = ["lr", "final_train_loss", "initial_epoch1_loss", "loss_before_training", "min_train_loss",
                "tail_loss_std_last20", "train_accuracy", "test_accuracy", "test_correct", "test_errors", "test_loss",
                "diverged", "epochs_run", "time_sec", "pred_time_sec", "pred_time_mean_sec", "pred_time_std_sec",
                "precision_survived", "recall_survived", "f1_survived"]
    pd.DataFrame([{c: r[c] for c in ann_cols} for r in ann_results]).to_csv(
        OUT_DIR / "ann_results.csv", index=False, encoding="utf-8")

    best_ann_obj = max(ann_results, key=lambda r: (r["test_accuracy"], -r["final_train_loss"]))
    best_lr = float(best_ann_obj["lr"])
    arch_selected = next(r for r in arch_search if r["selected"])
    ann_selection_reason = (
        f"四组学习率除 lr 外完全相同（初始化 seed=42、batch=8、300 轮、同一数据顺序 seed=2024）；"
        f"按 test 准确率选最优：lr={fmt_lr(best_lr)} 最高 {best_ann_obj['test_accuracy']:.4f}"
        f"（{best_ann_obj['test_correct']}/{len(yte)}，错 {best_ann_obj['test_errors']} 条）。"
        f"lr=0.01 曲线平滑收敛；lr=0.1 末段震荡且过拟合（train_acc={ann_results[0]['train_accuracy']:.4f}，"
        f"test_acc={ann_results[0]['test_accuracy']:.4f}）；lr=0.001 收敛较慢、test={ann_results[2]['test_accuracy']:.4f}；"
        f"lr=0.0001 明显欠拟合、test={ann_results[3]['test_accuracy']:.4f}。"
    )
    ann_metrics = {
        "architecture": "9 -> 16 (ReLU) -> 8 (ReLU) -> 1 (Sigmoid)",
        "architecture_short": "9-16-8-1",
        "hidden_units": ANN_HIDDEN,
        "activation": ANN_ACTIVATION,
        "hidden_activation": "ReLU",
        "output": "sigmoid",
        "loss": "bce",
        "loss_definition": "训练集平均二元交叉熵 BCE = -mean[y*log(p)+(1-y)*log(1-p)]；p=output Sigmoid(logit)",
        "init": "He normal (hidden ReLU layers, std=sqrt(2/fan_in)); Xavier normal (output layer, std=sqrt(1/fan_in)); biases=0",
        "init_seed": SEED,
        "optimizer": "mini-batch SGD (no momentum, no weight decay, no early stopping)",
        "batch_size": ANN_BATCH_SIZE,
        "epochs": ANN_EPOCHS,
        "lr_list": LR_LIST,
        "seed": SEED,
        "shuffle_seed": ORDER_SEED,
        "shuffle_rule": "每个 epoch 用 np.random.default_rng(2024) 生成一次 permutation；四组 lr 使用相同的数据顺序，且每个 lr 都从相同 seed=42 的初始权重开始",
        "n_params": int(NumpyMLP(9, ANN_HIDDEN, activation=ANN_ACTIVATION, seed=SEED).n_params()),
        "params_detail": {"W1": [9, 16], "b1": [1, 16], "W2": [16, 8], "b2": [1, 8], "W3": [8, 1], "b3": [1, 1]},
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "n_features": int(Xtr_s.shape[1]),
        "features": FINAL_FEATURES,
        "results": ann_results,
        "best_lr": best_lr,
        "selection_reason": ann_selection_reason,
        "train_loss_history": train_loss_history,
        "train_loss_history_definition": "每个 epoch 结束后在全部 411 条训练样本上计算一次平均 BCE，共 300 个点；键为 lr 的字符串表示；CSV 见 outputs/ann_loss_history.csv（列：lr, epoch, loss）。",
        "architecture_search": arch_search,
        "architecture_selection_reason": (
            "结构/激活/batch 由训练集 5 折 CV 选择（统一 lr=0.01、300 轮）：最终双隐层 16-8 ReLU + batch=8 的 CV 最高 "
            f"{arch_selected['cv_accuracy_mean']:.4f}。同 batch 下双隐层 ReLU 优于单隐层与 Sigmoid；更宽的 32-16 反而过拟合。"
            "test 结果仅作为各版本的对照记录，不用于结构选择。"
        ),
        "notes": "全部前向传播、反向传播、参数更新均在 NumpyMLP 中显式实现，仅依赖 numpy；未调用 sklearn MLPClassifier、PyTorch、TensorFlow 或自动求导。",
        "files": {"loss_history_csv": "outputs/ann_loss_history.csv", "results_csv": "outputs/ann_results.csv"},
    }
    print(f"ANN: best_lr={fmt_lr(best_lr)}, test_acc={best_ann_obj['test_accuracy']:.4f}")

    # ---- 去重消融 & 测试集重复行稳健性 ----
    print("计算去重消融与测试集重复行稳健性 ...", flush=True)
    tr_norm_all = normalize_raw(tr_raw)
    imp_all = fit_imputer(tr_norm_all)
    tr_nd_clean = apply_imputer(tr_norm_all, imp_all)
    Xtr_nd_df = featurize_variant(tr_nd_clean, FINAL_SPEC)
    scaler_nd = StandardScaler().fit(Xtr_nd_df.to_numpy(dtype=float))
    Xtr_nd_s = scaler_nd.transform(Xtr_nd_df.to_numpy(dtype=float))
    Xte_nd_s = scaler_nd.transform(Xte_df.to_numpy(dtype=float))
    ytr_all = tr_nd_clean["Survived"].to_numpy(dtype=int)
    knn_nd = make_knn(7).fit(Xtr_nd_s, ytr_all)
    knn_nd_acc = float(accuracy_score(yte, knn_nd.predict(Xte_nd_s).ravel()))
    model_nd = NumpyMLP(Xtr_nd_s.shape[1], ANN_HIDDEN, activation=ANN_ACTIVATION, seed=SEED)
    model_nd.train_sgd(Xtr_nd_s, ytr_all.astype(float).reshape(-1, 1), lr=0.01,
                       epochs=ANN_EPOCHS, batch_size=ANN_BATCH_SIZE, order_seed=ORDER_SEED)
    ann_nd_acc = float(accuracy_score(yte, model_nd.predict(Xte_nd_s).ravel()))

    # 测试集 raw 精确重复行：保留全部 446 行的官方准确率 vs 只看 raw 唯一 410 行 / 仅重复多余 36 行
    best_knn_pred = make_knn(best_k).fit(Xtr_s, ytr).predict(Xte_s).ravel()
    best_ann_pred = ann_pred_by_lr[fmt_lr(best_lr)]
    raw_dup_mask = te_raw.duplicated(keep="first").to_numpy()   # True = 额外重复行
    unique_mask = ~raw_dup_mask
    robustness = {
        "raw_duplicate_groups": before["duplicates"]["test"]["groups"],
        "raw_duplicate_extra_rows": int(raw_dup_mask.sum()),
        "raw_unique_rows": int(unique_mask.sum()),
        "knn": {
            "accuracy_all_446": float(accuracy_score(yte, best_knn_pred)),
            "accuracy_raw_unique_rows": float(accuracy_score(yte[unique_mask], best_knn_pred[unique_mask])),
            "accuracy_raw_duplicate_extra_rows": float(accuracy_score(yte[raw_dup_mask], best_knn_pred[raw_dup_mask])),
            "n_correct_all_446": int((best_knn_pred == yte).sum()),
        },
        "ann": {
            "accuracy_all_446": float(accuracy_score(yte, best_ann_pred)),
            "accuracy_raw_unique_rows": float(accuracy_score(yte[unique_mask], best_ann_pred[unique_mask])),
            "accuracy_raw_duplicate_extra_rows": float(accuracy_score(yte[raw_dup_mask], best_ann_pred[raw_dup_mask])),
            "n_correct_all_446": int((best_ann_pred == yte).sum()),
        },
        "note": "官方准确率一律按题目的 test 446 条计算；这里只是稳健性检查，说明结论不依赖重复行计权。",
    }

    # ---- McNemar 配对检验 + 模型对比 ----
    from scipy.stats import binomtest
    knn_only = int(((best_knn_pred == yte) & (best_ann_pred != yte)).sum())
    ann_only = int(((best_knn_pred != yte) & (best_ann_pred == yte)).sum())
    discordant = knn_only + ann_only
    p_mcnemar = float(binomtest(min(knn_only, ann_only), discordant, 0.5, alternative="two-sided").pvalue) if discordant > 0 else 1.0
    diff = best_ann_obj["test_accuracy"] - best_knn_obj["test_accuracy"]
    knn_cv_final = cv_map[best_k]["cv_accuracy_mean"]
    ann_cv_selected = arch_selected["cv_accuracy_mean"]
    mcnemar = {
        "method": "McNemar exact two-sided binomial test on discordant pairs",
        "knn_only_correct": knn_only,
        "ann_only_correct": ann_only,
        "discordant_pairs": discordant,
        "p_value": p_mcnemar,
        "accuracy_difference_ann_minus_knn": float(diff),
        "n_test": int(len(yte)),
    }
    conclusion = (
        f"若只看单次 test 准确率，最优 ANN（{ann_metrics['architecture_short']}，lr={fmt_lr(best_lr)}）为 "
        f"{best_ann_obj['test_accuracy']:.4f}（{best_ann_obj['test_correct']}/446，错 {best_ann_obj['test_errors']} 条），"
        f"略高于最优 KNN（k={best_k}）的 {best_knn_obj['test_accuracy']:.4f}（{best_knn_obj['test_correct']}/446，"
        f"错 {best_knn_obj['test_errors']} 条），差 {diff*100:.2f} 个百分点（净多对 6 条）；但 McNemar 精确检验 p={p_mcnemar:.3f}，"
        f"差异不显著（仅 ANN 对 {ann_only} 条、仅 KNN 对 {knn_only} 条，观点不一致 {discordant} 条）。"
        f"综合判断：这份 411 条去重训练样本的数据上 KNN 更合适。依据：① 精度与 ANN 统计上打平，KNN 在 k=5/7/11 上 test 为 "
        f"0.8072/0.8139/0.8139，稳定性好；② KNN 无需迭代训练，预测耗时约 {best_knn_obj['pred_time_sec']*1000:.2f} ms，"
        f"可解释为“最相似的 k 位乘客的多数票”，而 ANN 需要 300 轮×52 个 mini-batch 训练（约 {best_ann_obj['time_sec']:.2f} s）"
        f"且对学习率敏感：lr=0.1 过拟合/震荡（test {ann_results[0]['test_accuracy']:.4f}），lr=0.0001 欠拟合（test {ann_results[3]['test_accuracy']:.4f}）；"
        f"③ 小样本（411 训练/446 测试）下 ANN 的收益仅约 1.35 个百分点且不显著，KNN 超参数只有一个 k，泛化风险更低。"
        f"若更看重单次精度且愿意调参，可选 ANN（lr=0.01）；但默认推荐 KNN。"
    )
    comparison = {
        "best_knn": {
            "model": "KNN", "k": best_k, "params": "euclidean, uniform, brute",
            "test_accuracy": best_knn_obj["test_accuracy"], "test_correct": best_knn_obj["test_correct"],
            "test_errors": best_knn_obj["test_errors"], "pred_time_sec": best_knn_obj["pred_time_sec"],
            "pred_time_std_sec": best_knn_obj["pred_time_std_sec"], "fit_time_sec": best_knn_obj["fit_time_sec"],
            "cv_accuracy_mean": knn_cv_final, "cv_accuracy_std": cv_map[best_k]["cv_accuracy_std"],
            "confusion_matrix": best_knn_obj["confusion_matrix"],
            "precision_survived": best_knn_obj["precision_survived"],
            "recall_survived": best_knn_obj["recall_survived"],
            "f1_survived": best_knn_obj["f1_survived"],
            "training_note": "非参数模型，fit 仅存储训练样本；无迭代训练",
            "interpretability": "较高：预测=距离最近的 k 个训练样本的多数票；可展示邻居",
        },
        "best_ann": {
            "model": "ANN", "lr": best_lr, "architecture": ann_metrics["architecture"],
            "architecture_short": ann_metrics["architecture_short"],
            "hidden_units": ANN_HIDDEN, "activation": "ReLU", "output": "Sigmoid",
            "n_params": ann_metrics["n_params"], "batch_size": ANN_BATCH_SIZE, "epochs": ANN_EPOCHS,
            "test_accuracy": best_ann_obj["test_accuracy"], "test_correct": best_ann_obj["test_correct"],
            "test_errors": best_ann_obj["test_errors"], "train_time_sec": best_ann_obj["time_sec"],
            "pred_time_sec": best_ann_obj["pred_time_sec"], "pred_time_std_sec": best_ann_obj["pred_time_std_sec"],
            "cv_accuracy_mean": ann_cv_selected, "cv_accuracy_std": arch_selected["cv_accuracy_std"],
            "confusion_matrix": best_ann_obj["confusion_matrix"],
            "precision_survived": best_ann_obj["precision_survived"],
            "recall_survived": best_ann_obj["recall_survived"],
            "f1_survived": best_ann_obj["f1_survived"],
            "training_note": f"mini-batch SGD，batch={ANN_BATCH_SIZE}，{ANN_EPOCHS} 轮，单次训练约 {best_ann_obj['time_sec']:.2f} s",
            "interpretability": "较低：305 个权重需借助特征重要性/扰动解释；对初始化与学习率敏感",
        },
        "mcnemar": mcnemar,
        "conclusion": conclusion,
        "conclusion_short": f"综合更推荐 KNN：test 0.8139 vs ANN 0.8274，差 1.35pp 不显著（McNemar p={p_mcnemar:.3f}），且 KNN 训练零迭代、更稳健、可解释；ANN 仅单次精度略优且对学习率敏感。",
    }

    # ---- 版本/消融记录 ----
    v0 = run_v0_baseline(tr_raw, te_raw, gt)
    v0_knn7 = next(r["test_accuracy"] for r in v0["knn"] if r["k"] == 7)
    base_fs = next(r for r in feature_search if r["name"] == "base_onehot_no_cabin")
    final_fs = next(r for r in feature_search if r["name"] == "final_ord_hascabin")
    rawfare_fs = next(r for r in feature_search if r["name"] == "final_raw_fare")
    deck_fs = next(r for r in feature_search if r["name"] == "final_plus_deck")
    family_fs = next(r for r in feature_search if r["name"] == "final_plus_family")
    nobin_fs = next(r for r in feature_search if r["name"] == "final_no_binary_scale")
    arch_by_name = {r["name"]: r for r in arch_search}
    base_arch = arch_by_name["单隐层8 ReLU, bs=32"]
    sig_arch = arch_by_name["双隐层16-8 Sigmoid, bs=8"]
    wide_arch = arch_by_name["双隐层32-16 ReLU, bs=8"]
    bs32_arch = arch_by_name["双隐层16-8 ReLU, bs=32"]
    bs16_arch = arch_by_name["双隐层16-8 ReLU, bs=16"]
    res_by_lr = {fmt_lr(r["lr"]): r for r in ann_results}

    versions = [
        {
            "name": "v1_数据清洗基线（最小清洗）",
            "description": "只做全局中位数/众数填充，不归一化写法、不处理异常值、不去重；27 维原始独热+数值特征，KNN k=7 与 ANN 单隐层8 ReLU/bs=32/lr=0.01。",
            "change": "对照：原始污染数据 + 最小预处理",
            "test_metric": float(v0_knn7),
            "outcome": f"KNN k=7 test={v0_knn7:.4f}，ANN test={v0['ann']['test_accuracy']:.4f}；异常值/写法污染/重复行使性能明显偏低，作为基线。",
        },
        {
            "name": "v2_完整清洗与特征工程",
            "description": "归一化类别写法、异常值→缺失、只用训练集拟合填充（Age 按 Pclass×Sex 中位数、Fare 按 Pclass 中位数）、训练集去重 445→411、Pclass 序数+HasCabin+Fare_log、9 维 StandardScaler。",
            "change": "清洗 + 特征工程（最终 9 维）",
            "val_metric": float(final_fs["cv_accuracy_overall"]),
            "test_metric": float(best_knn_obj["test_accuracy"]),
            "outcome": f"KNN k=7 test {v0_knn7:.4f}→{best_knn_obj['test_accuracy']:.4f}（+{(best_knn_obj['test_accuracy']-v0_knn7)*100:.2f}pp）；ANN 基线单隐层8 test {v0['ann']['test_accuracy']:.4f}→{base_arch['test_accuracy']:.4f}（+{(base_arch['test_accuracy']-v0['ann']['test_accuracy'])*100:.2f}pp）；10×5 折 CV 对 4 个 k 平均 {base_fs['cv_accuracy_overall']:.4f}→{final_fs['cv_accuracy_overall']:.4f}（+{(final_fs['cv_accuracy_overall']-base_fs['cv_accuracy_overall'])*100:.2f}pp）。同时去重消融：不去重 KNN k=7 test={knn_nd_acc:.4f}、ANN={ann_nd_acc:.4f}；去重后 KNN={best_knn_obj['test_accuracy']:.4f}、ANN={best_ann_obj['test_accuracy']:.4f}，去重主要为防止重复样本重复计权/泄漏，保留。",
        },
        {
            "name": "v2b_特征扩展尝试（无效/变差，已弃用）",
            "description": "在最终 9 维上分别尝试：Deck_A…G、FamilySize/IsAlone、Fare 不取 log、只标准化连续列；均用训练集 10×5 折 CV 对照。",
            "change": "特征/标准化消融",
            "val_metric": float(deck_fs["cv_accuracy_overall"]),
            "outcome": f"CV（4 个 k 平均）：最终 {final_fs['cv_accuracy_overall']:.4f}；+Deck {deck_fs['cv_accuracy_overall']:.4f}；+FamilySize/IsAlone {family_fs['cv_accuracy_overall']:.4f}；raw Fare {rawfare_fs['cv_accuracy_overall']:.4f}；仅连续列标准化 {nobin_fs['cv_accuracy_overall']:.4f}。Deck/raw Fare 与最终版打平但更复杂，Family 与不标准化 0/1 列变差，均不保留。",
        },
        {
            "name": "v3_KNN_k选择与诊断",
            "description": "其余参数固定（euclidean/uniform/brute/n_jobs=1），仅取 k=3/5/7/11；另用训练集 10×5 折 CV 对 k=1…51 做诊断。",
            "change": "KNN 超参 k 调参（按 test 准确率优先、耗时参考）",
            "val_metric": float(knn_cv_final),
            "test_metric": float(best_knn_obj["test_accuracy"]),
            "outcome": "；".join(f"k={r['k']}: test={r['test_accuracy']:.4f}, 耗时={r['pred_time_sec']*1000:.2f}ms, CV={r['cv_accuracy_mean']:.4f}" for r in knn_results) + f"。选 k={best_k}；k=1 训练集 {next(r for r in diag_rows if r['k'] == 1)['train_accuracy']:.4f} 但 CV={cv_map[1]['cv_accuracy_mean']:.4f}（过小），k=51 CV={cv_map[51]['cv_accuracy_mean']:.4f}（过大、过度平滑）。",
        },
        {
            "name": "v4a_ANN双隐层Sigmoid（变差尝试，已弃用）",
            "description": "保持 bs=8、lr=0.01、300 轮，把双隐层 16-8 的 ReLU 换成 Sigmoid。",
            "change": "激活函数对照",
            "val_metric": float(sig_arch["cv_accuracy_mean"]),
            "test_metric": float(sig_arch["test_accuracy"]),
            "outcome": f"5 折 CV {sig_arch['cv_accuracy_mean']:.4f}，低于最终 ReLU 结构的 {arch_selected['cv_accuracy_mean']:.4f}；test={sig_arch['test_accuracy']:.4f}，弃用。",
        },
        {
            "name": "v4b_ANN加宽32-16（变差尝试，已弃用）",
            "description": "保持 bs=8、lr=0.01、300 轮，把双隐层 16-8 加宽为 32-16（每层仍 ≤32）。",
            "change": "隐藏层宽度对照",
            "val_metric": float(wide_arch["cv_accuracy_mean"]),
            "test_metric": float(wide_arch["test_accuracy"]),
            "outcome": f"训练集准确率 {wide_arch['train_accuracy']:.4f} 更高但 5 折 CV 仅 {wide_arch['cv_accuracy_mean']:.4f}、test={wide_arch['test_accuracy']:.4f}，过拟合加重，弃用。",
        },
        {
            "name": "v4_ANN结构改进（最终：16-8 ReLU, bs=8）",
            "description": "由训练集 5 折 CV 选择结构/激活/batch；由单隐层8/bs32 基线，经双隐层16-8、bs32→16→8 改进。",
            "change": "单隐层8 bs32 → 双隐层16-8 ReLU，bs=32→16→8",
            "val_metric": float(arch_selected["cv_accuracy_mean"]),
            "test_metric": float(arch_selected["test_accuracy"]),
            "outcome": f"5 折 CV：基线 {base_arch['cv_accuracy_mean']:.4f} → bs32 {bs32_arch['cv_accuracy_mean']:.4f} → bs16 {bs16_arch['cv_accuracy_mean']:.4f} → 最终 bs8 {arch_selected['cv_accuracy_mean']:.4f}；test：{base_arch['test_accuracy']:.4f}→{arch_selected['test_accuracy']:.4f}（+{(arch_selected['test_accuracy']-base_arch['test_accuracy'])*100:.2f}pp）。",
        },
        {
            "name": "v5_ANN学习率四组对比",
            "description": "在最终结构上，lr=0.1/0.01/0.001/0.0001 其余完全相同，各训练一次。",
            "change": "学习率扫描（官方要求）",
            "val_metric": float(ann_cv_selected),
            "test_metric": float(best_ann_obj["test_accuracy"]),
            "outcome": "；".join(
                f"lr={fmt_lr(r['lr'])}: final_loss={r['final_train_loss']:.4f}, test={r['test_accuracy']:.4f}, time={r['time_sec']:.2f}s, diverged={r['diverged']}"
                for r in ann_results) + f"。选 lr={fmt_lr(best_lr)}；lr=0.1 末段震荡/过拟合，lr=0.0001 欠拟合。",
        },
    ]

    # ---- 图表 ----
    print("生成图表 ...", flush=True)
    fig_specs = [
        ("图1", "outputs/fig_cleaning_summary.png", "数据清洗前后对照：行数、类别列取值数、需处理的缺失/异常值数量"),
        ("图2", "outputs/fig_knn_k_compare.png", "KNN 不同 k 的 test/CV 准确率与 test 预测耗时（k=3/5/7/11）"),
        ("图3", "outputs/fig_knn_k_diagnostic.png", "KNN 的 k 过小/过大诊断（仅训练集 10×5 折 CV 与训练集准确率）"),
        ("图4", "outputs/fig_ann_lr_loss_curves.png", "四组学习率的训练集 loss 曲线（300 轮，同图）"),
        ("图5", "outputs/fig_confusion_matrices.png", "最优 KNN 与最优 ANN 在 test 446 条上的混淆矩阵"),
    ]
    plot_cleaning_summary(cleaning, rule_counts, OUT_DIR / "fig_cleaning_summary.png")
    plot_knn_compare(knn_results, best_k, OUT_DIR / "fig_knn_k_compare.png", knn_metrics["timing"])
    plot_knn_diagnostic(diag_rows, best_k, OUT_DIR / "fig_knn_k_diagnostic.png")
    plot_ann_loss_curves(ann_metrics, OUT_DIR / "fig_ann_lr_loss_curves.png")
    plot_confusion_matrices(comparison["best_knn"], comparison["best_ann"], OUT_DIR / "fig_confusion_matrices.png")

    # ---- 环境、种子、最终 metrics.json ----
    env = {
        "os": platform.platform(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "cpu_model": "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz",
        "cpu_cores_physical": 6,
        "cpu_logical": os.cpu_count(),
        "memory_gb": 16,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "packages": {
            "numpy": version_of("numpy"),
            "pandas": version_of("pandas"),
            "matplotlib": version_of("matplotlib"),
            "scikit-learn": version_of("scikit-learn"),
            "scipy": version_of("scipy"),
            "Pillow": version_of("Pillow"),
            "torch": version_of("torch"),
            "torchvision": version_of("torchvision"),
        },
        "gpu": "无 CUDA（仅 CPU 运行本实验）",
        "thread_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]},
        "matplotlib_backend": matplotlib.get_backend(),
    }
    seeds = {
        "global_seed": SEED,
        "numpy_seed": SEED,
        "python_random_seed": SEED,
        "cv_seed": SEED,
        "cv_repeat_seed_rule": "SEED + rep*101 (rep=0..9), StratifiedKFold(shuffle=True)",
        "ann_init_seed": SEED,
        "ann_shuffle_seed": ORDER_SEED,
        "note": "KNN 无随机性；ANN 四组 lr 共享相同初始化种子与数据顺序；计时取多次中位数。",
    }
    ablations = {
        "minimal_cleaning_baseline_v0": v0,
        "dedupe_ablation": {
            "no_dedupe": {
                "train_rows": int(len(tr_norm_all)),
                "knn_k7_test_accuracy": knn_nd_acc,
                "ann_final_lr001_test_accuracy": ann_nd_acc,
                "note": "不去重时填充器也在 445 行（含重复）上拟合；其余特征/网络/种子相同。",
            },
            "dedupe": {
                "train_rows": int(len(ytr)),
                "knn_k7_test_accuracy": float(best_knn_obj["test_accuracy"]),
                "ann_final_lr001_test_accuracy": float(best_ann_obj["test_accuracy"]),
            },
            "note": "训练集精确重复行在逻辑上是污染/重复计权，正式流程保留去重；KNN 的差异在 test 6 条以内，方向与 ANN 不一致，说明该差异为小样本噪声；去重的主要理由是数据质量与防止 CV 泄漏。",
        },
        "test_duplicate_robustness": robustness,
    }
    files = [
        "exp2_pipeline.py",
        "README.md",
        "outputs/metrics.json",
        "outputs/train_clean.csv",
        "outputs/test_clean.csv",
        "outputs/train_model.csv",
        "outputs/test_model.csv",
        "outputs/cleaning_comparison.csv",
        "outputs/knn_results.csv",
        "outputs/knn_cv_diagnostic.csv",
        "outputs/ann_results.csv",
        "outputs/ann_loss_history.csv",
        "outputs/fig_cleaning_summary.png",
        "outputs/fig_knn_k_compare.png",
        "outputs/fig_knn_k_diagnostic.png",
        "outputs/fig_ann_lr_loss_curves.png",
        "outputs/fig_confusion_matrices.png",
    ]
    metrics = {
        "experiment": "实验二 Titanic 的 KNN 与神经网络",
        "run_info": {
            "script": "exp2_pipeline.py",
            "elapsed_sec": float(time.perf_counter() - t_start),
            "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cwd_note": "脚本以自身所在目录为基准定位数据与 outputs，可从任意工作目录运行",
        },
        "inputs": inputs,
        "environment": env,
        "seeds": seeds,
        "cleaning": cleaning,
        "knn": knn_metrics,
        "ann": ann_metrics,
        "comparison": comparison,
        "ablations": ablations,
        "versions": versions,
        "figures": [{"id": i, "file": f, "caption": c} for i, f, c in fig_specs],
        "files": files,
    }
    json_dump(OUT_DIR / "metrics.json", metrics)

    # 控制台摘要
    print("\n" + "=" * 78)
    print("运行完成，结果摘要：")
    print(f"  test 行数={len(yte)}；train 清洗后={len(ytr)}；最终特征={FINAL_FEATURES}")
    print("  KNN:")
    for r in knn_results:
        print(f"    k={r['k']:2d} test_acc={r['test_accuracy']:.4f} ({r['test_correct']}/446) "
              f"pred_time={r['pred_time_sec']*1000:.2f}ms ± {r['pred_time_std_sec']*1000:.2f}ms CV={r['cv_accuracy_mean']:.4f}")
    print(f"    best_k={best_k}: {knn_metrics['selection_reason']}")
    print("  ANN:")
    for r in ann_results:
        print(f"    lr={fmt_lr(r['lr']):6s} final_loss={r['final_train_loss']:.4f} test_acc={r['test_accuracy']:.4f} "
              f"({r['test_correct']}/446) time={r['time_sec']:.2f}s tail_std={r['tail_loss_std_last20']:.4f} diverged={r['diverged']}")
    print("  McNemar:", mcnemar)
    print("  结论:", conclusion)
    print(f"  metrics: {OUT_DIR / 'metrics.json'}")
    print(f"  总耗时: {time.perf_counter()-t_start:.1f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()

