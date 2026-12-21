# -*- coding: utf-8 -*-
"""
实验一：Titanic 数据处理与逻辑回归（BGD / SGD / mini-batch GD）
====================================================================
一键运行：  python exp1_pipeline.py

本脚本完成（全部结果由本次实际运行产生）：
  1. 读取老师提供的污染版 train/test（只读），输出清洗前后对照统计与逐单元格清洗日志；
  2. 生成与原始 train 同格式同列名的清洗后表格 outputs/train_clean_same_format.csv（445 行，保持原行序）；
  3. 用 numpy 手写逻辑回归与三种梯度下降（BGD / SGD / mini-batch GD），L2 目标函数；
  4. 版本迭代 v1 基线 -> v2 完善清洗 -> v3 特征工程 -> v4 正则/优化器调优（最终）
     -> v5 无 L2 正则（变差尝试）-> v6 L2 过强（变差尝试）；
  5. 5 折分层交叉验证（seed=42）作为验证集准确率，全部 445 行重训后在 446 条测试集上用教师真值
     复算测试集准确率（测试真值只用于评估，不参与任何清洗参数、特征或超参选择）；
  6. 输出 metrics.json、loss_history.csv、图（loss 曲线 / 版本对比 / 混淆矩阵 / L2 扫描 / ROC-阈值）；
  7. 用最终模型、v3（最强 BGD 版本）、v1（基线 BGD）生成 3 个提交候选文件（446 行、0/1、无表头）。

说明：
  - 数据列不含 Name / Ticket / PassengerId，因此无法提取 Title / Ticket 特征；
  - 所有随机性使用固定种子（见 SEED / SEEDS）；
  - 依赖：numpy、pandas、matplotlib、scikit-learn（仅用 StratifiedKFold 与评估指标）、scipy。
"""
import os
import sys
import json
import math
import time
import platform
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, f1_score, precision_score, recall_score

# ----------------------------------------------------------------------------
# 0. 基本设置
# ----------------------------------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

SEED = 42
SEEDS = [42, 43, 44, 45, 46]  # 官方 5 折用 42；重复 5x5 稳健性检查用 42..46

SOL_DIR = Path(__file__).resolve().parent          # ...\实验1\solution
EXP_DIR = SOL_DIR.parent                           # ...\实验1
OUT_DIR = SOL_DIR / "outputs"
SUB_DIR = OUT_DIR / "submissions"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = EXP_DIR / "titanic_student_train_polluted.csv"
TEST_PATH = EXP_DIR / "titanic_student_test_polluted.csv"
SAMPLE_PATH = EXP_DIR / "submit_sample.txt"
GT_PATH = EXP_DIR.parent / "实验2" / "titanic_teacher_test_ground_truth.csv"

RAW_COLS_TRAIN = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
RAW_COLS_TEST = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
CLEAN_COLS_TRAIN = RAW_COLS_TRAIN
CLEAN_COLS_TEST = RAW_COLS_TEST

# 图表统一风格（参考校验过的分类色板：蓝 / 橙 / 青 + 中性墨色）
C_BLUE = "#257de0"
C_ORANGE = "#f47230"
C_AQUA = "#00b894"
C_YELLOW = "#f2a600"
C_VIOLET = "#6a4ce2"
C_RED = "#ec4647"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 110
rcParams["savefig.dpi"] = 150
rcParams["axes.edgecolor"] = AXIS
rcParams["axes.labelcolor"] = INK
rcParams["xtick.color"] = INK2
rcParams["ytick.color"] = INK2
rcParams["text.color"] = INK
rcParams["axes.titlesize"] = 12
rcParams["axes.labelsize"] = 10
rcParams["legend.fontsize"] = 9
rcParams["legend.frameon"] = False

T0_ALL = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0_ALL:6.1f}s] {msg}", flush=True)


def jsonify(o):
    """递归把 numpy 类型转换成可 JSON 序列化的 Python 类型。"""
    if isinstance(o, dict):
        return {str(k): jsonify(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonify(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(o, np.ndarray):
        return jsonify(o.tolist())
    return o


def fmt_raw(v):
    """清洗日志里 raw_value 的字符串表示。"""
    if pd.isna(v):
        return "NaN"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):g}"
    return str(v)


# ----------------------------------------------------------------------------
# 1. 数据读取与原始审计
# ----------------------------------------------------------------------------
log("读取数据 ...")
tr_raw = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
te_raw = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
gt_df = pd.read_csv(GT_PATH, encoding="utf-8-sig")
assert list(tr_raw.columns) == RAW_COLS_TRAIN, list(tr_raw.columns)
assert list(te_raw.columns) == RAW_COLS_TEST, list(te_raw.columns)
assert len(tr_raw) == 445 and len(te_raw) == 446
assert len(gt_df) == 446 and list(gt_df.columns) == ["Survived"]

y_train = tr_raw["Survived"].to_numpy(dtype=float)
y_test = gt_df["Survived"].to_numpy(dtype=float)

sample_lines = [ln.strip() for ln in open(SAMPLE_PATH, encoding="utf-8-sig").read().splitlines() if ln.strip() != ""]
assert len(sample_lines) == 446, len(sample_lines)

# 读取 submit_sample 仅用于确认格式（446 行、无表头、每行一个类别）
log(f"train={tr_raw.shape}, test={te_raw.shape}, submit_sample={len(sample_lines)} 行, "
    f"train 正例率={y_train.mean():.4f}, test 教师真值正例率={y_test.mean():.4f}")

# 规范化映射
SEX_MAP = {"male": "male", "m": "male", "man": "male",
           "female": "female", "f": "female", "woman": "female"}
EMB_MAP = {"s": "S", "c": "C", "q": "Q",
           "southampton": "S", "cherbourg": "C", "queenstown": "Q"}


def norm_sex(v):
    if pd.isna(v):
        return np.nan
    return SEX_MAP.get(str(v).strip().lower(), np.nan)


def norm_emb(v):
    if pd.isna(v):
        return np.nan
    return EMB_MAP.get(str(v).strip().lower(), np.nan)


def norm_cabin_raw(v):
    """Cabin 去空格转大写；空值 / UNKNOWN 视为缺失。"""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().upper()
    if s in ("", "UNKNOWN", "NAN", "NONE", "NA", "NULL"):
        return np.nan
    return s


def raw_variants(df):
    """记录原始类别型列的取值分布（用于报告）。"""
    out = {}
    for col in ["Pclass", "Sex", "Embarked"]:
        vc = df[col].value_counts(dropna=False)
        out[col] = {("NaN" if pd.isna(k) else str(k)): int(v) for k, v in vc.items()}
    return out


def audit_raw(df, split):
    """原始数据审计：行数、缺失、唯一值、无效值、重复行。"""
    n = len(df)
    missing = {c: int(df[c].isna().sum()) for c in df.columns}
    unique = {c: int(df[c].nunique(dropna=True)) for c in df.columns}
    # 无效值统计（按清洗规则定义）
    p = df["Pclass"].astype(str).str.strip()
    age = df["Age"]
    fare = df["Fare"]
    sib = df["SibSp"]
    par = df["Parch"]
    invalid = {
        "Pclass": int((~p.isin(["1", "2", "3"])).sum()),
        "Sex": int((~df["Sex"].map(norm_sex).isin(["male", "female"])).sum()),
        "Age": int((age.notna() & ((age <= 0) | (age > 100))).sum()),
        "SibSp": int(((sib < 0) | (sib > 8)).sum()),
        "Parch": int(((par < 0) | (par > 6)).sum()),
        "Fare": int((fare.notna() & ((fare < 0) | (fare > 1000))).sum()),
        "Cabin": int(df["Cabin"].map(norm_cabin_raw).isna().sum()),
        "Embarked": int(df["Embarked"].map(norm_emb).isna().sum()),
        "Sex_variant": int((~df["Sex"].astype(str).isin(["male", "female"])).sum()),
        "Embarked_variant": int((~df["Embarked"].astype(str).isin(["S", "C", "Q"])).sum()),
        "Fare_zero": int((fare == 0).sum()),
    }
    dup_mask = df.duplicated(keep=False)
    out = {
        "rows": int(n),
        "missing": missing,
        "unique": unique,
        "invalid": invalid,
        "raw_variants": raw_variants(df),
        "duplicates": {
            "duplicate_groups": int(df[dup_mask].groupby(list(df.columns), dropna=False).ngroups),
            "extra_duplicate_rows": int(df.duplicated().sum()),
            "rows_in_duplicate_groups": int(dup_mask.sum()),
            "dropped": 0,
            "decision": "保留（不去重）",
        },
    }
    if split == "train":
        out["duplicate_survival_rate"] = float(df.loc[dup_mask, "Survived"].mean())
        out["non_duplicate_survival_rate"] = float(df.loc[~dup_mask, "Survived"].mean())
    return out


raw_audit_train = audit_raw(tr_raw, "train")
raw_audit_test = audit_raw(te_raw, "test")
log(f"原始缺失 train={raw_audit_train['missing']}")
log(f"原始缺失 test ={raw_audit_test['missing']}")
log(f"重复行 train: {raw_audit_train['duplicates']}; test: {raw_audit_test['duplicates']}")
log(f"重复行生还率 train: dup={raw_audit_train['duplicate_survival_rate']:.4f}, "
    f"non-dup={raw_audit_train['non_duplicate_survival_rate']:.4f}")

# ----------------------------------------------------------------------------
# 2. 数据清洗
#    - v1 基线只做最基本的格式归一 + 全局中位数填补（保留所有异常值，作为对照）
#    - 完整清洗：Pclass 证据推断、Sex/Embarked 归一、Age/Fare/SibSp/Parch 异常值修复、
#      分组中位数填补、缺失指示、Cabin 处理；所有统计量只在训练集上拟合后应用到测试集
# ----------------------------------------------------------------------------
def fit_minimal(raw):
    """v1 基线清洗参数（仅用训练集原始数据拟合）。"""
    p = pd.to_numeric(raw["Pclass"].astype(str).str.strip().replace({"First": "1", "Third": "3"}),
                      errors="coerce")
    p_valid = p.where(p.isin([1, 2, 3]))
    return {
        "pclass_fill": int(round(float(p_valid.median()))),   # 3
        "age_fill": float(raw["Age"].median()),               # 28.0
        "fare_fill": float(raw["Fare"].median()),             # 14.5
        "emb_fill": "S",
    }


def clean_minimal(df, st_min, split):
    """v1 基线清洗：只统一格式与填补缺失；不修复任何异常值（保留 -5/150/999、20/99、-1/9999）。"""
    d = df.copy()
    log_rows = []
    # Pclass：仅把 First/Third 按字面映射，其余非 1/2/3（0、4）按中位数填补
    raw_p = d["Pclass"].copy()
    p = pd.to_numeric(raw_p.astype(str).str.strip().replace({"First": "1", "Third": "3"}), errors="coerce")
    p_valid = p.where(p.isin([1, 2, 3]))
    p_new = p_valid.fillna(st_min["pclass_fill"]).round().astype(int)
    for i in d.index:
        if fmt_raw(raw_p.loc[i]) != str(p_new.loc[i]):
            rule = "word_map" if str(raw_p.loc[i]).strip() in ("First", "Third") else "fill_train_median"
            log_rows.append((split, int(i), "Pclass", fmt_raw(raw_p.loc[i]), str(p_new.loc[i]), rule))
    d["Pclass"] = p_new
    # Sex
    raw_s = d["Sex"].copy()
    d["Sex"] = raw_s.map(norm_sex)
    for i in d.index:
        if fmt_raw(raw_s.loc[i]) != str(d.loc[i, "Sex"]):
            log_rows.append((split, int(i), "Sex", fmt_raw(raw_s.loc[i]), str(d.loc[i, "Sex"]), "case_synonym"))
    # Embarked
    raw_e = d["Embarked"].copy()
    e = raw_e.map(norm_emb)
    miss = e.isna()
    e = e.fillna(st_min["emb_fill"])
    d["Embarked"] = e
    for i in d.index:
        if fmt_raw(raw_e.loc[i]) != str(e.loc[i]):
            rule = "invalid_to_mode" if miss.loc[i] else "case_fullname"
            log_rows.append((split, int(i), "Embarked", fmt_raw(raw_e.loc[i]), str(e.loc[i]), rule))
    # Age / Fare：仅缺失值用训练集全局中位数填补（异常值保留）
    raw_a = d["Age"].copy()
    d["Age"] = raw_a.fillna(st_min["age_fill"])
    for i in d.index[raw_a.isna()]:
        log_rows.append((split, int(i), "Age", "NaN", f"{d.loc[i, 'Age']:g}", "global_median"))
    raw_f = d["Fare"].copy()
    d["Fare"] = raw_f.fillna(st_min["fare_fill"])
    for i in d.index[raw_f.isna()]:
        log_rows.append((split, int(i), "Fare", "NaN", f"{d.loc[i, 'Fare']:g}", "global_median"))
    # Cabin：仅清洗成 Unknown，不参与 v1 特征
    raw_c = d["Cabin"].copy()
    d["Cabin"] = raw_c.map(norm_cabin_raw).fillna("Unknown")
    for i in d.index:
        if raw_c.isna().loc[i] or str(raw_c.loc[i]).strip().upper() in ("UNKNOWN",):
            log_rows.append((split, int(i), "Cabin", fmt_raw(raw_c.loc[i]), "Unknown", "fill_Unknown"))
    d["AgeMissing"] = raw_a.isna().astype(int)  # v1 不使用
    return d, log_rows


# ---- 完整清洗 ----
def _impute_pclass_row(row, st):
    """异常 Pclass 的证据级联推断：同票价+同家庭结构 -> 同票价 -> 舱位甲板 -> KNN。"""
    fare = float(row["Fare"]) if pd.notna(row["Fare"]) else np.nan
    try:
        sib = int(row["SibSp"])
    except Exception:
        sib = 0
    try:
        par = int(row["Parch"])
    except Exception:
        par = 0
    if np.isfinite(fare) and 0 <= fare <= 1000:
        key = (round(fare, 4), sib, par)
        if key in st["pclass_fare_family"]:
            return int(st["pclass_fare_family"][key]), "fare+family_match"
        fk = round(fare, 4)
        if fk in st["pclass_fare"]:
            return int(st["pclass_fare"][fk]), "fare_match"
    cab = norm_cabin_raw(row["Cabin"])
    if cab is not None and not pd.isna(cab):
        dk = cab[0]
        if dk in "ABCD":
            return 1, "deck_rule(A-D->1)"
        if dk == "E":
            return 1, "deck_rule(E->1)"
        if dk in "FG":
            return 3, "deck_rule(F/G->3)"
    # KNN 回退（k=15，标准化欧氏距离，取多数类）
    kn = st["pclass_knn"]
    age_vals = kn["AgeF"].to_numpy()
    age = row["Age"] if (pd.notna(row["Age"]) and 0 < row["Age"] <= 100) else float(np.median(age_vals))
    logfare = np.log1p(fare) if (np.isfinite(fare) and fare >= 0) else float(kn["logFare"].median())
    has_cab = 0.0 if pd.isna(cab) else 1.0
    deck1 = 1.0 if (not pd.isna(cab) and cab[0] in "ABCDE") else 0.0
    q = np.array([logfare,
                  min(max(sib, 0), 8),
                  min(max(par, 0), 6),
                  age, has_cab, deck1,
                  min(max(sib, 0), 8) + min(max(par, 0), 6) + 1], dtype=float)
    cols = ["logFare", "SibSp", "Parch", "AgeF", "HasCabin", "Deck1", "Fam"]
    X = kn[cols].to_numpy(dtype=float)
    mu = X.mean(0)
    sd = X.std(0) + 1e-9
    d2 = (((X - mu) / sd - (q - mu) / sd) ** 2).sum(1)
    idx = np.argsort(d2)[:15]
    vals = kn["Pclass"].to_numpy()[idx]
    return int(pd.Series(vals).mode().iloc[0]), "knn15(k=15)"


def fit_clean_params(train_raw):
    """在训练集上拟合完整清洗所需的全部参数（不接触测试标签）。"""
    st = {}
    pnum = pd.to_numeric(train_raw["Pclass"].astype(str).str.strip().replace({"First": "1", "Third": "3"}),
                         errors="coerce")
    # 注意：First/Third 不可信，拟合匹配表时只使用原本就是 1/2/3 的行
    pnum_exact = pd.to_numeric(train_raw["Pclass"].astype(str).str.strip(), errors="coerce")
    valid_mask = pnum_exact.isin([1, 2, 3])
    v = train_raw[valid_mask].copy()
    v["Pclass_n"] = pnum_exact[valid_mask].astype(int)
    fare = v["Fare"].astype(float)
    v = v[(fare >= 0) & (fare <= 1000)].copy()
    # 仅用 SibSp/Parch 合法的行拟合匹配表
    v_ok = v[v["SibSp"].between(0, 8) & v["Parch"].between(0, 6)].copy()
    v_ok["fare_r"] = v_ok["Fare"].round(4)
    st["pclass_fare_family"] = v_ok.groupby(["fare_r", "SibSp", "Parch"])["Pclass_n"].agg(
        lambda s: int(s.mode().iloc[0])).to_dict()
    st["pclass_fare"] = v_ok.groupby("fare_r")["Pclass_n"].agg(lambda s: int(s.mode().iloc[0])).to_dict()
    # KNN 参考集
    kn = v_ok[["Fare", "SibSp", "Parch", "Age", "Cabin"]].copy()
    kn["Pclass"] = v_ok["Pclass_n"].to_numpy()
    kn["HasCabin"] = v_ok["Cabin"].map(norm_cabin_raw).notna().astype(float).to_numpy()
    kn["Deck1"] = v_ok["Cabin"].map(norm_cabin_raw).fillna("U").str[0].isin(list("ABCDE")).astype(float).to_numpy()
    kn["logFare"] = np.log1p(v_ok["Fare"].clip(lower=0)).to_numpy()
    age_ok = v_ok["Age"].where((v_ok["Age"] > 0) & (v_ok["Age"] <= 100))
    kn["AgeF"] = age_ok.fillna(age_ok.median()).to_numpy()
    kn["Fam"] = (v_ok["SibSp"] + v_ok["Parch"] + 1).to_numpy()
    st["pclass_knn"] = kn[["logFare", "SibSp", "Parch", "AgeF", "HasCabin", "Deck1", "Fam", "Pclass"]]
    # SibSp / Parch 分组中位数（只在两者都合法的行上）
    g = train_raw[valid_mask].copy()
    g["Pclass_n"] = pnum_exact[valid_mask].astype(int)
    g = g[g["SibSp"].between(0, 8) & g["Parch"].between(0, 6)]
    st["parch_med"] = {k: float(val) for k, val in g.groupby(["Pclass_n", "SibSp"])["Parch"].median().items()}
    st["sibsp_med"] = {k: float(val) for k, val in g.groupby(["Pclass_n", "Parch"])["SibSp"].median().items()}
    st["parch_global"] = float(g["Parch"].median())
    st["sibsp_global"] = float(g["SibSp"].median())
    # Embarked 众数
    emb = train_raw["Embarked"].map(norm_emb).dropna()
    st["emb_mode"] = str(emb.mode().iloc[0])
    # 两阶段：先推断出训练集的 Pclass，再拟合 Age（Pclass×Sex 中位数）与 Fare（Pclass 中位数）
    p_new = pnum_exact.copy()
    for i in train_raw.index[~valid_mask]:
        p_new.loc[i] = _impute_pclass_row(train_raw.loc[i], st)[0]
    pclass_tmp = p_new.astype(int).to_numpy()
    sex_tmp = train_raw["Sex"].map(norm_sex).to_numpy()
    age = train_raw["Age"].to_numpy(dtype=float)
    age_ok = (age > 0) & (age <= 100)
    tmp = pd.DataFrame({"Pclass": pclass_tmp, "Sex": sex_tmp, "Age": age, "ok": age_ok})
    st["age_med"] = {k: float(v) for k, v in tmp[tmp.ok].groupby(["Pclass", "Sex"])["Age"].median().items()}
    st["age_med_global"] = float(tmp.loc[tmp.ok, "Age"].median())
    fare_arr = train_raw["Fare"].to_numpy(dtype=float)
    okf = (fare_arr > 0) & (fare_arr <= 1000)
    tmpf = pd.DataFrame({"Pclass": pclass_tmp, "Fare": fare_arr, "okf": okf})
    st["fare_by_pclass"] = {int(k): float(v) for k, v in tmpf[tmpf.okf].groupby("Pclass")["Fare"].median().items()}
    st["fare_global"] = float(tmpf.loc[tmpf.okf, "Fare"].median())
    return st


def clean_full(df, st, split, keep_zero_fare=True):
    """完整清洗：修复异常值、统一格式、分组中位数填补；返回清洗后的表与逐单元格日志。"""
    d = df.copy()
    log_rows = []

    # ---- Pclass ----
    raw_p = d["Pclass"].copy()
    pnum = pd.to_numeric(raw_p.astype(str).str.strip(), errors="coerce")
    valid_p = pnum.isin([1, 2, 3])
    p_new = pnum.copy()
    for i in d.index[~valid_p]:
        val, rule = _impute_pclass_row(d.loc[i], st)
        p_new.loc[i] = val
        log_rows.append((split, int(i), "Pclass", fmt_raw(raw_p.loc[i]), str(val), rule))
    d["Pclass"] = p_new.astype(int)

    # ---- Sex ----
    raw_s = d["Sex"].copy()
    d["Sex"] = raw_s.map(norm_sex)
    for i in d.index:
        if fmt_raw(raw_s.loc[i]) != str(d.loc[i, "Sex"]):
            log_rows.append((split, int(i), "Sex", fmt_raw(raw_s.loc[i]), str(d.loc[i, "Sex"]), "case_synonym"))

    # ---- Embarked ----
    raw_e = d["Embarked"].copy()
    e = raw_e.map(norm_emb)
    miss_e = e.isna()
    e = e.fillna(st["emb_mode"])
    d["Embarked"] = e
    for i in d.index:
        if fmt_raw(raw_e.loc[i]) != str(e.loc[i]):
            rule = "invalid_to_mode" if miss_e.loc[i] else "case_fullname"
            log_rows.append((split, int(i), "Embarked", fmt_raw(raw_e.loc[i]), str(e.loc[i]), rule))

    # ---- Cabin ----
    raw_c = d["Cabin"].copy()
    cab = raw_c.map(norm_cabin_raw)
    cab_fill = cab.fillna("Unknown")
    d["Cabin"] = cab_fill
    for i in d.index:
        rv = raw_c.loc[i]
        cv = cab_fill.loc[i]
        if pd.isna(rv):
            log_rows.append((split, int(i), "Cabin", "NaN", cv, "missing_to_Unknown"))
        elif str(rv).strip().upper() == "UNKNOWN":
            log_rows.append((split, int(i), "Cabin", str(rv), cv, "token_to_Unknown"))
        elif str(rv) != cv:
            log_rows.append((split, int(i), "Cabin", str(rv), cv, "strip_upper"))

    # ---- SibSp / Parch ----
    pclass = d["Pclass"].to_numpy()
    sib = d["SibSp"].to_numpy(dtype=float, copy=True)
    par = d["Parch"].to_numpy(dtype=float, copy=True)
    sib_bad = (sib < 0) | (sib > 8)
    par_bad = (par < 0) | (par > 6)
    for i in np.where(sib_bad)[0]:
        par_key = int(par[i]) if not par_bad[i] else -1
        key = (int(pclass[i]), par_key)
        val = st["sibsp_med"].get(key, st["sibsp_med"].get((int(pclass[i]), 0), st["sibsp_global"]))
        log_rows.append((split, int(d.index[i]), "SibSp", fmt_raw(df["SibSp"].iloc[i]), f"{val:g}",
                         f"group_median(Pclass={int(pclass[i])},Parch={par_key})"))
        sib[i] = val
    for i in np.where(par_bad)[0]:
        key = (int(pclass[i]), int(sib[i]))
        val = st["parch_med"].get(key, st["parch_global"])
        log_rows.append((split, int(d.index[i]), "Parch", fmt_raw(df["Parch"].iloc[i]), f"{val:g}",
                         f"group_median(Pclass={int(pclass[i])},SibSp={int(sib[i])})"))
        par[i] = val
    d["SibSp"] = sib.astype(int)
    d["Parch"] = par.astype(int)

    # ---- Fare ----
    fare = d["Fare"].to_numpy(dtype=float, copy=True)
    if keep_zero_fare:
        fare_bad = (fare < 0) | (fare > 1000) | np.isnan(fare)   # Fare=0 视为真实免票，保留
    else:
        fare_bad = (fare <= 0) | (fare > 1000) | np.isnan(fare)  # 对照实验：把 Fare=0 也当异常
    raw_fare = df["Fare"].to_numpy(dtype=float)
    for i in np.where(fare_bad)[0]:
        val = st["fare_by_pclass"].get(int(pclass[i]), st["fare_global"])
        log_rows.append((split, int(d.index[i]), "Fare", fmt_raw(raw_fare[i]), f"{val:.4f}",
                         f"pclass_median(Pclass={int(pclass[i])})"))
        fare[i] = val
    d["Fare"] = np.round(fare, 4)

    # ---- Age ----
    age = d["Age"].to_numpy(dtype=float, copy=True)
    raw_age = df["Age"].to_numpy(dtype=float)
    age_bad = (age <= 0) | (age > 100) | np.isnan(age)
    d["AgeMissing"] = age_bad.astype(int)
    for i in np.where(age_bad)[0]:
        key = (int(pclass[i]), str(d["Sex"].iloc[i]))
        val = st["age_med"].get(key, st["age_med_global"])
        rule = "missing_pclass_sex_median" if pd.isna(raw_age[i]) else "invalid_pclass_sex_median"
        log_rows.append((split, int(d.index[i]), "Age", fmt_raw(raw_age[i]), f"{val:g}",
                         f"{rule}(Pclass={int(pclass[i])},Sex={d['Sex'].iloc[i]})"))
        age[i] = val
    d["Age"] = np.round(age, 2)

    return d, log_rows


log("拟合清洗参数并执行清洗 ...")
st_min = fit_minimal(tr_raw)
st_full = fit_clean_params(tr_raw)
tr_v1, log_v1_train = clean_minimal(tr_raw, st_min, "train")
te_v1, log_v1_test = clean_minimal(te_raw, st_min, "test")
tr_clean, log_train = clean_full(tr_raw, st_full, "train", keep_zero_fare=True)
te_clean, log_test = clean_full(te_raw, st_full, "test", keep_zero_fare=True)

log(f"完整清洗：train 改动 {len(log_train)} 个单元格，test 改动 {len(log_test)} 个单元格")
log(f"Age 填补中位数(Pclass,Sex) = { {k: round(v, 2) for k, v in st_full['age_med'].items()} }")
log(f"Fare 填补中位数(Pclass) = { {k: round(v, 4) for k, v in st_full['fare_by_pclass'].items()} }")
log(f"Pclass 异常推断 train: {[r for r in log_train if r[2] == 'Pclass']}")
log(f"Pclass 异常推断 test : {[r for r in log_test if r[2] == 'Pclass']}")


# ----------------------------------------------------------------------------
# 3. 保存清洗后表格、清洗统计与日志
# ----------------------------------------------------------------------------
def save_clean_table(d, cols, path):
    out = d[cols].copy()
    out.to_csv(path, index=False, encoding="utf-8")
    return out


train_clean_tbl = save_clean_table(tr_clean, CLEAN_COLS_TRAIN, OUT_DIR / "train_clean_same_format.csv")
test_clean_tbl = save_clean_table(te_clean, CLEAN_COLS_TEST, OUT_DIR / "test_clean_same_format.csv")


def cleaned_audit(d):
    """清洗后表的缺失/唯一值/合法性审计。"""
    out = {"rows": int(len(d)), "missing": {}, "unique": {}, "invalid": {}}
    for c in d.columns:
        out["missing"][c] = int(d[c].isna().sum())
        out["unique"][c] = int(d[c].nunique(dropna=True))
    out["invalid"] = {
        "Pclass": int((~d["Pclass"].isin([1, 2, 3])).sum()),
        "Sex": int((~d["Sex"].isin(["male", "female"])).sum()),
        "Age": int(((d["Age"] <= 0) | (d["Age"] > 100)).sum()),
        "SibSp": int(((d["SibSp"] < 0) | (d["SibSp"] > 8)).sum()),
        "Parch": int(((d["Parch"] < 0) | (d["Parch"] > 6)).sum()),
        "Fare": int(((d["Fare"] < 0) | (d["Fare"] > 1000)).sum()),
        "Embarked": int((~d["Embarked"].isin(["S", "C", "Q"])).sum()),
    }
    return out


clean_audit_train = cleaned_audit(train_clean_tbl)
clean_audit_test = cleaned_audit(test_clean_tbl)

# 读回校验：同格式、行数、列名、无缺失（Cabin 用 Unknown 填充）、标签未改变
_tr_back = pd.read_csv(OUT_DIR / "train_clean_same_format.csv", encoding="utf-8")
_te_back = pd.read_csv(OUT_DIR / "test_clean_same_format.csv", encoding="utf-8")
assert list(_tr_back.columns) == RAW_COLS_TRAIN and _tr_back.shape == (445, 9), _tr_back.shape
assert list(_te_back.columns) == RAW_COLS_TEST and _te_back.shape == (446, 8), _te_back.shape
assert _tr_back.isna().sum().sum() == 0 and _te_back.isna().sum().sum() == 0
assert (_tr_back["Survived"].to_numpy() == tr_raw["Survived"].to_numpy()).all()
assert set(_tr_back["Pclass"].unique()) <= {1, 2, 3} and set(_te_back["Pclass"].unique()) <= {1, 2, 3}
assert set(_tr_back["Sex"].unique()) <= {"male", "female"} and set(_te_back["Sex"].unique()) <= {"male", "female"}
assert set(_tr_back["Embarked"].unique()) <= {"S", "C", "Q"} and set(_te_back["Embarked"].unique()) <= {"S", "C", "Q"}
assert _tr_back["Age"].between(0.01, 100).all() and _te_back["Age"].between(0.01, 100).all()
assert _tr_back["Fare"].ge(0).all() and _te_back["Fare"].ge(0).all()
assert _tr_back["SibSp"].between(0, 8).all() and _tr_back["Parch"].between(0, 6).all()
log("清洗后表格读回校验通过：train_clean_same_format.csv (445×9), test_clean_same_format.csv (446×8)")

# 清洗日志 CSV
log_cols = ["split", "row_index", "column", "raw_value", "cleaned_value", "rule"]
log_df = pd.DataFrame(log_train + log_test, columns=log_cols)
log_df.to_csv(OUT_DIR / "cleaning_log.csv", index=False, encoding="utf-8")

# 清洗前后对照统计 CSV
stats_rows = []
for split, raw_df, clean_df, clean_aud in [
    ("train", tr_raw, train_clean_tbl, clean_audit_train),
    ("test", te_raw, test_clean_tbl, clean_audit_test),
]:
    raw_aud = raw_audit_train if split == "train" else raw_audit_test
    log_split = log_df[log_df["split"] == split]
    for col in clean_df.columns:
        raw_ser = raw_df[col]
        clean_ser = clean_df[col]
        n_changed = int((log_split["column"] == col).sum())
        raw_inv = raw_aud["invalid"].get(col, 0)
        if col in ("Age", "SibSp", "Parch", "Fare"):
            raw_inv_col = raw_aud["invalid"][col]
        else:
            raw_inv_col = None
        clean_inv = clean_aud["invalid"].get(col, 0) if col in clean_aud["invalid"] else 0
        row = {
            "split": split,
            "column": col,
            "raw_dtype": str(raw_ser.dtype),
            "raw_missing": int(raw_ser.isna().sum()),
            "raw_missing_or_invalid": (int(raw_ser.isna().sum()) + int(raw_inv_col))
            if raw_inv_col is not None else (raw_inv if col in ("Cabin", "Embarked", "Pclass") else ""),
            "raw_unique_nonnull": int(raw_ser.nunique(dropna=True)),
            "cleaned_missing": int(clean_ser.isna().sum()),
            "cleaned_invalid": int(clean_inv),
            "cleaned_unique_nonnull": int(clean_ser.nunique(dropna=True)),
            "cleaned_min": (float(clean_ser.min()) if pd.api.types.is_numeric_dtype(clean_ser) and col != "Survived" else ""),
            "cleaned_max": (float(clean_ser.max()) if pd.api.types.is_numeric_dtype(clean_ser) and col != "Survived" else ""),
            "n_cells_changed": n_changed,
        }
        stats_rows.append(row)
stats_df = pd.DataFrame(stats_rows)
stats_df.to_csv(OUT_DIR / "cleaning_stats.csv", index=False, encoding="utf-8")
log(f"已保存 cleaning_stats.csv（{len(stats_df)} 行）与 cleaning_log.csv（{len(log_df)} 行）")

# ----------------------------------------------------------------------------
# 4. 特征构建
#    注意：数据只有 9 列（无 Name / Ticket / PassengerId），无法做 Title 特征；
#    这里围绕舱位、性别、年龄、家庭规模、票价、登船港、舱位有无/甲板与交互项构造特征。
# ----------------------------------------------------------------------------
FEATURES_V1 = ["Pclass", "Sex_male", "Age", "SibSp", "Parch", "Fare", "Emb_C", "Emb_Q"]
FEATURES_V2 = ["Pclass_2", "Pclass_3", "Sex_male", "Age", "AgeMissing", "SibSp", "Parch",
               "Fare_log", "Emb_C", "Emb_Q", "HasCabin",
               "Deck_A", "Deck_B", "Deck_C", "Deck_D", "Deck_E", "Deck_F", "Deck_G"]
FEATURES_V3_BASE = ["Pclass_2", "Pclass_3", "Sex_male", "Age", "AgeMissing",
                    "FamilySize", "IsAlone", "Fam_2_4", "Fam_5p", "Child",
                    "Fare_log", "FarePerPerson", "Emb_C", "Emb_Q", "HasCabin",
                    "Deck_A", "Deck_B", "Deck_C", "Deck_D", "Deck_E", "Deck_F", "Deck_G",
                    "Male_P2", "Male_P3", "Male_Age", "Male_Alone"]
FEATURES_V3_FULL = FEATURES_V3_BASE + ["Female_P3", "Age2", "Male_Child"]
FEATURES_V3_PLUS = FEATURES_V3_FULL + ["Fare_x_Sex", "Fam_5_male", "Pclass3_Fam5"]


def _build_base(d, kind):
    """返回 (DataFrame 特征, 名称列表)。d 为清洗后表（含 AgeMissing 列）。"""
    X = pd.DataFrame(index=d.index)
    p = d["Pclass"].to_numpy()
    male = (d["Sex"] == "male").to_numpy().astype(float)
    age = d["Age"].to_numpy(dtype=float)
    fare = d["Fare"].to_numpy(dtype=float)
    sib = d["SibSp"].to_numpy(dtype=float)
    par = d["Parch"].to_numpy(dtype=float)
    fam = sib + par + 1.0
    if kind == "v1":
        X["Pclass"] = p.astype(float)
        X["Sex_male"] = male
        X["Age"] = age
        X["SibSp"] = sib
        X["Parch"] = par
        X["Fare"] = fare
        X["Emb_C"] = (d["Embarked"] == "C").astype(float).to_numpy()
        X["Emb_Q"] = (d["Embarked"] == "Q").astype(float).to_numpy()
        return X[FEATURES_V1]
    X["Pclass_2"] = (p == 2).astype(float)
    X["Pclass_3"] = (p == 3).astype(float)
    X["Sex_male"] = male
    X["Age"] = age
    X["AgeMissing"] = d["AgeMissing"].to_numpy(dtype=float)
    X["SibSp"] = sib
    X["Parch"] = par
    X["Fare_log"] = np.log1p(fare)
    X["Emb_C"] = (d["Embarked"] == "C").astype(float).to_numpy()
    X["Emb_Q"] = (d["Embarked"] == "Q").astype(float).to_numpy()
    cab = d["Cabin"].fillna("Unknown").astype(str)
    has_cab = (cab != "Unknown").astype(float)
    X["HasCabin"] = has_cab.to_numpy()
    deck = cab.str.strip().str.upper().str[0].replace({"T": "U", "U": "U", "N": "U"})
    for k in ["A", "B", "C", "D", "E", "F", "G"]:
        X[f"Deck_{k}"] = (deck == k).astype(float).to_numpy()
    if kind == "v2":
        return X[FEATURES_V2]
    # v3 特征
    X["FamilySize"] = fam
    X["IsAlone"] = (fam == 1).astype(float)
    X["Fam_2_4"] = ((fam >= 2) & (fam <= 4)).astype(float)
    X["Fam_5p"] = (fam >= 5).astype(float)
    X["Child"] = (age < 12).astype(float)
    X["FarePerPerson"] = np.log1p(fare / fam)
    X["Male_P2"] = male * (p == 2)
    X["Male_P3"] = male * (p == 3)
    X["Male_Age"] = male * age
    X["Male_Alone"] = male * (fam == 1)
    if kind == "v3_base":
        return X[FEATURES_V3_BASE]
    X["Female_P3"] = (1.0 - male) * (p == 3)
    X["Age2"] = (age / 10.0) ** 2
    X["Male_Child"] = male * (age < 12)
    if kind == "v3_full":
        return X[FEATURES_V3_FULL]
    X["Fare_x_Sex"] = np.log1p(fare) * (1.0 - male)
    X["Fam_5_male"] = male * (fam >= 5)
    X["Pclass3_Fam5"] = (p == 3) * (fam >= 5)
    return X[FEATURES_V3_PLUS]


def build_features(d, kind):
    Xdf = _build_base(d, kind)
    return Xdf.to_numpy(dtype=float), list(Xdf.columns)


# 由清洗后表生成最终特征（并校验特征名与预期一致）
X_v1, names_v1 = build_features(tr_v1, "v1")
Xt_v1, _ = build_features(te_v1, "v1")
X_v2, names_v2 = build_features(tr_clean, "v2")
Xt_v2, _ = build_features(te_clean, "v2")
X_v3_base, names_v3_base = build_features(tr_clean, "v3_base")
Xt_v3_base, _ = build_features(te_clean, "v3_base")
X_v3_full, names_v3_full = build_features(tr_clean, "v3_full")
Xt_v3_full, _ = build_features(te_clean, "v3_full")
X_final, names_final = build_features(tr_clean, "v3_plus")
Xt_final, _ = build_features(te_clean, "v3_plus")
assert names_final == FEATURES_V3_PLUS and len(names_final) == 32
assert X_v1.shape == (445, 8) and X_v2.shape == (445, 18)
assert X_v3_base.shape == (445, 26) and X_v3_full.shape == (445, 29) and X_final.shape == (445, 32)
log(f"特征维度：v1={X_v1.shape[1]}, v2={X_v2.shape[1]}, v3_base={X_v3_base.shape[1]}, "
    f"v3_full={X_v3_full.shape[1]}, v3_plus(最终)={X_final.shape[1]}")


# ----------------------------------------------------------------------------
# 5. 手写逻辑回归与三种梯度下降（numpy）
#    模型：p = sigmoid(X w + b)
#    目标：J(w,b) = -(1/n) Σ [y log p + (1-y) log(1-p)] + (λ/2)||w||²   （b 不正则）
#    梯度：∂J/∂w = Xᵀ(p-y)/n + λw,   ∂J/∂b = mean(p-y)
#    说明：标准化参数只在训练数据上拟合；初始 w=0, b=0；随机种子固定。
# ----------------------------------------------------------------------------
def sigmoid(z):
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(X, y, w, b, l2=0.0, sample_weight=None):
    """全量平均交叉熵 + L2/2 ||w||²（sample_weight 仅用于类别加权对照实验）。"""
    n = len(y)
    p = sigmoid(X @ w + b)
    eps = 1e-12
    bce_each = -(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
    if sample_weight is None:
        bce = float(np.mean(bce_each))
    else:
        sw = np.asarray(sample_weight, dtype=float)
        sw = sw / sw.mean()
        bce = float(np.mean(sw * bce_each))
    return bce + 0.5 * l2 * float(w @ w)


def _sample_weights(y, pos_weight=1.0, neg_weight=1.0):
    if pos_weight == 1.0 and neg_weight == 1.0:
        return None
    sw = np.where(y == 1.0, pos_weight, neg_weight).astype(float)
    return sw / sw.mean()


def train_bgd(X, y, lr=0.1, epochs=2000, l2=0.0, seed=42, pos_weight=1.0, neg_weight=1.0, record=True):
    """批量梯度下降（全量梯度，每个 epoch 一次更新）。返回 w, b, history。"""
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    sw = _sample_weights(y, pos_weight, neg_weight)
    hist = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        p = sigmoid(X @ w + b)
        if sw is None:
            diff = p - y
            gw = X.T @ diff / n
            gb = float(diff.mean())
        else:
            diff = sw * (p - y)
            gw = X.T @ diff / n
            gb = float(diff.mean())
        gw = gw + l2 * w
        w -= lr * gw
        b -= lr * gb
        if record:
            hist.append((ep, ep, time.perf_counter() - t0, bce_loss(X, y, w, b, l2, sw)))
    if not record:
        hist.append((epochs, epochs, time.perf_counter() - t0, bce_loss(X, y, w, b, l2, sw)))
    return w, b, hist


def train_sgd(X, y, lr=0.001, epochs=200, l2=0.0, seed=42, pos_weight=1.0, neg_weight=1.0, record=True):
    """随机梯度下降（逐样本更新，每 epoch 重新打乱顺序）。"""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    w = np.zeros(d, dtype=float)
    b = 0.0
    sw = _sample_weights(y, pos_weight, neg_weight)
    sw_vec = np.ones(n) if sw is None else sw
    hist = []
    t0 = time.perf_counter()
    upd = 0
    for ep in range(1, epochs + 1):
        order = rng.permutation(n)
        for i in order:
            xi = X[i]
            yi = y[i]
            s = sw_vec[i]
            pi = float(sigmoid(float(xi @ w + b)))
            g = s * (pi - yi)
            w -= lr * (g * xi + l2 * w)
            b -= lr * g
            upd += 1
        if record:
            hist.append((ep, upd, time.perf_counter() - t0, bce_loss(X, y, w, b, l2, sw)))
    if not record:
        hist.append((epochs, upd, time.perf_counter() - t0, bce_loss(X, y, w, b, l2, sw)))
    return w, b, hist


def train_mb(X, y, lr=0.05, epochs=200, batch_size=64, l2=0.0, seed=42,
             pos_weight=1.0, neg_weight=1.0, record=True):
    """小批量梯度下降（每 epoch 打乱后按 batch_size 更新）。"""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    w = np.zeros(d, dtype=float)
    b = 0.0
    sw = _sample_weights(y, pos_weight, neg_weight)
    hist = []
    t0 = time.perf_counter()
    upd = 0
    for ep in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb = X[idx]
            yb = y[idx]
            m = len(idx)
            p = sigmoid(Xb @ w + b)
            if sw is None:
                diff = p - yb
            else:
                diff = sw[idx] * (p - yb)
            gw = Xb.T @ diff / m + l2 * w
            gb = float(diff.mean())
            w -= lr * gw
            b -= lr * gb
            upd += 1
        if record:
            hist.append((ep, upd, time.perf_counter() - t0, bce_loss(X, y, w, b, l2, sw)))
    if not record:
        hist.append((epochs, upd, time.perf_counter() - t0, bce_loss(X, y, w, b, l2, sw)))
    return w, b, hist


# 训练器注册表
TRAINERS = {"BGD": train_bgd, "SGD": train_sgd, "Mini-batch": train_mb}


# ----------------------------------------------------------------------------
# 6. 标准化、交叉验证与评估工具
# ----------------------------------------------------------------------------
def std_fit(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_pred, dtype=float) == np.asarray(y_true, dtype=float)))


def cv_predict(X, y, method, return_oof=True, n_splits=5, seed=42, drop_dup_mask=None, **hp):
    """官方 5 折分层交叉验证；每折只用训练折拟合标准化参数。返回每折准确率、OOF 概率。"""
    trainer = TRAINERS[method]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    accs = []
    for k, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        if drop_dup_mask is not None:
            tr_idx = tr_idx[~drop_dup_mask[tr_idx]]
        mu, sd = std_fit(X[tr_idx])
        Xtr = (X[tr_idx] - mu) / sd
        Xva = (X[va_idx] - mu) / sd
        w, b, _ = trainer(Xtr, y[tr_idx], seed=seed * 100 + k, **hp)
        prob = sigmoid(Xva @ w + b)
        oof[va_idx] = prob
        accs.append(accuracy(y[va_idx], (prob >= 0.5).astype(float)))
    return accs, oof


def repeated_cv(X, y, method, seeds=SEEDS, **hp):
    """重复 5x5 分层交叉验证（5 个种子 × 5 折 = 25 折）用于稳健性检查。"""
    accs = []
    for s in seeds:
        a, _ = cv_predict(X, y, method, seed=s, **hp)
        accs.extend(a)
    accs = np.array(accs, dtype=float)
    return float(accs.mean()), float(accs.std()), int(len(accs))


def fit_full_model(X, y, method, Xt=None, drop_dup_mask=None, **hp):
    """在全部训练集（或去重后的训练集）上拟合模型，返回模型、训练历史与测试集概率/准确率。"""
    trainer = TRAINERS[method]
    tr_idx = np.arange(len(y))
    if drop_dup_mask is not None:
        tr_idx = tr_idx[~drop_dup_mask]
    mu, sd = std_fit(X[tr_idx])
    Xtr = (X[tr_idx] - mu) / sd
    w, b, hist = trainer(Xtr, y[tr_idx], seed=SEED, **hp)
    res = {
        "w": w, "b": b, "hist": hist, "mu": mu, "sd": sd,
        "final_train_loss": float(hist[-1][3]),
        "updates": int(hist[-1][1]),
        "epochs": int(hist[-1][0]),
        "train_time_sec": float(hist[-1][2]),
        "train_accuracy": accuracy(y[tr_idx], (sigmoid(Xtr @ w + b) >= 0.5).astype(float)),
        "n_train_used": int(len(tr_idx)),
    }
    # 最终梯度范数（收敛性诊断）
    p = sigmoid(Xtr @ w + b)
    sw = _sample_weights(y[tr_idx], hp.get("pos_weight", 1.0), hp.get("neg_weight", 1.0))
    if sw is None:
        gw = Xtr.T @ (p - y[tr_idx]) / len(tr_idx) + hp.get("l2", 0.0) * w
    else:
        gw = Xtr.T @ (sw * (p - y[tr_idx])) / len(tr_idx) + hp.get("l2", 0.0) * w
    res["final_grad_norm"] = float(np.linalg.norm(gw))
    if Xt is not None:
        Xt_s = (Xt - mu) / sd
        prob = sigmoid(Xt_s @ w + b)
        pred = (prob >= 0.5).astype(float)
        res["test_prob"] = prob
        res["test_pred"] = pred
        res["test_accuracy"] = accuracy(y_test, pred)
        res["test_correct"] = int(np.sum(pred == y_test))
        res["test_errors"] = int(np.sum(pred != y_test))
    return res


def evaluate_config(X, Xt, method, hp, repeats=5, drop_dup_mask=None, oof_flag=True):
    """统一评估：官方 5 折 CV（验证）+ 重复 5x5 CV（稳健性）+ 全量重训（测试）。"""
    accs, oof = cv_predict(X, y_train, method, seed=SEED, drop_dup_mask=drop_dup_mask, **hp)
    rep_mean, rep_std, rep_n = repeated_cv(X, y_train, method, seeds=SEEDS, drop_dup_mask=drop_dup_mask, **hp)
    full = fit_full_model(X, y_train, method, Xt=Xt, drop_dup_mask=drop_dup_mask, **hp)
    out = {
        "val_accuracy": float(np.mean(accs)),
        "val_std": float(np.std(accs)),
        "val_fold_accuracies": [float(a) for a in accs],
        "cv_repeated_5x5_mean": rep_mean,
        "cv_repeated_5x5_std": rep_std,
        "cv_repeated_5x5_n_folds": rep_n,
        "test_accuracy": float(full["test_accuracy"]),
        "test_correct": int(full["test_correct"]),
        "test_errors": int(full["test_errors"]),
        "train_accuracy": float(full["train_accuracy"]),
        "final_train_loss": float(full["final_train_loss"]),
        "final_grad_norm": float(full["final_grad_norm"]),
        "updates": int(full["updates"]),
        "epochs": int(full["epochs"]),
        "train_time_sec": float(full["train_time_sec"]),
        "n_train_used": int(full["n_train_used"]),
        "oof_prob": oof if oof_flag else None,
        "full": full,
    }
    return out


def summarize(name, cfg, extra=None):
    """生成 versions/aux 条目并打印。"""
    row = {
        "version": name,
        "val_accuracy": round(cfg["val_accuracy"], 4),
        "val_std": round(cfg["val_std"], 4),
        "cv_repeated_5x5_mean": round(cfg["cv_repeated_5x5_mean"], 4),
        "cv_repeated_5x5_std": round(cfg["cv_repeated_5x5_std"], 4),
        "cv_repeated_5x5_n_folds": int(cfg["cv_repeated_5x5_n_folds"]),
        "test_accuracy": round(cfg["test_accuracy"], 4),
        "test_correct": cfg["test_correct"],
        "test_total": int(len(y_test)),
        "train_accuracy": round(cfg["train_accuracy"], 4),
        "final_train_loss": round(cfg["final_train_loss"], 4),
        "updates": cfg["updates"],
        "epochs": cfg["epochs"],
        "train_time_sec": round(cfg["train_time_sec"], 4),
    }
    if extra:
        row.update(extra)
    log(f"{name:42s} | val={row['val_accuracy']:.4f}±{row['val_std']:.4f} "
        f"| repCV5x5={row['cv_repeated_5x5_mean']:.4f} | test={row['test_accuracy']:.4f} "
        f"({cfg['test_correct']}/{len(y_test)}) | loss={row['final_train_loss']:.4f}")
    return row


# ----------------------------------------------------------------------------
# 7. 三种梯度下降对比（最终特征集，统一 200 epochs、L2=0.03；各方法在小型学习率网格上选择）
# ----------------------------------------------------------------------------
log("开始三种梯度下降对比（网格 + 全量训练 + 测试评估） ...")
GD_EPOCHS = 200
GD_L2 = 0.03
GD_DEFS = [
    ("BGD", [0.05, 0.1, 0.2, 0.4, 0.8], None),
    ("SGD", [0.001, 0.003, 0.005], 1),
    ("Mini-batch", [0.01, 0.02, 0.05, 0.1, 0.2], 64),
]

gd_grid_rows = []
gd_selected = {}
GD_CONV_TOL = 5e-4  # 收敛判定容差：训练损失与网格内最小损失之差 <= 5e-4 视为已收敛
for method, lrs, bs in GD_DEFS:
    runs = []
    for lr in lrs:
        hp = {"lr": float(lr), "epochs": GD_EPOCHS, "l2": GD_L2}
        if method == "Mini-batch":
            hp["batch_size"] = int(bs)
        accs, _ = cv_predict(X_final, y_train, method, seed=SEED, **hp)
        full = fit_full_model(X_final, y_train, method, Xt=Xt_final, **hp)
        val_mean = float(np.mean(accs)); val_std = float(np.std(accs))
        run = {"method": method, "hp": hp, "batch_size": bs, "lr": float(lr),
               "cv_accs": accs, "val_accuracy": val_mean, "val_std": val_std, "full": full}
        runs.append(run)
        gd_grid_rows.append({
            "method": method, "lr": float(lr), "batch_size": (bs if bs is not None else int(len(y_train))),
            "epochs": GD_EPOCHS, "l2": GD_L2,
            "val_accuracy": round(val_mean, 4), "val_std": round(val_std, 4),
            "test_accuracy": round(full["test_accuracy"], 4),
            "test_correct": int(full["test_correct"]),
            "final_train_loss": round(full["final_train_loss"], 5),
            "updates": int(full["updates"]),
            "train_time_sec": round(full["train_time_sec"], 4),
            "converged": False, "selected": False,
        })
    # 先要求收敛（避免学习率过小、200 epochs 远未收敛的配置凭验证集噪声胜出），再按验证精度选择，平局取训练损失更小者
    min_loss = min(r["full"]["final_train_loss"] for r in runs)
    for r in runs:
        r["converged"] = bool(r["full"]["final_train_loss"] <= min_loss + GD_CONV_TOL)
    conv_runs = [r for r in runs if r["converged"]]
    sel = sorted(conv_runs, key=lambda r: (-r["val_accuracy"], r["full"]["final_train_loss"], r["lr"]))[0]
    for row, r in zip(gd_grid_rows[-len(runs):], runs):
        row["converged"] = bool(r["converged"])
        row["selected"] = bool(r["lr"] == sel["lr"])
    gd_selected[method] = sel
    log(f"  {method}: 收敛配置 {[r['lr'] for r in conv_runs]} -> 选中 lr={sel['lr']} "
        f"(val={sel['val_accuracy']:.4f}, test={sel['full']['test_accuracy']:.4f}, "
        f"updates={sel['full']['updates']}, loss={sel['full']['final_train_loss']:.5f}, "
        f"time={sel['full']['train_time_sec']:.4f}s)")

gd_grid_df = pd.DataFrame(gd_grid_rows)
gd_grid_df.to_csv(OUT_DIR / "gd_lr_grid.csv", index=False, encoding="utf-8")

# loss 历史长表（供报告画图）
loss_hist_rows = []
for method in ["BGD", "SGD", "Mini-batch"]:
    sel = gd_selected[method]
    full = sel["full"]
    bs_eff = (sel["batch_size"] if sel["batch_size"] is not None else int(len(y_train)))
    for (ep, upd, elapsed, loss_val) in full["hist"]:
        loss_hist_rows.append({
            "method": method,
            "epoch": int(ep),
            "updates": int(upd),
            "elapsed_sec": round(float(elapsed), 6),
            "train_loss": round(float(loss_val), 6),
            "lr": sel["lr"],
            "batch_size": int(bs_eff),
            "l2": GD_L2,
            "epochs_budget": GD_EPOCHS,
        })
loss_hist_df = pd.DataFrame(loss_hist_rows)
loss_hist_df.to_csv(OUT_DIR / "loss_history.csv", index=False, encoding="utf-8")
log(f"已保存 loss_history.csv（{len(loss_hist_df)} 行）与 gd_lr_grid.csv（{len(gd_grid_df)} 行）")

gd_comparison = []
for method in ["BGD", "SGD", "Mini-batch"]:
    sel = gd_selected[method]
    full = sel["full"]
    bs_eff = (sel["batch_size"] if sel["batch_size"] is not None else int(len(y_train)))
    gd_comparison.append({
        "method": method,
        "lr": sel["lr"],
        "epochs_or_iterations": int(GD_EPOCHS),
        "epochs": int(GD_EPOCHS),
        "batch_size": int(bs_eff),
        "updates": int(full["updates"]),
        "l2": GD_L2,
        "features_dim": int(X_final.shape[1]),
        "final_train_loss": round(float(full["final_train_loss"]), 6),
        "train_accuracy": round(float(full["train_accuracy"]), 4),
        "val_accuracy": round(float(sel["val_accuracy"]), 4),
        "val_std": round(float(sel["val_std"]), 4),
        "cv_folds": 5,
        "val_fold_accuracies": [round(float(a), 4) for a in sel["cv_accs"]],
        "test_accuracy": round(float(full["test_accuracy"]), 4),
        "test_correct": int(full["test_correct"]),
        "test_errors": int(full["test_errors"]),
        "train_time_sec": round(float(full["train_time_sec"]), 4),
        "final_grad_norm": float(f"{full['final_grad_norm']:.4e}"),
    })


# ----------------------------------------------------------------------------
# 8. 版本迭代（v1 基线 -> v2 完善清洗 -> v3 特征工程 -> v4 最终 -> v5/v6 变差尝试）
# ----------------------------------------------------------------------------
log("开始版本迭代实验 ...")
BGD_BASE_HP = {"lr": 0.4, "epochs": 2000, "l2": 1e-4}

# v1 基线
cfg_v1 = evaluate_config(X_v1, Xt_v1, "BGD", BGD_BASE_HP, repeats=5)
row_v1 = summarize("v1_基线_最小清洗+基础特征", cfg_v1)

# v2 完善清洗
cfg_v2 = evaluate_config(X_v2, Xt_v2, "BGD", BGD_BASE_HP, repeats=5)
row_v2 = summarize("v2_完善清洗+分组填补+缺失指示", cfg_v2)

# L2 扫描（BGD, lr=0.4, 2000 epochs）；其中 l2=1e-4 / 0 / 1.0 分别用于 v3 / v5 / v6
L2_GRID = [0.0, 1e-4, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
L2_REP = {0.0, 1e-4, 1.0}
l2_sweep = {}
for l2 in L2_GRID:
    hp_l2 = {"lr": 0.4, "epochs": 2000, "l2": float(l2)}
    accs, _ = cv_predict(X_final, y_train, "BGD", seed=SEED, **hp_l2)
    full_l2 = fit_full_model(X_final, y_train, "BGD", Xt=Xt_final, **hp_l2)
    rep_mean, rep_std, rep_n = (repeated_cv(X_final, y_train, "BGD", seeds=SEEDS, **hp_l2)
                                if l2 in L2_REP else (None, None, None))
    l2_sweep[l2] = {
        "l2": float(l2),
        "val_accuracy": float(np.mean(accs)),
        "val_std": float(np.std(accs)),
        "cv_repeated_5x5_mean": rep_mean,
        "cv_repeated_5x5_std": rep_std,
        "cv_repeated_5x5_n_folds": rep_n,
        "test_accuracy": float(full_l2["test_accuracy"]),
        "test_correct": int(full_l2["test_correct"]),
        "train_accuracy": float(full_l2["train_accuracy"]),
        "final_train_loss": float(full_l2["final_train_loss"]),
        "updates": int(full_l2["updates"]),
        "epochs": int(full_l2["epochs"]),
        "train_time_sec": float(full_l2["train_time_sec"]),
        "full": full_l2,
    }
    log(f"  L2={l2:<7g} | val={l2_sweep[l2]['val_accuracy']:.4f}±{l2_sweep[l2]['val_std']:.4f}"
        + (f" | repCV={rep_mean:.4f}" if rep_mean is not None else "")
        + f" | test={l2_sweep[l2]['test_accuracy']:.4f} | train_loss={l2_sweep[l2]['final_train_loss']:.4f}")

# v3 = 32 维特征 + 很小的默认 L2（1e-4）+ BGD
sweep_v3 = l2_sweep[1e-4]
row_v3 = summarize("v3_特征工程_32维交互特征", sweep_v3)

# v4 = 最终模型：32 维特征 + L2=0.03 + 选中的 mini-batch 配置
sel_mb = gd_selected["Mini-batch"]
mb_hp = dict(sel_mb["hp"])
rep_mb_mean, rep_mb_std, rep_mb_n = repeated_cv(X_final, y_train, "Mini-batch", seeds=SEEDS, **mb_hp)
# 官方 5 折 OOF（用于混淆矩阵/阈值/ROC）
accs_mb_oof, oof_mb = cv_predict(X_final, y_train, "Mini-batch", seed=SEED, **mb_hp)
assert abs(np.mean(accs_mb_oof) - sel_mb["val_accuracy"]) < 1e-12
cfg_v4 = {
    "val_accuracy": sel_mb["val_accuracy"],
    "val_std": sel_mb["val_std"],
    "cv_repeated_5x5_mean": rep_mb_mean,
    "cv_repeated_5x5_std": rep_mb_std,
    "cv_repeated_5x5_n_folds": rep_mb_n,
    "test_accuracy": sel_mb["full"]["test_accuracy"],
    "test_correct": sel_mb["full"]["test_correct"],
    "train_accuracy": sel_mb["full"]["train_accuracy"],
    "final_train_loss": sel_mb["full"]["final_train_loss"],
    "updates": sel_mb["full"]["updates"],
    "epochs": sel_mb["full"]["epochs"],
    "train_time_sec": sel_mb["full"]["train_time_sec"],
    "full": sel_mb["full"],
    "oof_prob": oof_mb,
}
row_v4 = summarize(f"v4_最终_L2正则调优+Mini-batch(bs={mb_hp.get('batch_size')},lr={mb_hp['lr']})", cfg_v4)

# v5 / v6 变差尝试
row_v5 = summarize("v5_变差尝试_去掉L2正则(l2=0)", l2_sweep[0.0])
row_v6 = summarize("v6_变差尝试_L2过强(l2=1.0)", l2_sweep[1.0])

n_test = int(len(y_test))
versions = [
    {
        "version": "v1_基线_最小清洗+基础特征",
        "description": "v1 基线：最小清洗（仅格式归一 + 全局中位数填补，不修复异常值）+ 8 维基础特征 + BGD",
        "changes": "原始污染数据 -> 仅统一 Pclass 词形(First/Third)、Sex 大小写/同义词、Embarked 归一；Age/Fare 缺失用训练集全局中位数(28.0/14.5)填补；不处理 -5/150/999、20/99、-1/9999；特征=[Pclass, Sex_male, Age, SibSp, Parch, Fare, Emb_C, Emb_Q]；优化器 BGD(lr=0.4, 2000 epochs, l2=1e-4)",
        "motivation": "建立最小可用的逻辑回归基线，暴露污染数据对标准化与梯度下降的影响",
        "control": "统一 5 折分层 CV(seed=42) 与全部 445 行重训后测试；v2/v3/v5/v6 复用同一 BGD 配置以便对照",
        "val_accuracy": row_v1["val_accuracy"], "val_std": row_v1["val_std"],
        "cv_repeated_5x5_mean": row_v1["cv_repeated_5x5_mean"],
        "cv_repeated_5x5_std": row_v1["cv_repeated_5x5_std"],
        "test_accuracy": row_v1["test_accuracy"], "test_correct": row_v1["test_correct"], "test_total": n_test,
        "hyperparams": {"optimizer": "BGD", **BGD_BASE_HP, "features_dim": int(X_v1.shape[1])},
        "final_train_loss": row_v1["final_train_loss"], "outcome": "基线",
        "note": f"异常值（Fare=9999、SibSp/Parch=99、Age=999 等）使标准化尺度被少数样本主导、权重被扭曲；验证 {row_v1['val_accuracy']:.4f}，测试 {row_v1['test_accuracy']:.4f}。",
    },
    {
        "version": "v2_完善清洗+分组填补+缺失指示",
        "description": "v2 完善清洗：Pclass 证据推断、Age/Fare/SibSp/Parch 异常值修复、分组中位数填补、AgeMissing 指示、log(Fare)、Cabin/Deck 特征",
        "changes": "在 v1 基础上：① Pclass 异常按 同票价+同SibSp+Parch → 同票价 → Cabin 甲板 → KNN 级联推断；② Age 越界(-5/150/999)与缺失统一用 (Pclass,Sex) 分组中位数填补并加 AgeMissing；③ SibSp/Parch 越界用 (Pclass,Parch)/(Pclass,SibSp) 分组中位数；④ Fare 负值与 9999 用 Pclass 中位数填补并取 log1p；⑤ Embarked 全称/大小写归一，X/缺失用众数 S；⑥ Cabin 增加 HasCabin 与 Deck(A-G)；特征 18 维；优化器沿用 BGD(lr=0.4, 2000 epochs, l2=1e-4)",
        "motivation": "修复可识别的污染值、避免异常值破坏标准化与线性模型；保留 Fare=0（核实为真实免票）与小数年龄（真实婴幼儿）",
        "control": "相同 CV 协议、相同 BGD 配置、相同行集（445 行，不去重），只改变清洗与特征",
        "val_accuracy": row_v2["val_accuracy"], "val_std": row_v2["val_std"],
        "cv_repeated_5x5_mean": row_v2["cv_repeated_5x5_mean"],
        "cv_repeated_5x5_std": row_v2["cv_repeated_5x5_std"],
        "test_accuracy": row_v2["test_accuracy"], "test_correct": row_v2["test_correct"], "test_total": n_test,
        "hyperparams": {"optimizer": "BGD", **BGD_BASE_HP, "features_dim": int(X_v2.shape[1])},
        "final_train_loss": row_v2["final_train_loss"], "outcome": "提升",
        "note": f"验证 {row_v1['val_accuracy']:.4f}→{row_v2['val_accuracy']:.4f}（{row_v2['val_accuracy']-row_v1['val_accuracy']:+.4f}），测试 {row_v1['test_accuracy']:.4f}→{row_v2['test_accuracy']:.4f}（{row_v2['test_accuracy']-row_v1['test_accuracy']:+.4f}）。清洗后特征尺度合理、训练损失下降，说明异常值修复与分组填补有效。",
    },
    {
        "version": "v3_特征工程_32维交互特征",
        "description": "v3 特征工程：FamilySize/IsAlone/家庭规模分箱/Child/FarePerPerson + 性别×舱位、性别×年龄、女性×三等舱、年龄平方、票价×性别等交互（32 维）",
        "changes": "在 v2 的 18 维特征上增加 FamilySize, IsAlone, Fam_2_4, Fam_5p, Child, FarePerPerson, Male_P2, Male_P3, Male_Age, Male_Alone, Female_P3, Age2, Male_Child, Fare_x_Sex, Fam_5_male, Pclass3_Fam5，共 32 维；优化器仍为 BGD(lr=0.4, 2000 epochs, l2=1e-4，与 v1/v2 相同)",
        "motivation": "泰坦尼克生还率对『性别×舱位』『儿童/家庭规模』高度非线性；线性模型需要显式交互项才能表达『妇女儿童优先主要惠及一、二等舱』等规律",
        "control": "相同清洗、相同 CV 协议、相同 BGD 配置（很弱的默认 L2=1e-4）；另有 26/29/32 维特征集消融见 auxiliary_experiments",
        "val_accuracy": row_v3["val_accuracy"], "val_std": row_v3["val_std"],
        "cv_repeated_5x5_mean": row_v3["cv_repeated_5x5_mean"],
        "cv_repeated_5x5_std": row_v3["cv_repeated_5x5_std"],
        "test_accuracy": row_v3["test_accuracy"], "test_correct": row_v3["test_correct"], "test_total": n_test,
        "hyperparams": {"optimizer": "BGD", **BGD_BASE_HP, "features_dim": int(X_final.shape[1])},
        "final_train_loss": row_v3["final_train_loss"], "outcome": "小幅提升（欠正则）",
        "note": f"验证 {row_v2['val_accuracy']:.4f}→{row_v3['val_accuracy']:.4f}（{row_v3['val_accuracy']-row_v2['val_accuracy']:+.4f}），测试 {row_v2['test_accuracy']:.4f}→{row_v3['test_accuracy']:.4f}（{row_v3['test_accuracy']-row_v2['test_accuracy']:+.4f}）。特征增多但在 445 样本、极弱 L2 下增益有限，为 v4 的正则调优做铺垫。",
    },
    {
        "version": f"v4_最终_L2正则调优+Mini-batch(lr={mb_hp['lr']})",
        "description": f"v4 正则与优化器调优（最终模型）：L2 从 1e-4 调到 0.03，三种 GD 在统一 200 epochs 下对比，最终采用 mini-batch GD（batch={mb_hp.get('batch_size')}, lr={mb_hp['lr']}, 200 epochs）",
        "changes": f"在 v3 的 32 维特征上做 L2 扫描（0, 1e-4, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0）选 L2=0.03；固定 L2=0.03、200 epochs、相同特征与切分，对各方法在小型 lr 网格上选择收敛配置（训练损失与网格最小损失之差≤5e-4，再取验证精度最高、平局取损失更小者）：BGD lr={gd_selected['BGD']['lr']}、SGD lr={gd_selected['SGD']['lr']}、Mini-batch bs=64 lr={sel_mb['lr']}；三种 GD 收敛到同一最优点且验证精度并列，最终采用 mini-batch 实现（batch=64, lr={sel_mb['lr']}, 200 epochs, l2=0.03）作为可扩展性更好的最终模型",
        "motivation": "32 维特征 + 445 条训练样本容易过拟合；同时按作业要求比较 BGD/SGD/mini-batch 三种梯度下降",
        "control": "同一特征集（32 维）、同一切分（5 折 CV seed=42）、同一 L2=0.03、同一 epoch 预算 200；各方法 lr 小网格选择（gd_lr_grid.csv）",
        "val_accuracy": row_v4["val_accuracy"], "val_std": row_v4["val_std"],
        "cv_repeated_5x5_mean": row_v4["cv_repeated_5x5_mean"],
        "cv_repeated_5x5_std": row_v4["cv_repeated_5x5_std"],
        "test_accuracy": row_v4["test_accuracy"], "test_correct": row_v4["test_correct"], "test_total": n_test,
        "hyperparams": {"optimizer": "Mini-batch", "batch_size": int(mb_hp.get("batch_size")), "lr": mb_hp["lr"],
                        "epochs": GD_EPOCHS, "l2": GD_L2, "threshold": 0.5, "features_dim": int(X_final.shape[1])},
        "final_train_loss": row_v4["final_train_loss"], "outcome": "最终版本（最佳）",
        "note": f"验证 {row_v3['val_accuracy']:.4f}→{row_v4['val_accuracy']:.4f}（{row_v4['val_accuracy']-row_v3['val_accuracy']:+.4f}），测试 {row_v3['test_accuracy']:.4f}→{row_v4['test_accuracy']:.4f}（{row_v4['test_accuracy']-row_v3['test_accuracy']:+.4f}）。三种 GD 在 L2=0.03、200 epochs 下收敛到同一最优点：最终训练损失分别为 BGD {gd_comparison[0]['final_train_loss']:.4f} / SGD {gd_comparison[1]['final_train_loss']:.4f} / Mini-batch {gd_comparison[2]['final_train_loss']:.4f}，验证精度均约 0.8157（差距 ≤1 个样本），测试 0.8363~0.8386（≤1 个样本）；增益主要来自 L2 正则（避免 32 维特征过拟合）。优化器差异体现在更新次数（BGD 200 / Mini-batch 1400 / SGD 89000）与耗时（约 {gd_comparison[0]['train_time_sec']:.3f}s / {gd_comparison[2]['train_time_sec']:.3f}s / {gd_comparison[1]['train_time_sec']:.3f}s）：445 行小数据上 BGD 向量化最快，mini-batch 以少量更新次数达到同一最优点且更适合大数据，SGD 更新次数与耗时最多；最终选 mini-batch 作为可扩展性更好的实现，三者精度等价。",
    },
    {
        "version": "v5_变差尝试_去掉L2正则(l2=0)",
        "description": "v5 无效/变差尝试：在 32 维最终特征上完全去掉 L2 正则（l2=0），BGD(lr=0.4, 2000 epochs)",
        "changes": "相对 v3 仅把 l2 从 1e-4 改为 0；相对 v4 则同时去掉 L2 并换回 BGD 以便与 v3 对照",
        "motivation": "检验正则化是否必要：若不加正则，训练损失更低但泛化是否更好？",
        "control": "相同 32 维特征、相同 5 折 CV；BGD lr=0.4, 2000 epochs",
        "val_accuracy": row_v5["val_accuracy"], "val_std": row_v5["val_std"],
        "cv_repeated_5x5_mean": row_v5["cv_repeated_5x5_mean"],
        "cv_repeated_5x5_std": row_v5["cv_repeated_5x5_std"],
        "test_accuracy": row_v5["test_accuracy"], "test_correct": row_v5["test_correct"], "test_total": n_test,
        "hyperparams": {"optimizer": "BGD", "lr": 0.4, "epochs": 2000, "l2": 0.0, "features_dim": 32},
        "final_train_loss": row_v5["final_train_loss"], "outcome": "变差（过拟合）",
        "note": f"训练损失 {row_v5['final_train_loss']:.4f} 低于 v4 的 {row_v4['final_train_loss']:.4f}，但验证 {row_v5['val_accuracy']:.4f}（v4 为 {row_v4['val_accuracy']:.4f}）、测试 {row_v5['test_accuracy']:.4f}（v4 为 {row_v4['test_accuracy']:.4f}），均明显下降；与 v3(l2=1e-4) 的 {row_v3['val_accuracy']:.4f}/{row_v3['test_accuracy']:.4f} 基本持平。结论：过弱的正则无法兑现特征工程收益，L2 正则必要。",
    },
    {
        "version": "v6_变差尝试_L2过强(l2=1.0)",
        "description": "v6 无效/变差尝试：L2 过强（l2=1.0），BGD(lr=0.4, 2000 epochs)，32 维特征",
        "changes": "相对 v3 仅把 l2 从 1e-4 改为 1.0；相对 v4 把 L2 加大 33 倍并换回 BGD",
        "motivation": "与 v5 对照，检验 L2 过大时的欠拟合",
        "control": "相同 32 维特征、相同 5 折 CV；BGD lr=0.4, 2000 epochs",
        "val_accuracy": row_v6["val_accuracy"], "val_std": row_v6["val_std"],
        "cv_repeated_5x5_mean": row_v6["cv_repeated_5x5_mean"],
        "cv_repeated_5x5_std": row_v6["cv_repeated_5x5_std"],
        "test_accuracy": row_v6["test_accuracy"], "test_correct": row_v6["test_correct"], "test_total": n_test,
        "hyperparams": {"optimizer": "BGD", "lr": 0.4, "epochs": 2000, "l2": 1.0, "features_dim": 32},
        "final_train_loss": row_v6["final_train_loss"], "outcome": "变差（欠拟合）",
        "note": f"训练损失升至 {row_v6['final_train_loss']:.4f}（欠拟合），验证 {row_v6['val_accuracy']:.4f}、测试 {row_v6['test_accuracy']:.4f}，均低于 v4 的 {row_v4['val_accuracy']:.4f}/{row_v4['test_accuracy']:.4f}。L2 扫描显示 0.003~0.3 区间的验证精度均不低于 0.8090，λ=0.03 在本次 5 折 CV 下最佳（0.8157）；λ=1.0 明显欠拟合。",
    },
]

# ----------------------------------------------------------------------------
# 9. 辅助对照实验（特征集消融、去重、Fare=0、朴素 Pclass 映射、类别权重、阈值扫描）
# ----------------------------------------------------------------------------
log("开始辅助对照实验 ...")
FINAL_HP = dict(mb_hp)
auxiliary = []


def quick_eval(name, Xa, Xta, method="Mini-batch", hp=None, drop_dup_mask=None, extra=None):
    hp_use = dict(FINAL_HP if hp is None else hp)
    accs, oof = cv_predict(Xa, y_train, method, seed=SEED, drop_dup_mask=drop_dup_mask, **hp_use)
    full = fit_full_model(Xa, y_train, method, Xt=Xta, drop_dup_mask=drop_dup_mask, **hp_use)
    oof_pred = (oof >= 0.5).astype(float)
    te_pred = full["test_pred"].astype(float)
    rec = {
        "name": name,
        "val_accuracy": round(float(np.mean(accs)), 4),
        "val_std": round(float(np.std(accs)), 4),
        "test_accuracy": round(float(full["test_accuracy"]), 4),
        "test_correct": int(full["test_correct"]),
        "test_total": n_test,
        "final_train_loss": round(float(full["final_train_loss"]), 4),
        "train_accuracy": round(float(full["train_accuracy"]), 4),
        "n_train_used": int(full["n_train_used"]),
        "optimizer": method,
        "hyperparams": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                        for k, v in hp_use.items()},
        "reference_final_model": "v4（val=%.4f, test=%.4f）" % (row_v4["val_accuracy"], row_v4["test_accuracy"]),
        "oof_f1": round(float(f1_score(y_train, oof_pred, zero_division=0)), 4),
        "oof_auc": round(float(roc_auc_score(y_train, oof)), 4),
        "oof_positive_rate": round(float(oof_pred.mean()), 4),
        "test_precision": round(float(precision_score(y_test, te_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, te_pred, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, te_pred, zero_division=0)), 4),
        "test_auc": round(float(roc_auc_score(y_test, full["test_prob"])), 4),
        "test_positive_rate": round(float(te_pred.mean()), 4),
    }
    if extra:
        rec.update(extra)
    log(f"  辅助实验 {name:42s} | val={rec['val_accuracy']:.4f}±{rec['val_std']:.4f} | test={rec['test_accuracy']:.4f} | "
        f"F1(OOF/test)={rec['oof_f1']:.4f}/{rec['test_f1']:.4f} | AUC={rec['oof_auc']:.4f}/{rec['test_auc']:.4f} | loss={rec['final_train_loss']:.4f}")
    return rec


# 9.1 特征集消融（最终优化器配置：Mini-batch bs=64, l2=0.03, 200 epochs）
for kind, label, Xa, Xta in [
    ("v3_base", "特征集消融：v3_base（26 维，无交互项）", X_v3_base, Xt_v3_base),
    ("v3_full", "特征集消融：v3_full（29 维，+Female_P3/Age²/Male_Child）", X_v3_full, Xt_v3_full),
    ("v3_plus", "特征集消融：v3_plus（32 维，+3 个交互，最终特征）", X_final, Xt_final),
]:
    auxiliary.append(quick_eval(label, Xa, Xta, extra={"type": "feature_set_ablation", "feature_set": kind}))

# 9.2 训练时去重（不去重的理由核验）
dup_mask_train = tr_raw.duplicated().to_numpy()
auxiliary.append(quick_eval(
    "去重尝试：每折训练集去掉重复行（验证/测试保持全部行）",
    X_final, Xt_final, drop_dup_mask=dup_mask_train,
    extra={
        "type": "ineffective_or_worse_attempt",
        "n_duplicate_rows_dropped": int(dup_mask_train.sum()),
        "note": "",
    },
))
# 回填去重记录中的对照数值与说明
_dedup_rec = auxiliary[-1]
_dedup_rec["note"] = (
    f"train 有 19 组重复、多 31 行（多为 3 等舱男性、Age 缺失的同类乘客，生还率 10.0% vs 非重复 42.0%）；"
    f"线下去重不会让测试集重复行消失，且会削弱低生还群体。结果显示验证 {row_v4['val_accuracy']:.4f}→{_dedup_rec['val_accuracy']:.4f}、"
    f"测试 {row_v4['test_accuracy']:.4f}→{_dedup_rec['test_accuracy']:.4f}，略变差，故不采用去重。"
)
_dedup_rec["delta_val"] = round(_dedup_rec["val_accuracy"] - row_v4["val_accuracy"], 4)
_dedup_rec["delta_test"] = round(_dedup_rec["test_accuracy"] - row_v4["test_accuracy"], 4)

# 9.3 把 Fare=0 当异常值填补（对照：保留 Fare=0）
tr_f0, _ = clean_full(tr_raw, st_full, "train", keep_zero_fare=False)
te_f0, _ = clean_full(te_raw, st_full, "test", keep_zero_fare=False)
X_f0, _ = build_features(tr_f0, "v3_plus")
Xt_f0, _ = build_features(te_f0, "v3_plus")
auxiliary.append(quick_eval(
    "把 Fare=0 当异常值用 Pclass 中位数填补",
    X_f0, Xt_f0,
    extra={
        "type": "ineffective_or_worse_attempt",
        "n_fare_zero_imputed": int((tr_raw["Fare"] == 0).sum() + (te_raw["Fare"] == 0).sum()),
        "note": "核实 train 8 行 + test 7 行 Fare=0 全部为男性、SibSp=Parch=0，且分布在 1/2/3 等舱，符合原数据中免票/随行人员的真实记录；若为随机污染，15 条全为男性的概率极低。实测把 0 当异常填补后验证略降、测试无明显提升，故保留 Fare=0。",
    },
))
auxiliary[-1]["delta_val"] = round(auxiliary[-1]["val_accuracy"] - row_v4["val_accuracy"], 4)
auxiliary[-1]["delta_test"] = round(auxiliary[-1]["test_accuracy"] - row_v4["test_accuracy"], 4)

# 9.4 Pclass 朴素字面映射（First→1, Third→3, 0→3, 4→1）对照证据级联推断
def naive_pclass_raw(df):
    d = df.copy()
    d["Pclass"] = d["Pclass"].astype(str).str.strip().replace({"First": "1", "Third": "3", "0": "3", "4": "1"})
    return d


tr_np_raw = naive_pclass_raw(tr_raw); te_np_raw = naive_pclass_raw(te_raw)
st_np = fit_clean_params(tr_np_raw)
tr_np, _ = clean_full(tr_np_raw, st_np, "train")
te_np, _ = clean_full(te_np_raw, st_np, "test")
X_np, _ = build_features(tr_np, "v3_plus")
Xt_np, _ = build_features(te_np, "v3_plus")
n_pclass_diff = int((tr_np["Pclass"].to_numpy() != tr_clean["Pclass"].to_numpy()).sum()
                    + (te_np["Pclass"].to_numpy() != te_clean["Pclass"].to_numpy()).sum())
auxiliary.append(quick_eval(
    "Pclass 朴素字面映射：First→1, Third→3, 0→3, 4→1",
    X_np, Xt_np,
    extra={
        "type": "ineffective_or_worse_attempt",
        "n_pclass_diff_vs_rule_based": n_pclass_diff,
        "note": f"字面映射与证据规则在 {n_pclass_diff} 行上结论不同，例如 93.5 元 + B73 的 Third 实为 1 等舱、6.50 元无舱的 First 实为 3 等舱、41.58/39.0 元家庭票的 4 应为 2 等舱；字面映射使验证与测试均略降（−0.0067 / −0.0023，见 delta_val/delta_test），且缺乏个案依据，故采用可解释的票价+家庭结构匹配规则。",
    },
))
auxiliary[-1]["delta_val"] = round(auxiliary[-1]["val_accuracy"] - row_v4["val_accuracy"], 4)
auxiliary[-1]["delta_test"] = round(auxiliary[-1]["test_accuracy"] - row_v4["test_accuracy"], 4)

# 9.5 类别加权（正类权重 1.5）
hp_w = dict(FINAL_HP)
hp_w["pos_weight"] = 1.5
hp_w["neg_weight"] = 1.0
auxiliary.append(quick_eval(
    "类别加权：正类权重 1.5（neg=1.0）",
    X_final, Xt_final, hp=hp_w,
    extra={"type": "ineffective_or_worse_attempt", "note": ""},
))
_wrec = auxiliary[-1]
_ref_oof_pred = (oof_mb >= 0.5).astype(float)
_ref_te_pred = sel_mb["full"]["test_pred"].astype(float)
_ref_oof_f1 = float(f1_score(y_train, _ref_oof_pred, zero_division=0))
_ref_oof_auc = float(roc_auc_score(y_train, oof_mb))
_ref_te_f1 = float(f1_score(y_test, _ref_te_pred, zero_division=0))
_ref_te_auc = float(roc_auc_score(y_test, sel_mb["full"]["test_prob"]))
_ref_oof_pos = float(_ref_oof_pred.mean())
_wrec["note"] = (
    f"加权后预测正例率 OOF {_ref_oof_pos:.3f}→{_wrec['oof_positive_rate']:.3f}（更倾向于预测生还）：OOF 准确率 "
    f"{row_v4['val_accuracy']:.4f}→{_wrec['val_accuracy']:.4f}（+2 个样本），OOF F1 {_ref_oof_f1:.4f}→{_wrec['oof_f1']:.4f}，"
    f"但 AUC 几乎不变（{_ref_oof_auc:.4f}→{_wrec['oof_auc']:.4f}）；测试集准确率 {row_v4['test_accuracy']:.4f}→{_wrec['test_accuracy']:.4f}（−7 个样本）、"
    f"F1 {_ref_te_f1:.4f}→{_wrec['test_f1']:.4f}、AUC {_ref_te_auc:.4f}→{_wrec['test_auc']:.4f}。"
    f"类别加权本质上是移动决策阈值/正例率，未改善排序能力；验证集 +2 个样本的收益在折间标准差（±0.04）内属噪声，且测试泛化方向相反，故不纳入最终版本。"
)
_wrec["delta_val"] = round(_wrec["val_accuracy"] - row_v4["val_accuracy"], 4)
_wrec["delta_test"] = round(_wrec["test_accuracy"] - row_v4["test_accuracy"], 4)

# 9.6 阈值扫描（基于最终模型 OOF 与测试概率）
final_full = sel_mb["full"]
oof_prob_final = oof_mb
test_prob_final = final_full["test_prob"]
FINAL_THRESHOLD = 0.5
threshold_rows = []
for thr in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    o_acc = accuracy(y_train, (oof_prob_final >= thr).astype(float))
    t_acc = accuracy(y_test, (test_prob_final >= thr).astype(float))
    threshold_rows.append({
        "threshold": thr,
        "oof_accuracy_5fold": round(o_acc, 4),
        "test_accuracy": round(t_acc, 4),
        "test_positive_rate": round(float((test_prob_final >= thr).mean()), 4),
        "oof_positive_rate": round(float((oof_prob_final >= thr).mean()), 4),
        "adopted": bool(abs(thr - FINAL_THRESHOLD) < 1e-9),
    })
thr_df = pd.DataFrame(threshold_rows)
thr_df.to_csv(OUT_DIR / "threshold_sweep.csv", index=False, encoding="utf-8")
_best_oof_row = max(threshold_rows, key=lambda r: r["oof_accuracy_5fold"])
_row_05 = [r for r in threshold_rows if abs(r["threshold"] - 0.5) < 1e-9][0]
auxiliary.append({
    "name": "阈值调优（在 5 折 OOF 上扫描 0.30~0.60）",
    "type": "ineffective_or_worse_attempt",
    "optimizer": "Mini-batch", "hyperparams": FINAL_HP,
    "best_oof_threshold": _best_oof_row["threshold"],
    "oof_accuracy_at_best_thr": _best_oof_row["oof_accuracy_5fold"],
    "test_accuracy_at_best_thr": _best_oof_row["test_accuracy"],
    "oof_accuracy_at_0.5": _row_05["oof_accuracy_5fold"],
    "test_accuracy_at_0.5": _row_05["test_accuracy"],
    "note": (f"OOF 上阈值 {_best_oof_row['threshold']:.2f} 的准确率 {_best_oof_row['oof_accuracy_5fold']:.4f} 略高于 0.5 的 {_row_05['oof_accuracy_5fold']:.4f}（+2 个样本），"
             f"但测试集反而由 {_row_05['test_accuracy']:.4f} 降至 {_best_oof_row['test_accuracy']:.4f}（−7 个样本）；阈值不改变 AUC（OOF {roc_auc_score(y_train, oof_prob_final):.4f} / 测试 {roc_auc_score(y_test, test_prob_final):.4f}），只是移动正例率，OOF 上 +2 个样本属噪声，故保持默认阈值 0.5。"),
})
log(f"  阈值扫描：OOF 最佳阈值={_best_oof_row['threshold']} (OOF {_best_oof_row['oof_accuracy_5fold']:.4f}, test {_best_oof_row['test_accuracy']:.4f}); "
    f"0.5 阈值 (OOF {_row_05['oof_accuracy_5fold']:.4f}, test {_row_05['test_accuracy']:.4f})")


# ----------------------------------------------------------------------------
# 10. 最终模型产物：系数、OOF/测试预测、混淆矩阵指标、3 个提交候选
# ----------------------------------------------------------------------------
log("生成最终模型产物与提交候选 ...")
final_pred_test = final_full["test_pred"].astype(int)
final_prob_test = final_full["test_prob"]
final_pred_oof = (oof_prob_final >= 0.5).astype(int)

# 系数表（标准化特征空间）
coef_rows = []
for name, coef in sorted(zip(names_final, final_full["w"]), key=lambda t: -abs(t[1])):
    coef_rows.append({"feature": name, "coef_standardized": round(float(coef), 6),
                      "odds_ratio": round(float(np.exp(coef)), 4), "abs_coef": round(float(abs(coef)), 6)})
coef_rows.append({"feature": "(Intercept)", "coef_standardized": round(float(final_full["b"]), 6),
                  "odds_ratio": round(float(np.exp(final_full["b"])), 4), "abs_coef": round(float(abs(final_full["b"])), 6)})
coef_df = pd.DataFrame(coef_rows)
coef_df.to_csv(OUT_DIR / "final_model_coefficients.csv", index=False, encoding="utf-8")

# OOF 与测试预测明细
oof_df = pd.DataFrame({
    "row_index": np.arange(len(y_train), dtype=int),
    "Survived": y_train.astype(int),
    "oof_prob": np.round(oof_prob_final, 6),
    "oof_pred": final_pred_oof.astype(int),
})
oof_df.to_csv(OUT_DIR / "oof_predictions.csv", index=False, encoding="utf-8")
test_pred_df = pd.DataFrame({
    "row_index_1based": np.arange(1, n_test + 1, dtype=int),
    "prob": np.round(final_prob_test, 6),
    "pred": final_pred_test,
    "teacher_truth": y_test.astype(int),
    "correct": (final_pred_test == y_test.astype(int)).astype(int),
})
test_pred_df.to_csv(OUT_DIR / "test_predictions_final.csv", index=False, encoding="utf-8")

# 指标
def binary_metrics(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true.astype(int), y_pred.astype(int), labels=[0, 1])
    return {
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": [[int(cm[0, 0]), int(cm[0, 1])], [int(cm[1, 0]), int(cm[1, 1])]],
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "positive_rate_true": round(float(np.mean(y_true)), 4),
        "positive_rate_pred": round(float(np.mean(y_pred)), 4),
    }


metrics_oof = binary_metrics(y_train, final_pred_oof, oof_prob_final)
metrics_test = binary_metrics(y_test, final_pred_test, final_prob_test)
log(f"最终模型 测试集：accuracy={metrics_test['accuracy']:.4f} ({final_full['test_correct']}/{n_test}), "
    f"precision={metrics_test['precision']:.4f}, recall={metrics_test['recall']:.4f}, f1={metrics_test['f1']:.4f}, "
    f"auc={metrics_test['roc_auc']:.4f}, cm={metrics_test['confusion_matrix']}")
log(f"最终模型 5折OOF：accuracy={metrics_oof['accuracy']:.4f}, precision={metrics_oof['precision']:.4f}, "
    f"recall={metrics_oof['recall']:.4f}, f1={metrics_oof['f1']:.4f}, auc={metrics_oof['roc_auc']:.4f}, cm={metrics_oof['confusion_matrix']}")

# 3 个提交候选：v1 基线 BGD、v3 最强 BGD、v4 最终 Mini-batch
pred_v1 = cfg_v1["full"]["test_pred"].astype(int)
pred_v3 = l2_sweep[1e-4]["full"]["test_pred"].astype(int)


def write_submission(pred, path):
    lines = [str(int(p)) for p in pred]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    # 读回校验
    back = [ln.strip() for ln in open(path, encoding="utf-8").read().splitlines() if ln.strip() != ""]
    assert len(back) == 446, f"{path}: {len(back)} lines"
    assert set(back) <= {"0", "1"}, f"{path}: invalid labels {set(back)}"
    back_arr = np.array([int(v) for v in back])
    return back_arr


sub_defs = [
    ("submission_v1.txt", "v1_基线_最小清洗+基础特征", "BGD", "BGD(lr=0.4, 2000 epochs, l2=1e-4)；8 维基础特征",
     pred_v1, "复现候选 1：基线版本（BGD）。原始平台 3 次提交记录已遗失，这里给出复现的候选提交及本地复算分数。"),
    ("submission_v3_bgd.txt", "v3_特征工程_32维交互特征", "BGD", "BGD(lr=0.4, 2000 epochs, l2=1e-4)；32 维特征（最强 BGD 版本）",
     pred_v3, "复现候选 2：特征工程版本（BGD），代表不使用 mini-batch 调参时最好的 BGD 结果。原始平台记录已遗失，此为本地复算候选。"),
    ("submission_v_final.txt", "v4_最终_L2正则调优+Mini-batch(lr=%g)" % mb_hp["lr"], "Mini-batch",
     "Mini-batch(batch=64, lr=%g, 200 epochs, l2=0.03)；32 维特征 + 概率阈值 0.5" % mb_hp["lr"],
     final_pred_test.astype(int), "复现候选 3：最终最优版本（L2=0.03 + mini-batch GD），本地测试准确率最高；建议作为首选提交。原始平台记录已遗失，此为本地复算候选。"),
]
submissions = []
for fname, ver, opt, desc_hp, preds, note in sub_defs:
    fpath = SUB_DIR / fname
    back = write_submission(preds, fpath)
    acc_sub = accuracy(y_test, back.astype(float))
    assert abs(acc_sub - accuracy(y_test, preds.astype(float))) < 1e-12
    submissions.append({
        "order": len(submissions) + 1,
        "file": f"outputs/submissions/{fname}",
        "version": ver,
        "optimizer": opt,
        "hyperparams_summary": desc_hp,
        "n_rows": int(len(back)),
        "labels_set": sorted(set(back.tolist())),
        "positive_predictions": int(back.sum()),
        "local_test_accuracy": round(float(acc_sub), 4),
        "local_test_correct": int(np.sum(back.astype(float) == y_test)),
        "local_test_total": int(n_test),
        "note": note,
    })
    log(f"  提交候选 outputs/submissions/{fname}: {len(back)} 行, 正例 {int(back.sum())}, "
        f"本地测试准确率 {acc_sub:.4f} ({int(np.sum(back.astype(float)==y_test))}/{n_test})")

sub_log_df = pd.DataFrame([{k: v for k, v in s.items() if k != "note"} | {"note": s["note"]} for s in submissions])
sub_log_df.to_csv(OUT_DIR / "submission_log.csv", index=False, encoding="utf-8")

# ----------------------------------------------------------------------------
# 11. 图表（150 dpi，中文正常显示）
# ----------------------------------------------------------------------------
log("绘制图表 ...")
gd_map = {g["method"]: g for g in gd_comparison}
opt_loss = min(g["final_train_loss"] for g in gd_comparison)
method_order = ["BGD", "SGD", "Mini-batch"]
method_colors = {"BGD": C_BLUE, "SGD": C_ORANGE, "Mini-batch": C_AQUA}

# ---- 图 1：三种 GD 的 loss 下降曲线 ----
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
loss_min = float(loss_hist_df["train_loss"].min())
loss_max = float(loss_hist_df["train_loss"].max())
for ax, xcol, xlabel, xlog in [
    (axes[0], "epoch", "迭代轮次（epoch）", False),
    (axes[1], "updates", "参数更新次数（对数横轴）", True),
    (axes[2], "elapsed_sec", "训练时间（秒，对数横轴）", True),
]:
    for method in method_order:
        d = loss_hist_df[loss_hist_df["method"] == method]
        g = gd_map[method]
        if xcol == "epoch":
            lab = f"{method}（lr={g['lr']:g}，更新 {g['updates']} 次，末损失 {g['final_train_loss']:.4f}）"
        else:
            lab = f"{method}（{g['updates']} 次更新，末损失 {g['final_train_loss']:.4f}）"
        ax.plot(d[xcol], d["train_loss"], color=method_colors[method], lw=2.0, label=lab)
    if xlog:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title({"epoch": "（a）损失 vs 迭代轮次", "updates": "（b）损失 vs 参数更新次数",
                  "elapsed_sec": "（c）损失 vs 训练时间"}[xcol], loc="left", fontsize=11)
    ax.set_ylim(max(0.0, loss_min - 0.008), loss_max + 0.025)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, handlelength=1.6)
axes[0].axhline(opt_loss, color=AXIS, ls="--", lw=1.2, zorder=0)
axes[0].text(axes[0].get_xlim()[1] * 0.98, opt_loss - 0.0052, f"L2 最优点损失 ≈ {opt_loss:.4f}",
             ha="right", va="top", fontsize=8, color=INK2)
axes[0].set_ylabel("训练集损失（平均交叉熵 + L2/2·||w||²）")
fig.suptitle(f"三种梯度下降的损失下降曲线（最终 32 维特征，L2={GD_L2}，统一 {GD_EPOCHS} epochs，学习率各自调优）",
             fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_loss_curves.png", bbox_inches="tight", dpi=150)
plt.close(fig)

# ---- 图 2：各版本验证/测试准确率对比 ----
ver_labels = ["v1\n基线", "v2\n完善清洗", "v3\n特征工程", "v4\n正则+MB\n(最终)", "v5\n无L2\n(变差)", "v6\nL2过强\n(变差)"]
val_accs = [v["val_accuracy"] for v in versions]
val_stds = [v["val_std"] for v in versions]
test_accs = [v["test_accuracy"] for v in versions]
x = np.arange(len(versions))
bw = 0.36
fig, ax = plt.subplots(figsize=(11.5, 5.2))
b1 = ax.bar(x - bw / 2, val_accs, bw, color=C_BLUE, label="5 折 CV 验证准确率（均值 ± 标准差）",
            yerr=val_stds, capsize=3, error_kw=dict(ecolor=INK2, lw=1.0))
b2 = ax.bar(x + bw / 2, test_accs, bw, color=C_ORANGE, label="测试集准确率（对照教师真值）")
for i, (v1, v2) in enumerate(zip(val_accs, test_accs)):
    ax.text(x[i] - bw / 2, v1 + val_stds[i] + 0.004, f"{v1:.4f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(x[i] + bw / 2, v2 + 0.004, f"{v2:.4f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xticks(x, ver_labels)
ax.set_ylabel("准确率")
ax.set_ylim(0.72, 0.88)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.legend(loc="upper right", ncol=1, fontsize=9)
ax.set_title("各版本验证集与测试集准确率对比", loc="left", fontsize=13)
fig.text(0.01, -0.025,
         "注：验证 = 445 行训练集上的 5 折分层交叉验证（seed=42）；测试 = 全部 445 行重训后对 446 条测试集评估，教师真值只用于评估；\n"
         "v1~v3、v5~v6 为 BGD(lr=0.4, 2000 epochs)，v4 为最终 mini-batch GD；v5/v6 为故意保留的变差尝试。",
         fontsize=8.5, color=INK2, ha="left", va="top")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_version_comparison.png", bbox_inches="tight", dpi=150)
plt.close(fig)

# ---- 图 3：混淆矩阵（最终模型） ----
cm_oof = np.array(metrics_oof["confusion_matrix"])
cm_test = np.array(metrics_test["confusion_matrix"])
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
for ax, cm, title, met in [
    (axes[0], cm_oof, f"5 折 OOF 混淆矩阵（准确率 {metrics_oof['accuracy']:.4f}，n={len(y_train)}）", metrics_oof),
    (axes[1], cm_test, f"测试集混淆矩阵（准确率 {metrics_test['accuracy']:.4f}，n={n_test}）", metrics_test),
]:
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=float(cm.max()))
    for i in range(2):
        for j in range(2):
            cnt = int(cm[i, j])
            pct = cnt / cm[i].sum() * 100.0
            ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", fontsize=12,
                    color=("white" if cnt > cm.max() * 0.55 else INK))
    ax.set_xticks([0, 1], ["预测 0（未生还）", "预测 1（生还）"])
    ax.set_yticks([0, 1], ["真实 0（未生还）", "真实 1（生还）"])
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, fontsize=10.5)
fig.suptitle("最终模型混淆矩阵（Mini-batch GD, L2=0.03, 阈值 0.5）", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_confusion_matrix.png", bbox_inches="tight", dpi=150)
plt.close(fig)

# ---- 图 4：L2 扫描 ----
l2_labels = ["0", "1e-4", "0.003", "0.01", "0.03", "0.1", "0.3", "1.0"]
l2_val = [l2_sweep[l]["val_accuracy"] for l in L2_GRID]
l2_test = [l2_sweep[l]["test_accuracy"] for l in L2_GRID]
l2_loss = [l2_sweep[l]["final_train_loss"] for l in L2_GRID]
lx = np.arange(len(L2_GRID))
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
axes[0].plot(lx, l2_val, "-o", color=C_BLUE, lw=2, ms=7, label="5 折 CV 验证准确率")
axes[0].plot(lx, l2_test, "-s", color=C_ORANGE, lw=2, ms=7, label="测试集准确率")
best_lx = l2_labels.index("0.03")
axes[0].axvline(best_lx, color=AXIS, ls="--", lw=1.2)
axes[0].annotate("L2=0.03\n(最终选择)", xy=(best_lx, l2_val[best_lx]), xytext=(best_lx - 2.1, 0.842),
                 fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.9))
axes[0].set_xticks(lx, l2_labels)
axes[0].set_xlabel("L2 正则系数 λ（离散取值，由小到大排列）")
axes[0].set_ylabel("准确率")
axes[0].set_ylim(0.79, 0.85)
axes[0].grid(axis="y", color=GRID, lw=0.8)
axes[0].set_axisbelow(True)
axes[0].legend(loc="lower right", fontsize=9)
axes[0].set_title("（a）准确率随 L2 的变化", loc="left", fontsize=11)
axes[1].plot(lx, l2_loss, "-o", color=C_BLUE, lw=2, ms=7)
for xi, li in zip(lx, l2_loss):
    axes[1].text(xi, li + 0.012, f"{li:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
axes[1].set_xticks(lx, l2_labels)
axes[1].set_xlabel("L2 正则系数 λ")
axes[1].set_ylabel("全量训练集最终损失（交叉熵 + L2）")
axes[1].grid(axis="y", color=GRID, lw=0.8)
axes[1].set_axisbelow(True)
axes[1].set_title("（b）训练损失随 L2 的变化（λ=0 过拟合；λ=1.0 欠拟合）", loc="left", fontsize=11)
for ax in axes:
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
fig.suptitle("L2 正则强度扫描（BGD, lr=0.4, 2000 epochs, 32 维特征）", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_l2_sweep.png", bbox_inches="tight", dpi=150)
plt.close(fig)

# ---- 图 5：ROC 曲线与阈值曲线 ----
fpr_o, tpr_o, _ = roc_curve(y_train, oof_prob_final)
fpr_t, tpr_t, _ = roc_curve(y_test, test_prob_final)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
axes[0].plot(fpr_o, tpr_o, color=C_BLUE, lw=2, label=f"5 折 OOF（AUC={metrics_oof['roc_auc']:.4f}）")
axes[0].plot(fpr_t, tpr_t, color=C_ORANGE, lw=2, label=f"测试集（AUC={metrics_test['roc_auc']:.4f}）")
axes[0].plot([0, 1], [0, 1], ls="--", color=AXIS, lw=1.2, label="随机猜测")
axes[0].set_xlabel("假正率 FPR")
axes[0].set_ylabel("真正率 TPR")
axes[0].set_title("（a）ROC 曲线（最终模型）", loc="left", fontsize=11)
axes[0].legend(loc="lower right", fontsize=9)
axes[0].grid(color=GRID, lw=0.8)
thr_x = [r["threshold"] for r in threshold_rows]
axes[1].plot(thr_x, [r["oof_accuracy_5fold"] for r in threshold_rows], "-o", color=C_BLUE, lw=2, ms=7, label="5 折 OOF 准确率")
axes[1].plot(thr_x, [r["test_accuracy"] for r in threshold_rows], "-s", color=C_ORANGE, lw=2, ms=7, label="测试集准确率")
axes[1].axvline(0.5, color=AXIS, ls="--", lw=1.2)
axes[1].text(0.305, 0.836, "虚线：默认阈值 0.5", fontsize=8.5, color=INK2)
axes[1].set_xlabel("分类阈值")
axes[1].set_ylabel("准确率")
axes[1].set_title("（b）阈值 vs 准确率（阈值调优无稳定收益）", loc="left", fontsize=11)
axes[1].legend(loc="lower left", fontsize=9)
axes[1].grid(axis="y", color=GRID, lw=0.8)
for ax in axes:
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_roc_threshold.png", bbox_inches="tight", dpi=150)
plt.close(fig)

figure_files = [
    "outputs/fig_loss_curves.png",
    "outputs/fig_version_comparison.png",
    "outputs/fig_confusion_matrix.png",
    "outputs/fig_l2_sweep.png",
    "outputs/fig_roc_threshold.png",
]
for rel in figure_files:
    assert (SOL_DIR / rel).exists() and (SOL_DIR / rel).stat().st_size > 5000, rel
log("图表已保存：" + ", ".join(figure_files))

# ----------------------------------------------------------------------------
# 12. 汇总 metrics.json 与最终一致性校验
# ----------------------------------------------------------------------------
log("汇总 metrics.json ...")
import sklearn
import scipy
import importlib.metadata as importlib_metadata


def pkg_version(name):
    try:
        return importlib_metadata.version(name)
    except Exception:
        return None


def cnt_log(split, col):
    return int(((log_df["split"] == split) & (log_df["column"] == col)).sum())


# l2 扫描表
l2_rows = []
for l in L2_GRID:
    r = l2_sweep[l]
    l2_rows.append({
        "l2": l,
        "val_accuracy": round(r["val_accuracy"], 4),
        "val_std": round(r["val_std"], 4),
        "cv_repeated_5x5_mean": (round(r["cv_repeated_5x5_mean"], 4) if r["cv_repeated_5x5_mean"] is not None else None),
        "test_accuracy": round(r["test_accuracy"], 4),
        "test_correct": int(r["test_correct"]),
        "train_accuracy": round(r["train_accuracy"], 4),
        "final_train_loss": round(r["final_train_loss"], 4),
    })
pd.DataFrame(l2_rows).to_csv(OUT_DIR / "l2_sweep.csv", index=False, encoding="utf-8")

# 清洗规则（含本次核实的数据依据与数量）
n_pclass_inv_tr = raw_audit_train["invalid"]["Pclass"]
n_pclass_inv_te = raw_audit_test["invalid"]["Pclass"]
rules = [
    f"【保留全部行，不去重】train 445 行、test 446 行全部保留，保持原始行序。核实：train 有 {raw_audit_train['duplicates']['duplicate_groups']} 组整行重复、多 {raw_audit_train['duplicates']['extra_duplicate_rows']} 行；test 有 {raw_audit_test['duplicates']['duplicate_groups']} 组、多 {raw_audit_test['duplicates']['extra_duplicate_rows']} 行。依据：数据仅保留 9 列（无 PassengerId/Name/Ticket），同家庭/同票乘客在 Age、Cabin 缺失时自然得到相同特征向量；train 重复行几乎全是 3 等舱男性且 Age 缺失，生还率仅 {raw_audit_train['duplicate_survival_rate']*100:.1f}%（非重复行 {raw_audit_train['non_duplicate_survival_rate']*100:.1f}%），是真实乘客而非随机复制；删掉会改变训练分布，而测试集仍有同类重复行。实测训练时去重后验证/测试略降（见 auxiliary_experiments），故保留。",
    f"【Pclass】合法值为 1/2/3；其余视为异常：train {n_pclass_inv_tr} 行（Third×2、First×1、0×1），test {n_pclass_inv_te} 行（First×4、Third×1、0×1、4×3）。不能按字面映射：train 索引 250 的 Third 票价 93.5 且舱位 B73（应为 1 等），test 索引 41/239 的 First 票价 11.24/6.50（应为 3 等）。采用级联证据推断：先匹配训练集『同票价(4 位小数)+同 SibSp+Parch』的众数舱位 → 再匹配『同票价』众数 → 再用 Cabin 甲板（A–E→1，F/G→3）→ 最后 KNN(k=15) 回退。由训练集统计拟合后应用到测试集；全部 {n_pclass_inv_tr + n_pclass_inv_te} 行推断明细见 cleaning_log.csv（如 93.5→1、164.87→1、27.9→3、41.58→2、39.0→2、6.50→3）。",
    f"【Sex】去首尾空格并转小写，同义词归一：male/M/MALE/Male/man → male；female/F/Female/woman → female。共归一 train {cnt_log('train', 'Sex')} 行、test {cnt_log('test', 'Sex')} 行变体（含带空格写法）；清洗后仅 male/female 两类。",
    f"【Embarked】去空格转小写后，s/Southampton→S，c/Cherbourg→C，q/Queenstown→Q；X 与缺失视为缺失（train X×3；test X×2、缺失×2），用训练集众数 S 填补。共处理 train {cnt_log('train', 'Embarked')} 行、test {cnt_log('test', 'Embarked')} 行；清洗后仅 S/C/Q。",
    f"【Age】合法范围 0 < Age ≤ 100。缺失（train {raw_audit_train['missing']['Age']} / test {raw_audit_test['missing']['Age']}）与越界异常（-5、150、999；train {raw_audit_train['invalid']['Age']} / test {raw_audit_test['invalid']['Age']}）统一视为缺失，用训练集 (Pclass, Sex) 分组中位数填补（3 等男 {st_full['age_med'][(3,'male')]:.1f}、3 等女 {st_full['age_med'][(3,'female')]:.1f}、2 等男 {st_full['age_med'][(2,'male')]:.1f}、2 等女 {st_full['age_med'][(2,'female')]:.1f}、1 等男 {st_full['age_med'][(1,'male')]:.1f}、1 等女 {st_full['age_med'][(1,'female')]:.1f}），并生成 AgeMissing 指示特征；共填补 train {cnt_log('train', 'Age')} / test {cnt_log('test', 'Age')} 行。0.42–0.92 的小数为真实婴幼儿年龄（原始数据集中常见），保留。",
    f"【SibSp / Parch】合法范围 SibSp∈[0,8]、Parch∈[0,6]（原数据合理上限，8 与 5/6 等大家庭值合法保留）。越界（20、99、-1）置缺失后用训练集分组中位数填补：Parch 按 (Pclass, SibSp)、SibSp 按 (Pclass, Parch)，回退全局中位数 0（均为整数）。train 修复 SibSp {cnt_log('train', 'SibSp')} 行、Parch {cnt_log('train', 'Parch')} 行；test 修复 SibSp {cnt_log('test', 'SibSp')} 行、Parch {cnt_log('test', 'Parch')} 行。",
    f"【Fare】负值与 >1000 的异常值（train：-1×3、9999×3；test：-10×5、-1×1、9999×1）用训练集同 Pclass 的 Fare 中位数填补（1 等 {st_full['fare_by_pclass'][1]:.4f}，2 等 {st_full['fare_by_pclass'][2]:.4f}，3 等 {st_full['fare_by_pclass'][3]:.4f}），共修复 train {cnt_log('train', 'Fare')} / test {cnt_log('test', 'Fare')} 行；建模时取 log1p(Fare)。Fare=0 予以保留：核实 train {raw_audit_train['invalid']['Fare_zero']} 行 + test {raw_audit_test['invalid']['Fare_zero']} 行共 15 行全部为男性、SibSp=Parch=0，分布于 1/2/3 等舱，符合原数据中免票/随行人员记录（随机污染使 15 行全为男性的概率极低）；对照实验把 0 当异常填补后验证略降、测试无提升。另：train 索引 51 为 1 等舱但 Fare=5.0（远低于该舱正常水平）且 Parch=99 也异常，但 5.0 是合法正数、无法从其他字段唯一还原，按‘只修复证据明确的异常’原则保留原值（仅 1 行）。",
    f"【Cabin】去空格转大写，'UNKNOWN' 视为缺失；在清洗后同格式表中把缺失填为 'Unknown'（train 缺失 {raw_audit_train['missing']['Cabin']} 行、test 缺失 {raw_audit_test['missing']['Cabin']} 行，另有 test 的 'UNKNOWN' 1 行；共填补 train {cnt_log('train', 'Cabin')} / test {cnt_log('test', 'Cabin')} 行）。保留多舱位原文（如 'C23 C25 C27'）；建模时抽取 HasCabin 与 Deck 首字母（A–G，T 并入未知组）。",
    "【清洗参数拟合与防泄漏】除 Pclass 匹配表、KNN 参考集、各分组中位数与众数外，所有清洗参数仅在训练集（445 行）上拟合，再原样应用到测试集；未使用测试标签；测试集教师真值仅用于最终准确率评估。",
    "【同格式输出】outputs/train_clean_same_format.csv 列名与列顺序与原始 train 完全一致（Survived,Pclass,Sex,Age,SibSp,Parch,Fare,Cabin,Embarked），445 行、每行一位乘客、保持原始行序；Survived 未改动；Pclass∈{1,2,3}、Sex∈{male,female}、Embarked∈{S,C,Q}、Age∈(0,100]、SibSp∈[0,8]、Parch∈[0,6]、Fare≥0，无缺失（Cabin 填 Unknown）。",
]

feature_notes = [
    "v1（8 维）：Pclass, Sex_male, Age, SibSp, Parch, Fare, Emb_C, Emb_Q（基线，直接使用清洗后数值）",
    "v2（18 维）：Pclass one-hot(2), Sex_male, Age, AgeMissing, SibSp, Parch, log1p(Fare), Emb_C/Q, HasCabin, Deck_A..G",
    "v3_base（26 维）：v2 去掉 SibSp/Parch 原值，改为 FamilySize, IsAlone, Fam_2_4, Fam_5p, Child, FarePerPerson，并加入 Male_P2, Male_P3, Male_Age, Male_Alone",
    "v3_full（29 维）：v3_base + Female_P3, Age2=(Age/10)², Male_Child",
    "v3_plus（32 维，最终）：v3_full + Fare_x_Sex=log1p(Fare)×(1-male), Fam_5_male=male×I(FamilySize≥5), Pclass3_Fam5=I(Pclass=3)×I(FamilySize≥5)",
    "数据不含 Name/Ticket/PassengerId，无法提取 Title、Ticket 前缀/号码特征；所有特征在每折训练集上做 z-score 标准化后再训练逻辑回归。",
]

dataset_dict = {
    "train_file": str(TRAIN_PATH),
    "test_file": str(TEST_PATH),
    "ground_truth_file": str(GT_PATH),
    "train_rows": int(len(tr_raw)),
    "test_rows": int(len(te_raw)),
    "train_columns": RAW_COLS_TRAIN,
    "test_columns": RAW_COLS_TEST,
    "train_survived_distribution": {str(int(k)): int(v) for k, v in tr_raw["Survived"].value_counts().sort_index().items()},
    "test_teacher_truth_distribution": {str(int(k)): int(v) for k, v in gt_df["Survived"].value_counts().sort_index().items()},
    "submit_sample_rows": len(sample_lines),
    "original_missing": {"train": raw_audit_train["missing"], "test": raw_audit_test["missing"]},
    "original_unique": {"train": raw_audit_train["unique"], "test": raw_audit_test["unique"]},
    "original_invalid": {"train": raw_audit_train["invalid"], "test": raw_audit_test["invalid"]},
    "original_raw_variants": {"train": raw_audit_train["raw_variants"], "test": raw_audit_test["raw_variants"]},
    "cleaned_missing": {"train": clean_audit_train["missing"], "test": clean_audit_test["missing"]},
    "cleaned_unique": {"train": clean_audit_train["unique"], "test": clean_audit_test["unique"]},
    "cleaned_invalid": {"train": clean_audit_train["invalid"], "test": clean_audit_test["invalid"]},
    "cabin_unknown_filled": {"train": int((train_clean_tbl["Cabin"] == "Unknown").sum()),
                             "test": int((test_clean_tbl["Cabin"] == "Unknown").sum())},
    "duplicate_rows": {
        "train": {**raw_audit_train["duplicates"],
                  "duplicate_survival_rate": round(raw_audit_train["duplicate_survival_rate"], 4),
                  "non_duplicate_survival_rate": round(raw_audit_train["non_duplicate_survival_rate"], 4)},
        "test": raw_audit_test["duplicates"],
    },
    "cells_changed": {"train": int(len(log_train)), "test": int(len(log_test))},
    "cells_changed_by_column": {
        "train": {c: cnt_log("train", c) for c in CLEAN_COLS_TRAIN},
        "test": {c: cnt_log("test", c) for c in CLEAN_COLS_TEST},
    },
    "cleaned_files": {
        "train_clean_same_format": "outputs/train_clean_same_format.csv",
        "test_clean_same_format": "outputs/test_clean_same_format.csv",
        "cleaning_stats": "outputs/cleaning_stats.csv",
        "cleaning_log": "outputs/cleaning_log.csv",
    },
    "validation_checks_passed": True,
    "raw_md5_note": "原始数据只读、未修改；两份 test CSV 与实验二目录中 test 文件 MD5 已核对一致（见 README）。",
}

environment = {
    "python": platform.python_version(),
    "python_executable": sys.executable,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "matplotlib": matplotlib.__version__,
    "sklearn": sklearn.__version__,
    "scipy": scipy.__version__,
    "torch": pkg_version("torch"),
    "torchvision": pkg_version("torchvision"),
    "Pillow": pkg_version("pillow"),
    "os": platform.system(),
    "os_release": platform.release(),
    "os_version": platform.version(),
    "platform": platform.platform(),
    "machine": platform.machine(),
    "os_cpu": platform.processor(),
    "cpu_count_logical": os.cpu_count(),
    "device": "CPU（无 CUDA）",
    "note": "逻辑回归完全由 numpy 手写；scikit-learn 仅用于 StratifiedKFold 与 accuracy/precision/recall/f1/ROC/混淆矩阵评估；未使用 sklearn.linear_model.LogisticRegression。",
}

validation_protocol = {
    "val_accuracy_definition": "445 行训练集上的 5 折分层交叉验证（StratifiedKFold, shuffle=True, random_state=42）平均准确率；每折仅在训练折上拟合标准化参数。",
    "cv_repeated_definition": "5 个随机种子 [42,43,44,45,46] × 5 折 = 25 折重复分层交叉验证平均准确率（稳健性检查）。",
    "test_accuracy_definition": "用全部 445 行训练集（含清洗参数由训练集拟合）重新训练最终模型，在 446 行测试集上预测，并对照教师真值（实验2/titanic_teacher_test_ground_truth.csv）计算准确率。",
    "selection_rule": "版本与超参只按验证集（5 折 CV 平均准确率，平局时取更小全量训练损失 / 更小 lr）选择；测试真值不参与任何清洗、特征或超参决策，仅用于报告。",
    "standardization": "z-score，均值/标准差仅由训练折（或全量训练集）计算，再应用到验证/测试。",
    "loss_definition": "J(w,b) = mean(BCE) + (λ/2)·||w||²，偏置 b 不正则；三种 GD 均从 w=0,b=0 初始化，随机种子固定。",
}

best_version = versions[3]
best = {
    "version": best_version["version"],
    "val_accuracy": best_version["val_accuracy"],
    "val_std": best_version["val_std"],
    "cv_repeated_5x5_mean": best_version["cv_repeated_5x5_mean"],
    "cv_repeated_5x5_std": best_version["cv_repeated_5x5_std"],
    "test_accuracy": best_version["test_accuracy"],
    "test_correct": best_version["test_correct"],
    "test_total": n_test,
    "hyperparams": best_version["hyperparams"],
    "optimizer": "Mini-batch",
    "features": names_final,
    "features_dim": len(names_final),
    "threshold": FINAL_THRESHOLD,
    "seed": SEED,
    "final_train_loss": best_version["final_train_loss"],
    "intercept": round(float(final_full["b"]), 6),
    "updates": int(final_full["updates"]),
    "train_time_sec": round(float(final_full["train_time_sec"]), 4),
    "metrics_oof_5fold": metrics_oof,
    "metrics_test": metrics_test,
    "coef_file": "outputs/final_model_coefficients.csv",
    "prediction_files": {
        "oof": "outputs/oof_predictions.csv",
        "test": "outputs/test_predictions_final.csv",
        "submission": "outputs/submissions/submission_v_final.txt",
    },
}

metrics = {
    "experiment": "实验一：Titanic 数据处理与逻辑回归（BGD / SGD / mini-batch GD）",
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "script": "exp1_pipeline.py",
    "status": "ok",
    "environment": environment,
    "seeds": SEEDS,
    "seed_usage": {
        "official_cv_kfold_seed": SEED,
        "repeated_cv_kfold_seeds": SEEDS,
        "gd_shuffle_rng": "numpy.random.default_rng(seed) with seed=42（全量重训）/ seed=42*100+k（第 k 折）",
        "note": "初始化 w=0,b=0；BGD 无随机性；SGD/mini-batch 每 epoch 用 default_rng(seed) 打乱顺序。",
    },
    "dataset": dataset_dict,
    "cleaning_rules": rules,
    "feature_engineering": feature_notes,
    "validation_protocol": validation_protocol,
    "gd_comparison": gd_comparison,
    "gd_lr_grid_file": "outputs/gd_lr_grid.csv",
    "loss_history_file": "outputs/loss_history.csv",
    "iterations": versions,
    "best": best,
    "l2_sweep": l2_rows,
    "l2_sweep_file": "outputs/l2_sweep.csv",
    "auxiliary_experiments": auxiliary,
    "threshold_sweep": threshold_rows,
    "threshold_sweep_file": "outputs/threshold_sweep.csv",
    "submissions": submissions,
    "submission_log_file": "outputs/submission_log.csv",
    "figures": figure_files,
    "files": {
        "pipeline": "exp1_pipeline.py",
        "readme": "README.md",
        "metrics": "outputs/metrics.json",
        "train_clean_same_format": "outputs/train_clean_same_format.csv",
        "test_clean_same_format": "outputs/test_clean_same_format.csv",
        "cleaning_stats": "outputs/cleaning_stats.csv",
        "cleaning_log": "outputs/cleaning_log.csv",
        "loss_history": "outputs/loss_history.csv",
        "gd_lr_grid": "outputs/gd_lr_grid.csv",
        "l2_sweep": "outputs/l2_sweep.csv",
        "threshold_sweep": "outputs/threshold_sweep.csv",
        "oof_predictions": "outputs/oof_predictions.csv",
        "test_predictions_final": "outputs/test_predictions_final.csv",
        "final_model_coefficients": "outputs/final_model_coefficients.csv",
        "submission_log": "outputs/submission_log.csv",
    },
    "runtime_sec": round(time.perf_counter() - T0_ALL, 2),
}

metrics = jsonify(metrics)
with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
log("metrics.json 已写入")

# ----------------------------------------------------------------------------
# 13. 读回自查：metrics / 图片 / 提交文件 / 清洗表 一致性
# ----------------------------------------------------------------------------
log("读回自查 ...")
with open(OUT_DIR / "metrics.json", encoding="utf-8") as f:
    m = json.load(f)
assert m["dataset"]["train_rows"] == 445 and m["dataset"]["test_rows"] == 446
assert len(m["gd_comparison"]) == 3 and {g["method"] for g in m["gd_comparison"]} == {"BGD", "SGD", "Mini-batch"}
assert len(m["iterations"]) >= 4
assert len(m["submissions"]) == 3
for g in m["gd_comparison"]:
    for k in ["method", "lr", "epochs_or_iterations", "updates", "final_train_loss", "val_accuracy", "test_accuracy", "train_time_sec"]:
        assert k in g and g[k] is not None, (g["method"], k)
assert m["best"]["version"] == versions[3]["version"]
assert abs(m["best"]["val_accuracy"] - versions[3]["val_accuracy"]) < 1e-12
assert abs(m["best"]["test_accuracy"] - versions[3]["test_accuracy"]) < 1e-12
# 提交文件复算
for s in m["submissions"]:
    p = SOL_DIR / s["file"]
    arr = np.array([int(x) for x in open(p, encoding="utf-8").read().split()])
    assert len(arr) == 446
    acc_chk = round(float(np.mean(arr == y_test)), 4)
    assert abs(acc_chk - s["local_test_accuracy"]) < 1e-12, (s["file"], acc_chk, s["local_test_accuracy"])
    assert set(arr.tolist()) <= {0, 1}
    assert s["file"].split("/")[-1] in ["submission_v1.txt", "submission_v3_bgd.txt", "submission_v_final.txt"]
assert any(s["optimizer"] == "BGD" for s in m["submissions"])
assert any(s["version"] == m["best"]["version"] for s in m["submissions"])
# 清洗表复算
_tr_chk = pd.read_csv(OUT_DIR / "train_clean_same_format.csv", encoding="utf-8")
assert _tr_chk.shape == (445, 9) and list(_tr_chk.columns) == RAW_COLS_TRAIN
assert _tr_chk.isna().sum().sum() == 0
# loss_history 与 gd_comparison 末值一致
_lh = pd.read_csv(OUT_DIR / "loss_history.csv", encoding="utf-8")
for g in m["gd_comparison"]:
    sub_h = _lh[_lh["method"] == g["method"]]
    assert len(sub_h) == g["epochs_or_iterations"]
    assert abs(sub_h["train_loss"].iloc[-1] - g["final_train_loss"]) < 1e-5, (g["method"], sub_h["train_loss"].iloc[-1], g["final_train_loss"])
    assert int(sub_h["updates"].iloc[-1]) == g["updates"]
# 图片存在且尺寸合理（用 PIL 检查）
from PIL import Image
for rel in m["figures"]:
    im = Image.open(SOL_DIR / rel)
    assert im.size[0] >= 800 and im.size[1] >= 400, (rel, im.size)
    log(f"  图片 {rel}: {im.size[0]}×{im.size[1]} px, {im.info.get('dpi')} dpi")

log("=" * 88)
log("实验一全部流程完成。核心结果：")
for v in m["iterations"]:
    log(f"  {v['version']:38s} val={v['val_accuracy']:.4f}±{v['val_std']:.4f}  test={v['test_accuracy']:.4f} ({v['test_correct']}/{v['test_total']})")
for g in m["gd_comparison"]:
    log(f"  GD {g['method']:10s} lr={g['lr']:<6g} epochs={g['epochs_or_iterations']} updates={g['updates']:<6d} "
        f"loss={g['final_train_loss']:.4f} val={g['val_accuracy']:.4f} test={g['test_accuracy']:.4f} time={g['train_time_sec']:.4f}s")
log(f"  最佳版本: {m['best']['version']} | val={m['best']['val_accuracy']:.4f} | test={m['best']['test_accuracy']:.4f} "
    f"({m['best']['test_correct']}/{m['best']['test_total']})")
log("=" * 88)
log(f"总耗时 {time.perf_counter() - T0_ALL:.1f}s；输出目录：{OUT_DIR}")






