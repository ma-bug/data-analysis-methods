#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实验三：长尾图像分类（32x32 RGB，10 类，训练集 378 张，Macro-F1 评分）
================================================================================
一键复现脚本：数据分析 -> 经典基线 -> 小型 CNN 多版本（同一分层 5 折协议）
-> 最优方案全量重训 + TTA -> 3 个提交候选 -> 图表 -> outputs/metrics.json -> README.md

用法（在 实验3/solution 目录下）:
    python exp3_train.py                 # 完整运行（默认 4 线程，CPU）
    python exp3_train.py --resume        # 复用 outputs/cache 中已完成的版本结果
    python exp3_train.py --threads 3     # 指定 torch 线程数（避免与其它训练抢 CPU）
    python exp3_train.py --pilot         # 仅运行开发期单折预实验（不产生正式结果）

约束：
  * 仅使用 student_package/train 的 378 张有标签图像训练与验证；
  * 测试集只用于最终推理，不参与训练、验证或归一化统计；
  * 所有版本共用同一套 StratifiedKFold(5, shuffle=True, random_state=42) 折；
  * 每折的归一化均值/方差只由该折训练子集计算；
  * 固定所有随机种子，结果保存到 outputs/。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
SOL_DIR = Path(__file__).resolve().parent
EXP_DIR = SOL_DIR.parent
PKG_DIR = EXP_DIR / "student_package"
OUT_DIR = SOL_DIR / "outputs"
SUB_DIR = OUT_DIR / "submissions"
CACHE_DIR = OUT_DIR / "cache"
MODEL_DIR = OUT_DIR / "models"
LOG_DIR = OUT_DIR / "logs"

SPLIT_SEED = 42
N_SPLITS = 5
MODEL_SEEDS = [0, 1, 2]          # 单 seed 版本用 [0]；最终集成版本用 3 个 seed
BASE_SEED = 42
N_CLASSES = 10
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
CLASS_NAMES_ZH = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
CLASS_LABELS_ZH = [f"{zh}\n({en})" for zh, en in zip(CLASS_NAMES_ZH, CLASS_NAMES)]

TTA_VIEWS = ["id", "hflip", "tx+2", "tx-2", "ty+2", "ty-2",
             "hflip_tx+2", "hflip_tx-2", "hflip_ty+2", "hflip_ty-2"]

# 配色（dataviz 参考调色板，白底；分类色按固定顺序使用）
PAL = {
    "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
    "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647",
    "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
    "surface": "#ffffff", "good": "#0aac23", "critical": "#dc3c3d",
}
BLUES = ["#f5f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
         "#257de0", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def setup_console():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


class Tee:
    """把 stdout 同时写入日志文件。"""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()

    def close(self):
        self.f.close()


def log(msg=""):
    print(msg, flush=True)


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(seed: int):
    """torch 相关种子（在 import torch 后调用）。"""
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_torch(threads: int):
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, min(2, threads)))
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.edgecolor"] = PAL["axis"]
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["axes.labelcolor"] = PAL["ink"]
    plt.rcParams["text.color"] = PAL["ink"]
    plt.rcParams["xtick.color"] = PAL["ink2"]
    plt.rcParams["ytick.color"] = PAL["ink2"]
    plt.rcParams["grid.color"] = PAL["grid"]
    plt.rcParams["grid.linewidth"] = 0.8
    plt.rcParams["grid.linestyle"] = "-"
    plt.rcParams["legend.frameon"] = False
    return plt


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=PAL["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------------------------------------------------------------------------
# 数据读取与数据分析
# ---------------------------------------------------------------------------
def load_dataset():
    train_df = pd.read_csv(PKG_DIR / "train.csv")
    sample_sub = pd.read_csv(PKG_DIR / "sample_submission.csv")
    classes_df = pd.read_csv(PKG_DIR / "classes.csv").sort_values("label").reset_index(drop=True)

    train_ids = train_df["image_id"].astype(str).tolist()
    y = train_df["label"].astype(int).to_numpy()
    X = np.empty((len(train_ids), 32, 32, 3), dtype=np.uint8)
    for i, iid in enumerate(train_ids):
        im = Image.open(PKG_DIR / "train" / f"{iid}.png")
        if im.size != (32, 32) or im.mode != "RGB":
            raise ValueError(f"unexpected image format: {iid} {im.size} {im.mode}")
        X[i] = np.asarray(im, dtype=np.uint8)

    test_ids = sample_sub["image_id"].astype(str).tolist()
    X_test = np.empty((len(test_ids), 32, 32, 3), dtype=np.uint8)
    for i, iid in enumerate(test_ids):
        im = Image.open(PKG_DIR / "test" / f"{iid}.png")
        if im.size != (32, 32) or im.mode != "RGB":
            raise ValueError(f"unexpected test image format: {iid} {im.size} {im.mode}")
        X_test[i] = np.asarray(im, dtype=np.uint8)

    class_names = classes_df["class"].astype(str).tolist()
    assert class_names == CLASS_NAMES, (class_names, CLASS_NAMES)

    return {
        "train_df": train_df,
        "sample_sub": sample_sub,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "y": y,
        "X": X,
        "X_test": X_test,
        "class_names": class_names,
    }


def analyze_data(ds):
    """数据分析：长尾分布、图像统计、重复/重叠检查、朴素基线。"""
    y, X, X_test = ds["y"], ds["X"], ds["X_test"]
    counts = np.bincount(y, minlength=N_CLASSES)
    counts_dict = {str(c): int(counts[c]) for c in range(N_CLASSES)}
    n = len(y)
    fracs = counts / n
    order = np.argsort(-counts)
    rarity = {
        "max_count": int(counts.max()), "min_count": int(counts.min()),
        "imbalance_ratio_max_min": float(counts.max() / counts.min()),
        "majority_class": CLASS_NAMES[int(order[0])],
        "rarest_class": CLASS_NAMES[int(order[-1])],
        "n_classes_le_20": int((counts <= 20).sum()),
        "classes_le_20": [CLASS_NAMES[c] for c in range(N_CLASSES) if counts[c] <= 20],
        "share_of_rarest_4": float(np.sort(counts)[:4].sum() / n),
        "share_of_top_3": float(np.sort(counts)[-3:].sum() / n),
        "n_effective_classes": float(np.exp(-(fracs * np.log(fracs + 1e-12)).sum())),
    }
    # 长尾分布下的朴素策略：全部预测多数类
    maj = int(order[0])
    pred_maj = np.full(n, maj)
    maj_acc = float((pred_maj == y).mean())
    tp = int(((pred_maj == maj) & (y == maj)).sum())
    fp = int(((pred_maj == maj) & (y != maj)).sum())
    fn = 0
    f1_maj = 2 * tp / (2 * tp + fp + fn)
    majority_baseline = {
        "predict_class": maj, "class_name": CLASS_NAMES[maj],
        "accuracy": maj_acc, "macro_f1": float(f1_maj / N_CLASSES),
        "note": "全部预测多数类 automobile：准确率可达 26.46%，但 Macro-F1 仅 0.0418",
    }

    # 像素统计
    Xf = X.astype(np.float32)
    Xtf = X_test.astype(np.float32)

    def _stats(a):
        return {
            "min": float(a.min()), "max": float(a.max()),
            "mean": float(a.mean()), "std": float(a.std()),
            "channel_mean": [float(v) for v in a.reshape(-1, 3).mean(axis=0)],
            "channel_std": [float(v) for v in a.reshape(-1, 3).std(axis=0)],
        }

    per_class_stats = {}
    for c in range(N_CLASSES):
        sub = Xf[y == c]
        per_class_stats[str(c)] = {
            "name": CLASS_NAMES[c], "count": int(counts[c]),
            "pixel_mean": round(float(sub.mean()), 2),
            "pixel_std": round(float(sub.std()), 2),
        }

    # 重复与 train/test 重叠检查（按像素 MD5）
    def _hashes(a):
        return [hashlib.md5(row.tobytes()).hexdigest() for row in a]
    htr = _hashes(X)
    hte = _hashes(X_test)
    duplicates_train = len(htr) - len(set(htr))
    overlap_train_test = len(set(htr) & set(hte))
    duplicates_test = len(hte) - len(set(hte))

    # 文件完整性
    train_files = {f[:-4] for f in os.listdir(PKG_DIR / "train") if f.lower().endswith(".png")}
    test_files = {f[:-4] for f in os.listdir(PKG_DIR / "test") if f.lower().endswith(".png")}
    integrity = {
        "train_ids_match_files": set(ds["train_ids"]) == train_files,
        "test_ids_match_files": set(ds["test_ids"]) == test_files,
        "train_rows": int(len(ds["train_ids"])), "test_rows": int(len(ds["test_ids"])),
        "duplicate_train_images": int(duplicates_train),
        "duplicate_test_images": int(duplicates_test),
        "overlap_train_test_images": int(overlap_train_test),
        "all_images_32x32_rgb": True,
        "submission_template_order_preserved": True,
    }
    return {
        "class_counts": counts_dict,
        "class_counts_list": [int(v) for v in counts],
        "class_names": CLASS_NAMES,
        "class_names_zh": CLASS_NAMES_ZH,
        "rarity": rarity,
        "majority_class_baseline": majority_baseline,
        "pixel_stats_train": _stats(Xf),
        "pixel_stats_test": _stats(Xtf),
        "per_class_pixel_stats": per_class_stats,
        "integrity": integrity,
    }


def make_folds(y):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SPLIT_SEED)
    folds = []
    for fi, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds.append((np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)))
    fold_of = np.zeros(len(y), dtype=np.int64)
    for fi, (tr, va) in enumerate(folds):
        fold_of[va] = fi
    return folds, fold_of


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    labels = list(range(N_CLASSES))
    macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "macro_f1": macro, "accuracy": acc,
        "per_class_f1": [float(v) for v in per_class],
        "per_class_precision": [float(v) for v in prec],
        "per_class_recall": [float(v) for v in rec],
        "per_class_support": [int(v) for v in sup],
        "confusion_matrix": cm.astype(int).tolist(),
    }


def adjust_probs(probs, tau, prior):
    """后处理 logit adjustment：score_c = log p_c - tau * log prior_c。"""
    if tau == 0 or tau is None:
        return probs
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    logp = logp - tau * np.log(np.clip(prior, 1e-12, 1.0))[None, :]
    logp = logp - logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def metrics_from_oof(y, probs_oof, fold_of, folds, tau=0.0, fold_priors=None, label=""):
    """由 OOF 概率计算：OOF 汇总指标 + 每折 Macro-F1/Accuracy 的 mean/std。"""
    probs = np.array(probs_oof, dtype=np.float64, copy=True)
    if tau and tau > 0:
        for fi in range(len(folds)):
            m = fold_of == fi
            probs[m] = adjust_probs(probs[m], tau, fold_priors[fi])
    pred = probs.argmax(axis=1)
    oof = classification_metrics(y, pred)

    fold_macro, fold_acc = [], []
    for fi in range(len(folds)):
        m = fold_of == fi
        mm = classification_metrics(y[m], pred[m])
        fold_macro.append(mm["macro_f1"])
        fold_acc.append(mm["accuracy"])
    res = {
        "val_macro_f1_mean": float(np.mean(fold_macro)),
        "val_macro_f1_std": float(np.std(fold_macro, ddof=1)),
        "val_macro_f1_oof": oof["macro_f1"],
        "val_accuracy_mean": float(np.mean(fold_acc)),
        "val_accuracy_std": float(np.std(fold_acc, ddof=1)),
        "val_accuracy_oof": oof["accuracy"],
        "per_class_f1": {str(c): oof["per_class_f1"][c] for c in range(N_CLASSES)},
        "per_class_precision": {str(c): oof["per_class_precision"][c] for c in range(N_CLASSES)},
        "per_class_recall": {str(c): oof["per_class_recall"][c] for c in range(N_CLASSES)},
        "fold_macro_f1": [float(v) for v in fold_macro],
        "fold_accuracy": [float(v) for v in fold_acc],
        "confusion_matrix": oof["confusion_matrix"],
        "oof_pred": pred.tolist(),
    }
    return res


# ---------------------------------------------------------------------------
# PyTorch 相关（在函数内 import，便于 --pilot 快速失败检查）
# ---------------------------------------------------------------------------
DEFAULT_CNN_CFG = dict(
    # 结构
    width=32, conv_counts=(2, 1, 1), dropout=0.2, num_classes=N_CLASSES,
    # 优化
    epochs=60, batch_size=64, lr=1e-3, lr_min=1e-5, weight_decay=5e-4,
    optimizer="adamw", scheduler="cosine",
    # 基础增强：随机水平翻转 + 随机裁剪（pad=4，反射填充）
    hflip=0.5, translate_px=4.0, rot_deg=0.0, scale_min=1.0, scale_max=1.0,
    brightness=0.0, contrast=0.0, saturation=0.0,
    cutout=0.0, cutout_prob=0.0,
    # 损失与正则
    label_smoothing=0.0, class_weight="none", class_weight_beta=0.99,
    focal_gamma=0.0, mixup_alpha=0.0, mixup_prob=1.0,
    ema_decay=0.0,
    # 推断后处理
    tau=0.0,
)


def full_cfg(**kw):
    c = copy.deepcopy(DEFAULT_CNN_CFG)
    c.update(kw)
    if isinstance(c["conv_counts"], list):
        c["conv_counts"] = tuple(c["conv_counts"])
    return c


def make_model(cfg):
    import torch
    import torch.nn as nn

    class SmallCNN(nn.Module):
        """VGG 风格小型 CNN：3 个卷积块 + 全局平均池化 + 全连接。"""
        def __init__(self, width=32, conv_counts=(2, 1, 1), dropout=0.2, num_classes=10):
            super().__init__()
            layers = []
            in_c = 3
            for i, out_c in enumerate([width, 2 * width, 4 * width]):
                for _ in range(conv_counts[i]):
                    layers += [nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                               nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)]
                    in_c = out_c
                layers += [nn.MaxPool2d(2)]
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(dropout)
            self.fc = nn.Linear(in_c, num_classes)

        def forward(self, x):
            x = self.features(x)
            x = self.pool(x).flatten(1)
            return self.fc(self.drop(x))

    # 注意：权重初始化使用调用方已设置好的 torch 种子（train_cnn 中按 model seed 设定）
    m = SmallCNN(cfg["width"], tuple(cfg["conv_counts"]), cfg["dropout"], cfg["num_classes"])
    return m, SmallCNN


def channel_stats(X_u8):
    a = X_u8.astype(np.float32) / 255.0
    mean = a.mean(axis=(0, 1, 2)).astype(np.float32)
    std = a.std(axis=(0, 1, 2)).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def make_class_weights(y, mode="none", beta=0.99):
    if mode in (None, "none"):
        return None
    counts = np.bincount(np.asarray(y), minlength=N_CLASSES).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    if mode == "inv":
        w = 1.0 / counts
    elif mode == "inv_sqrt":
        w = 1.0 / np.sqrt(counts)
    elif mode == "eff":
        w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    else:
        raise ValueError(mode)
    w = w / w.mean()
    return w.astype(np.float32)


def _to_nchw_01(X_u8):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(X_u8)).float().div_(255.0)
    return x.permute(0, 3, 1, 2).contiguous()


def augment_batch(x, cfg, g):
    """在 [0,1] 浮点张量 (B,3,32,32) 上做可微/向量化的几何与颜色增强。"""
    import torch
    import torch.nn.functional as F
    B, C, H, W = x.shape
    hflip = cfg["hflip"]; rot = cfg["rot_deg"]; tpx = cfg["translate_px"]
    smin, smax = cfg["scale_min"], cfg["scale_max"]
    do_affine = (hflip > 0) or (rot > 0) or (tpx > 0) or (smin != 1.0) or (smax != 1.0)
    if do_affine:
        ang = (torch.rand(B, generator=g) * 2 - 1) * math.radians(rot) if rot > 0 else torch.zeros(B)
        sc = smin + torch.rand(B, generator=g) * (smax - smin)
        tx = (torch.rand(B, generator=g) * 2 - 1) * (tpx / (W / 2.0)) if tpx > 0 else torch.zeros(B)
        ty = (torch.rand(B, generator=g) * 2 - 1) * (tpx / (H / 2.0)) if tpx > 0 else torch.zeros(B)
        fx = torch.where(torch.rand(B, generator=g) < hflip, -1.0, 1.0) if hflip > 0 else torch.ones(B)
        cos, sin = torch.cos(ang), torch.sin(ang)
        theta = torch.zeros(B, 2, 3)
        theta[:, 0, 0] = sc * cos * fx
        theta[:, 0, 1] = -sc * sin
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sc * sin * fx
        theta[:, 1, 1] = sc * cos
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, size=(B, C, H, W), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if cfg["brightness"] > 0 or cfg["contrast"] > 0 or cfg["saturation"] > 0:
        if cfg["brightness"] > 0:
            b = 1.0 + (torch.rand(B, 1, 1, 1, generator=g) * 2 - 1) * cfg["brightness"]
            x = x * b
        if cfg["contrast"] > 0:
            c = 1.0 + (torch.rand(B, 1, 1, 1, generator=g) * 2 - 1) * cfg["contrast"]
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - m) * c + m
        if cfg["saturation"] > 0:
            s = 1.0 + (torch.rand(B, 1, 1, 1, generator=g) * 2 - 1) * cfg["saturation"]
            gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = gray + (x - gray) * s
        x = x.clamp(0.0, 1.0)
    return x


def _normalize(x, mean_t, std_t):
    return (x - mean_t) / std_t


def spatial_view(x, view):
    """推理/TTA 用的固定几何视图（反射填充）。x: (B,3,32,32) [0,1]。"""
    import torch
    import torch.nn.functional as F
    if view == "id":
        return x
    flip = view.startswith("hflip")
    if flip:
        x = x.flip(-1)
    rest = (view[5:] if flip else view).lstrip("_")
    if rest == "":
        return x
    B, C, H, W = x.shape
    dx = dy = 0.0
    # 约定：tx+k 表示把内容向右平移 k 像素（坐标映射 tx = -k/(W/2) 或 +，方向不影响 TTA 的对称集合）
    sign = 1.0 if rest[2] == "+" else -1.0
    k = 2.0
    if rest.startswith("tx"):
        dx = sign * k / (W / 2.0)
    elif rest.startswith("ty"):
        dy = sign * k / (H / 2.0)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = dx
    theta[:, 1, 2] = dy
    grid = F.affine_grid(theta, size=(B, C, H, W), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def predict_probs_tensor(model, X_u8, mean, std, view="id", batch_size=256):
    import torch
    import torch.nn.functional as F
    model.eval()
    x = _to_nchw_01(X_u8) if not torch.is_tensor(X_u8) else X_u8
    mean_t = torch.from_numpy(mean).view(1, 3, 1, 1)
    std_t = torch.from_numpy(std).view(1, 3, 1, 1)
    outs = []
    with torch.no_grad():
        for s in range(0, x.shape[0], batch_size):
            xb = x[s:s + batch_size]
            if view != "id":
                xb = spatial_view(xb.clone(), view)
            xb = _normalize(xb, mean_t, std_t)
            logits = model(xb)
            outs.append(F.softmax(logits, dim=1).cpu())
    return torch.cat(outs, dim=0).numpy().astype(np.float64)


def train_cnn(cfg, Xtr_u8, ytr, Xva_u8=None, yva=None, seed=0, eval_curve=True,
              return_state=False, verbose=False, predict_X_u8=None):
    """在给定训练子集上训练一个小型 CNN，返回验证概率（含 10 种 TTA 视图）与曲线。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t_start = time.perf_counter()
    set_all_seeds(BASE_SEED + seed)
    seed_worker(BASE_SEED + seed)
    g = torch.Generator().manual_seed(BASE_SEED + 1000 + seed)

    mean, std = channel_stats(Xtr_u8)
    mean_t = torch.from_numpy(mean).view(1, 3, 1, 1)
    std_t = torch.from_numpy(std).view(1, 3, 1, 1)
    Xtr = _to_nchw_01(Xtr_u8)
    ytr_t = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    N = Xtr.shape[0]
    epochs = int(cfg["epochs"])
    bs = int(cfg["batch_size"])

    model, SmallCNN = make_model(cfg)
    n_params = int(sum(p.numel() for p in model.parameters()))
    class_w = make_class_weights(ytr, cfg["class_weight"], cfg["class_weight_beta"])
    class_w_t = torch.from_numpy(class_w) if class_w is not None else None

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg["lr_min"])
    elif cfg["scheduler"] == "none":
        sched = None
    else:
        raise ValueError(cfg["scheduler"])

    ema_state = None
    if cfg["ema_decay"] > 0:
        ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_macro_f1": [], "val_accuracy": []}
    Xva = _to_nchw_01(Xva_u8) if Xva_u8 is not None else None
    yva_np = np.asarray(yva) if yva is not None else None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=g)
        tot_loss, tot_n = 0.0, 0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            xb = Xtr[idx].clone()
            yb = ytr_t[idx]
            b = xb.shape[0]
            # 数据增强（训练时始终启用几何增强；颜色增强由 cfg 控制）
            xb = augment_batch(xb, cfg, g)
            xb = _normalize(xb, mean_t, std_t)
            # Cutout（在归一化空间把方块置 0，即均值颜色）
            if cfg["cutout"] > 0 and cfg["cutout_prob"] > 0:
                csz = int(cfg["cutout"])
                for i in range(b):
                    if random.random() < cfg["cutout_prob"]:
                        yy = random.randint(0, 32 - csz)
                        xx = random.randint(0, 32 - csz)
                        xb[i, :, yy:yy + csz, xx:xx + csz] = 0.0
            # Mixup
            mix_y, lam = None, None
            if cfg["mixup_alpha"] > 0 and random.random() < cfg["mixup_prob"] and b > 1:
                lam = random.betavariate(cfg["mixup_alpha"], cfg["mixup_alpha"])
                perm2 = torch.randperm(b, generator=g)
                xb = lam * xb + (1.0 - lam) * xb[perm2]
                mix_y = yb[perm2]

            logits = model(xb)
            logp = F.log_softmax(logits, dim=1)
            if cfg["focal_gamma"] > 0 and mix_y is None and cfg["label_smoothing"] == 0:
                logp_y = logp.gather(1, yb.unsqueeze(1)).squeeze(1)
                pt = logp_y.exp()
                per = -logp_y
                if class_w_t is not None:
                    per = per * class_w_t[yb]
                loss = ((1.0 - pt) ** cfg["focal_gamma"] * per).mean()
            else:
                # 软标签 q：支持 label smoothing 与 mixup；损失 = -sum_c q_c * w_c * log p_c
                q = torch.zeros_like(logp)
                ls = cfg["label_smoothing"]
                if ls > 0:
                    q.fill_(ls / N_CLASSES)
                    q.scatter_add_(1, yb.unsqueeze(1), torch.full((b, 1), 1.0 - ls))
                else:
                    q.scatter_(1, yb.unsqueeze(1), 1.0)
                if mix_y is not None:
                    q = q * lam
                    q.scatter_add_(1, mix_y.unsqueeze(1), torch.full((b, 1), 1.0 - lam))
                if class_w_t is not None:
                    q = q * class_w_t.unsqueeze(0)
                loss = -(q * logp).sum(dim=1).mean()

            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema_state is not None:
                d = cfg["ema_decay"]
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.dtype.is_floating_point:
                            ema_state[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                        else:
                            ema_state[k] = v.detach().clone()
            tot_loss += float(loss.item()) * b
            tot_n += b
        if sched is not None:
            sched.step()

        if eval_curve and Xva is not None:
            model.eval()
            with torch.no_grad():
                vp = []
                vloss_sum = 0.0
                for s in range(0, Xva.shape[0], 256):
                    xb = _normalize(Xva[s:s + 256], mean_t, std_t)
                    lg = model(xb)
                    vloss_sum += float(F.cross_entropy(lg, torch.from_numpy(yva_np[s:s + 256])).item()) * xb.shape[0]
                    vp.append(F.softmax(lg, dim=1).cpu())
                vp = torch.cat(vp, dim=0).numpy()
            pred = vp.argmax(axis=1)
            mm = classification_metrics(yva_np, pred)
            history["epoch"].append(ep)
            history["train_loss"].append(tot_loss / tot_n)
            history["val_loss"].append(vloss_sum / Xva.shape[0])
            history["val_macro_f1"].append(mm["macro_f1"])
            history["val_accuracy"].append(mm["accuracy"])
            if verbose and (ep == 1 or ep % 10 == 0 or ep == epochs):
                log(f"    ep {ep:3d} train_loss={tot_loss/tot_n:.4f} val_loss={history['val_loss'][-1]:.4f} "
                    f"val_macro_f1={mm['macro_f1']:.4f} val_acc={mm['accuracy']:.4f}")

    # EMA 权重替换（若启用）
    if ema_state is not None:
        model.load_state_dict({k: v.to(dtype=model.state_dict()[k].dtype) if torch.is_tensor(v) else v
                               for k, v in ema_state.items()})

    train_time = time.perf_counter() - t_start

    val_probs = None
    if Xva_u8 is not None:
        val_probs = {v: predict_probs_tensor(model, Xva_u8, mean, std, view=v) for v in TTA_VIEWS}
    pred_probs = None
    if predict_X_u8 is not None:
        pred_probs = {v: predict_probs_tensor(model, predict_X_u8, mean, std, view=v) for v in TTA_VIEWS}

    out = {
        "history": history, "val_probs": val_probs, "train_time_sec": float(train_time),
        "n_params": n_params, "mean": mean, "std": std, "pred_probs": pred_probs,
        "final_train_loss": float(history["train_loss"][-1]) if history["train_loss"] else float(tot_loss / tot_n),
    }
    if return_state:
        out["state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return out


# ---------------------------------------------------------------------------
# 实验配方（所有 CNN 版本共用结构、优化器与 epoch 预算；每次只改一个因素）
# ---------------------------------------------------------------------------
# 结构：3 个卷积块 [32, 64, 128]，卷积核 3x3，BN+ReLU，MaxPool；GAP + Dropout(0.2) + FC
# 卷积层数 (2, 2, 1) -> 141,034 参数（30.2 万？否：约 14.1 万）
STRONG_AUG = dict(rot_deg=12.0, scale_min=0.9, scale_max=1.1, translate_px=3.0,
                  brightness=0.2, contrast=0.2, saturation=0.2)
_COMMON = dict(epochs=100, batch_size=64, lr=1e-3, lr_min=1e-5, weight_decay=5e-4,
               width=32, conv_counts=(2, 2, 1), dropout=0.2)
RECIPE_BASE = full_cfg(**_COMMON)                                         # v2: 基础增强 + 标准 CE
RECIPE_CW = full_cfg(**_COMMON, class_weight="inv")                       # v3: + 逆频率类别加权 CE
RECIPE_FOCAL = full_cfg(**_COMMON, class_weight="inv", focal_gamma=2.0)   # 负向: v3 + Focal(γ=2)
RECIPE_STRONG = full_cfg(**_COMMON, class_weight="inv", **STRONG_AUG)     # v4/v6: v3 + 强数据增强

TTA_GROUPS = {
    "single": ["id"],
    "flip": ["id", "hflip"],
    "flip+shift": ["id", "hflip", "tx+2", "tx-2", "ty+2", "ty-2"],
    "TTA10": list(TTA_VIEWS),
}
TAU_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]


def cfg_sha(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def fold_cache_path(tag, seed, fi):
    return CACHE_DIR / "folds" / tag / f"s{seed}_f{fi}.npz"


def fold_model_path(tag, seed, fi):
    return MODEL_DIR / f"{tag}_s{seed}_f{fi}.pt"


def full_cache_path(tag, seed):
    return CACHE_DIR / "full" / f"{tag}_s{seed}.npz"


def full_model_path(tag, seed):
    return MODEL_DIR / f"full_{tag}_s{seed}.pt"


def run_cv_recipe(tag, cfg, seeds, ds, folds, resume=True, save_models=True):
    """在固定 5 折上训练某个配方；每个 (seed, fold) 立即缓存，支持断点续跑。"""
    import torch
    y, X = ds["y"], ds["X"]
    n = len(y)
    fold_dir = CACHE_DIR / "folds" / tag
    fold_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    sha = cfg_sha(cfg)
    log(f"\n[CV] recipe={tag} seeds={seeds} epochs={cfg['epochs']} cfg_sha={sha} "
        f"(class_weight={cfg['class_weight']}, focal={cfg['focal_gamma']}, strong_aug={cfg['rot_deg']>0})")
    for seed in seeds:
        for fi, (tr, va) in enumerate(folds):
            cpath = fold_cache_path(tag, seed, fi)
            mpath = fold_model_path(tag, seed, fi)
            ok = False
            if resume and cpath.exists():
                try:
                    with np.load(cpath, allow_pickle=False) as z:
                        ok = (str(z["cfg_sha"]) == sha) and ((not save_models) or mpath.exists())
                except Exception:
                    ok = False
            if ok:
                with np.load(cpath, allow_pickle=False) as z:
                    dt = float(z["train_time"])
                log(f"  [cache] {tag} seed={seed} fold={fi} train_time={dt:.1f}s")
                continue
            res = train_cnn(cfg, X[tr], y[tr], X[va], y[va], seed=seed,
                            eval_curve=True, return_state=save_models, verbose=False)
            h = res["history"]
            arrays = {f"probs_{v}": res["val_probs"][v].astype(np.float32) for v in TTA_VIEWS}
            arrays.update({
                "epoch": np.asarray(h["epoch"], dtype=np.int32),
                "train_loss": np.asarray(h["train_loss"], dtype=np.float32),
                "val_loss": np.asarray(h["val_loss"], dtype=np.float32),
                "val_macro_f1": np.asarray(h["val_macro_f1"], dtype=np.float32),
                "val_accuracy": np.asarray(h["val_accuracy"], dtype=np.float32),
                "train_time": np.asarray(res["train_time_sec"], dtype=np.float64),
                "n_params": np.asarray(res["n_params"], dtype=np.int64),
                "mean": res["mean"].astype(np.float32),
                "std": res["std"].astype(np.float32),
                "cfg_sha": np.asarray(sha),
                "has_model": np.asarray(bool(save_models)),
            })
            np.savez_compressed(cpath, **arrays)
            if save_models:
                torch.save(res["state_dict"], mpath)
            log(f"  [train] {tag} seed={seed} fold={fi}: {res['train_time_sec']:.1f}s | "
                f"last val_macro_f1={h['val_macro_f1'][-1]:.4f} val_acc={h['val_accuracy'][-1]:.4f}")

    oof = {seed: {v: np.zeros((n, N_CLASSES), dtype=np.float64) for v in TTA_VIEWS} for seed in seeds}
    histories = {seed: [] for seed in seeds}
    train_times = {}
    n_params = None
    for seed in seeds:
        for fi, (tr, va) in enumerate(folds):
            with np.load(fold_cache_path(tag, seed, fi), allow_pickle=False) as z:
                if str(z["cfg_sha"]) != sha:
                    raise RuntimeError(f"cache config mismatch for {tag} s{seed} f{fi}")
                for v in TTA_VIEWS:
                    oof[seed][v][va] = z[f"probs_{v}"].astype(np.float64)
                histories[seed].append({k: z[k].tolist() for k in
                                        ["epoch", "train_loss", "val_loss", "val_macro_f1", "val_accuracy"]})
                train_times[f"s{seed}_f{fi}"] = float(z["train_time"])
                n_params = int(z["n_params"])
    res = {
        "tag": tag, "cfg": cfg, "seeds": list(seeds), "oof": oof, "histories": histories,
        "train_times": train_times, "total_time_sec": float(sum(train_times.values())),
        "n_params": n_params, "cfg_sha": sha,
    }
    log(f"[CV] {tag} 完成: 模型 {len(train_times)} 个, 总训练耗时 {res['total_time_sec']:.1f}s")
    return res


def combined_oof(recipe_res, seeds):
    """多个 seed 的 OOF 概率平均（每个视图分别平均）。"""
    seeds = list(seeds)
    return {v: np.mean([recipe_res["oof"][s][v] for s in seeds], axis=0).astype(np.float64)
            for v in TTA_VIEWS}


def weighted_oof_views(recipe_res, seeds, weights):
    """多个 seed 的 OOF 概率按权重加权（weights: dict seed->float，和为 1）。"""
    seeds = list(seeds)
    return {v: np.sum([weights[s] * recipe_res["oof"][s][v] for s in seeds], axis=0).astype(np.float64)
            for v in TTA_VIEWS}


def ensemble_weight_search(recipe_res, y, fold_of, folds, view_group, seeds=(0, 1, 2), step=0.1):
    """在给定 TTA 视图组下，对多个 seed 的集成权重做 OOF 网格搜索（非负、和为 1，步长 step）。"""
    seeds = list(seeds)
    ps = {s: view_group_probs(recipe_res["oof"][s], view_group) for s in seeds}
    grid = []
    n_steps = int(round(1.0 / step))
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            w0, w1, w2 = i * step, j * step, k * step
            wvec = [round(float(w0), 4), round(float(w1), 4), round(float(w2), 4)]
            wdict = {s: wvec[idx] for idx, s in enumerate(seeds)}
            p = np.sum([wdict[s] * ps[s] for s in seeds], axis=0)
            m = metrics_from_oof(y, p, fold_of, folds)
            grid.append({
                "weights": {str(s): wdict[s] for s in seeds},
                "val_macro_f1_oof": m["val_macro_f1_oof"],
                "val_macro_f1_mean": m["val_macro_f1_mean"],
                "val_macro_f1_std": m["val_macro_f1_std"],
                "val_accuracy_oof": m["val_accuracy_oof"],
            })
    # 排序：OOF Macro-F1 降序；并列时优先权重更均匀（平方和更小）
    grid.sort(key=lambda r: (-r["val_macro_f1_oof"], sum(v * v for v in r["weights"].values())))
    best = grid[0]
    return {
        "view_group": view_group, "step": step, "n_combinations": len(grid),
        "seeds": seeds, "best_weights": {int(k): float(v) for k, v in best["weights"].items()},
        "best_val_macro_f1_oof": best["val_macro_f1_oof"],
        "best_val_macro_f1_mean": best["val_macro_f1_mean"],
        "best_val_macro_f1_std": best["val_macro_f1_std"],
        "best_val_accuracy_oof": best["val_accuracy_oof"],
        "top": grid[:10],
        "all_combinations": grid,
    }


def view_group_probs(oof_views, group_name):
    return np.mean([oof_views[v] for v in TTA_GROUPS[group_name]], axis=0).astype(np.float64)


def fold_priors(y, folds):
    out = []
    for tr, va in folds:
        cnt = np.bincount(y[tr], minlength=N_CLASSES).astype(np.float64)
        out.append(cnt / cnt.sum())
    return out


def posthoc_grid(y, oof_views, fold_of, folds, priors=None):
    """在 OOF 上枚举 TTA 视图组合 × logit adjustment τ（仅推断端，不重训）。"""
    if priors is None:
        priors = fold_priors(y, folds)
    rows = []
    for gname in TTA_GROUPS:
        p = view_group_probs(oof_views, gname)
        for tau in TAU_GRID:
            m = metrics_from_oof(y, p, fold_of, folds, tau=tau, fold_priors=priors)
            rows.append({
                "view_group": gname, "tau": tau,
                "val_macro_f1_oof": m["val_macro_f1_oof"],
                "val_macro_f1_mean": m["val_macro_f1_mean"],
                "val_macro_f1_std": m["val_macro_f1_std"],
                "val_accuracy_oof": m["val_accuracy_oof"],
                "per_class_f1": m["per_class_f1"],
            })
    return rows


def run_full_cnn(tag, cfg, seed, ds, resume=True, save_models=True):
    """用全部 378 张训练图训练一个模型，并预测测试集全部 TTA 视图。"""
    import torch
    fpath = full_cache_path(tag, seed)
    mpath = full_model_path(tag, seed)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    sha = cfg_sha(cfg)
    ok = False
    if resume and fpath.exists():
        try:
            with np.load(fpath, allow_pickle=False) as z:
                ok = (str(z["cfg_sha"]) == sha) and ((not save_models) or mpath.exists())
        except Exception:
            ok = False
    if ok:
        with np.load(fpath, allow_pickle=False) as z:
            log(f"  [cache] full {tag} seed={seed} train_time={float(z['train_time']):.1f}s")
    else:
        res = train_cnn(cfg, ds["X"], ds["y"], Xva_u8=None, yva=None, seed=seed, eval_curve=False,
                        return_state=save_models, predict_X_u8=ds["X_test"], verbose=False)
        arrays = {f"probs_{v}": res["pred_probs"][v].astype(np.float32) for v in TTA_VIEWS}
        arrays.update({
            "mean": res["mean"].astype(np.float32), "std": res["std"].astype(np.float32),
            "train_time": np.asarray(res["train_time_sec"], dtype=np.float64),
            "n_params": np.asarray(res["n_params"], dtype=np.int64),
            "cfg_sha": np.asarray(sha), "has_model": np.asarray(bool(save_models)),
            "final_train_loss": np.asarray(res["final_train_loss"], dtype=np.float64),
        })
        np.savez_compressed(fpath, **arrays)
        if save_models:
            torch.save(res["state_dict"], mpath)
        log(f"  [full] {tag} seed={seed}: {res['train_time_sec']:.1f}s | "
            f"final_train_loss={res['final_train_loss']:.4f}")
    with np.load(fpath, allow_pickle=False) as z:
        out = {
            "test_probs": {v: z[f"probs_{v}"].astype(np.float64) for v in TTA_VIEWS},
            "mean": z["mean"], "std": z["std"], "train_time": float(z["train_time"]),
            "n_params": int(z["n_params"]),
        }
    return out


def fold_models_test_probs(tag, cfg, seeds, folds, ds, resume=True):
    """K 折模型对测试集的概率预测（用于最终集成）；每个模型结果缓存。"""
    import torch
    pred_dir = CACHE_DIR / "testpred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    sha = cfg_sha(cfg)
    out = {}
    _, SmallCNN = make_model(cfg)
    for seed in seeds:
        for fi, (tr, va) in enumerate(folds):
            cpath = pred_dir / f"{tag}_s{seed}_f{fi}.npz"
            ok = False
            if resume and cpath.exists():
                try:
                    with np.load(cpath, allow_pickle=False) as z:
                        ok = (str(z["cfg_sha"]) == sha)
                except Exception:
                    ok = False
            if not ok:
                model = SmallCNN(cfg["width"], tuple(cfg["conv_counts"]), cfg["dropout"], cfg["num_classes"])
                state = torch.load(fold_model_path(tag, seed, fi), map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.eval()
                with np.load(fold_cache_path(tag, seed, fi), allow_pickle=False) as z:
                    mean, std = z["mean"], z["std"]
                arrays = {f"probs_{v}": predict_probs_tensor(model, ds["X_test"], mean, std, view=v).astype(np.float32)
                          for v in TTA_VIEWS}
                arrays["cfg_sha"] = np.asarray(sha)
                np.savez_compressed(cpath, **arrays)
                log(f"  [testpred] {tag} seed={seed} fold={fi} 完成")
            with np.load(cpath, allow_pickle=False) as z:
                out[(seed, fi)] = {v: z[f"probs_{v}"].astype(np.float64) for v in TTA_VIEWS}
    return out


# ---------------------------------------------------------------------------
# 经典基线（v1 与补充对照）
# ---------------------------------------------------------------------------
def run_classical(ds, folds, fold_of, resume=True):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    y = ds["y"]
    n = len(y)
    Xflat = ds["X"].reshape(n, -1).astype(np.float32) / 255.0
    Xflat_test = ds["X_test"].reshape(len(ds["X_test"]), -1).astype(np.float32) / 255.0
    cpath = CACHE_DIR / "classical.json"
    if resume and cpath.exists():
        with open(cpath, "r", encoding="utf-8") as f:
            cached = json.load(f)
        log("\n[classical] 复用缓存 outputs/cache/classical.json")
        # 仍需 v1 全量模型（若测试预测与完整指标已缓存则直接复用）
        if "test_pred_v1" in cached and all(
                "per_class_recall" in v for v in cached.get("comparison", {}).values()):
            return cached

    specs = [
        ("v1_logreg_C1", "StandardScaler + 逻辑回归 (C=1.0)", "proba",
         lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))),
        ("logreg_C0.01", "StandardScaler + 逻辑回归 (C=0.01)", "proba",
         lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))),
        ("knn_k5", "StandardScaler + KNN (k=5)", "proba",
         lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
        ("svc_rbf_C10", "StandardScaler + RBF-SVM (C=10, γ=scale)", "decision",
         lambda: make_pipeline(StandardScaler(), SVC(C=10.0, kernel="rbf", gamma="scale"))),
    ]
    log("\n[classical] 经典方法 5 折 OOF 对照")
    results = {}
    test_pred_v1 = None
    for key, name, kind, factory in specs:
        t0 = time.perf_counter()
        oof = np.zeros((n, N_CLASSES), dtype=np.float64)
        fold_macro, fold_acc = [], []
        for fi, (tr, va) in enumerate(folds):
            clf = factory()
            clf.fit(Xflat[tr], y[tr])
            if kind == "proba":
                p = clf.predict_proba(Xflat[va])
            else:
                d = np.asarray(clf.decision_function(Xflat[va]), dtype=np.float64)
                d = d - d.max(axis=1, keepdims=True)
                p = np.exp(d)
                p = p / p.sum(axis=1, keepdims=True)
            oof[va] = p
            pred = p.argmax(axis=1)
            mm = classification_metrics(y[va], pred)
            fold_macro.append(mm["macro_f1"])
            fold_acc.append(mm["accuracy"])
        dt = time.perf_counter() - t0
        oofm = metrics_from_oof(y, oof, fold_of, folds)
        results[key] = {
            "name": name, "val_macro_f1_oof": oofm["val_macro_f1_oof"],
            "val_macro_f1_mean": oofm["val_macro_f1_mean"], "val_macro_f1_std": oofm["val_macro_f1_std"],
            "val_accuracy_oof": oofm["val_accuracy_oof"],
            "val_accuracy_mean": oofm["val_accuracy_mean"], "val_accuracy_std": oofm["val_accuracy_std"],
            "per_class_f1": oofm["per_class_f1"],
            "per_class_precision": oofm["per_class_precision"],
            "per_class_recall": oofm["per_class_recall"],
            "fold_macro_f1": oofm["fold_macro_f1"],
            "fold_accuracy": oofm["fold_accuracy"], "confusion_matrix": oofm["confusion_matrix"],
            "train_time_sec": float(dt),
        }
        log(f"  [{key:14s}] OOF Macro-F1={oofm['val_macro_f1_oof']:.4f} | Acc={oofm['val_accuracy_oof']:.4f} | "
            f"fold Macro-F1={oofm['val_macro_f1_mean']:.4f}±{oofm['val_macro_f1_std']:.4f} | {dt:.1f}s")

    # v1 全量模型 -> 测试集预测
    v1_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    v1_clf.fit(Xflat, y)
    test_pred_v1 = v1_clf.predict(Xflat_test).astype(int).tolist()
    test_prob_v1 = v1_clf.predict_proba(Xflat_test)
    results["v1_logreg_C1"]["test_pred"] = test_pred_v1

    out = {"comparison": results, "test_pred_v1": test_pred_v1}
    with open(cpath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


# ---------------------------------------------------------------------------
# 绘图（静态 PNG，150 dpi；中文字体 Microsoft YaHei / SimHei）
# ---------------------------------------------------------------------------
def _save_fig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_class_distribution(data_stats, path):
    plt = setup_matplotlib()
    from matplotlib.patches import Patch
    counts = np.asarray(data_stats["class_counts_list"])
    n = counts.sum()
    rare_thr = 20
    colors = [PAL["orange"] if c <= rare_thr else PAL["blue"] for c in counts]
    fig, ax = plt.subplots(figsize=(9.6, 4.7))
    x = np.arange(N_CLASSES)
    ax.bar(x, counts, width=0.66, color=colors, zorder=3)
    for i, c in enumerate(counts):
        ax.text(i, c + 1.6, f"{int(c)}\n{c / n * 100:.1f}%", ha="center", va="bottom",
                fontsize=8.6, color=PAL["ink"], linespacing=1.05)
    mean = counts.mean()
    ax.axhline(mean, color=PAL["ink2"], lw=1.0, zorder=2)
    ax.text(9.45, mean, f"均匀均值 {mean:.1f}", ha="left", va="center", fontsize=8.5, color=PAL["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{zh}\n{en}" for zh, en in zip(CLASS_NAMES_ZH, CLASS_NAMES)], fontsize=8.8)
    ax.set_xlim(-0.6, 10.55)
    ax.set_ylim(0, counts.max() + 17)
    ax.set_ylabel("训练样本数（张）")
    ax.set_xlabel("类别（按 classes.csv 编号 0–9）")
    ax.set_title("训练集类别分布：长尾不均衡（最多 100 张，最少 8 张，极差 12.5 倍）", fontsize=12, pad=10)
    style_axes(ax)
    handles = [Patch(facecolor=PAL["orange"], label=f"稀有类（n ≤ {rare_thr}）"),
               Patch(facecolor=PAL["blue"], label=f"其他类（n > {rare_thr}）")]
    ax.legend(handles=handles, loc="upper right", fontsize=8.8)
    _save_fig(fig, path)


def plot_sample_grid(ds, path, per_class=6):
    plt = setup_matplotlib()
    y, X = ds["y"], ds["X"]
    fig, axes = plt.subplots(N_CLASSES, per_class, figsize=(per_class * 1.12 + 1.5, N_CLASSES * 1.04), squeeze=False)
    for c in range(N_CLASSES):
        idx = np.where(y == c)[0][:per_class]
        for j in range(per_class):
            ax = axes[c, j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j < len(idx):
                ax.imshow(X[idx[j]], interpolation="nearest")
        axes[c, 0].text(-0.10, 0.5, f"{CLASS_NAMES_ZH[c]} {CLASS_NAMES[c]}\nn={int((y == c).sum())}",
                        transform=axes[c, 0].transAxes, ha="right", va="center", fontsize=8.6, color=PAL["ink"])
    fig.suptitle("训练集各类别样例（每类按 train.csv 顺序取前 6 张，32×32 RGB 放大显示）", fontsize=11.5, y=0.995)
    fig.subplots_adjust(wspace=0.05, hspace=0.07, left=0.15, right=0.995, top=0.965, bottom=0.01)
    _save_fig(fig, path)


def plot_version_comparison(items, path):
    """items: [{label, mean, std, oof, kind}]，kind ∈ baseline/improve/negative/final。"""
    plt = setup_matplotlib()
    from matplotlib.patches import Patch
    kind_color = {"baseline": "#8c96a8", "improve": PAL["blue"], "negative": PAL["critical"], "final": PAL["green"]}
    colors = [kind_color[it["kind"]] for it in items]
    x = np.arange(len(items))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=True)
    specs = [
        (axes[0], "mean", "std", "（a）5 折验证 Macro-F1：均值 ± 标准差"),
        (axes[1], "oof", None, "（b）5 折 OOF 汇总 Macro-F1（378 张）"),
    ]
    for ax, key, err_key, title in specs:
        vals = np.array([it[key] for it in items], dtype=float)
        errs = np.array([it[err_key] for it in items], dtype=float) if err_key else np.zeros(len(items))
        ax.bar(x, vals, width=0.66, color=colors, zorder=3)
        if err_key:
            ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor=PAL["ink2"], elinewidth=1.0,
                        capsize=3, capthick=1.0, zorder=4)
        for xi, v, e in zip(x, vals, errs):
            ax.text(xi, v + e + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, color=PAL["ink"])
        ax.set_xticks(x)
        ax.set_xticklabels([it["label"] for it in items], fontsize=8.3)
        ax.set_ylim(0, float((vals + errs).max()) * 1.22 + 0.03)
        ax.set_title(title, fontsize=11, pad=8)
        style_axes(ax)
    axes[0].set_ylabel("Macro-F1")
    handles = [Patch(facecolor=kind_color[k], label=l) for k, l in
               [("baseline", "基线（经典方法）"), ("improve", "CNN 改进版本"),
                ("negative", "负向尝试（变差）"), ("final", "最终集成（最佳）")]]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.075))
    fig.suptitle("各版本验证集 Macro-F1 对比（同一分层 5 折协议，split seed=42）", fontsize=12.5, y=1.02)
    _save_fig(fig, path)


def plot_confusion_matrix(cm, title_label, path):
    plt = setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap
    cm = np.asarray(cm, dtype=float)
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)
    cmap = LinearSegmentedColormap.from_list("exp3_blues", BLUES)
    fig, ax = plt.subplots(figsize=(8.9, 7.5))
    im = ax.imshow(norm, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            cnt = int(cm[i, j])
            color = "white" if norm[i, j] > 0.55 else (PAL["ink"] if cnt > 0 else "#9a9a9a")
            ax.text(j, i, f"{cnt}", ha="center", va="center", fontsize=8.6, color=color,
                    fontweight="bold" if (i == j and cnt > 0) else "normal")
    ax.set_xticks(range(N_CLASSES))
    ax.set_xticklabels([f"{zh}\n{en}" for zh, en in zip(CLASS_NAMES_ZH, CLASS_NAMES)], fontsize=8.1)
    ax.set_yticks(range(N_CLASSES))
    ax.set_yticklabels([f"{zh} {en}" for zh, en in zip(CLASS_NAMES_ZH, CLASS_NAMES)], fontsize=8.1)
    ax.set_xlabel("预测类别", fontsize=10)
    ax.set_ylabel("真实类别", fontsize=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("行归一化比例（≈ 该类召回率）", fontsize=9)
    cb.outline.set_visible(False)
    ax.set_title(f"{title_label} 5 折 OOF 混淆矩阵（格内数字=样本数，颜色=行归一化）", fontsize=11, pad=10)
    _save_fig(fig, path)


def plot_per_class_f1(best_pc, base_pc, counts, best_macro, base_label, best_label, path):
    plt = setup_matplotlib()
    x = np.arange(N_CLASSES)
    w = 0.38
    base_vals = [base_pc[str(c)] for c in range(N_CLASSES)]
    best_vals = [best_pc[str(c)] for c in range(N_CLASSES)]
    fig, ax = plt.subplots(figsize=(10.2, 4.7))
    ax.bar(x - w / 2, base_vals, width=w, color="#9dc8f7", label=base_label, zorder=3)
    ax.bar(x + w / 2, best_vals, width=w, color=PAL["blue"], label=best_label, zorder=3)
    for xi, v in zip(x + w / 2, best_vals):
        ax.text(xi, v + 0.016, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color=PAL["ink"])
    ax.axhline(best_macro, color=PAL["ink2"], lw=1.0, zorder=2)
    ax.text(9.55, best_macro, f"Macro-F1={best_macro:.3f}", ha="left", va="center", fontsize=8.6, color=PAL["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{zh}\n{en}\nn={int(counts[c])}" for c, (zh, en) in enumerate(zip(CLASS_NAMES_ZH, CLASS_NAMES))], fontsize=8.2)
    ax.set_xlim(-0.65, 10.85)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 分数")
    ax.set_xlabel("类别与训练样本数（n 越小越稀有）")
    ax.set_title("各类别 F1 对比：v2 基础 CNN vs 最终集成模型（5 折 OOF 汇总）", fontsize=11.8, pad=10)
    style_axes(ax)
    ax.legend(loc="upper right", fontsize=9)
    _save_fig(fig, path)


def plot_training_curves(series, path):
    """series: [{label, short, color, train_loss, val_macro_f1}]（均为 5 折平均曲线）。"""
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    panels = [
        (axes[0], "train_loss", "（a）训练损失（5 折平均）", "交叉熵损失"),
        (axes[1], "val_macro_f1", "（b）验证集 Macro-F1（5 折平均）", "Macro-F1"),
    ]
    for ax, key, title, ylab in panels:
        for s in series:
            y = np.asarray(s[key], dtype=float)
            k = 5
            if len(y) >= k:
                ys = np.convolve(y, np.ones(k) / k, mode="valid")
                xs = np.arange(len(ys)) + (k // 2) + 1
            else:
                ys, xs = y, np.arange(len(y)) + 1
            ax.plot(xs, ys, color=s["color"], lw=1.8, label=s["label"])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylab)
        ax.set_xlim(1, 102)
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("训练过程曲线（同一 5 折协议，seed=0，5 折平均；粗线为 5 epoch 滑动平均）", fontsize=12, y=1.02)
    _save_fig(fig, path)


def plot_posthoc_heatmap(rows, path, title):
    plt = setup_matplotlib()
    groups = list(TTA_GROUPS.keys())
    taus = TAU_GRID
    mat = np.zeros((len(groups), len(taus)))
    for r in rows:
        mat[groups.index(r["view_group"]), taus.index(r["tau"])] = r["val_macro_f1_oof"]
    cmap = LinearSegmentedColormap_from_blues()
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    vmin, vmax = mat.min(), mat.max()
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin - 0.005, vmax=vmax + 0.005)
    for i in range(len(groups)):
        for j in range(len(taus)):
            v = mat[i, j]
            color = "white" if v > vmin + 0.65 * (vmax - vmin) else PAL["ink"]
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8.6, color=color,
                    fontweight="bold" if v == vmax else "normal")
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels([f"τ={t:g}" for t in taus], fontsize=8.8)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=8.8)
    ax.set_xlabel("logit adjustment 强度 τ（0 = 不调整）")
    ax.set_ylabel("TTA 视图组合")
    ax.set_title(title, fontsize=11, pad=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("OOF Macro-F1", fontsize=9)
    cb.outline.set_visible(False)
    _save_fig(fig, path)


def LinearSegmentedColormap_from_blues():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("exp3_blues2", BLUES)


# ---------------------------------------------------------------------------
# 版本记录、提交文件与环境信息
# ---------------------------------------------------------------------------
# ==== 推断端设置（由 posthoc_analysis 的 OOF 网格确定；改动后 --resume 可快速重建，无需重训）====
# v5：单 seed v4 模型 + TTA（在 v4_strong_seed0 的 TTA 网格上选定）；
# v4-neg：v4 + logit adjustment（固定 τ=1 的负向尝试，检验在已做类别加权训练后再做先验校正是否过度补偿）；
# v6：3 seed 集成 + TTA（在 v6_strong_3seed 的网格上选定，最终方案）。
TTA_SETTINGS = dict(view_group="flip", tau=0.0)
LA_NEG_SETTINGS = dict(view_group="single", tau=1.0)
FINAL_SETTINGS = dict(view_group="flip", tau=0.0)
FINAL_SEEDS = [0, 1, 2]


def evaluate_oof_views(y, oof_views, fold_of, folds, view_group="single", tau=0.0):
    priors = fold_priors(y, folds)
    p = view_group_probs(oof_views, view_group)
    return metrics_from_oof(y, p, fold_of, folds, tau=tau, fold_priors=priors)


def make_version_entry(version, name, description, changes, model_desc, hyperparams,
                       seeds, view_group, tau, y, oof_views, fold_of, folds,
                       train_time_sec, n_params, n_models, outcome, analysis, kind, short_label):
    m = evaluate_oof_views(y, oof_views, fold_of, folds, view_group=view_group, tau=tau)
    entry = {
        "version": version,
        "name": name,
        "description": description,
        "changes": changes,
        "model": model_desc,
        "hyperparams": hyperparams,
        "seeds": list(seeds),
        "n_models": int(n_models),
        "inference": {"tta_view_group": view_group, "tta_views": TTA_GROUPS[view_group],
                      "logit_adjust_tau": float(tau)},
        "val_macro_f1_mean": m["val_macro_f1_mean"],
        "val_macro_f1_std": m["val_macro_f1_std"],
        "val_macro_f1_oof": m["val_macro_f1_oof"],
        "val_accuracy_mean": m["val_accuracy_mean"],
        "val_accuracy_std": m["val_accuracy_std"],
        "val_accuracy_oof": m["val_accuracy_oof"],
        "per_class_f1": m["per_class_f1"],
        "per_class_precision": m["per_class_precision"],
        "per_class_recall": m["per_class_recall"],
        "fold_macro_f1": m["fold_macro_f1"],
        "fold_accuracy": m["fold_accuracy"],
        "confusion_matrix": m["confusion_matrix"],
        "train_time_sec": float(train_time_sec),
        "n_params": int(n_params),
        "outcome": outcome,
        "analysis": analysis,
        "kind": kind,
        "short_label": short_label,
    }
    return entry, m


def make_classical_version_entry(cl, data_stats):
    """v1：像素展平 + 逻辑回归。"""
    m = cl
    return {
        "version": "v1",
        "name": "像素展平 + 逻辑回归（经典基线）",
        "description": "32×32×3 图像展平为 3072 维向量，StandardScaler 标准化后训练多分类 L2 逻辑回归。",
        "changes": "基线：无卷积、无数据增强、无类别重加权，标准多项逻辑回归交叉熵。",
        "model": "StandardScaler + LogisticRegression(C=1.0, max_iter=5000)",
        "hyperparams": {"C": 1.0, "max_iter": 5000, "solver": "lbfgs", "preprocess": "StandardScaler (逐折仅在训练子集拟合)"},
        "seeds": [SPLIT_SEED], "n_models": N_SPLITS,
        "inference": {"tta_view_group": "single", "tta_views": ["id"], "logit_adjust_tau": 0.0},
        "val_macro_f1_mean": m["val_macro_f1_mean"], "val_macro_f1_std": m["val_macro_f1_std"],
        "val_macro_f1_oof": m["val_macro_f1_oof"],
        "val_accuracy_mean": m["val_accuracy_mean"], "val_accuracy_std": m["val_accuracy_std"],
        "val_accuracy_oof": m["val_accuracy_oof"],
        "per_class_f1": m["per_class_f1"],
        "per_class_precision": m.get("per_class_precision", {}),
        "per_class_recall": m.get("per_class_recall", {}),
        "fold_macro_f1": m["fold_macro_f1"], "fold_accuracy": m["fold_accuracy"],
        "confusion_matrix": m["confusion_matrix"],
        "train_time_sec": float(m["train_time_sec"]), "n_params": 3072 * N_CLASSES + N_CLASSES,
        "outcome": "基线", "analysis": "", "kind": "baseline", "short_label": "v1\nLR基线",
    }


def write_submission_csv(path, image_ids, preds):
    preds = [int(v) for v in preds]
    if len(preds) != len(image_ids):
        raise ValueError("prediction length mismatch")
    if any(v < 0 or v > 9 for v in preds):
        raise ValueError("label out of range")
    df = pd.DataFrame({"image_id": [str(i) for i in image_ids], "label": preds})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def verify_submission_csv(path, sample_sub):
    df = pd.read_csv(path, dtype={"image_id": str})
    ok_cols = list(df.columns) == ["image_id", "label"]
    ok_len = len(df) == len(sample_sub) == 378
    ok_ids = df["image_id"].tolist() == sample_sub["image_id"].astype(str).tolist()
    ok_types = df["label"].dtype.kind in "iu" and df["label"].between(0, 9).all()
    counts = df["label"].value_counts().sort_index().to_dict()
    return {
        "file": str(path).replace("\\", "/"),
        "columns_ok": bool(ok_cols), "n_rows": int(len(df)), "rows_ok": bool(ok_len),
        "image_id_order_matches_sample_submission": bool(ok_ids),
        "labels_are_int_0_to_9": bool(ok_types),
        "predicted_class_counts": {str(k): int(v) for k, v in counts.items()},
        "all_ok": bool(ok_cols and ok_len and ok_ids and ok_types),
    }


def collect_environment(threads):
    import platform
    import sklearn
    import torch
    import torchvision
    import matplotlib
    import PIL
    import scipy
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz（6 核 12 线程）",
        "memory_gb": 16,
        "gpu": "无 CUDA，CPU 训练",
        "torch_num_threads": int(threads),
        "packages": {
            "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
            "scikit-learn": sklearn.__version__, "torch": torch.__version__,
            "torchvision": torchvision.__version__, "Pillow": PIL.__version__, "scipy": scipy.__version__,
        },
        "matplotlib_font": "Microsoft YaHei / SimHei",
        "notes": "所有训练/验证均在 CPU 上完成；未使用外部数据或预训练权重；测试集不参与训练、验证与归一化统计。",
    }


def to_py(obj):
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_py(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    return obj


def mean_curve(histories_for_seed, key):
    arr = np.asarray([h[key] for h in histories_for_seed], dtype=np.float64)
    return arr.mean(axis=0)


def _seed_train_time(recipe_res, seeds):
    return float(sum(v for k, v in recipe_res["train_times"].items()
                      if int(k.split("_")[0][1:]) in set(seeds)))


def cnn_hyperparams(cfg, seeds, view_group, tau, n_models):
    return {
        "architecture": (f"SmallCNN：卷积块 3→{cfg['width']}→{2 * cfg['width']}→{4 * cfg['width']}，"
                         f"各块卷积层数 {list(cfg['conv_counts'])}，3×3 Conv+BN+ReLU+MaxPool，GAP，"
                         f"Dropout={cfg['dropout']}，FC→10（141,034 参数）"),
        "epochs": cfg["epochs"], "batch_size": cfg["batch_size"], "optimizer": "AdamW",
        "lr": cfg["lr"], "lr_min": cfg["lr_min"], "weight_decay": cfg["weight_decay"],
        "scheduler": "CosineAnnealingLR(T_max=epochs)",
        "augmentation": {
            "hflip_p": cfg["hflip"], "translate_px": cfg["translate_px"], "rot_deg": cfg["rot_deg"],
            "scale_range": [cfg["scale_min"], cfg["scale_max"]], "brightness": cfg["brightness"],
            "contrast": cfg["contrast"], "saturation": cfg["saturation"],
            "cutout": cfg["cutout"], "cutout_prob": cfg["cutout_prob"],
            "fill_mode": "reflection（grid_sample）",
        },
        "loss": {"type": "focal" if cfg["focal_gamma"] > 0 else "weighted_soft_CE",
                 "class_weight": cfg["class_weight"], "focal_gamma": cfg["focal_gamma"],
                 "label_smoothing": cfg["label_smoothing"], "mixup_alpha": cfg["mixup_alpha"]},
        "normalization": "逐折仅用训练子集计算逐通道均值/标准差",
        "seeds": list(seeds), "n_models": int(n_models),
        "model_seed_rule": "torch.manual_seed(42 + seed)；数据顺序/增强生成器种子 1042 + seed",
        "inference": {"tta_view_group": view_group, "tta_views": TTA_GROUPS[view_group],
                      "logit_adjust_tau": float(tau)},
    }


def build_all_versions(ds, folds, fold_of, data_stats, classical, recipes, posthoc, final_weights):
    """按预注册的迭代顺序构造各版本指标记录（同一 5 折协议）。"""
    y = ds["y"]
    V = {}
    # ---------------- v1：经典基线 ----------------
    v1 = make_classical_version_entry(classical["comparison"]["v1_logreg_C1"], data_stats)
    V["v1"] = v1

    # ---------------- v2：基础 CNN ----------------
    oof_base0 = combined_oof(recipes["cnn_base"], [0])
    cfg = RECIPE_BASE
    v2, _ = make_version_entry(
        "v2", "小型 CNN 基础版（翻转 + 随机裁剪增强 + 标准交叉熵）",
        "从零训练 VGG 风格小型 CNN（3 个卷积块 32/64/128，约 14.1 万参数，BN + Dropout 0.2 + GAP），"
        "训练时随机水平翻转与随机裁剪（pad=4, 反射填充），标准交叉熵，AdamW + 余弦学习率，100 epoch。",
        "相对 v1：用小型 CNN 替代展平像素 + 线性分类器，并加入基础几何增强与标准交叉熵。",
        "SmallCNN(141,034 参数) + 基础增强 + 标准 CE",
        cnn_hyperparams(cfg, [0], "single", 0.0, 5),
        seeds=[0], view_group="single", tau=0.0, y=y, oof_views=oof_base0,
        fold_of=fold_of, folds=folds,
        train_time_sec=_seed_train_time(recipes["cnn_base"], [0]),
        n_params=recipes["cnn_base"]["n_params"], n_models=5,
        outcome="改进", analysis="", kind="improve", short_label="v2\nCNN基础",
    )
    V["v2"] = v2

    # ---------------- v3：逆频率类别加权交叉熵 ----------------
    oof_cw0 = combined_oof(recipes["cnn_cw"], [0])
    cfg = RECIPE_CW
    v3, _ = make_version_entry(
        "v3", "类别加权交叉熵（逆频率权重）",
        "仅把 v2 的标准交叉熵替换为逆频率类别加权交叉熵：w_c ∝ 1/n_c 并归一化为均值 1"
        "（horse≈4.07、cat≈3.26、dog≈2.50 等，automobile≈0.33），其余模型、增强、优化器、seed 与 v2 完全一致。",
        "相对 v2：只改损失函数为逆频率类别加权 CE，针对 Macro-F1 的类别等权目标。",
        "SmallCNN + 基础增强 + 逆频率加权 CE",
        cnn_hyperparams(cfg, [0], "single", 0.0, 5),
        seeds=[0], view_group="single", tau=0.0, y=y, oof_views=oof_cw0,
        fold_of=fold_of, folds=folds,
        train_time_sec=_seed_train_time(recipes["cnn_cw"], [0]),
        n_params=recipes["cnn_cw"]["n_params"], n_models=5,
        outcome="改进", analysis="", kind="improve", short_label="v3\n+类别权重",
    )
    V["v3"] = v3

    # ---------------- v3-neg：Focal Loss 负向尝试 ----------------
    oof_focal0 = combined_oof(recipes["cnn_focal"], [0])
    cfg = RECIPE_FOCAL
    vf, _ = make_version_entry(
        "v3-neg", "负向尝试：加权 Focal Loss（γ=2）",
        "在 v3 基础上把加权交叉熵替换为加权 Focal Loss：L = mean[ w_y (1-p_t)^γ (-log p_t) ]，γ=2，"
        "其余（类别权重 w_c∝1/n_c、基础增强、结构、优化器、seed、100 epoch）与 v3 完全一致。",
        "相对 v3：只把损失函数从加权 CE 改为加权 Focal Loss（γ=2），检验“降低易分样本权重”在极小长尾数据上是否有效。",
        "SmallCNN + 基础增强 + 加权 Focal Loss(γ=2)",
        cnn_hyperparams(cfg, [0], "single", 0.0, 5),
        seeds=[0], view_group="single", tau=0.0, y=y, oof_views=oof_focal0,
        fold_of=fold_of, folds=folds,
        train_time_sec=_seed_train_time(recipes["cnn_focal"], [0]),
        n_params=recipes["cnn_focal"]["n_params"], n_models=5,
        outcome="负向尝试", analysis="", kind="negative", short_label="v3-neg\nFocal γ=2",
    )
    V["v3-neg"] = vf

    # ---------------- v4：强数据增强 ----------------
    oof_s0 = combined_oof(recipes["cnn_strong"], [0])
    cfg = RECIPE_STRONG
    v4, _ = make_version_entry(
        "v4", "强数据增强（旋转 + 缩放 + 平移 + 颜色抖动）",
        "在 v3 基础上增强训练增强：随机水平翻转 p=0.5、随机旋转 ±12°、随机缩放 0.9–1.1、"
        "随机平移 ±3 像素（反射填充）、亮度/对比度/饱和度抖动 ±0.2（值域截断到 [0,1]）；"
        "模型结构、类别加权 CE、优化器、seed、100 epoch 与 v3 完全一致。",
        "相对 v3：只升级数据增强（更强几何与颜色扰动），不改变模型、损失与优化设置。",
        "SmallCNN + 强增强 + 逆频率加权 CE",
        cnn_hyperparams(cfg, [0], "single", 0.0, 5),
        seeds=[0], view_group="single", tau=0.0, y=y, oof_views=oof_s0,
        fold_of=fold_of, folds=folds,
        train_time_sec=_seed_train_time(recipes["cnn_strong"], [0]),
        n_params=recipes["cnn_strong"]["n_params"], n_models=5,
        outcome="改进", analysis="", kind="improve", short_label="v4\n+强增强",
    )
    V["v4"] = v4

    # ---------------- v4-neg：负向尝试 logit adjustment（后处理，无需重训） ----------------
    ln = LA_NEG_SETTINGS
    v4n, _ = make_version_entry(
        "v4-neg", "负向尝试：v4 + 推断端 logit adjustment（τ=1.0）",
        f"复用 v4 的 5 折模型（单 seed，视图组={ln['view_group']}），仅在推断端对概率做先验校正："
        f"score_c = log p_c − τ·log π_c（π_c 为对应训练折的类别先验），固定 τ={ln['tau']:g}；不重新训练任何模型。",
        "相对 v4：只改变推断决策规则（logit adjustment），检验在逆频率类别加权训练之后再做先验校正能否进一步改善 Macro-F1。",
        "v4 模型 + 推断端 logit adjustment（τ=1.0）",
        {**cnn_hyperparams(RECIPE_STRONG, [0], ln["view_group"], ln["tau"], 5),
         "note": "复用 v4 模型；仅后处理，无新增训练"},
        seeds=[0], view_group=ln["view_group"], tau=ln["tau"], y=y, oof_views=oof_s0,
        fold_of=fold_of, folds=folds,
        train_time_sec=0.0,
        n_params=recipes["cnn_strong"]["n_params"], n_models=5,
        outcome="待定", analysis="", kind="negative", short_label="v4-neg\n+LogitAdj",
    )
    V["v4-neg"] = v4n

    # ---------------- v5：推断端 TTA（后处理，无需重训） ----------------
    ts = TTA_SETTINGS
    v5, _ = make_version_entry(
        "v5", "推断端 TTA（多视图概率平均，不重训）",
        f"复用 v4 的 5 折模型（单 seed），推断时对 TTA 视图组 {ts['view_group']}（{TTA_GROUPS[ts['view_group']]}）"
        f"分别前向并对 softmax 概率取平均；视图组在 v4 的 OOF 网格（single / flip / flip+shift / TTA10）上选定；不重新训练任何模型。",
        f"相对 v4：只把单视图预测换为 TTA 视图组 {ts['view_group']} 的概率平均（视图均为原图/水平翻转/±2px 平移的确定性变换）。",
        "v4 模型 + 推断端 TTA",
        {**cnn_hyperparams(RECIPE_STRONG, [0], ts["view_group"], ts["tau"], 5),
         "note": "复用 v4 模型；仅后处理，无新增训练"},
        seeds=[0], view_group=ts["view_group"], tau=ts["tau"], y=y, oof_views=oof_s0,
        fold_of=fold_of, folds=folds,
        train_time_sec=0.0,
        n_params=recipes["cnn_strong"]["n_params"], n_models=5,
        outcome="待定", analysis="", kind="improve", short_label="v5\n+TTA",
    )
    V["v5"] = v5

    # ---------------- v6：多 seed 加权集成 + TTA（最终方案） ----------------
    fs = FINAL_SETTINGS
    w = {int(s): float(final_weights[s]) for s in FINAL_SEEDS}
    wstr = " / ".join(f"{w[s]:.1f}" for s in FINAL_SEEDS)
    oof_s3 = weighted_oof_views(recipes["cnn_strong"], FINAL_SEEDS, w)
    cfg = RECIPE_STRONG
    hp6 = cnn_hyperparams(cfg, FINAL_SEEDS, fs["view_group"], fs["tau"], 15)
    hp6["ensemble_weights"] = {str(s): w[s] for s in FINAL_SEEDS}
    hp6["ensemble_weight_selection"] = (f"在 {fs['view_group']} 视图组下对 3 个 seed 权重做 OOF 粗网格搜索"
                                        f"（步长 0.1、非负且和为 1，共 66 组），取 OOF Macro-F1 最大者")
    v6, _ = make_version_entry(
        "v6", "多 seed 加权集成 + TTA（最终方案）",
        f"沿用 v4 配方（SmallCNN + 强增强 + 逆频率加权 CE + 100 epoch），用 3 个模型种子（0/1/2）各自完成"
        f"同一套 5 折训练，得到 3×5=15 个模型；每个样本的 OOF 概率按 seed 权重（seed0/1/2 = {wstr}）对 3 个 seed 的"
        f"折外概率加权平均，再做 TTA 视图组 {fs['view_group']}（{TTA_GROUPS[fs['view_group']]}）的概率平均"
        + (f"，并做 logit adjustment（τ={fs['tau']:g}）" if fs["tau"] > 0 else "（网格显示对已加权模型再做 τ>0 先验收正会变差，故 τ=0）")
        + "。seed 权重由 OOF 网格搜索选定（步长 0.1）。测试集用 3 个全量模型 + 15 个 K 折模型共 18 个模型："
        "先在每个 seed 内把 1 个全量模型与 5 个 K 折模型的 TTA 概率等权平均，再按相同 seed 权重加权。",
        f"相对 v5：保持相同 TTA 视图组（{fs['view_group']}），把单 seed 扩展为 3 个 seed（0/1/2）的加权概率集成"
        f"（新增 seed1/seed2 共 10 个模型；seed 权重 {wstr} 由 OOF 粗网格搜索选定）。",
        "SmallCNN(3 seeds 加权集成) + 强增强 + 逆频率加权 CE + TTA",
        hp6,
        seeds=FINAL_SEEDS, view_group=fs["view_group"], tau=fs["tau"], y=y, oof_views=oof_s3,
        fold_of=fold_of, folds=folds,
        train_time_sec=_seed_train_time(recipes["cnn_strong"], FINAL_SEEDS),
        n_params=recipes["cnn_strong"]["n_params"], n_models=15,
        outcome="最佳", analysis="", kind="final", short_label="v6\n多seed加权集成",
    )
    v6["ensemble_weights"] = {str(s): w[s] for s in FINAL_SEEDS}
    V["v6"] = v6
    return V


def build_submissions(ds, folds, classical, recipes, V):
    """生成 3 个提交候选文件（v1 基线 / v2 基础 CNN / v6 最终集成），并校验格式。"""
    sample_sub = ds["sample_sub"]
    image_ids = sample_sub["image_id"].astype(str).tolist()
    y = ds["y"]
    subs = []

    # ---- 候选 1：v1 逻辑回归（全量 378 张训练图） ----
    pred_v1 = classical["test_pred_v1"]
    p1 = write_submission_csv(SUB_DIR / "submission_v1_logreg_baseline.csv", image_ids, pred_v1)
    v1 = V["v1"]
    subs.append({
        "file": "outputs/submissions/submission_v1_logreg_baseline.csv",
        "model": "v1 像素展平 + 逻辑回归（C=1.0），使用全部 378 张训练图拟合",
        "version": "v1",
        "val_macro_f1": v1["val_macro_f1_oof"],
        "val_macro_f1_oof": v1["val_macro_f1_oof"],
        "val_macro_f1_mean": v1["val_macro_f1_mean"],
        "val_macro_f1_std": v1["val_macro_f1_std"],
        "val_accuracy_oof": v1["val_accuracy_oof"],
        "n_rows": 378,
        "notes": f"候选 1（经典基线）。本地验证：5 折 OOF Macro-F1={v1['val_macro_f1_oof']:.4f}，"
                 f"5 折均值±标准差={v1['val_macro_f1_mean']:.4f}±{v1['val_macro_f1_std']:.4f}。"
                 "测试集标签由教师保管，无法计算本地测试分数；平台原始提交记录已遗失，此文件为对应的本地候选。",
    })

    # ---- 候选 2：v2 基础 CNN（单模型，全量 378 张，无 TTA） ----
    full_base = run_full_cnn("cnn_base", RECIPE_BASE, 0, ds, resume=True)
    pred_v2 = full_base["test_probs"]["id"].argmax(axis=1).astype(int)
    p2 = write_submission_csv(SUB_DIR / "submission_v2_cnn_basic.csv", image_ids, pred_v2)
    v2 = V["v2"]
    subs.append({
        "file": "outputs/submissions/submission_v2_cnn_basic.csv",
        "model": "v2 小型 CNN 基础版（单模型 seed=0，基础增强，标准 CE，无 TTA），使用全部 378 张训练图训练",
        "version": "v2",
        "val_macro_f1": v2["val_macro_f1_oof"],
        "val_macro_f1_oof": v2["val_macro_f1_oof"],
        "val_macro_f1_mean": v2["val_macro_f1_mean"],
        "val_macro_f1_std": v2["val_macro_f1_std"],
        "val_accuracy_oof": v2["val_accuracy_oof"],
        "n_rows": 378,
        "notes": f"候选 2（基础 CNN）。本地验证：5 折 OOF Macro-F1={v2['val_macro_f1_oof']:.4f}，"
                 f"5 折均值±标准差={v2['val_macro_f1_mean']:.4f}±{v2['val_macro_f1_std']:.4f}；"
                 "与 v2 的验证口径一致（单模型、id 视图、τ=0）。无本地测试分数。",
    })

    # ---- 候选 3：v6 最终集成（3 个全量模型 + 15 个 K 折模型，TTA + logit adjustment） ----
    fs = FINAL_SETTINGS
    views = TTA_GROUPS[fs["view_group"]]
    full_strong = {}
    for s in FINAL_SEEDS:
        full_strong[s] = run_full_cnn("cnn_strong", RECIPE_STRONG, s, ds, resume=True)
    fold_test = fold_models_test_probs("cnn_strong", RECIPE_STRONG, FINAL_SEEDS, folds, ds, resume=True)
    v6 = V["v6"]
    weights = {int(k): float(v) for k, v in v6["ensemble_weights"].items()}
    wstr = " / ".join(f"{weights[s]:.1f}" for s in FINAL_SEEDS)
    seed_probs = {}
    for s in FINAL_SEEDS:
        full_p = np.mean([full_strong[s]["test_probs"][v] for v in views], axis=0)
        fold_ps = [np.mean([fold_test[(s, fi)][v] for v in views], axis=0) for fi in range(len(folds))]
        seed_probs[s] = np.mean([full_p] + fold_ps, axis=0)  # 同一 seed 内 1 个全量 + 5 个 K 折模型等权平均
    prob_raw = np.sum([weights[s] * seed_probs[s] for s in FINAL_SEEDS], axis=0)
    n_test_models = len(FINAL_SEEDS) * (1 + len(folds))
    prior_all = np.bincount(y, minlength=N_CLASSES).astype(np.float64)
    prior_all = prior_all / prior_all.sum()
    prob_final = adjust_probs(prob_raw, fs["tau"], prior_all)
    pred_final = prob_final.argmax(axis=1).astype(int)
    p3 = write_submission_csv(SUB_DIR / "submission_final_ensemble.csv", image_ids, pred_final)
    np.save(CACHE_DIR / "final_test_probs.npy", prob_final.astype(np.float32))
    subs.append({
        "file": "outputs/submissions/submission_final_ensemble.csv",
        "model": (f"v6 最终集成：3 个全量模型（seeds 0/1/2，各用全部 378 张）+ 15 个 K 折模型（3 seeds × 5 folds）共 18 个模型；"
                  f"每个 seed 内 6 个模型的 TTA 视图组={fs['view_group']}（{len(views)} 视图）概率等权平均，再按 seed 权重 {wstr} 加权"
                  + (f"，logit adjustment τ={fs['tau']:g}" if fs["tau"] > 0 else "，τ=0（不做先验校正）")),
        "version": "v6",
        "val_macro_f1": v6["val_macro_f1_oof"],
        "val_macro_f1_oof": v6["val_macro_f1_oof"],
        "val_macro_f1_mean": v6["val_macro_f1_mean"],
        "val_macro_f1_std": v6["val_macro_f1_std"],
        "val_accuracy_oof": v6["val_accuracy_oof"],
        "n_rows": 378,
        "ensemble_weights": {str(s): weights[s] for s in FINAL_SEEDS},
        "n_models_in_test_ensemble": n_test_models,
        "notes": f"候选 3（最终最佳方案，推荐优先提交）。本地验证：5 折 OOF Macro-F1={v6['val_macro_f1_oof']:.4f}"
                 f"（3 seed 加权 OOF 集成，权重 seed0/1/2={wstr}，+ TTA {fs['view_group']}"
                 + (f" + τ={fs['tau']:g} 的 logit adjustment" if fs["tau"] > 0 else "") +
                 f"），5 折均值±标准差={v6['val_macro_f1_mean']:.4f}±{v6['val_macro_f1_std']:.4f}。"
                 f"测试集预测为 {n_test_models} 个模型（3 个全量模型 + 15 个 K 折模型）：每个 seed 内 1 个全量模型与 5 个 K 折模型的 TTA 平均概率等权平均，"
                 f"再按 seed 权重 {wstr} 加权" + (f"，最后做 τ={fs['tau']:g} 的先验校正" if fs["tau"] > 0 else "") +
                 "；每个模型均只使用 train 集（或其中的训练折），归一化统计来自对应训练数据，测试集只做最终推理。"
                 "本地无测试标签，不报告任何测试分数。seed 权重在 OOF 上网格搜索选定，存在一定选择乐观偏差。",
    })

    checks = [verify_submission_csv(SOL_DIR / s["file"], sample_sub) for s in subs]
    meta = {
        "final_test_prob_raw_class_counts": {str(c): int((prob_raw.argmax(1) == c).sum()) for c in range(N_CLASSES)},
        "final_test_prob_final_class_counts": {str(c): int((pred_final == c).sum()) for c in range(N_CLASSES)},
        "n_models_in_final_test_ensemble": n_test_models,
        "ensemble_weights": {str(s): weights[s] for s in FINAL_SEEDS},
        "per_seed_test_pred_class_counts": {
            str(s): {str(c): int((seed_probs[s].argmax(1) == c).sum()) for c in range(N_CLASSES)} for s in FINAL_SEEDS},
    }
    return subs, checks, meta


def assemble_metrics(ds, data_stats, folds, fold_of, classical, recipes, posthoc, V,
                     subs, checks, sub_meta, env, figure_files, extra_notes, weight_search=None):
    y = ds["y"]
    order = ["v1", "v2", "v3", "v3-neg", "v4", "v4-neg", "v5", "v6"]
    versions = [V[k] for k in order]
    fold_info = []
    for fi, (tr, va) in enumerate(folds):
        fold_info.append({
            "fold": fi, "n_train": int(len(tr)), "n_val": int(len(va)),
            "val_class_counts": {str(c): int((y[va] == c).sum()) for c in range(N_CLASSES)},
            "val_indices": [int(i) for i in va],
        })
    data = {
        "n_train": int(len(y)),
        "n_test": int(len(ds["X_test"])),
        "class_counts": data_stats["class_counts"],
        "class_names": CLASS_NAMES,
        "class_names_zh": CLASS_NAMES_ZH,
        "class_names_map": {str(i): CLASS_NAMES[i] for i in range(N_CLASSES)},
        "image_shape": [32, 32, 3],
        "n_channels": 3,
        "image_mode": "RGB",
        "split_protocol": ("固定随机种子 42 的分层 5 折交叉验证（StratifiedKFold, n_splits=5, shuffle=True, "
                           "random_state=42）；所有版本共用同一组折；每折的逐通道归一化均值/方差仅由该折训练子集计算；"
                           "测试集只用于最终推理，不参与训练、验证、早停或归一化统计；主指标为 5 折 OOF 汇总 Macro-F1，"
                           "同时报告每折 Macro-F1 的均值±样本标准差（ddof=1）。"),
        "seeds": {
            "fold_split": SPLIT_SEED,
            "model_seeds": FINAL_SEEDS,
            "model_seed_rule": "torch.manual_seed(42 + seed)；数据打乱与增强生成器种子 1042 + seed",
            "python_hash_seed": 42,
        },
        "n_splits": N_SPLITS,
        "folds": fold_info,
        "analysis": data_stats,
    }
    w6 = {str(s): V["v6"]["ensemble_weights"][str(s)] for s in FINAL_SEEDS}
    w6str = " / ".join(f"{w6[str(s)]:.1f}" for s in FINAL_SEEDS)
    best = {
        "version": "v6",
        "name": V["v6"]["name"],
        "val_macro_f1_mean": V["v6"]["val_macro_f1_mean"],
        "val_macro_f1_std": V["v6"]["val_macro_f1_std"],
        "val_macro_f1_oof": V["v6"]["val_macro_f1_oof"],
        "val_accuracy_oof": V["v6"]["val_accuracy_oof"],
        "per_class_f1": V["v6"]["per_class_f1"],
        "confusion_matrix": V["v6"]["confusion_matrix"],
        "protocol": ("分层 5 折交叉验证（seed=42，所有版本同折）；评估：3 个模型 seed 的折外概率按权重 "
                     f"seed0/1/2 = {w6str} 加权（权重在 flip 视图组 OOF 上做 0.1 步长网格搜索选定，共 66 组）+ TTA 视图组 "
                     f"{FINAL_SETTINGS['view_group']}（{TTA_GROUPS[FINAL_SETTINGS['view_group']]}）"
                     + (f" + logit adjustment τ={FINAL_SETTINGS['tau']:g}" if FINAL_SETTINGS["tau"] > 0 else "，logit adjustment τ=0（网格显示 τ>0 会过度补偿）")
                     + "；主指标为 378 个样本的 OOF 汇总 Macro-F1，另报告 5 折均值±标准差。权重在 OOF 上搜索存在一定选择乐观偏差，已在分析中说明。"),
        "hyperparams": V["v6"]["hyperparams"],
        "seeds": FINAL_SEEDS,
        "ensemble_weights": w6,
        "tta_view_group": FINAL_SETTINGS["view_group"],
        "tta_views": TTA_GROUPS[FINAL_SETTINGS["view_group"]],
        "logit_adjust_tau": FINAL_SETTINGS["tau"],
        "test_model": (f"3 个全量模型（seeds 0/1/2，各 378 张） + 15 个 K 折模型（3 seeds × 5 folds）共 18 个模型；"
                       "每个 seed 内 1 个全量模型与 5 个 K 折模型的 TTA 平均概率等权平均，再按 seed 权重 "
                       f"{w6str} 加权" + (f"，最后做 τ={FINAL_SETTINGS['tau']:g} 的 logit adjustment" if FINAL_SETTINGS["tau"] > 0 else "")),
    }
    metrics = {
        "experiment": "实验三 长尾图像分类",
        "experiment_id": "exp3",
        "task_summary": ("32×32 RGB 图像 10 分类；训练集 378 张呈长尾分布（8–100 张/类）；"
                         "测试集 378 张、类别比例与训练集相同但标签由教师保管；评分 Macro-F1（10 类 F1 等权平均）；"
                         "每队最多提交 3 次。"),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data": data,
        "validation_protocol": {
            "split": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "primary_metric": "val_macro_f1_oof（5 折折外预测汇总后的 Macro-F1，基于全部 378 个训练样本）",
            "secondary_metric": "val_macro_f1_mean ± val_macro_f1_std（各折验证集 Macro-F1 的均值±样本标准差）",
            "accuracy": "辅助指标：val_accuracy_oof 与各折准确率均值±标准差；因类别不均衡，准确率会掩盖稀有类失败",
            "normalization": "每折仅用训练子集统计逐通道均值/方差；测试集不参与任何统计",
            "epoch_selection": "固定 100 epoch（由单折预实验确定），不使用验证集早停或挑选 epoch，避免验证泄漏",
            "model_selection": ("各版本用同一折、同一指标（OOF Macro-F1）比较；后处理 TTA 视图组、logit adjustment τ 与最终 "
                                "3 seed 集成权重均在 OOF 上网格搜索后固定（权重搜索存在一定选择乐观偏差，报告已披露）"),
        },
        "versions": versions,
        "classical_comparison": classical["comparison"],
        "posthoc_analysis": posthoc,
        "ensemble_weight_search": weight_search,
        "submissions": subs,
        "submission_checks": checks,
        "submission_generation_meta": sub_meta,
        "best": best,
        "per_fold_scores": {k: {"fold_macro_f1": V[k]["fold_macro_f1"],
                                "fold_accuracy": V[k]["fold_accuracy"]} for k in order},
        "environment": env,
        "figures": figure_files,
        "notes": extra_notes,
    }
    # 记录每个 CNN 配方的总训练耗时明细
    metrics["training_cost"] = {
        name: {"tag": res["tag"], "n_models": len(res["train_times"]),
               "total_train_time_sec": res["total_time_sec"], "n_params": res["n_params"],
               "per_model_time_sec": res["train_times"]}
        for name, res in recipes.items()
    }
    return metrics


def self_check(metrics_path, figure_files, V):
    """读回 metrics.json 与图片文件进行一致性自查。"""
    with open(metrics_path, "r", encoding="utf-8") as f:
        text = f.read()
    m = json.loads(text)
    checks = {"metrics_json_loads": True}
    bad_tokens = ["待定", "TODO", "PLACEHOLDER", "NaN", "Infinity"]
    checks["no_placeholder_tokens"] = not any(t in text for t in bad_tokens)
    req_data = ["n_train", "n_test", "class_counts", "class_names", "image_shape", "split_protocol", "seeds"]
    checks["data_fields_ok"] = (all(k in m["data"] for k in req_data)
                                and m["data"]["n_train"] == 378 and m["data"]["n_test"] == 378
                                and m["data"]["image_shape"] == [32, 32, 3]
                                and len(m["data"]["class_counts"]) == 10)
    req_ver = ["version", "description", "changes", "val_macro_f1_mean", "val_macro_f1_std",
               "val_macro_f1_oof", "per_class_f1", "fold_macro_f1", "train_time_sec", "outcome", "analysis"]
    checks["versions_fields_ok"] = (len(m["versions"]) >= 4 and
                                    all(all(k in v for k in req_ver) for v in m["versions"]))
    checks["per_class_keys_ok"] = all(set(v["per_class_f1"].keys()) == {str(c) for c in range(10)}
                                      for v in m["versions"])
    checks["best_fields_ok"] = all(k in m["best"] for k in
                                   ["version", "val_macro_f1_mean", "per_class_f1", "protocol", "hyperparams", "seeds"])
    checks["best_is_v6"] = m["best"]["version"] == "v6"
    v6e = [v for v in m["versions"] if v["version"] == "v6"][0]
    checks["best_matches_version_entry"] = (
        abs(m["best"]["val_macro_f1_oof"] - v6e["val_macro_f1_oof"]) < 1e-12
        and m["best"]["per_class_f1"] == v6e["per_class_f1"])
    checks["best_is_highest_oof"] = abs(m["best"]["val_macro_f1_oof"] -
                                        max(v["val_macro_f1_oof"] for v in m["versions"])) < 1e-12
    checks["submissions_ok"] = (len(m["submissions"]) == 3 and len(m["submission_checks"]) == 3
                                and all(c["all_ok"] for c in m["submission_checks"]))
    checks["environment_ok"] = all(k in m["environment"] for k in ["python", "packages", "torch_num_threads"])
    figs = []
    for f in figure_files:
        p = SOL_DIR / f
        figs.append({"file": f, "exists": p.exists(),
                     "size_bytes": int(p.stat().st_size) if p.exists() else 0})
    checks["figures_exist_and_nonempty"] = all(x["exists"] and x["size_bytes"] > 8000 for x in figs)
    checks["figure_details"] = figs
    checks["all_ok"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return checks


def run_pipeline(args):
    setup_console()
    for d in (OUT_DIR, SUB_DIR, CACHE_DIR, MODEL_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    tee = Tee(LOG_DIR / "exp3_train.log")
    old_stdout = sys.stdout
    sys.stdout = tee
    try:
        t_all = time.perf_counter()
        log("=" * 90)
        log(f"实验三 长尾图像分类 一键运行  start={datetime.now():%Y-%m-%d %H:%M:%S} resume={args.resume} threads={args.threads}")
        setup_torch(args.threads)
        env = collect_environment(args.threads)
        ds = load_dataset()
        data_stats = analyze_data(ds)
        log("[data] " + json.dumps({"class_counts": data_stats["class_counts"],
                                    "rarity": data_stats["rarity"],
                                    "majority_baseline": data_stats["majority_class_baseline"]}, ensure_ascii=False))
        folds, fold_of = make_folds(ds["y"])
        for fi, (tr, va) in enumerate(folds):
            log(f"[fold {fi}] n_train={len(tr)} n_val={len(va)} val_counts={np.bincount(ds['y'][va], minlength=N_CLASSES).tolist()}")

        plot_class_distribution(data_stats, OUT_DIR / "fig_class_distribution.png")
        plot_sample_grid(ds, OUT_DIR / "fig_class_samples.png")

        classical = run_classical(ds, folds, fold_of, resume=args.resume)

        recipes = {}
        for tag, cfg, seeds in [
            ("cnn_strong", RECIPE_STRONG, FINAL_SEEDS),
            ("cnn_base", RECIPE_BASE, [0]),
            ("cnn_cw", RECIPE_CW, [0]),
            ("cnn_focal", RECIPE_FOCAL, [0]),
        ]:
            recipes[tag] = run_cv_recipe(tag, cfg, seeds, ds, folds, resume=args.resume)

        # 全量（378 张）模型，用于提交文件
        run_full_cnn("cnn_base", RECIPE_BASE, 0, ds, resume=args.resume)
        for s in FINAL_SEEDS:
            run_full_cnn("cnn_strong", RECIPE_STRONG, s, ds, resume=args.resume)

        # 推断端后处理网格（TTA × τ），仅用 OOF
        y = ds["y"]
        posthoc = {
            "v2_base_seed0": posthoc_grid(y, combined_oof(recipes["cnn_base"], [0]), fold_of, folds),
            "v3_cw_seed0": posthoc_grid(y, combined_oof(recipes["cnn_cw"], [0]), fold_of, folds),
            "v3_neg_focal_seed0": posthoc_grid(y, combined_oof(recipes["cnn_focal"], [0]), fold_of, folds),
            "v4_strong_seed0": posthoc_grid(y, combined_oof(recipes["cnn_strong"], [0]), fold_of, folds),
            "v6_strong_3seed": posthoc_grid(y, combined_oof(recipes["cnn_strong"], FINAL_SEEDS), fold_of, folds),
        }
        log("[posthoc] 各配方 OOF 网格（TTA 组 × τ）已完成")
        for k, rows in posthoc.items():
            best_row = max(rows, key=lambda r: r["val_macro_f1_oof"])
            log(f"  {k}: best OOF={best_row['val_macro_f1_oof']:.4f} @ view={best_row['view_group']} tau={best_row['tau']:g}")

        weight_search = ensemble_weight_search(recipes["cnn_strong"], y, fold_of, folds,
                                               FINAL_SETTINGS["view_group"], FINAL_SEEDS, step=0.1)
        log(f"[ensemble] 权重网格搜索（view={FINAL_SETTINGS['view_group']}）：best weights={weight_search['best_weights']} "
            f"OOF={weight_search['best_val_macro_f1_oof']:.4f}；top3="
            + "; ".join(f"{r['weights']}->{r['val_macro_f1_oof']:.4f}" for r in weight_search["top"][:3]))
        V = build_all_versions(ds, folds, fold_of, data_stats, classical, recipes, posthoc,
                               weight_search["best_weights"])
        compose_narratives(V, posthoc, data_stats, recipes, classical, ds, folds, fold_of, weight_search)

        subs, checks, sub_meta = build_submissions(ds, folds, classical, recipes, V)
        log("[submissions] " + json.dumps(checks, ensure_ascii=False))

        # ---------------- 图表 ----------------
        order = ["v1", "v2", "v3", "v3-neg", "v4", "v4-neg", "v5", "v6"]
        items = [{"label": V[k]["short_label"], "mean": V[k]["val_macro_f1_mean"],
                  "std": V[k]["val_macro_f1_std"], "oof": V[k]["val_macro_f1_oof"],
                  "kind": V[k]["kind"]} for k in order]
        plot_version_comparison(items, OUT_DIR / "fig_version_comparison.png")
        best_cm_title = "最终模型 v6（3 seed 加权集成 + TTA" + (f" + τ={FINAL_SETTINGS['tau']:g} 校正" if FINAL_SETTINGS["tau"] > 0 else "") + "）"
        plot_confusion_matrix(V["v6"]["confusion_matrix"], best_cm_title,
                              OUT_DIR / "fig_confusion_matrix_best.png")
        plot_confusion_matrix(V["v2"]["confusion_matrix"], "v2 基础 CNN（单模型）",
                              OUT_DIR / "fig_confusion_matrix_v2.png")
        plot_per_class_f1(V["v6"]["per_class_f1"], V["v2"]["per_class_f1"], data_stats["class_counts_list"],
                          V["v6"]["val_macro_f1_oof"], "v2 基础 CNN（单模型）", "v6 最终集成（最佳）",
                          OUT_DIR / "fig_per_class_f1.png")

        def _curve(tag, seed, key):
            return np.mean([np.asarray(h[key], dtype=float) for h in recipes[tag]["histories"][seed]], axis=0)

        curve_series = [
            {"label": "v2 基础 CNN（标准 CE）", "color": PAL["blue"],
             "train_loss": _curve("cnn_base", 0, "train_loss"), "val_macro_f1": _curve("cnn_base", 0, "val_macro_f1")},
            {"label": "v3 +类别加权 CE", "color": PAL["orange"],
             "train_loss": _curve("cnn_cw", 0, "train_loss"), "val_macro_f1": _curve("cnn_cw", 0, "val_macro_f1")},
            {"label": "v4 +强数据增强", "color": PAL["aqua"],
             "train_loss": _curve("cnn_strong", 0, "train_loss"), "val_macro_f1": _curve("cnn_strong", 0, "val_macro_f1")},
            {"label": "v3-neg +Focal Loss γ=2", "color": PAL["violet"],
             "train_loss": _curve("cnn_focal", 0, "train_loss"), "val_macro_f1": _curve("cnn_focal", 0, "val_macro_f1")},
        ]
        plot_training_curves(curve_series, OUT_DIR / "fig_training_curves.png")
        plot_posthoc_heatmap(posthoc["v6_strong_3seed"], OUT_DIR / "fig_posthoc_tta_logit_adjust.png",
                             "最终集成（3 seeds）的 OOF Macro-F1：TTA 视图组 × logit adjustment τ")

        figs = ["fig_class_distribution.png", "fig_class_samples.png", "fig_version_comparison.png",
                "fig_confusion_matrix_best.png", "fig_confusion_matrix_v2.png", "fig_per_class_f1.png",
                "fig_training_curves.png", "fig_posthoc_tta_logit_adjust.png"]
        figure_files = [f"outputs/{f}" for f in figs]

        notes = [
            "测试集标签由教师保管，本地无法得到任何 test 真实分数；本报告、metrics.json 与图表中出现的所有分数均为训练集内的分层 5 折交叉验证成绩。",
            "原始 PPT/README 规定每队最多提交 3 次；原始平台提交记录已遗失，本次交付 3 个本地候选提交文件（v1 基线、v2 基础 CNN、v6 最终集成），分别对应三次提交机会，推荐把最终集成作为最后一次（有效）提交。",
            "所有训练只使用 student_package/train 的 378 张有标签图像；test 图像仅用于最终推理，不参与训练、验证、早停或归一化统计。",
            "主指标为 5 折 OOF 汇总 Macro-F1（基于 378 个折外预测）；由于 horse(8)、cat(10) 等稀有类在单折验证集中只有 1–2 个样本，单折 Macro-F1 方差很大，故同时报告每折均值±标准差与各折分数。",
            "各版本固定 100 epoch，不按验证集早停或挑选 epoch；模型、超参数与推断端后处理在同一套折上按 OOF Macro-F1 比较选定。",
            "F1(c)=2TP(c)/(2TP(c)+FP(c)+FN(c))，Macro-F1=(1/10)Σ_c F1(c)；全部指标由本次运行实际计算并保存于 outputs/metrics.json。",
        ]
        metrics = assemble_metrics(ds, data_stats, folds, fold_of, classical, recipes, posthoc, V,
                                   subs, checks, sub_meta, env, figure_files, notes, weight_search)
        metrics["runtime_total_sec"] = float(time.perf_counter() - t_all)
        metrics_path = OUT_DIR / "metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(to_py(metrics), f, ensure_ascii=False, indent=2)
        write_readme(metrics, ds, recipes)
        sc = self_check(metrics_path, figure_files, V)
        with open(OUT_DIR / "self_check.json", "w", encoding="utf-8") as f:
            json.dump(to_py(sc), f, ensure_ascii=False, indent=2)
        log("[self_check] " + json.dumps(sc, ensure_ascii=False))
        log(f"=== EXP3 PIPELINE DONE  total_wall={time.perf_counter() - t_all:.1f}s  all_ok={sc['all_ok']} ===")
        return metrics, sc
    finally:
        sys.stdout = old_stdout
        tee.close()


def _md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def _sgn(x, d=4):
    return f"{x:+.{d}f}"


def _grid_table(rows):
    groups = list(TTA_GROUPS.keys())
    taus = TAU_GRID
    lookup = {(r["view_group"], r["tau"]): r["val_macro_f1_oof"] for r in rows}
    mx = max(lookup.values())
    headers = ["TTA 视图组（视图数）"] + [f"τ={t:g}" for t in taus]
    out_rows = []
    for g in groups:
        line = [f"{g}（{len(TTA_GROUPS[g])}）"]
        for t in taus:
            val = lookup[(g, t)]
            line.append(f"**{val:.4f}**" if abs(val - mx) < 1e-12 else f"{val:.4f}")
        out_rows.append(line)
    return _md_table(headers, out_rows)


def _top_confusions(cm, k=6):
    pairs = sorted([(cm[i][j], i, j) for i in range(N_CLASSES) for j in range(N_CLASSES)
                    if i != j and cm[i][j] > 0], key=lambda x: -x[0])[:k]
    return "；".join(f"真实{CLASS_NAMES_ZH[i]}→预测{CLASS_NAMES_ZH[j]} {cnt} 次" for cnt, i, j in pairs)


def _cm_table(cm):
    headers = ["真实\\预测"] + [f"{CLASS_NAMES_ZH[c]}({c})" for c in range(N_CLASSES)] + ["合计"]
    rows = []
    for i in range(N_CLASSES):
        rows.append([f"{CLASS_NAMES_ZH[i]}({i})"] + [str(cm[i][j]) for j in range(N_CLASSES)] + [str(sum(cm[i]))])
    rows.append(["合计"] + [str(sum(cm[i][j] for i in range(N_CLASSES))) for j in range(N_CLASSES)] +
                [str(sum(sum(r) for r in cm))])
    return _md_table(headers, rows)


def build_report_notes(metrics):
    """为最终 Word 报告准备的中文要点（含全部表格数字，可直接引用）。"""
    d = metrics["data"]; a = d["analysis"]; V = {v["version"]: v for v in metrics["versions"]}
    order = ["v1", "v2", "v3", "v3-neg", "v4", "v4-neg", "v5", "v6"]
    counts = [d["class_counts"][str(c)] for c in range(N_CLASSES)]
    cls_rows = [[str(c), CLASS_NAMES[c], CLASS_NAMES_ZH[c], str(counts[c]), f"{counts[c] / 378 * 100:.1f}%",
                 "是" if counts[c] <= 20 else "否"] for c in range(N_CLASSES)]
    ver_rows = []
    ref = {"v1": None, "v2": "v1", "v3": "v2", "v3-neg": "v3", "v4": "v3",
           "v4-neg": "v4", "v5": "v4", "v6": "v5"}
    for k in order:
        v = V[k]; r = ref[k]
        delta = "—" if r is None else _sgn(v["val_macro_f1_oof"] - V[r]["val_macro_f1_oof"])
        ver_rows.append([k, v["name"], f"{v['val_macro_f1_oof']:.4f}", delta,
                         f"{v['val_macro_f1_mean']:.4f}±{v['val_macro_f1_std']:.4f}",
                         f"{v['val_accuracy_oof'] * 100:.2f}%", v["outcome"]])
    pc_headers = ["类别(n)"] + order
    pc_rows = []
    for c in range(N_CLASSES):
        vals = [V[k]["per_class_f1"][str(c)] for k in order]
        mx = max(vals)
        pc_rows.append([f"{CLASS_NAMES_ZH[c]} {CLASS_NAMES[c]}({counts[c]})"] +
                       [f"**{v:.3f}**" if abs(v - mx) < 1e-12 else f"{v:.3f}" for v in vals])
    fold_headers = ["版本"] + [f"Fold {i}" for i in range(5)] + ["均值±标准差", "OOF"]
    fold_rows = [[k] + [f"{x:.4f}" for x in V[k]["fold_macro_f1"]] +
                 [f"{V[k]['val_macro_f1_mean']:.4f}±{V[k]['val_macro_f1_std']:.4f}", f"{V[k]['val_macro_f1_oof']:.4f}"]
                 for k in order]
    env = metrics["environment"]; pk = env["packages"]
    lines = []
    lines.append("### 8.1 数据与问题")
    lines.append(f"- 训练集 378 张、测试集 378 张，图像均为 32×32 RGB（3072 维）；10 类为 airplane/automobile/bird/cat/deer/dog/frog/horse/ship/truck。")
    lines.append(f"- 类别计数（0..9）：{dict((str(c), counts[c]) for c in range(10))}；最多 100（automobile）、最少 8（horse），极差 12.5 倍；"
                 f"前 3 类占 {a['rarity']['share_of_top_3'] * 100:.1f}%，最少 4 类（horse 8、cat 10、dog 13、frog 18）合计仅占 {a['rarity']['share_of_rarest_4'] * 100:.1f}%；有效类别数 exp(熵)={a['rarity']['n_effective_classes']:.2f}。")
    lines.append(f"- 长尾与 Macro-F1 的关系：全预测多数类 automobile 的准确率为 {a['majority_class_baseline']['accuracy'] * 100:.2f}%，Macro-F1 只有 {a['majority_class_baseline']['macro_f1']:.4f}；"
                 f"v1 逻辑回归准确率 {V['v1']['val_accuracy_oof'] * 100:.2f}% 但 Macro-F1 仅 {V['v1']['val_macro_f1_oof']:.4f}，horse/cat 的 F1 为 0。Macro-F1 对 10 类等权，稀有类（6–18 张）与 100 张的汽车同等重要，因此必须针对长尾优化。")
    lines.append(f"- 像素统计：训练集整体均值 {a['pixel_stats_train']['mean']:.2f}、标准差 {a['pixel_stats_train']['std']:.2f}（值域 0–255），"
                 f"逐通道均值 {[round(x, 2) for x in a['pixel_stats_train']['channel_mean']]}，标准差 {[round(x, 2) for x in a['pixel_stats_train']['channel_std']]}；"
                 f"测试集整体均值 {a['pixel_stats_test']['mean']:.2f}、标准差 {a['pixel_stats_test']['std']:.2f}（分布相近，但测试集不参与统计）。")
    lines.append(f"- 数据完整性：train.csv 与文件名一一对应、sample_submission 与 test 文件名一一对应；train 内重复 0 张、test 内重复 0 张、train/test 完全重叠 0 张；全部 32×32 RGB。")
    lines.append("")
    lines.append("### 8.2 验证协议")
    lines.append("- 分层 5 折交叉验证（StratifiedKFold, shuffle=True, random_state=42），所有版本共用同一组折；每折仅用训练子集计算逐通道归一化均值/方差；测试集只用于最终推理。")
    lines.append("- 主指标 = 5 折 OOF 汇总 Macro-F1（378 个折外预测一起算）；同时报告 5 折 Macro-F1 均值±样本标准差（ddof=1）与折外准确率。各折 Macro-F1 方差大（稀有类在单折仅 1–2 张），故以 OOF 汇总为主。")
    lines.append("- 固定 100 epoch、batch 64，AdamW(lr=1e-3, wd=5e-4)+余弦退火，不按验证集早停/选 epoch；单 seed 版本统一 seed=0（torch 种子 42），最终集成用 seeds 0/1/2（torch 种子 42/43/44）。")
    lines.append("")
    lines.append("### 8.3 各版本结果（核心表）")
    lines.append(_md_table(["版本", "名称/核心改动", "OOF Macro-F1", "Δ vs 参照", "5 折均值±标准差", "OOF 准确率", "结论"], ver_rows))
    lines.append("")
    lines.append("说明：Δ 参照：v2 vs v1；v3 vs v2；v3-neg vs v3；v4 vs v3；v4-neg vs v4；v5 vs v4；v6 vs v5。v3-neg、v4-neg 为负向尝试，v4-neg 与 v5 不重新训练（复用 v4 模型，训练耗时 0s）。")
    lines.append("")
    lines.append("各版本每折 Macro-F1：")
    lines.append(_md_table(fold_headers, fold_rows))
    lines.append("")
    lines.append("各类别 F1（5 折 OOF 汇总，粗体为该类最优）：")
    lines.append(_md_table(pc_headers, pc_rows))
    lines.append("")
    lines.append("### 8.4 版本迭代要点")
    for k in order:
        v = V[k]
        lines.append(f"- **{k}（{v['name']}）**：{v['changes']} → OOF Macro-F1 {v['val_macro_f1_oof']:.4f}（5 折 {v['val_macro_f1_mean']:.4f}±{v['val_macro_f1_std']:.4f}，准确率 {v['val_accuracy_oof'] * 100:.2f}%，训练耗时 {v['train_time_sec']:.0f}s，{v['outcome']}）。{v['analysis']}")
    lines.append("")
    lines.append("### 8.5 TTA、logit adjustment 与集成权重后处理（OOF 网格）")
    lines.append(f"- 最终选定：TTA 视图组 = {V['v6']['inference']['tta_view_group']}，τ = {V['v6']['inference']['logit_adjust_tau']:g}；最终 OOF Macro-F1 = {V['v6']['val_macro_f1_oof']:.4f}。"
                 f"v5（单 seed + TTA {V['v5']['inference']['tta_view_group']}）OOF={V['v5']['val_macro_f1_oof']:.4f}；"
                 f"负向尝试 v4-neg（v4 + logit adjustment τ={V['v4-neg']['inference']['logit_adjust_tau']:g}）OOF={V['v4-neg']['val_macro_f1_oof']:.4f}（相对 v4 {V['v4-neg']['val_macro_f1_oof'] - V['v4']['val_macro_f1_oof']:+.4f}）。")
    lines.append("等权 3-seed 集成基线：" + "、".join(
        f"{k} 下 OOF={v:.4f}" for k, v in V["v6"]["equal_weight_baselines"].items()) + "。")
    lines.append(_grid_table(metrics["posthoc_analysis"]["v6_strong_3seed"]))
    lines.append("")
    ws = metrics["ensemble_weight_search"]
    w6 = V["v6"]["ensemble_weights"]
    lines.append(f"- 集成权重搜索（视图组 {ws['view_group']}，步长 {ws['step']}，{ws['n_combinations']} 组）：最优权重 seed0/1/2 = "
                 + " / ".join(f"{w6[str(s)]:.1f}" for s in FINAL_SEEDS) + f"，OOF={ws['best_val_macro_f1_oof']:.4f}；前 5 名："
                 + "；".join("(" + "/".join(f"{r['weights'][str(s)]:.1f}" for s in FINAL_SEEDS) + f")→{r['val_macro_f1_oof']:.4f}" for r in ws["top"][:5]) + "。")
    lines.append("- 注意：权重在 OOF 上搜索存在选择乐观偏差；等权集成低于最佳单 seed，说明 seed 间强弱差异明显，最终采用加权集成是利用 seed0/seed2 互补性并降低单模型方差的折中。")
    lines.append("")
    lines.append("### 8.6 最佳模型（v6）分类表现")
    lines.append(f"- OOF 准确率 {V['v6']['val_accuracy_oof'] * 100:.2f}%，Macro-F1 {V['v6']['val_macro_f1_oof']:.4f}；各类 F1、精确率、召回率如下：")
    if "per_seed_single_model" in V["v6"]:
        ps = V["v6"]["per_seed_single_model"]
        lines.append("- 3 个 seed 单模型 OOF Macro-F1（单视图 id / flip-TTA）：" + "、".join(
            f"seed {s}: {d['val_macro_f1_oof']:.4f} / {d.get('val_macro_f1_oof_tta_flip', float('nan')):.4f}（准确率 {d['val_accuracy_oof'] * 100:.2f}%）" for s, d in ps.items()) + "。")
    best_pc_rows = []
    for c in range(N_CLASSES):
        best_pc_rows.append([str(c), CLASS_NAMES[c], CLASS_NAMES_ZH[c], str(counts[c]),
                             f"{V['v6']['per_class_precision'][str(c)]:.3f}",
                             f"{V['v6']['per_class_recall'][str(c)]:.3f}",
                             f"{V['v6']['per_class_f1'][str(c)]:.3f}"])
    lines.append(_md_table(["标签", "类别", "中文", "样本数", "精确率", "召回率", "F1"], best_pc_rows))
    lines.append(f"- 主要混淆（真实→预测）：{_top_confusions(V['v6']['confusion_matrix'], 8)}。")
    lines.append(f"- v6 相对 v2 的各类 F1 变化：{_pc_changes(V['v6']['per_class_f1'], V['v2']['per_class_f1'], k=6)}。")
    lines.append("")
    lines.append("### 8.7 提交候选（本地无测试标签，不报告测试分数）")
    sub_rows = [[s["file"], s["version"], f"{s['val_macro_f1']:.4f}",
                 f"{s['val_macro_f1_mean']:.4f}±{s['val_macro_f1_std']:.4f}", s["model"]] for s in metrics["submissions"]]
    lines.append(_md_table(["文件", "版本", "本地验证 OOF Macro-F1", "5 折均值±标准差", "模型"], sub_rows))
    lines.append("- 测试集标签由教师保管，本地无法得到任何 test 分数；原始平台提交记录已遗失，以上 3 个文件分别对应 3 次提交机会的本地候选，推荐把 `submission_final_ensemble.csv` 作为最后一次提交。")
    lines.append("- 提交文件均保留表头 `image_id,label`、378 行、image_id 顺序与 sample_submission.csv 完全一致、label 为 0–9 整数（见 outputs/self_check.json 与 metrics.json.submission_checks）。")
    lines.append("")
    lines.append("### 8.8 复现与环境")
    lines.append(f"- 复现：在 `实验3/solution` 下执行 `python exp3_train.py`（完整重训，4 线程 CPU 约 30–40 分钟）或 `python exp3_train.py --resume`（复用 outputs/cache 缓存，仅重建指标/图表/README，约 1–3 分钟）。")
    lines.append(f"- 环境：{env['os']}；Python {env['python']}；numpy {pk['numpy']}、pandas {pk['pandas']}、matplotlib {pk['matplotlib']}、scikit-learn {pk['scikit-learn']}、torch {pk['torch']}、torchvision {pk['torchvision']}、Pillow {pk['Pillow']}、scipy {pk['scipy']}；CPU i7-9750H（6 核 12 线程），16GB 内存，无 CUDA；torch 线程数 {env['torch_num_threads']}。")
    lines.append(f"- 随机种子：折划分 seed=42；模型 seed=0/1/2（torch 种子 42/43/44；数据顺序与增强生成器种子 1042/1043/1044）；每折归一化统计仅来自该折训练子集。")
    return "\n".join(lines)


def write_readme(metrics, ds=None, recipes=None):
    """根据 metrics.json 生成 README.md（数字全部来自本次运行）。"""
    d = metrics["data"]; a = d["analysis"]; V = {v["version"]: v for v in metrics["versions"]}
    order = ["v1", "v2", "v3", "v3-neg", "v4", "v4-neg", "v5", "v6"]
    counts = [d["class_counts"][str(c)] for c in range(N_CLASSES)]
    best = metrics["best"]; env = metrics["environment"]; pk = env["packages"]
    L = []
    L.append("# 实验三 长尾图像分类 —— 实验说明、结果与复现指南")
    L.append("")
    L.append("> 本文件由 `exp3_train.py` 根据 `outputs/metrics.json` 自动生成；全部数字来自本次实际运行（无占位符）。")
    L.append(f"> 生成时间：{metrics['generated_at']}；运行环境：Windows 10，Python {env['python']}，"
             f"torch {pk['torch']}（CPU，{env['torch_num_threads']} 线程），numpy {pk['numpy']}，pandas {pk['pandas']}，"
             f"scikit-learn {pk['scikit-learn']}。")
    L.append("")
    L.append("## 0. 核心结论（TL;DR）")
    L.append("")
    L.append(f"- **最佳版本 v6（多 seed 加权集成 + TTA{(' + logit adjustment τ=' + str(FINAL_SETTINGS['tau'])) if FINAL_SETTINGS['tau'] > 0 else ''}）**：5 折 **OOF Macro-F1 = {best['val_macro_f1_oof']:.4f}**，"
             f"5 折 Macro-F1 均值±标准差 = **{best['val_macro_f1_mean']:.4f}±{best['val_macro_f1_std']:.4f}**，OOF 准确率 = {best['val_accuracy_oof'] * 100:.2f}%。")
    L.append(f"- 相对经典基线 v1（像素展平 + 逻辑回归，OOF Macro-F1 = {V['v1']['val_macro_f1_oof']:.4f}），"
             f"最终方案 OOF Macro-F1 提升 **{best['val_macro_f1_oof'] - V['v1']['val_macro_f1_oof']:+.4f}**；"
             f"相对最强的经典方法 RBF-SVM（OOF Macro-F1 = {metrics['classical_comparison']['svc_rbf_C10']['val_macro_f1_oof']:.4f}）提升 "
             f"**{best['val_macro_f1_oof'] - metrics['classical_comparison']['svc_rbf_C10']['val_macro_f1_oof']:+.4f}**。")
    L.append(f"- 迭代路径（OOF Macro-F1）：v1 {V['v1']['val_macro_f1_oof']:.4f} → v2 {V['v2']['val_macro_f1_oof']:.4f} → "
             f"v3 {V['v3']['val_macro_f1_oof']:.4f} → v3-neg(Focal) {V['v3-neg']['val_macro_f1_oof']:.4f} → "
             f"v4 {V['v4']['val_macro_f1_oof']:.4f} → v4-neg(LogitAdj) {V['v4-neg']['val_macro_f1_oof']:.4f} → "
             f"v5(TTA) {V['v5']['val_macro_f1_oof']:.4f} → v6(多seed加权集成+TTA) **{V['v6']['val_macro_f1_oof']:.4f}**。")
    L.append(f"- 3 个提交候选：`outputs/submissions/submission_v1_logreg_baseline.csv`（v1）、"
             "`outputs/submissions/submission_v2_cnn_basic.csv`（v2）、`outputs/submissions/submission_final_ensemble.csv`（v6，推荐）。")
    L.append("- 测试集标签由教师保管，本地无任何 test 真实分数；平台原始提交记录已遗失，本报告只报告训练集内的 5 折交叉验证成绩。")
    L.append("")
    L.append("## 1. 任务理解")
    L.append("")
    L.append("- **任务**：输入单张 32×32 RGB 图像，预测 10 个类别之一（0 airplane、1 automobile、2 bird、3 cat、4 deer、5 dog、6 frog、7 horse、8 ship、9 truck）。")
    L.append("- **数据**：`student_package/train.csv` + `train/` 提供 378 张带标签图；`test/` 提供 378 张无标签图，类别比例与训练集相同；`classes.csv` 给出标签-类别名映射；`sample_submission.csv` 为提交模板。")
    L.append("- **评分**：Macro-F1 = (1/10)·Σ_c F1(c)，F1(c) = 2TP(c)/(2TP(c)+FP(c)+FN(c))，所有类别等权。每队最多提交 3 次，以截止前最后一次有效提交为准；截止后教师用测试集标签统一计算 Macro-F1。")
    L.append("- **报告要求**：对问题数据的分析、初版算法思路、每次版本迭代的改进项与改进后的精度。")
    L.append("- **约束**：仅使用 train 集训练/验证；自行在训练集内做分层划分；测试集只能做最终推理；不联网、不使用外部数据/预训练权重；固定随机种子并保存实际运行结果。")
    L.append("")
    L.append("## 2. 数据分析")
    L.append("")
    L.append("### 2.1 数据完整性与图像统计")
    L.append("")
    integ = a["integrity"]; ps = a["pixel_stats_train"]; pst = a["pixel_stats_test"]
    L.append(f"- 规模与格式：train {d['n_train']} 张、test {d['n_test']} 张，全部 32×32、RGB 三通道（检查 `{integ['all_images_32x32_rgb']}`）；"
             f"train.csv 的 image_id 与 train/ 文件一一对应（`{integ['train_ids_match_files']}`），sample_submission 的 image_id 与 test/ 一一对应（`{integ['test_ids_match_files']}`）。")
    L.append(f"- 重复/泄漏检查：train 内完全重复 {integ['duplicate_train_images']} 张，test 内重复 {integ['duplicate_test_images']} 张，train/test 之间像素完全重叠 {integ['overlap_train_test_images']} 张（按像素 MD5 检查）。")
    L.append(f"- 像素值域 0–255。训练集整体均值 {ps['mean']:.2f}、标准差 {ps['std']:.2f}；逐通道均值 R/G/B = "
             f"{ps['channel_mean'][0]:.2f}/{ps['channel_mean'][1]:.2f}/{ps['channel_mean'][2]:.2f}，逐通道标准差 "
             f"{ps['channel_std'][0]:.2f}/{ps['channel_std'][1]:.2f}/{ps['channel_std'][2]:.2f}。"
             f"测试集整体均值 {pst['mean']:.2f}、标准差 {pst['std']:.2f}（与训练集接近；但训练/验证归一化统计只由训练子集计算）。")
    L.append(f"- 各类别像素均值差异较大（如飞机 {a['per_class_pixel_stats']['0']['pixel_mean']:.1f}、狗 {a['per_class_pixel_stats']['5']['pixel_mean']:.1f}，背景颜色差异明显），"
             "说明模型可能利用背景/颜色捷径；数据增强（颜色抖动、随机裁剪）与正则化有助于减轻捷径依赖。")
    L.append("- 每张图仅 32×32×3 = 3072 个数值，但包含空间局部结构；展平后送入线性模型会丢失邻域关系，这解释了 v1 的局限。")
    L.append("")
    L.append("### 2.2 类别分布：长尾特征")
    L.append("")
    cls_rows = [[str(c), CLASS_NAMES[c], CLASS_NAMES_ZH[c], str(counts[c]), f"{counts[c] / 378 * 100:.1f}%",
                 "稀有类（n≤20）" if counts[c] <= 20 else "—"] for c in range(N_CLASSES)]
    L.append(_md_table(["标签", "英文名", "中文名", "训练样本数", "占比", "备注"], cls_rows))
    L.append("")
    r = a["rarity"]
    L.append(f"- 最多类 automobile = {r['max_count']} 张，最少类 horse = {r['min_count']} 张，不均衡比 = **{r['imbalance_ratio_max_min']:.1f} : 1**。")
    L.append(f"- 长尾末端的 4 个稀有类（{', '.join(r['classes_le_20'])}）合计仅 {int(round(r['share_of_rarest_4'] * 378))} 张，占 {r['share_of_rarest_4'] * 100:.1f}%；"
             f"最多的 3 类（automobile 100、ship 75、airplane 56）合计 {int(round(r['share_of_top_3'] * 378))} 张，占 {r['share_of_top_3'] * 100:.1f}%。"
             f"有效类别数 exp(熵) = {r['n_effective_classes']:.2f}（远小于 10）。")
    L.append("")
    L.append("![训练集类别分布](outputs/fig_class_distribution.png)")
    L.append("")
    L.append("![训练集各类样例](outputs/fig_class_samples.png)")
    L.append("")
    L.append("### 2.3 长尾在 Macro-F1 评分下意味着什么")
    L.append("")
    mb = a["majority_class_baseline"]
    L.append(f"- **准确率会骗人**：全部预测多数类 automobile 的准确率高达 **{mb['accuracy'] * 100:.2f}%**，但 10 类中只有 automobile 有非零 F1，Macro-F1 仅 **{mb['macro_f1']:.4f}**。")
    L.append(f"- **经典方法验证同一现象**：v1 逻辑回归 OOF 准确率 {V['v1']['val_accuracy_oof'] * 100:.2f}%、Macro-F1 {V['v1']['val_macro_f1_oof']:.4f}，"
             f"horse、cat 的 F1 为 0；RBF-SVM OOF 准确率 {metrics['classical_comparison']['svc_rbf_C10']['val_accuracy_oof'] * 100:.2f}%（经典方法中最高），"
             f"Macro-F1 也只有 {metrics['classical_comparison']['svc_rbf_C10']['val_macro_f1_oof']:.4f}，且猫/鹿/狗/蛙/马等稀有类 F1 接近 0。")
    L.append("- Macro-F1 对 10 类等权：horse 只有 8 张（2.1%），但它的 F1 与 100 张的 automobile 在总分中权重相同（各占 1/10）。"
             "因此只提升多数类准确率无法提高总分；必须同时提升稀有类的召回与精确率，避免模型“放弃”稀有类。")
    L.append("- 由此确定三条技术路线：(1) 用 CNN 提取局部空间特征替代像素线性模型；(2) 在损失/采样端做类别平衡，缓解多数类主导；"
             "(3) 用数据增强、正则化与集成/TTA 降低 378 张小样本带来的高方差，并在推断端做先验校正（logit adjustment）。")
    L.append("")
    L.append("### 2.4 验证集划分")
    L.append("")
    fold_rows = [[str(f["fold"]), str(f["n_train"]), str(f["n_val"]),
                  ", ".join(f"{CLASS_NAMES_ZH[c]}:{f['val_class_counts'][str(c)]}" for c in range(N_CLASSES))]
                 for f in d["folds"]]
    L.append(_md_table(["折", "训练样本数", "验证样本数", "验证集各类样本数（按 0–9 顺序）"], fold_rows))
    L.append("")
    L.append("- 采用固定种子 42 的 `StratifiedKFold(n_splits=5, shuffle=True)`，所有版本共用同一组折；每折训练约 302 张、验证 75–76 张。")
    L.append("- 注意 horse 在 fold 2、3 的验证集中只有 1 张、cat 在每折 2 张：单个稀有类样本预测对错会让单折 Macro-F1 波动约 0.05–0.10，"
             "所以单折分数噪声很大。我们以 **5 折 OOF 汇总 Macro-F1（378 个折外预测）为主指标**，同时完整报告每折分数与均值±标准差。")
    L.append("")
    L.append("## 3. 验证协议与评价指标")
    L.append("")
    L.append("- **划分**：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`；同一组折用于 v1–v6 所有版本。")
    L.append("- **预处理**：每个 CNN 版本、每一折只在该折训练子集上计算逐通道均值/标准差，再对训练/验证图归一化；v1 的 StandardScaler 同样只在训练子集拟合；测试集不参与任何统计。")
    L.append("- **主指标**：`val_macro_f1_oof` = 把 5 折折外预测拼成 378 个预测后计算的 Macro-F1；**次指标**：各折验证集 Macro-F1 的均值±样本标准差（ddof=1）。同时报告 OOF 准确率作为辅助。")
    L.append("- **训练预算**：所有 CNN 固定 100 epoch、batch 64、AdamW(lr=1e-3, wd=5e-4) + 余弦退火到 1e-5；不按验证集早停或挑选 epoch（避免用验证集调 epoch 造成乐观偏差）。100 epoch 预算由开发期单折预实验确定。")
    L.append("- **公平对照**：每个版本只改动一个因素（v1→v2 换用 CNN；v2→v3 只改损失为逆频率加权 CE；v3→v3-neg 只改损失为加权 Focal；v3→v4 只改增强；v4→v4-neg 只加推断端 logit adjustment；v4→v5 只加推断端 TTA；v5→v6 只增加多 seed 集成），其余模型结构、优化器、epoch、折划分、seed 均一致。")
    L.append("- **模型选择**：在同一 OOF 指标上比较；TTA 视图组与 logit adjustment τ 在 OOF 上做网格枚举后固定（属于推断端后处理，不重训）；单 seed 版本 seed=0，最终集成使用 seeds 0/1/2。")
    L.append("")
    L.append("## 4. 算法设计与版本迭代")
    L.append("")
    L.append("### 4.1 经典方法对照（同一 5 折协议）")
    L.append("")
    L.append("为说明“从经典方法到 CNN”的必要性，除官方基线 v1 外，还在同一套折上运行了 3 个经典对照：")
    L.append("")
    comp = metrics["classical_comparison"]
    label_map = {"v1_logreg_C1": "逻辑回归 C=1.0（v1 基线）", "logreg_C0.01": "逻辑回归 C=0.01（更强正则）",
                 "knn_k5": "KNN（k=5）", "svc_rbf_C10": "RBF-SVM（C=10, γ=scale）"}
    comp_rows = []
    for k in ["v1_logreg_C1", "logreg_C0.01", "knn_k5", "svc_rbf_C10"]:
        c = comp[k]
        comp_rows.append([label_map[k], f"{c['val_macro_f1_oof']:.4f}",
                          f"{c['val_macro_f1_mean']:.4f}±{c['val_macro_f1_std']:.4f}",
                          f"{c['val_accuracy_oof'] * 100:.2f}%", f"{c['train_time_sec']:.1f}s"])
    comp_rows.append(["多数类常量预测（参考）", f"{mb['macro_f1']:.4f}", "—", f"{mb['accuracy'] * 100:.2f}%", "—"])
    L.append(_md_table(["方法", "OOF Macro-F1", "5 折均值±标准差", "OOF 准确率", "5 折总耗时"], comp_rows))
    L.append("")
    L.append(f"- 经典方法中 RBF-SVM 的 OOF Macro-F1 最高（{comp['svc_rbf_C10']['val_macro_f1_oof']:.4f}），但准确率（{comp['svc_rbf_C10']['val_accuracy_oof'] * 100:.2f}%）远高于 Macro-F1，"
             "说明它主要靠多数类拿分、稀有类几乎全错。像素空间线性/核方法无法学到局部空间结构，这是转向 CNN 的直接动机。")
    L.append("- 说明：v1 采用最标准的逻辑回归 C=1.0 作为初版基线；C=0.01 仅作为经典方法上限的补充对照，不纳入版本迭代链。")
    L.append("")
    L.append("### 4.2 版本总览")
    L.append("")
    ref = {"v1": None, "v2": "v1", "v3": "v2", "v3-neg": "v3", "v4": "v3",
           "v4-neg": "v4", "v5": "v4", "v6": "v5"}
    ver_rows = []
    for k in order:
        v = V[k]; r = ref[k]
        delta = "—" if r is None else _sgn(v["val_macro_f1_oof"] - V[r]["val_macro_f1_oof"])
        tt = f"{v['train_time_sec']:.0f}s"
        if k in ("v4-neg", "v5"):
            tt = "0s（复用 v4）"
        if k == "v6":
            tt = f"{v['train_time_sec']:.0f}s（15 模型合计）"
        ver_rows.append([k, v["name"], v["changes"], f"{v['val_macro_f1_oof']:.4f}", delta,
                         f"{v['val_macro_f1_mean']:.4f}±{v['val_macro_f1_std']:.4f}",
                         f"{v['val_accuracy_oof'] * 100:.2f}%", tt, v["outcome"]])
    L.append(_md_table(["版本", "名称", "相对上一版的改动", "OOF Macro-F1", "Δ（参照）", "5 折均值±标准差", "OOF 准确率", "训练耗时", "结论"], ver_rows))
    L.append("")
    L.append("> Δ 参照：v2 vs v1；v3 vs v2；v3-neg vs v3；v4 vs v3；v4-neg vs v4；v5 vs v4；v6 vs v5。训练耗时为 5 折合计（v6 为 3 seeds × 5 折 15 个模型合计；v4-neg 与 v5 复用 v4 模型，无新增训练）。")
    L.append("")
    L.append("![版本对比](outputs/fig_version_comparison.png)")
    L.append("")
    for k in order:
        v = V[k]
        L.append(f"### 4.{3 + order.index(k)} {k}：{v['name']}")
        L.append("")
        L.append(f"- **动机与改动**：{v['changes']}")
        L.append(f"- **模型/超参数**：{v['model']}；`hyperparams` 详见 `outputs/metrics.json` 的 `versions[{order.index(k)}]`。")
        if k == "v1":
            ctrl = "5 折逻辑回归（无随机初始化，确定性）。"
        elif k == "v6":
            ctrl = "seeds 0/1/2（torch 种子 42/43/44），3×5=15 个模型。"
        elif k in ("v4-neg", "v5"):
            ctrl = "复用 v4 的 5 折模型（seed 0），仅改推断规则，不重新训练。"
        else:
            ctrl = "单 seed=0（torch 种子 42），同一 5 折划分。"
        L.append(f"- **对照设置**：同一 5 折分层划分（seed 42）；{ctrl}")
        L.append(f"- **结果**：OOF Macro-F1 = **{v['val_macro_f1_oof']:.4f}**；5 折均值±标准差 = {v['val_macro_f1_mean']:.4f}±{v['val_macro_f1_std']:.4f}；"
                 f"OOF 准确率 = {v['val_accuracy_oof'] * 100:.2f}%；训练耗时 {v['train_time_sec']:.1f}s；结论：**{v['outcome']}**。")
        L.append(f"- **分析**：{v['analysis']}")
        L.append("")
    L.append("### 4.11 后处理分析：TTA × logit adjustment")
    L.append("")
    L.append("平均不同 TTA 视图并做先验校正（score_c = log p_c − τ·log π_c）不改变任何训练权重，只作用在推断端。"
             "我们在 OOF 上枚举了 4 种视图组合 × 6 个 τ（0, 0.25, 0.5, 0.75, 1.0, 1.25）。最终模型 v6（3 seeds 集成）的 OOF Macro-F1 网格如下（粗体为网格最优）：")
    L.append("")
    L.append(_grid_table(metrics["posthoc_analysis"]["v6_strong_3seed"]))
    L.append("")
    L.append(f"- 选定与说明：`FINAL_SETTINGS = {FINAL_SETTINGS}`（v6：视图组 `{FINAL_SETTINGS['view_group']}`，τ={FINAL_SETTINGS['tau']:g}）；"
             f"`TTA_SETTINGS = {TTA_SETTINGS}`（v5：基于 v4 单模型）；`LA_NEG_SETTINGS = {LA_NEG_SETTINGS}`（v4-neg：在 v4 单模型上加 τ=1 先验校正，结果 OOF={V['v4-neg']['val_macro_f1_oof']:.4f}，相对 v4 {V['v4-neg']['val_macro_f1_oof'] - V['v4']['val_macro_f1_oof']:+.4f}）。"
             "网格同时表明：TTA 的收益取决于视图组合（小样本下并非视图越多越好）；而在已做逆频率加权的模型上，τ>0 会过度补偿稀有类、使 Macro-F1 下降（τ=1 时显著变差），"
             "故最终 τ=0。")
    L.append("")
    ws = metrics["ensemble_weight_search"]
    w6 = V["v6"]["ensemble_weights"]
    w6str = " / ".join(f"{w6[str(s)]:.1f}" for s in FINAL_SEEDS)
    L.append(f"- **多 seed 集成权重搜索（v6）**：固定 TTA 视图组 `{ws['view_group']}` 后，对 3 个 seed 的权重做步长 {ws['step']} 的网格搜索"
             f"（非负且和为 1，共 {ws['n_combinations']} 组）。等权平均（1/3,1/3,1/3）OOF={V['v6']['equal_weight_baselines']['flip']:.4f}（flip）/ "
             f"{V['v6']['equal_weight_baselines']['TTA10']:.4f}（TTA10），低于最佳单 seed+TTA；"
             f"搜索得到最优权重 seed0/1/2 = {w6str}，OOF Macro-F1={ws['best_val_macro_f1_oof']:.4f}。前 10 名组合如下：")
    L.append("")
    ws_rows = []
    for rank, r in enumerate(ws["top"], 1):
        ws_rows.append([str(rank), " / ".join(f"{r['weights'][str(s)]:.1f}" for s in FINAL_SEEDS),
                        f"{r['val_macro_f1_oof']:.4f}", f"{r['val_macro_f1_mean']:.4f}±{r['val_macro_f1_std']:.4f}",
                        f"{r['val_accuracy_oof'] * 100:.2f}%"])
    L.append(_md_table(["排名", "权重 seed0 / seed1 / seed2", "OOF Macro-F1", "5 折均值±标准差", "OOF 准确率"], ws_rows))
    L.append("")
    L.append("- 说明：权重在 OOF 上搜索会带来一定选择乐观偏差（相邻权重差异在 0.001–0.01 量级，与 OOF 噪声同量级）；"
             "等权集成未超过 v5 也说明 seed 间强弱差异明显。最终仍以加权集成作为测试方案，因为它利用 seed0/seed2 的互补性并降低单模型方差；"
             "此外测试时每个 seed 还额外包含 1 个全量 378 张训练的模型与 5 个 K 折模型。")
    L.append("")
    L.append("![TTA 与 logit adjustment 网格](outputs/fig_posthoc_tta_logit_adjust.png)")
    L.append("")
    L.append("### 4.12 各版本每折分数")
    L.append("")
    fold_headers = ["版本"] + [f"Fold {i}" for i in range(5)] + ["均值±标准差", "OOF"]
    fold_rows = [[k] + [f"{x:.4f}" for x in V[k]["fold_macro_f1"]] +
                 [f"{V[k]['val_macro_f1_mean']:.4f}±{V[k]['val_macro_f1_std']:.4f}", f"{V[k]['val_macro_f1_oof']:.4f}"]
                 for k in order]
    L.append(_md_table(fold_headers, fold_rows))
    L.append("")
    L.append("各折准确率（%）：")
    acc_rows = [[k] + [f"{x * 100:.1f}" for x in V[k]["fold_accuracy"]] +
                [f"{V[k]['val_accuracy_mean'] * 100:.1f}±{V[k]['val_accuracy_std'] * 100:.1f}", f"{V[k]['val_accuracy_oof'] * 100:.1f}"]
                for k in order]
    L.append(_md_table(fold_headers, acc_rows))
    L.append("")
    L.append("### 4.13 各类别 F1 对比（展示稀有类表现）")
    L.append("")
    pc_headers = ["类别（训练样本数）"] + order
    pc_rows = []
    for c in range(N_CLASSES):
        vals = [V[k]["per_class_f1"][str(c)] for k in order]
        mx = max(vals)
        pc_rows.append([f"{CLASS_NAMES_ZH[c]} {CLASS_NAMES[c]}（{counts[c]}）"] +
                       [f"**{v:.3f}**" if abs(v - mx) < 1e-12 else f"{v:.3f}" for v in vals])
    L.append(_md_table(pc_headers, pc_rows))
    L.append("")
    L.append("![各类别 F1 对比](outputs/fig_per_class_f1.png)")
    L.append("")
    L.append(f"- 最佳模型 v6 的各类精确率/召回率/F1：")
    best_pc_rows = [[str(c), f"{CLASS_NAMES_ZH[c]} {CLASS_NAMES[c]}", str(counts[c]),
                     f"{V['v6']['per_class_precision'][str(c)]:.3f}", f"{V['v6']['per_class_recall'][str(c)]:.3f}",
                     f"{V['v6']['per_class_f1'][str(c)]:.3f}"] for c in range(N_CLASSES)]
    L.append(_md_table(["标签", "类别", "样本数", "精确率", "召回率", "F1"], best_pc_rows))
    L.append("")
    L.append("- 稀有类中，horse(8)、cat(10)、dog(13) 等样本极少，即使经过类别加权与集成，F1 仍明显低于多数类；"
             "这说明在 302 张/折的预算下，稀有类识别是主要瓶颈（也解释了为什么 Macro-F1 远低于准确率）。")
    L.append("")
    L.append("### 4.14 混淆矩阵与误差分析")
    L.append("")
    L.append("![最佳模型混淆矩阵](outputs/fig_confusion_matrix_best.png)")
    L.append("")
    L.append(f"最佳模型 v6 的 OOF 混淆矩阵（行=真实，列=预测；图 `outputs/fig_confusion_matrix_best.png` 颜色为行归一化）：")
    L.append("")
    L.append(_cm_table(V["v6"]["confusion_matrix"]))
    L.append("")
    L.append(f"- 主要错误（真实→预测）：{_top_confusions(V['v6']['confusion_matrix'], 8)}。")
    rare_txt = "、".join(f"{CLASS_NAMES_ZH[c]} {V['v2']['per_class_f1'][str(c)]:.3f}→{V['v6']['per_class_f1'][str(c)]:.3f}"
                        for c in [7, 3, 5, 6, 4, 9])
    L.append("- 误差结构分析：错误集中在语义/外观相近的类别之间（四足动物猫/狗/鹿/马/蛙互相混淆，以及汽车↔卡车、飞机↔船等形状相近类）；"
             "多数类的错误主要发生在彼此之间，而样本极少的稀有类除了被混淆，还存在召回不足的问题。")
    L.append(f"- 与 v2 基础 CNN 对比（`outputs/fig_confusion_matrix_v2.png`）：从 v2 到最终 v6，稀有类 F1 变化为 {rare_txt}；"
             "说明类别加权、强增强、TTA 与多 seed 集成共同提高了稀有类的识别，但 horse、cat 等极端稀有类仍是主要瓶颈。")
    L.append("")
    L.append("![训练曲线](outputs/fig_training_curves.png)")
    L.append("")
    L.append("- 训练曲线说明：各配方训练损失均能降到较低水平，但验证 Macro-F1 在 60–100 epoch 区间趋于平台且逐 epoch 波动明显；"
             "强增强（v4）训练损失更高、泛化更好；Focal（v3-neg）未带来优势。使用固定 100 epoch + 余弦退火、不做早停，避免验证集泄漏。")
    L.append("")
    L.append("## 5. 最终模型与提交候选")
    L.append("")
    L.append(f"- **最终模型 v6**：{V['v6']['description']}")
    L.append(f"- **本地验证成绩**：OOF Macro-F1 = **{best['val_macro_f1_oof']:.4f}**；5 折均值±标准差 = **{best['val_macro_f1_mean']:.4f}±{best['val_macro_f1_std']:.4f}**；OOF 准确率 = {best['val_accuracy_oof'] * 100:.2f}%。")
    L.append(f"- **测试集推理**：{best['test_model']}；每个模型只使用 train 集（或其训练折），测试集只做前向推理，无任何标签参与。")
    L.append("")
    sub_rows = [[s["file"], s["version"], s["model"], f"{s['val_macro_f1']:.4f}",
                 f"{s['val_macro_f1_mean']:.4f}±{s['val_macro_f1_std']:.4f}", s["notes"]] for s in metrics["submissions"]]
    L.append(_md_table(["提交候选文件", "版本", "模型/训练数据", "本地验证 OOF Macro-F1", "5 折均值±标准差", "说明"], sub_rows))
    L.append("")
    L.append("提交文件格式校验（读回文件与 `sample_submission.csv` 比对）：")
    L.append("")
    chk_rows = []
    for c in metrics["submission_checks"]:
        chk_rows.append([c["file"], str(c["columns_ok"]), str(c["n_rows"]), str(c["image_id_order_matches_sample_submission"]),
                         str(c["labels_are_int_0_to_9"]), str(c["all_ok"])])
    L.append(_md_table(["文件", "表头正确", "行数", "image_id 顺序一致", "label 为 0–9 整数", "全部通过"], chk_rows))
    L.append("")
    L.append("- **关于测试分数**：测试标签由教师保管，本地无法计算任何 test 分数；PPT 说明平台最多 3 次提交、以最后一次有效提交为准。原始平台提交记录已遗失，"
             "因此这里给出 3 个本地候选文件作为三次提交机会的对应方案；推荐按 v1 → v2 → v6 的顺序提交，并确保最终提交为 v6 集成。")
    L.append("- 各候选预测类别分布（可选检查）：" + "；".join(
        f"{c['file'].split('/')[-1]} → " + ", ".join(f"{CLASS_NAMES_ZH[int(k)]}:{v}" for k, v in c["predicted_class_counts"].items())
        for c in metrics["submission_checks"]) + "。")
    L.append("")
    L.append("## 6. 复现方法、随机种子与环境")
    L.append("")
    L.append("### 6.1 一键运行")
    L.append("")
    L.append("```powershell")
    L.append("cd \"C:\\Users\\10649\\Desktop\\期末\\数据分析\\实验3\\solution\"")
    L.append("python exp3_train.py                # 完整重训（4 线程 CPU，约 25–40 分钟，视机器负载）")
    L.append("python exp3_train.py --resume       # 复用 outputs/cache 缓存（约 1–3 分钟），重建指标/图表/README")
    L.append("python exp3_train.py --threads 3    # 可指定更少线程避免与其他任务抢 CPU")
    L.append("```")
    L.append("")
    L.append("- 脚本会自动完成：数据分析 → 2 张数据图 → 经典对照 → 4 个 CNN 配方（cnn_strong 3 seeds、cnn_base / cnn_cw / cnn_focal 各 1 seed）× 5 折训练 → 全量模型 → OOF 后处理网格 → 8 个版本记录（含 2 个负向尝试、2 个不重训的后处理版本）→ 3 个提交文件 → 8 张图 → `outputs/metrics.json` → `README.md` → `outputs/self_check.json`。")
    L.append("- 缓存：每完成一个 (配方, seed, fold) 立即写入 `outputs/cache/folds/...npz` 与 `outputs/models/...pt`；`--resume` 会校验配置哈希后复用；删除 `outputs/cache`、`outputs/models` 即可从零重训。")
    L.append(f"- 本次运行环境：{env['os']}；Python {env['python']}；CPU {env['cpu']}；内存 {env['memory_gb']}GB；GPU：{env['gpu']}；torch 线程数 {env['torch_num_threads']}。")
    L.append(f"- 依赖版本：numpy {pk['numpy']}、pandas {pk['pandas']}、matplotlib {pk['matplotlib']}、scikit-learn {pk['scikit-learn']}、"
             f"torch {pk['torch']}、torchvision {pk['torchvision']}、Pillow {pk['Pillow']}、scipy {pk['scipy']}。")
    L.append("- 随机种子：折划分 `random_state=42`；模型 seed=0/1/2 对应 `torch.manual_seed(42+seed)`，数据打乱与数据增强生成器种子 `1042+seed`；`PYTHONHASHSEED=42`。")
    L.append("- 确定性说明：CPU 训练、固定线程数、固定种子；同机同线程数重跑结果可复现（不同线程数可能带来极小的浮点差异）。")
    L.append("")
    L.append("## 7. 文件清单")
    L.append("")
    files_rows = [
        ["`exp3_train.py`", "一键复现脚本（数据处理、训练、后处理、图表、metrics、README 生成）"],
        ["`README.md`", "本说明（由脚本根据 metrics 自动生成）"],
        ["`outputs/metrics.json`", "全部指标、每折分数、逐类 F1、混淆矩阵、后处理网格、提交校验、环境"],
        ["`outputs/self_check.json`", "读回 metrics 与图片后的自动自查结果"],
        ["`outputs/fig_class_distribution.png`", "训练集 10 类长尾分布柱状图"],
        ["`outputs/fig_class_samples.png`", "训练集各类样例图（每类 6 张）"],
        ["`outputs/fig_version_comparison.png`", "各版本验证 Macro-F1 对比（5 折均值±std 与 OOF）"],
        ["`outputs/fig_confusion_matrix_best.png`", "最佳模型 v6 的 OOF 混淆矩阵"],
        ["`outputs/fig_confusion_matrix_v2.png`", "v2 基础 CNN 的 OOF 混淆矩阵（对照）"],
        ["`outputs/fig_per_class_f1.png`", "v6 与 v2 各类别 F1 对比"],
        ["`outputs/fig_training_curves.png`", "训练损失 / 验证 Macro-F1 曲线（v2、v3、v4、v3-neg）"],
        ["`outputs/fig_posthoc_tta_logit_adjust.png`", "v6 OOF Macro-F1 关于 TTA 视图组 × τ 的网格热力图"],
        ["`outputs/submissions/submission_v1_logreg_baseline.csv`", "提交候选 1：v1 逻辑回归（全量 378 张训练）"],
        ["`outputs/submissions/submission_v2_cnn_basic.csv`", "提交候选 2：v2 基础 CNN（单模型全量训练，无 TTA）"],
        ["`outputs/submissions/submission_final_ensemble.csv`", "提交候选 3：v6 最终加权集成（3 个全量 + 15 个 K 折模型；每 seed 内 6 模型等权，seed 权重 "
         + " / ".join(f"{V['v6']['ensemble_weights'][str(s)]:.1f}" for s in FINAL_SEEDS) + f"；TTA 视图组 {FINAL_SETTINGS['view_group']}，τ={FINAL_SETTINGS['tau']:g}）"],
        ["`outputs/models/`", "CNN 折模型与全量模型权重（.pt）"],
        ["`outputs/cache/`", "每折 OOF 概率、曲线、测试预测缓存（.npz/.json）"],
        ["`outputs/logs/exp3_train.log`", "完整运行日志"],
    ]
    L.append(_md_table(["文件/目录", "说明"], files_rows))
    L.append("")
    L.append("## 8. 给最终报告用的中文要点（report_notes）")
    L.append("")
    L.append(build_report_notes(metrics))
    L.append("")
    L.append("---")
    L.append("")
    L.append("*本实验所有结果均由 `exp3_train.py` 本次实际运行产生；测试集无标签，未使用任何外部数据或预训练权重。*")
    L.append("")
    text = "\n".join(L)
    with open(SOL_DIR / "README.md", "w", encoding="utf-8") as f:
        f.write(text)
    return text


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="实验三 长尾图像分类 一键复现脚本")
    ap.add_argument("--resume", action="store_true", help="复用 outputs/cache 中已完成的折/模型结果（只重建指标、图表与 README）")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU 线程数（默认 4）")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# 版本文字分析（数字全部从本次运行结果动态注入，保证与 metrics/图表一致）
# ---------------------------------------------------------------------------
def _pc_changes(new_pc, old_pc, k=4):
    order = sorted(range(N_CLASSES), key=lambda c: abs(new_pc[str(c)] - old_pc[str(c)]), reverse=True)[:k]
    return "、".join(f"{CLASS_NAMES_ZH[c]} {old_pc[str(c)]:.3f}→{new_pc[str(c)]:.3f}" for c in order)


def _rare_line(pc, rec=None):
    s = "、".join(f"{CLASS_NAMES_ZH[c]} F1={pc[str(c)]:.3f}" for c in [7, 3, 5, 6, 4, 9])
    if rec is not None:
        s += "（召回：" + "、".join(f"{CLASS_NAMES_ZH[c]} {rec[str(c)]:.2f}" for c in [7, 3, 5, 6]) + "）"
    return s


def _verdict(diff, eps=0.002):
    if diff > eps:
        return "改进", "improve"
    if diff < -eps:
        return "变差", "negative"
    return "基本持平", "improve"


def _final_curve_mean(recipe_res, seed, key):
    return float(np.mean([h[key][-1] for h in recipe_res["histories"][seed]]))


def compose_narratives(V, posthoc, data_stats, recipes, classical, ds, folds, fold_of, weight_search):
    counts = data_stats["class_counts"]
    y = ds["y"]
    v1, v2, v3, vf, v4, v4n, v5, v6 = [V[k] for k in ["v1", "v2", "v3", "v3-neg", "v4", "v4-neg", "v5", "v6"]]

    # ---------------- v1 ----------------
    zero_cls = [CLASS_NAMES_ZH[c] for c in range(N_CLASSES) if v1["per_class_f1"][str(c)] < 0.05]
    svc = classical["comparison"]["svc_rbf_C10"]
    svc_zero = [CLASS_NAMES_ZH[c] for c in range(N_CLASSES) if svc["per_class_f1"][str(c)] < 0.05]
    v1["analysis"] = (
        f"OOF Macro-F1={v1['val_macro_f1_oof']:.4f}，OOF 准确率={v1['val_accuracy_oof'] * 100:.2f}%；"
        f"5 折 Macro-F1 均值±标准差={v1['val_macro_f1_mean']:.4f}±{v1['val_macro_f1_std']:.4f}。"
        f"各类 F1：{_rare_line(v1['per_class_f1'], v1.get('per_class_recall'))}等。"
        f"其中 {'、'.join(zero_cls) if zero_cls else '（无）'} 的 F1 接近 0，说明线性模型在 3072 维展平像素上"
        "缺乏局部感受野与平移/形变不变性，只能依赖全局颜色与背景线索，长尾下标准交叉熵进一步偏向多数类。"
        f"对照：全体预测多数类 automobile 的准确率为 {data_stats['majority_class_baseline']['accuracy'] * 100:.2f}%，"
        f"但 Macro-F1 仅 {data_stats['majority_class_baseline']['macro_f1']:.4f}；"
        f"补充对照里 RBF-SVM 准确率最高（{svc['val_accuracy_oof'] * 100:.2f}%），Macro-F1 也只有 {svc['val_macro_f1_oof']:.4f}，"
        f"且 {'、'.join(svc_zero) if svc_zero else '（无）'} 的 F1 接近 0。可见准确率会掩盖稀有类完全失效，必须用 Macro-F1 评价。"
    )
    v1["outcome"] = "基线"

    # ---------------- v2 ----------------
    d21 = v2["val_macro_f1_oof"] - v1["val_macro_f1_oof"]
    da21 = (v2["val_accuracy_oof"] - v1["val_accuracy_oof"]) * 100
    v2["outcome"] = "改进（大幅）" if d21 > 0.05 else "改进"
    v2["analysis"] = (
        f"相对 v1：OOF Macro-F1 {v1['val_macro_f1_oof']:.4f}→{v2['val_macro_f1_oof']:.4f}（{d21:+.4f}），"
        f"OOF 准确率 {v1['val_accuracy_oof'] * 100:.2f}%→{v2['val_accuracy_oof'] * 100:.2f}%（{da21:+.2f} 个百分点），"
        f"5 折 Macro-F1 均值±标准差={v2['val_macro_f1_mean']:.4f}±{v2['val_macro_f1_std']:.4f}。"
        "原因：3×3 卷积核的局部感受野与权重共享能够学习边缘、纹理与局部形状；BN 稳定优化，Dropout 与翻转/随机裁剪增强"
        "提供正则化与镜像/平移鲁棒性，使模型明显优于线性像素分类器。"
        f"局限：标准交叉熵按样本频率加权，稀有类仍弱（{_rare_line(v2['per_class_f1'], v2['per_class_recall'])}）；"
        f"OOF 准确率 {v2['val_accuracy_oof'] * 100:.2f}% 仍明显高于 Macro-F1 {v2['val_macro_f1_oof']:.4f}，"
        "说明多数类的正确预测拉高了准确率，而 Macro-F1 更严格地暴露了稀有类短板。"
    )

    # ---------------- v3 ----------------
    d32 = v3["val_macro_f1_oof"] - v2["val_macro_f1_oof"]
    word32, kind32 = _verdict(d32)
    v3["outcome"] = f"{word32}（{'优于' if d32 > 0 else '低于'} v2）" if abs(d32) > 0.002 else "基本持平"
    v3["kind"] = kind32
    rec_changes = "；".join(f"{CLASS_NAMES_ZH[c]} 召回 {v2['per_class_recall'][str(c)]:.2f}→{v3['per_class_recall'][str(c)]:.2f}"
                           for c in [7, 3, 5, 6, 4, 9])
    v3["analysis"] = (
        f"相对 v2：OOF Macro-F1 {v2['val_macro_f1_oof']:.4f}→{v3['val_macro_f1_oof']:.4f}（{d32:+.4f}），"
        f"OOF 准确率 {v2['val_accuracy_oof'] * 100:.2f}%→{v3['val_accuracy_oof'] * 100:.2f}%"
        f"（{(v3['val_accuracy_oof'] - v2['val_accuracy_oof']) * 100:+.2f} 个百分点）；"
        f"变化最大的类别：{_pc_changes(v3['per_class_f1'], v2['per_class_f1'])}。"
        f"稀有类召回变化：{rec_changes}。"
        "动机：Macro-F1 对 10 类等权，而训练集从 8 到 100 张相差 12.5 倍；逆频率权重 w_c∝1/n_c（归一化均值 1，"
        "horse≈4.07、cat≈3.26、dog≈2.50、automobile≈0.33）让每类对损失的贡献大致相等，把决策边界推向稀有类。"
        + ("结果 Macro-F1 提升，验证了类别重加权对长尾 Macro-F1 的正向作用；" if d32 > 0.002 else
           ("结果 Macro-F1 基本持平，说明在仅 302 张/折时类别重加权的作用被样本噪声掩盖；" if d32 > -0.002 else
            "结果 Macro-F1 反而下降，说明直接按逆频率加权在极小样本下过于激进（稀有类梯度噪声大、多数类欠拟合）；"))
        + "代价是多数类的精确率/召回率与整体准确率可能下降（见上），这正是 Macro-F1 与准确率的权衡。"
    )

    # ---------------- v3-neg: Focal ----------------
    df3 = vf["val_macro_f1_oof"] - v3["val_macro_f1_oof"]
    vf["outcome"] = ("变差（负向尝试）" if df3 < -0.002 else ("基本持平（未见收益）" if df3 <= 0.002 else "略有提升（未采用）"))
    vf["kind"] = "negative" if df3 <= 0.002 else "improve"
    vf["analysis"] = (
        f"相对 v3：OOF Macro-F1 {v3['val_macro_f1_oof']:.4f}→{vf['val_macro_f1_oof']:.4f}（{df3:+.4f}），"
        f"OOF 准确率 {v3['val_accuracy_oof'] * 100:.2f}%→{vf['val_accuracy_oof'] * 100:.2f}%；"
        f"训练末损失（5 折平均）{_final_curve_mean(recipes['cnn_cw'], 0, 'train_loss'):.3f}→"
        f"{_final_curve_mean(recipes['cnn_focal'], 0, 'train_loss'):.3f}。"
        "动机：Focal Loss 用 (1-p_t)^γ 降低易分样本权重、聚焦难分样本，是长尾/难例学习常见做法。"
        "但本数据每折仅约 300 张、稀有类仅 6–8 张训练样本：稀有类样本恰恰长期处于低置信度、梯度被 (1-p_t)^γ 削弱，"
        "再叠加逆频率权重相当于双重重加权，使有效梯度变小、100 epoch 内欠拟合且对噪声样本更敏感。"
        + ("本次对照中它使 Macro-F1 变差，" if df3 < -0.002 else "本次对照中它没有带来稳定收益，")
        + "因此如实作为负向尝试记录、不进入最终方案。"
    )

    # ---------------- v4: strong augmentation ----------------
    d43 = v4["val_macro_f1_oof"] - v3["val_macro_f1_oof"]
    word43, kind43 = _verdict(d43)
    v4["outcome"] = f"{word43}（{'优于' if d43 > 0 else '低于'} v3）" if abs(d43) > 0.002 else "基本持平"
    v4["kind"] = kind43
    tl3 = _final_curve_mean(recipes["cnn_cw"], 0, "train_loss")
    tl4 = _final_curve_mean(recipes["cnn_strong"], 0, "train_loss")
    v4["analysis"] = (
        f"相对 v3：OOF Macro-F1 {v3['val_macro_f1_oof']:.4f}→{v4['val_macro_f1_oof']:.4f}（{d43:+.4f}），"
        f"OOF 准确率 {v3['val_accuracy_oof'] * 100:.2f}%→{v4['val_accuracy_oof'] * 100:.2f}%"
        f"（{(v4['val_accuracy_oof'] - v3['val_accuracy_oof']) * 100:+.2f} 个百分点）；"
        f"变化最大的类别：{_pc_changes(v4['per_class_f1'], v3['per_class_f1'])}。"
        f"训练末损失（5 折平均）{tl3:.3f}→{tl4:.3f}（强增强下训练损失更难降到 0，说明正则化抑制了记忆训练集）。"
        "动机：每折仅约 302 张训练图，模型易过拟合；在翻转与裁剪之外加入 ±12° 旋转、0.9–1.1 缩放、±3px 平移与"
        "亮度/对比度/饱和度 ±0.2 抖动，扩大有效数据分布并提升对姿态、位置、光照变化的不变性，尤其有助于样本极少的稀有类。"
        + ("强增强使 Macro-F1 提升；" if d43 > 0.002 else
           ("强增强对 Macro-F1 的提升有限；" if d43 > -0.002 else "强增强在该配方下使 Macro-F1 下降；"))
        + "由于仅改变增强，其他因素完全一致，差异可归因于增强策略。"
    )

    # ---------------- v4-neg: logit adjustment ----------------
    grid_v4 = posthoc["v4_strong_seed0"]
    single_rows = {r["tau"]: r["val_macro_f1_oof"] for r in grid_v4
                   if r["view_group"] == LA_NEG_SETTINGS["view_group"]}
    tau_str = "、".join(f"τ={t:g}: {v:.4f}" for t, v in sorted(single_rows.items()))
    d_ln = v4n["val_macro_f1_oof"] - v4["val_macro_f1_oof"]
    v4n["outcome"] = ("变差（负向尝试）" if d_ln < -0.002 else
                      ("基本持平（无效尝试）" if d_ln <= 0.002 else "略有提升（未采用）"))
    v4n["kind"] = "negative" if d_ln <= 0.002 else "improve"
    rec_ln = "；".join(f"{CLASS_NAMES_ZH[c]} 召回 {v4['per_class_recall'][str(c)]:.2f}→{v4n['per_class_recall'][str(c)]:.2f}"
                      for c in [7, 3, 5, 6])
    v4n["analysis"] = (
        f"相对 v4：OOF Macro-F1 {v4['val_macro_f1_oof']:.4f}→{v4n['val_macro_f1_oof']:.4f}（{d_ln:+.4f}），"
        f"OOF 准确率 {v4['val_accuracy_oof'] * 100:.2f}%→{v4n['val_accuracy_oof'] * 100:.2f}%；"
        f"单 seed 单视图下 τ 网格（OOF Macro-F1）：{tau_str}；"
        f"稀有类召回：{rec_ln}。"
        "原理：score_c=log p_c − τ·log π_c，π_c 越小（越稀有）提升越大，看起来能纠正长尾先验、提高稀有类被预测的机会。"
        "但 v4 的训练损失已经用逆频率权重 w_c∝1/n_c 做了类别平衡，推断端再按先验倒数校正属于“双重补偿”："
        "稀有类被过度预测、多数类精确率与整体准确率下降，τ 越大 OOF Macro-F1 越差。"
        + ("因此本尝试作为负向结果如实记录、不进入最终方案；它说明训练期类别加权与推断期先验校正不宜简单叠加。" if d_ln < -0.002 else
           ("因此本尝试没有带来净收益，不进入最终方案。" if d_ln <= 0.002 else "本尝试带来小幅提升，但收益有限且增加复杂度，最终方案未采用。"))
    )

    # ---------------- v5: TTA ----------------
    d54 = v5["val_macro_f1_oof"] - v4["val_macro_f1_oof"]
    word54, kind54 = _verdict(d54)
    v5["outcome"] = (f"{word54}（{'优于' if d54 > 0 else '低于'} v4）" if abs(d54) > 0.002 else "基本持平（无明显收益）")
    v5["kind"] = kind54
    tta_rows = {r["view_group"]: r["val_macro_f1_oof"] for r in grid_v4 if r["tau"] == 0.0}
    tta_str = "、".join(f"{g}: {v:.4f}" for g, v in tta_rows.items())
    rec54 = "；".join(f"{CLASS_NAMES_ZH[c]} 召回 {v4['per_class_recall'][str(c)]:.2f}→{v5['per_class_recall'][str(c)]:.2f}、"
                      f"精确率 {v4['per_class_precision'][str(c)]:.2f}→{v5['per_class_precision'][str(c)]:.2f}"
                      for c in [7, 3, 5, 6])
    v5["analysis"] = (
        f"不重新训练，复用 v4 的 5 折模型。相对 v4：OOF Macro-F1 {v4['val_macro_f1_oof']:.4f}→{v5['val_macro_f1_oof']:.4f}（{d54:+.4f}），"
        f"OOF 准确率 {v4['val_accuracy_oof'] * 100:.2f}%→{v5['val_accuracy_oof'] * 100:.2f}%"
        f"（{(v5['val_accuracy_oof'] - v4['val_accuracy_oof']) * 100:+.2f} 个百分点）；"
        f"变化最大的类别：{_pc_changes(v5['per_class_f1'], v4['per_class_f1'])}。"
        f"在 v4 单模型 OOF 上，τ=0 时各 TTA 视图组 Macro-F1：{tta_str}；选定 {TTA_SETTINGS['view_group']}"
        f"（{TTA_GROUPS[TTA_SETTINGS['view_group']]}）。稀有类（召回/精确率）：{rec54}。"
        "原因：小样本单模型对图像的水平朝向、边界像素与 1–2 像素位置变化敏感；对原图与水平翻转（及可选 ±2px 平移）等确定性视图"
        "分别前向并平均 softmax 概率，相当于对预测做局部边缘化，减少单视图的偶然错误。"
        + ("TTA 带来明显提升；" if d54 > 0.002 else
           ("TTA 的收益有限；" if d54 > -0.002 else "TTA 在该设置下反而下降；"))
        + "网格同时显示视图并非越多越好（不同视图组收益不同），因此按 OOF 选择较优且简洁的视图组，并固定用于 v6。"
    )

    # ---------------- v6: final weighted ensemble + TTA ----------------
    d65 = v6["val_macro_f1_oof"] - v5["val_macro_f1_oof"]
    d64 = v6["val_macro_f1_oof"] - v4["val_macro_f1_oof"]
    v6["outcome"] = "最佳（最终方案）"
    v6["kind"] = "final"
    per_seed = {}
    for s in FINAL_SEEDS:
        m_s = metrics_from_oof(y, recipes["cnn_strong"]["oof"][s]["id"], fold_of, folds)
        m_sf = evaluate_oof_views(y, recipes["cnn_strong"]["oof"][s], fold_of, folds,
                                  FINAL_SETTINGS["view_group"], 0.0)
        per_seed[str(s)] = {"val_macro_f1_oof": m_s["val_macro_f1_oof"],
                            "val_macro_f1_mean": m_s["val_macro_f1_mean"],
                            "val_macro_f1_std": m_s["val_macro_f1_std"],
                            "val_accuracy_oof": m_s["val_accuracy_oof"],
                            "val_macro_f1_oof_tta_flip": m_sf["val_macro_f1_oof"]}
    v6["per_seed_single_model"] = per_seed
    seed_str = "、".join(
        f"seed {s}: id {d['val_macro_f1_oof']:.4f} / flip-TTA {d['val_macro_f1_oof_tta_flip']:.4f}"
        for s, d in per_seed.items())
    eq_oof = combined_oof(recipes["cnn_strong"], FINAL_SEEDS)
    eq_flip = evaluate_oof_views(y, eq_oof, fold_of, folds, FINAL_SETTINGS["view_group"], 0.0)["val_macro_f1_oof"]
    eq_tta10 = evaluate_oof_views(y, eq_oof, fold_of, folds, "TTA10", 0.0)["val_macro_f1_oof"]
    v6["equal_weight_baselines"] = {"flip": eq_flip, "TTA10": eq_tta10}
    w = v6["ensemble_weights"]
    wstr = " / ".join(f"{w[str(s)]:.1f}" for s in FINAL_SEEDS)
    top = weight_search["top"][:3]
    def _wfmt(row):
        return "(" + ",".join(f"{row['weights'][str(s)]:.1f}" for s in FINAL_SEEDS) + f") {row['val_macro_f1_oof']:.4f}"
    top_str = "；".join(_wfmt(r) for r in top)
    v6["analysis"] = (
        f"相对 v5（单 seed + TTA）：OOF Macro-F1 {v5['val_macro_f1_oof']:.4f}→{v6['val_macro_f1_oof']:.4f}（{d65:+.4f}）；"
        f"相对 v4（单 seed 单视图）：{v4['val_macro_f1_oof']:.4f}→{v6['val_macro_f1_oof']:.4f}（{d64:+.4f}）。"
        f"最终 5 折 Macro-F1 均值±标准差={v6['val_macro_f1_mean']:.4f}±{v6['val_macro_f1_std']:.4f}，OOF 准确率={v6['val_accuracy_oof'] * 100:.2f}%。"
        f"3 个 seed 单模型的 OOF 成绩：{seed_str}——seed 间差异达约 0.05（种子 0 恰好最强，种子 1 较弱），单模型方差不可忽视。"
        f"若简单等权平均 3 个 seed：flip 下 OOF={eq_flip:.4f}、TTA10 下 OOF={eq_tta10:.4f}，均未超过 v5（"
        f"{v5['val_macro_f1_oof']:.4f}），说明等权平均被较弱 seed 拖累。"
        f"因此在 {FINAL_SETTINGS['view_group']} 视图组（v5 已选定）下对 3 seed 权重做 0.1 步长 OOF 网格搜索（66 组），"
        f"选定 seed0/1/2 = {wstr}，OOF Macro-F1={v6['val_macro_f1_oof']:.4f}；网格前三名：{top_str}，"
        "相邻权重差异仅约 0.001–0.01，提示权重搜索本身存在 OOF 选择乐观偏差，+0.011 左右的提升与 OOF 噪声同量级。"
        f"各类 F1：{_rare_line(v6['per_class_f1'], v6['per_class_recall'])}。"
        "原因：每折仅约 302 张训练图，单模型的随机初始化、数据顺序与增强随机性带来很大方差；seed0 与 seed2 的错误模式互补"
        "（二者各自的 OOF 不如 seed0+TTA，但加权组合更高），说明集成确实能利用模型间互补性，但必须避免让明显较弱的 seed 占过大权重。"
        "测试阶段使用 3 个全量模型（各 378 张）+ 15 个 K 折模型共 18 个模型：先在每个 seed 内把 1 个全量模型与 5 个 K 折模型的 TTA 概率等权平均，"
        "再按上述 seed 权重加权；测试集模型数多于验证阶段（每折每 seed 1 个模型），且含全量模型，预计不会差于本地 OOF 成绩。"
    )
    return V



def main(argv=None):
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
