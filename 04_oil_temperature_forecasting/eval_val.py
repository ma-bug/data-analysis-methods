"""Evaluate/blend validation predictions for Experiment 4 (fixed split: seed 42, val = last 2673 of permutation)."""
import os, sys, argparse, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"C:\Users\10649\Desktop\期末\数据分析\实验4\学生包"

def load_val():
    Y = np.load(os.path.join(DATA, "train_y.npy")).astype(np.float64)
    N = len(Y)
    rng = np.random.RandomState(42); perm = rng.permutation(N)
    va_idx = perm[N - 2673:]
    return Y[va_idx], va_idx

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()
    Yva, va_idx = load_val()
    ps = []
    for p in args.preds:
        arr = np.load(p).astype(np.float64)
        idx = np.load(p.replace(".npy", "_idx.npy")) if os.path.exists(p.replace(".npy", "_idx.npy")) else va_idx
        assert np.array_equal(idx, va_idx), "split mismatch!"
        assert arr.shape == Yva.shape
        mae = np.abs(arr - Yva).mean()
        print(f"{os.path.basename(p)}: val MAE={mae:.4f} per-j: {np.abs(arr-Yva).mean(0)[::12].round(3)}")
        ps.append(arr)
    if len(ps) > 1:
        w = args.weights if args.weights else [1.0] * len(ps)
        w = np.array(w, dtype=np.float64); w /= w.sum()
        blend = sum(wi * p for wi, p in zip(w, ps))
        err = np.abs(blend - Yva)
        print(f"BLEND: val MAE={err.mean():.4f} per-j: {err.mean(0)[::12].round(3)}")
        # error quantiles
        es = err.mean(1)
        print("per-sample MAE quantiles [50,90,99,max]:", np.quantile(es, [.5, .9, .99, 1]).round(3))
