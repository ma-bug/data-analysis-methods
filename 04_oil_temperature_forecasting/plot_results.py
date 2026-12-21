"""Plot training curves / per-horizon validation MAE for Experiment 4 report figures."""
import os, re, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = r"C:\Users\10649\Desktop\期末\数据分析\实验4\学生包"

def parse_log(path):
    eps, tl, vm = [], [], []
    for line in open(path, encoding="utf-8"):
        m = re.search(r"ep\s+(\d+)/\d+ train_loss=([\d.]+)", line)
        mv = re.search(r"val_MAE=([\d.]+)", line)
        if m:
            eps.append(int(m.group(1))); tl.append(float(m.group(2)))
            if mv: vm.append(float(mv.group(1)))
            else: vm.append(np.nan)
    return np.array(eps), np.array(tl), np.array(vm)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", default=[])
    ap.add_argument("--preds", nargs="+", default=[])
    args = ap.parse_args()
    if args.logs:
        plt.figure(figsize=(10, 4))
        for lp in args.logs:
            e, tl, vm = parse_log(lp)
            name = os.path.basename(lp).replace(".log", "")
            plt.subplot(1, 2, 1); plt.plot(e, tl, label=name)
            plt.subplot(1, 2, 2)
            ok = ~np.isnan(vm); plt.plot(e[ok], vm[ok], label=name)
        plt.subplot(1, 2, 1); plt.xlabel("epoch"); plt.ylabel("train L1 (standardized)"); plt.legend(); plt.grid(alpha=.3); plt.title("Training loss")
        plt.subplot(1, 2, 2); plt.xlabel("epoch"); plt.ylabel("val MAE (°C)"); plt.legend(); plt.grid(alpha=.3); plt.title("Validation MAE")
        plt.tight_layout(); p = os.path.join(OUT, "fig_training_curves.png"); plt.savefig(p, dpi=150); print("saved", p)
    if args.preds:
        Y = np.load(os.path.join(DATA, "train_y.npy")).astype(np.float64)
        N = len(Y); perm = np.random.RandomState(42).permutation(N); va_idx = perm[N - 2673:]
        Yva = Y[va_idx]
        plt.figure(figsize=(10, 4))
        for pp in args.preds:
            pred = np.load(pp)
            err = np.abs(pred - Yva).mean(0)
            plt.plot(np.arange(1, 97), err, label=f"{os.path.basename(pp)} (MAE {np.abs(pred-Yva).mean():.3f})")
        plt.xlabel("forecast step j (hours)"); plt.ylabel("MAE (°C)"); plt.legend(); plt.grid(alpha=.3)
        plt.title("Validation MAE by forecast horizon")
        plt.tight_layout(); p = os.path.join(OUT, "fig_val_mae_by_horizon.png"); plt.savefig(p, dpi=150); print("saved", p)

if __name__ == "__main__":
    main()
