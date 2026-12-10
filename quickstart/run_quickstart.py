"""BEED quickstart: a short, reproducible pipeline showing why evaluation protocol matters on the
Bangalore EEG Epilepsy Dataset (BEED, UCI doi:10.24432/C5K33B).

It reproduces the *idea* of the full study (Version 1/code_v1, Version 2, IJCRT) in about a minute:

  1. Structure check  - rows, classes, duplicate rows, positions where the class label changes.
  2. Random vs blocked evaluation - the same classifiers scored with a row-level random split (as in many papers)
     and with a temporally blocked split (whole 200-row blocks held out, 50-row purge between train and test).
  3. Leakage vs block size - 1-NN macro-F1 as the held-out block grows from 1 row to 200 rows.

Outputs: results/quickstart_results.json and PNG figures in figures/.
Run:  python run_quickstart.py            (about 1-2 minutes on 8 CPU cores)
      python run_quickstart.py --quick    (smoke test)

All numbers are produced by THIS script on the BEED file in "Version 1/code_v1/data/". The blocked protocol here
uses temporal order inside each class; the full study additionally groups class-0 rows by their Bonn source
segment, uses nested tuning and cluster bootstrap, so its numbers differ slightly from these.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Version 1" / "code_v1" / "data" / "BEED_Data.csv"
SEED = 42
BLOCK = 200  # rows per temporal block
PURGE = 50   # rows removed from training around every test block


def load():
    """16 raw EEG channel values per row (X1..X16) and the class label y in {0,1,2,3}."""
    df = pd.read_csv(DATA)
    return df[[f"X{i}" for i in range(1, 17)]].to_numpy(float), df["y"].to_numpy(), df


def models():
    return {
        "kNN (k=1)": lambda: KNeighborsClassifier(1),
        "Random forest": lambda: RandomForestClassifier(200, n_jobs=-1, random_state=SEED),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=200, random_state=SEED),
    }


def blocked_folds(y, block=BLOCK, purge=PURGE, n_folds=5, gap=PURGE):
    """Yield (train_idx, test_idx): whole contiguous blocks (per class) are held out; training rows within
    `gap` rows of a test block are removed (purge)."""
    n = len(y)
    block_id = np.arange(n) // block
    blocks = np.unique(block_id)
    # deterministic spread: block b goes to fold (b % n_folds), so every fold sees every class
    fold_of_block = {b: i % n_folds for i, b in enumerate(blocks)}
    fold = np.array([fold_of_block[b] for b in block_id])
    for f in range(n_folds):
        te = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        if gap:
            near = np.zeros(n, bool)
            for i in te:
                near[max(0, i - gap): i + gap + 1] = True
            tr = tr[~near[tr]]
        yield tr, te


def evaluate(make, X, y, folds):
    scores = []
    for tr, te in folds:
        m = make().fit(X[tr], y[tr])
        scores.append(f1_score(y[te], m.predict(X[te]), average="macro"))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    X, y, df = load()
    # --- 1. structure check
    changes = [int(i) for i in np.where(np.diff(y) != 0)[0]]
    res = {"n_rows": int(len(df)), "class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
           "duplicate_rows": int(df.duplicated().sum()), "label_changes_after_row": changes}
    print("[1] structure:", res)

    # --- 2. random vs blocked
    random_folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    blocked = list(blocked_folds(y))
    res["random_vs_blocked"] = {}
    for name, make in models().items():
        if args.quick and name != "kNN (k=1)":
            continue
        r_mean, r_sd = evaluate(make, X, y, random_folds)
        b_mean, b_sd = evaluate(make, X, y, blocked)
        res["random_vs_blocked"][name] = {"random_macro_f1": r_mean, "random_sd": r_sd,
                                          "blocked_macro_f1": b_mean, "blocked_sd": b_sd}
        print(f"[2] {name:18s} random={r_mean:.3f}  blocked={b_mean:.3f}")

    # --- 3. leakage vs block size (1-NN, no purge, so the effect of block size is isolated)
    res["block_size_curve"] = {}
    for b in ([1, 20, 200] if args.quick else [1, 5, 10, 20, 50, 100, 200]):
        folds = list(blocked_folds(y, block=b, gap=0))
        mean, sd = evaluate(lambda: KNeighborsClassifier(1), X, y, folds)
        res["block_size_curve"][str(b)] = {"macro_f1": mean, "sd": sd}
        print(f"[3] block size {b:4d}: 1-NN macro-F1 = {mean:.3f}")

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("quickstart_results_quick.json" if args.quick else "quickstart_results.json")).write_text(
        json.dumps(res, indent=2))
    if not args.quick:
        fig_dir = HERE / "figures"; fig_dir.mkdir(exist_ok=True)
        names = list(res["random_vs_blocked"]); x = np.arange(len(names))
        plt.figure(figsize=(6.5, 4))
        plt.bar(x - .2, [res["random_vs_blocked"][n]["random_macro_f1"] for n in names], .4, color="#6495ED", label="random row split")
        plt.bar(x + .2, [res["random_vs_blocked"][n]["blocked_macro_f1"] for n in names], .4, color="#C9D6FA", label="blocked + purge")
        plt.xticks(x, names); plt.ylabel("macro-F1 (4 classes, 5 folds)"); plt.ylim(0, 1.05)
        plt.title("Random vs blocked evaluation (quickstart)"); plt.legend(); plt.tight_layout()
        plt.savefig(fig_dir / "quickstart_random_vs_blocked.png", dpi=150); plt.close()
        bs = list(res["block_size_curve"])
        plt.figure(figsize=(6.5, 4))
        plt.plot([int(b) for b in bs], [res["block_size_curve"][b]["macro_f1"] for b in bs], "o-", color="#3E6FD8")
        plt.xscale("log"); plt.ylim(0, 1.05); plt.xlabel("held-out block size (rows)"); plt.ylabel("1-NN macro-F1")
        plt.title("Leakage shrinks as blocks grow (quickstart)"); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(fig_dir / "quickstart_block_size.png", dpi=150); plt.close()
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
