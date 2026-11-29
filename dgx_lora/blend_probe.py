#!/usr/bin/env python3
"""Pick the blend weight between the Qwen LoRA probabilities and another member
(the existing DeBERTa ensemble), scored by balanced accuracy on cross-validation.

Both matrices must be (n_train, 18) in the same sorted class order and aligned to
train.csv rows.  Rows with NaN in either matrix are ignored (partial fold runs).

    python blend_probe.py --lora_cv runs/qwen25-3B_r16_ep3/cv_probs_lora.npy \
        --other_cv existing/deberta_v12_cv_probs.npy --data_dir ../data

Prints a weight sweep, the best linear-probability blend weight, and writes
blend_recommendation.json next to the LoRA file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bal_acc(y, pred):
    from sklearn.metrics import balanced_accuracy_score

    return float(balanced_accuracy_score(y, pred))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora_cv", required=True)
    p.add_argument("--other_cv", required=True)
    p.add_argument("--data_dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    p.add_argument("--min_weight", type=float, default=0.0)
    p.add_argument("--max_weight", type=float, default=1.0)
    p.add_argument("--step", type=float, default=0.05)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    tr = pd.read_csv(Path(a.data_dir) / "train.csv")
    classes = sorted(tr["model"].unique())
    y = tr["model"].map({c: i for i, c in enumerate(classes)}).to_numpy()

    A = np.load(a.lora_cv).astype(np.float64)  # LoRA
    B = np.load(a.other_cv).astype(np.float64)  # existing ensemble
    if A.shape != B.shape or A.shape[0] != len(y):
        raise SystemExit(f"shape mismatch: lora {A.shape}, other {B.shape}, train {len(y)}")
    ok = ~(np.isnan(A).any(1) | np.isnan(B).any(1))
    A, B, y = A[ok], B[ok], y[ok]
    A = A / A.sum(1, keepdims=True)
    B = B / B.sum(1, keepdims=True)
    print(f"rows scored {len(y)} / {len(ok)} | lora alone {bal_acc(y, A.argmax(1)):.4f} | "
          f"other alone {bal_acc(y, B.argmax(1)):.4f}")

    rows = []
    ws = np.round(np.arange(a.min_weight, a.max_weight + 1e-9, a.step), 3)
    for w in ws:
        P = w * A + (1 - w) * B
        G = w * np.log(np.maximum(A, 1e-12)) + (1 - w) * np.log(np.maximum(B, 1e-12))
        rows.append({"w_lora": float(w),
                     "linear_bal_acc": round(bal_acc(y, P.argmax(1)), 4),
                     "log_bal_acc": round(bal_acc(y, G.argmax(1)), 4)})
    linear = max(rows, key=lambda r: r["linear_bal_acc"])
    geometric = max(rows, key=lambda r: r["log_bal_acc"])
    for r in rows:
        mark = " <=" if r is linear or r["w_lora"] == geometric["w_lora"] else ""
        print(f"  w_lora {r['w_lora']:.2f}  linear {r['linear_bal_acc']:.4f}  log {r['log_bal_acc']:.4f}{mark}")
    print(f"\nbest linear  w_lora={linear['w_lora']:.2f} -> {linear['linear_bal_acc']:.4f} "
          f"(gain {linear['linear_bal_acc'] - max(bal_acc(y, A.argmax(1)), bal_acc(y, B.argmax(1))):+.4f} "
          f"over the better single member)")
    print(f"best log     w_lora={geometric['w_lora']:.2f} -> {geometric['log_bal_acc']:.4f}")

    out = Path(a.out) if a.out else Path(a.lora_cv).with_name("blend_recommendation.json")
    rec = {
        "rows_scored": int(len(y)),
        "lora_alone": round(bal_acc(y, A.argmax(1)), 4),
        "other_alone": round(bal_acc(y, B.argmax(1)), 4),
        "best_linear": linear,
        "best_log": geometric,
        "other_cv": str(a.other_cv),
        "note": "infer_kaggle.py blends linearly; pass --blend_weight <w_lora> --blend_with <other test probs>",
        "sweep": rows,
    }
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
