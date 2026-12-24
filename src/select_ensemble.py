"""Validation-only model comparison and greedy ensemble selection (no test data is read).

Collects runs/<name>/val_result.json and val_probs_tta{1,8}.npy for runs trained on the fixed split, prints a
leaderboard, and performs greedy forward ensemble selection (Caruana et al. style, without replacement) on the
cleaned validation set. Output: runs/val_leaderboard.csv, runs/ensemble_selection.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import common as C


def main(prefixes=("m4_", "m5_", "m6_"), tta=8, max_members=5):
    d = C.load_cache(224)
    y = d["labels"][(d["split"] == "val") & ~d["quarantined"]]
    rows, probs = [], {}
    for run in sorted(C.RUNS.iterdir()):
        if not run.name.startswith(prefixes) or not (run / "val_result.json").exists() or (run / "cv_info.json").exists():
            continue
        res = json.loads((run / "val_result.json").read_text())
        cfg = json.loads((run / "config.json").read_text())
        p = np.load(run / f"val_probs_tta{tta}.npy")
        if len(p) != len(y):
            continue
        probs[run.name] = p
        rows.append(dict(run=run.name, model=cfg["model"], size=cfg["size"], best_epoch=res["best_epoch"],
                         epochs=res["epochs_completed"], minutes=res["train_seconds"] / 60,
                         val_acc=res["val_tta1"]["acc"], val_f1=res["val_tta1"]["f1"], val_loss=res["val_tta1"]["loss"],
                         val_acc_tta8=res["val_tta8"]["acc"], val_f1_tta8=res["val_tta8"]["f1"], val_loss_tta8=res["val_tta8"]["loss"]))
    lb = pd.DataFrame(rows).sort_values("val_acc_tta8", ascending=False)
    lb.to_csv(C.RUNS / "val_leaderboard.csv", index=False)
    print(lb.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    chosen, best_acc, trace = [], 0.0, []
    while len(chosen) < max_members:
        cand = None
        for name, p in probs.items():
            if name in chosen:
                continue
            acc = (np.mean([probs[c] for c in chosen] + [p], 0).argmax(1) == y).mean()
            if cand is None or acc > cand[1]:
                cand = (name, acc)
        if cand is None or cand[1] <= best_acc:
            break
        chosen.append(cand[0]); best_acc = cand[1]
        ens = np.mean([probs[c] for c in chosen], 0)
        trace.append(dict(members=list(chosen), val_acc=float(best_acc), val_f1=float(f1_score(y, ens.argmax(1), average="macro"))))
        print("ensemble", chosen, f"val acc {best_acc:.4f}")
    C.save_json({"tta": tta, "trace": trace}, C.RUNS / "ensemble_selection.json")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("m4_", "m5_", "m6_"))
