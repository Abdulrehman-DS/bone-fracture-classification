"""Post-hoc analysis of the frozen test results (reported as such; never used for selection).

* Cluster (duplicate-group) bootstrap confidence intervals: test crops are clustered in a few dozen picture groups, so
  crop-level bootstrap intervals understate uncertainty.
* Paired cluster-bootstrap differences between the selected models.
* Test accuracy of each individual member of the final ensemble.
Writes reports/tables/final/test_analysis.json
"""
import json

import numpy as np
import pandas as pd
import torch

import common as C
from evaluate import run_probs

FIN = C.ROOT / "reports" / "tables" / "final"


def cluster_boot(correct: dict, groups, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    keys = list(correct)
    stats = {k: [] for k in keys}
    pairs = {}
    for _ in range(n):
        gs = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        for k in keys:
            stats[k].append(correct[k][idx].mean())
    out = {k: dict(acc=float(correct[k].mean()), ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
           for k, v in stats.items()}
    for a in keys:
        for b in keys:
            if a < b:
                d = np.array(stats[a]) - np.array(stats[b])
                pairs[f"{a} - {b}"] = dict(diff=float(correct[a].mean() - correct[b].mean()),
                                           ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                           p_two_sided=float(2 * min((d <= 0).mean(), (d >= 0).mean())))
    return out, pairs


def main(selection="selection.json", out=None, compare="m5_imp1_ft"):
    global FIN
    FIN = out or FIN
    sel = json.loads((C.RUNS / selection).read_text())
    d = C.load_cache(224)
    m = (d["split"] == "test") & ~d["quarantined"]
    groups, y = d["group"][m], d["labels"][m]
    correct = {k: (np.load(FIN / f"probs_test_clean_{k}.npy").argmax(1) == y) for k in sel["models"]}
    ci, pairs = cluster_boot(correct, groups)
    dev = torch.device("cuda")
    members = {}
    for run in sel["models"][sel["final"]]["runs"]:
        p, yy, _ = run_probs([run], "test", 1, dev, clean=True)
        members[run] = float((p.argmax(1) == yy).mean())
    # per-class concentration: how many picture groups each test class comes from, and the per-group oblique outcome
    names = C.load_manifest().original_name.values[m]
    groups_per_class = {C.CLASSES[c]: int(len(np.unique(groups[y == c]))) for c in range(6)}
    ob = y == C.CLASSES.index("oblique")
    rows = []
    for g in np.unique(groups[ob]):
        sel_g = ob & (groups == g)
        row = dict(group=int(g), example_name=str(names[sel_g][0]), n=int(sel_g.sum()))
        for k in (compare, sel["final"]):
            pred = np.load(FIN / f"probs_test_clean_{k}.npy").argmax(1)[sel_g]
            row[f"{k}_correct"] = int((pred == C.CLASSES.index("oblique")).sum())
            row[f"{k}_as_transverse"] = int((pred == C.CLASSES.index("transverse")).sum())
        rows.append(row)
    pd.DataFrame(rows).sort_values("n", ascending=False).to_csv(FIN / "oblique_by_group.csv", index=False)
    res = dict(n_test_groups=int(len(np.unique(groups))), n_test_crops=int(m.sum()), cluster_bootstrap=ci,
               paired_differences=pairs, final_members_test_acc_tta1=members, test_groups_per_class=groups_per_class)
    (FIN / "test_analysis.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    import sys
    if "--v2" in sys.argv:
        main("selection_v2.json", C.ROOT / "reports" / "tables" / "final_v2", compare="m6_final")
    else:
        main()
