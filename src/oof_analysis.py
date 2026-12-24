"""Out-of-fold (OOF) analysis of the final cross-validation runs (validation-type data only; no test).

Every train+val crop is predicted by exactly one fold model that never trained on it. OOF accuracy of each
candidate configuration (Swin-T folds, ConvNeXt-T folds, both averaged; with/without 8-view TTA) is used to choose
the final ensemble configuration before the test set is read.
Writes reports/tables/final/oof_summary.json and oof_by_fold.csv.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import common as C

FAMILIES = {"swin_t": "m6_cv_swin_t_f{}", "convnext_t": "m6_cv_convnext_t_f{}"}


def oof(family, tta, n=7394, k=5):
    P = np.full((n, 6), np.nan)
    for f in range(k):
        rd = C.RUNS / FAMILIES[family].format(f)
        idx = np.load(rd / "val_index.npy")
        P[idx] = np.load(rd / f"val_probs_tta{tta}.npy")
    return P


def main():
    d = C.load_cache(224)
    y = d["labels"]
    pool = np.isin(d["split"], ["train", "val"])
    rows, summ = [], {}
    probs = {}
    for fam in FAMILIES:
        for tta in (1, 8):
            probs[(fam, tta)] = oof(fam, tta)
    for tta in (1, 8):
        probs[("both", tta)] = (probs[("swin_t", tta)] + probs[("convnext_t", tta)]) / 2
    fold = C.cv_folds(d, 5)
    for (fam, tta), P in probs.items():
        m = pool & ~np.isnan(P).any(1)
        pred = P[m].argmax(1)
        summ[f"{fam}_tta{tta}"] = dict(n=int(m.sum()), oof_accuracy=float((pred == y[m]).mean()),
                                       oof_macro_f1=float(f1_score(y[m], pred, average="macro")),
                                       oof_nll=float(-np.log(np.clip(P[m][np.arange(m.sum()), y[m]], 1e-7, 1)).mean()))
        for f in range(5):
            mf = m & (fold == f)
            rows.append(dict(config=f"{fam}_tta{tta}", fold=f, n=int(mf.sum()), acc=float((P[mf].argmax(1) == y[mf]).mean())))
    # note: OOF of 'both' averages two independent fold models per crop, the test-time ensemble averages 10
    best = max(summ, key=lambda k: (summ[k]["oof_accuracy"], -summ[k]["oof_nll"]))
    summ["selected_config"] = best
    out = C.ROOT / "reports" / "tables" / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "oof_summary.json").write_text(json.dumps(summ, indent=2))
    pd.DataFrame(rows).to_csv(out / "oof_by_fold.csv", index=False)
    print(json.dumps(summ, indent=1))
    print(pd.DataFrame(rows).pivot(index="config", columns="fold", values="acc").round(4))


if __name__ == "__main__":
    main()
