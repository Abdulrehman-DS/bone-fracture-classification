"""Final, one-time test evaluation of every model named in runs/selection.json.

runs/selection.json is written *before* this script is run and records which models were chosen for each
development step and why (validation evidence only). This script then evaluates each entry once on:
  * the cleaned test set (primary result) and the full original test set (continuity),
  * the cleaned validation set (for reference),
  * the FracAtlas external set (binary fracture presence),
and writes reports/tables/final/{test_metrics.csv, per_class_<key>.csv, confusion_<key>.csv, probs}.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import common as C
from evaluate import bootstrap_ci, full_metrics, run_probs

OUT = C.ROOT / "reports" / "tables" / "final"


def external(probs, y):
    pf = 1 - probs[:, C.NORMAL_IDX]
    pr = (pf >= 0.5).astype(int)
    tp, fp, fn = int(((pr == 1) & (y == 1)).sum()), int(((pr == 1) & (y == 0)).sum()), int(((pr == 0) & (y == 1)).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(ext_accuracy=float((pr == y).mean()), ext_precision=prec, ext_recall=rec,
                ext_f1=2 * prec * rec / max(1e-9, prec + rec), ext_auc=float(roc_auc_score(y, pf)))


def main(selection="selection.json", out=None):
    global OUT
    OUT = out or OUT
    sel = json.loads((C.RUNS / selection).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    rows = []
    for key, e in sel["models"].items():
        runs, tta = e["runs"], e.get("tta", 1)
        rec = {"key": key, "label": e["label"], "milestone": e["milestone"], "runs": "+".join(runs), "tta": tta}
        pv, yv, _ = run_probs(runs, "val", tta, dev, clean=True)
        rec.update({f"val_{k}": v for k, v in full_metrics(pv, yv).items() if not isinstance(v, dict)})
        pt, yt, _ = run_probs(runs, "test", tta, dev, clean=True)
        m = full_metrics(pt, yt) | bootstrap_ci(pt, yt)
        rec.update({f"test_{k}": (json.dumps(v) if isinstance(v, list) else v) for k, v in m.items()})
        pf, yf, _ = run_probs(runs, "test", tta, dev, clean=False)
        rec.update({f"testfull_{k}": v for k, v in full_metrics(pf, yf).items()})
        pe, ye, _ = run_probs(runs, None, tta, dev, external=True)
        rec.update(external(pe, ye))
        rows.append(rec)
        np.save(OUT / f"probs_test_clean_{key}.npy", pt)
        np.save(OUT / f"probs_val_clean_{key}.npy", pv)
        np.save(OUT / "labels_test_clean.npy", yt)
        np.save(OUT / "labels_val_clean.npy", yv)
        pd.DataFrame(confusion_matrix(yt, pt.argmax(1)), index=C.CLASSES, columns=C.CLASSES).to_csv(OUT / f"confusion_{key}.csv")
        pd.DataFrame(classification_report(yt, pt.argmax(1), target_names=C.CLASSES, output_dict=True)).T.to_csv(OUT / f"per_class_{key}.csv")
        print(f"{key:28s} val {rec['val_accuracy']:.4f} | test(clean) {rec['test_accuracy']:.4f} F1 {rec['test_macro_f1']:.4f} "
              f"| test(full) {rec['testfull_accuracy']:.4f} | ext {rec['ext_accuracy']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "test_metrics.csv", index=False)


if __name__ == "__main__":
    import sys
    if "--v2" in sys.argv:   # second read-out: frozen runs/selection_v2.json -> reports/tables/final_v2
        main("selection_v2.json", C.ROOT / "reports" / "tables" / "final_v2")
    else:
        main()
