"""Evaluate one run, or an ensemble of runs, on the validation or the held-out test split.

The test split is only read when --split test is given. Model selection must be finished (and
recorded in runs/selection.json) before that happens.

Examples:
    python src/evaluate.py --runs convnext_t --split val --tta 8
    python src/evaluate.py --runs a b c --split test --tta 8 --out final_ensemble --external
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, cohen_kappa_score)

import common as C
from models import build_model
from train import predict


def load_checkpoint(path, dev):
    """Load a saved best.pt (or a copy of it, e.g. in models/M6_final_v2_ensemble/) and return (model, norm, args).
    The ImageNet initialisation is not downloaded: the strict state-dict load replaces every weight."""
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    model, norm = build_model(a["model"], len(C.CLASSES), frozen=a.get("frozen", False), img_size=a["size"], pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), norm, a


def load_run(name, dev):
    return load_checkpoint(C.RUNS / name / "best.pt", dev)


def ece_score(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def full_metrics(probs, y):
    pred = probs.argmax(1)
    yb, pb = (y != C.NORMAL_IDX).astype(int), 1 - probs[:, C.NORMAL_IDX]
    return dict(
        n=int(len(y)), accuracy=float(accuracy_score(y, pred)), error_rate=float(1 - accuracy_score(y, pred)),
        loss=float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1)).mean()),
        macro_precision=float(precision_score(y, pred, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y, pred, average="macro")),
        macro_f1=float(f1_score(y, pred, average="macro")),
        weighted_f1=float(f1_score(y, pred, average="weighted")),
        cohen_kappa=float(cohen_kappa_score(y, pred)),
        macro_auc_ovr=float(roc_auc_score(y, probs, multi_class="ovr", average="macro")),
        top2_accuracy=float((np.argsort(-probs, 1)[:, :2] == y[:, None]).any(1).mean()),
        ece=ece_score(probs, y), correct=int((pred == y).sum()),
        # Stage-1 view (fracture present vs no_fracture) derived from the 6-class output
        binary_accuracy=float(((pb >= 0.5).astype(int) == yb).mean()),
        binary_fracture_recall=float(((pb >= 0.5) & (yb == 1)).sum() / max(1, yb.sum())),
        binary_specificity=float(((pb < 0.5) & (yb == 0)).sum() / max(1, (yb == 0).sum())),
        binary_auc=float(roc_auc_score(yb, pb)),
        # Stage-2 view: fracture-type accuracy among true-fracture crops, 5-way (no_fracture output excluded)
        type_accuracy_5way=float((probs[yb == 1][:, :5].argmax(1) == y[yb == 1]).mean()),
    )


def bootstrap_ci(probs, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pred = probs.argmax(1)
    accs, f1s = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        accs.append((pred[i] == y[i]).mean())
        f1s.append(f1_score(y[i], pred[i], average="macro"))
    return dict(acc_ci95=[float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
                f1_ci95=[float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))])


def run_probs(names, split, tta, dev, size_override=None, external=False, clean=False):
    cache_by_size, probs = {}, []
    for nm in names:
        model, norm, a = load_run(nm, dev)
        size = size_override or a["size"]
        if external:
            Xe, ye = C.load_external(size)
            X = Xe
            if a.get("clahe"):
                X = C.apply_clahe(X)
            y = ye
        else:
            if size not in cache_by_size:
                cache_by_size[size] = C.load_cache(size)
            d = cache_by_size[size]
            m = d["split"] == split
            if clean:
                m = m & ~d["quarantined"]
            X = d["images"][m]
            if a.get("clahe"):
                X = C.apply_clahe(X)
            y = d["labels"][m]
        probs.append(predict(model, C.to_tensor(X).to(dev), norm, tta=tta))
        del model
        torch.cuda.empty_cache()
    return np.mean(probs, 0), y, probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--tta", type=int, default=1)
    p.add_argument("--out", default="")
    p.add_argument("--external", action="store_true", help="also evaluate binary fracture presence on FracAtlas")
    a = p.parse_args()
    dev = torch.device("cuda")
    out_name = a.out or (a.runs[0] if len(a.runs) == 1 else "ensemble_" + "+".join(a.runs))
    out = C.RUNS / "eval" / out_name / f"{a.split}_tta{a.tta}"
    out.mkdir(parents=True, exist_ok=True)

    # full (original preprocessing) split, kept for continuity with the first-pass numbers
    probs_full, y_full, _ = run_probs(a.runs, a.split, a.tta, dev)
    np.save(out / "probs_full.npy", probs_full)
    np.save(out / "labels_full.npy", y_full)
    # cleaned split (verified cross-split duplicates quarantined): the primary reported result
    probs, y, _ = run_probs(a.runs, a.split, a.tta, dev, clean=True)
    res = full_metrics(probs, y) | bootstrap_ci(probs, y) | {"runs": a.runs, "split": a.split + "_clean", "tta": a.tta}
    res["full_split"] = full_metrics(probs_full, y_full)
    pred = probs.argmax(1)
    np.save(out / "probs.npy", probs)
    np.save(out / "labels.npy", y)
    pd.DataFrame(confusion_matrix(y, pred), index=C.CLASSES, columns=C.CLASSES).to_csv(out / "confusion_matrix.csv")
    rep = classification_report(y, pred, target_names=C.CLASSES, output_dict=True, digits=4)
    pd.DataFrame(rep).T.to_csv(out / "per_class.csv")
    if a.external:
        pe, ye, _ = run_probs(a.runs, None, a.tta, dev, external=True)
        pf = 1 - pe[:, C.NORMAL_IDX]
        pr = (pf >= 0.5).astype(int)
        tp, fp = int(((pr == 1) & (ye == 1)).sum()), int(((pr == 1) & (ye == 0)).sum())
        fn = int(((pr == 0) & (ye == 1)).sum())
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        res["external_fracatlas"] = dict(n=int(len(ye)), binary_accuracy=float((pr == ye).mean()),
                                         fracture_precision=prec, fracture_recall=rec,
                                         fracture_f1=2 * prec * rec / max(1e-9, prec + rec),
                                         auc=float(roc_auc_score(ye, pf)))
    C.save_json(res, out / "metrics.json")
    print(out_name, a.split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


if __name__ == "__main__":
    main()
