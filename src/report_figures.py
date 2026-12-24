"""Figures that need the one-time test evaluation (reports/tables/final).

Run after final_evaluation.py. Reads probabilities/metrics only; never retrains.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as C
import figures as Fg

FIN = C.ROOT / "reports" / "tables" / "final"
F4, F5, F6 = Fg.FIG / "m4", Fg.FIG / "m5", Fg.FIG / "m6"


def main():
    for f in (F4, F5, F6):
        f.mkdir(parents=True, exist_ok=True)
    sel = json.loads((C.RUNS / "selection.json").read_text())
    t = pd.read_csv(FIN / "test_metrics.csv").set_index("key")
    orig = pd.read_csv(C.RUNS / "original_keras_rescored" / "rescored_metrics.csv")
    ot = orig[(orig.split == "test") & (orig.subset == "clean")].set_index("model")
    yt = np.load(FIN / "labels_test_clean.npy")

    # ---------------- M4
    Fg.confusion(FIN / "confusion_m4_baseline.csv", F4 / "baseline_confusion.png", "Baseline CNN - cleaned test set")
    Fg.misclassified_grid(FIN / "probs_test_clean_m4_baseline.npy", FIN / "labels_test_clean.npy", 224, "test", F4 / "baseline_errors.png")
    Fg.sample_predictions(FIN / "probs_test_clean_m4_baseline.npy", FIN / "labels_test_clean.npy", 224, "test", F4 / "baseline_samples.png")

    # ---------------- M5: progression of selected models on the cleaned test set
    labels = ["Original M4\n(Keras, 12 ep)", "Original M5\nImpr. 2 (Keras)"]
    vals = [100 * ot.loc["M4_baseline (original)", "accuracy"], 100 * ot.loc["M5_improvement2 (original)", "accuracy"]]
    keys = [k for k in sel["models"] if k in t.index]
    for k in keys:
        labels.append(sel["models"][k]["short"])
        vals.append(100 * t.loc[k, "test_accuracy"])
    cb = json.loads((FIN / "test_analysis.json").read_text())["cluster_bootstrap"]   # picture-group bootstrap CIs
    errs = [None, None] + [cb[k]["ci95"] for k in keys]
    errs = [(v, v) if e is None else (100 * e[0], 100 * e[1]) for v, e in zip(vals, errs)]
    final_i = [i for i, k in enumerate(["", ""] + keys) if k == sel["final"]]
    Fg.bars(labels, vals, F6 / "accuracy_progression.png", "Accuracy (%)", "Six-class accuracy, cleaned test set (955 crops / 59 picture groups); 95% group-bootstrap CI",
            highlight=final_i, errors=errs, ylim=(0, 100), ref=(100 * np.bincount(yt).max() / len(yt), "majority class"))
    m5keys = [k for k in keys if sel["models"][k]["milestone"] in ("M4", "M5")]
    Fg.bars([sel["models"][k]["short"] for k in m5keys], [100 * t.loc[k, "test_accuracy"] for k in m5keys], F5 / "m5_accuracy_comparison.png",
            "Accuracy (%)", "Baseline and improvements on the cleaned test set", ylim=(0, 100),
            errors=[tuple(100 * np.array(cb[k]["ci95"])) for k in m5keys])
    pcs = {sel["models"][k]["short"].replace("\n", " "): pd.read_csv(FIN / f"per_class_{k}.csv", index_col=0) for k in keys}
    Fg.per_class_bars(pcs, F5 / "m5_per_class_f1.png")

    # ---------------- M6
    fk = sel["final"]
    Fg.confusion(FIN / f"confusion_{fk}.csv", F6 / "final_confusion.png", "Final model - cleaned test set")
    Fg.misclassified_grid(FIN / f"probs_test_clean_{fk}.npy", FIN / "labels_test_clean.npy", sel["models"][fk].get("size", 224), "test", F6 / "final_errors.png")
    Fg.reliability(np.load(FIN / f"probs_test_clean_{fk}.npy"), yt, F6 / "final_reliability.png", "Final model calibration (cleaned test)")
    Fg.sample_predictions(FIN / f"probs_test_clean_{fk}.npy", FIN / "labels_test_clean.npy", sel["models"][fk].get("size", 224), "test", F6 / "final_samples.png")
    for k in keys:
        Fg.confusion(FIN / f"confusion_{k}.csv", F5 / f"confusion_{k}.png", sel["models"][k]["short"].replace("\n", " "))
    Fg.cv_curves({"Swin-T": "m6_cv_swin_t_f{}", "ConvNeXt-T": "m6_cv_convnext_t_f{}"}, F6 / "cv_curves.png")
    # Grad-CAM from one ConvNeXt-T ensemble member (CNN feature maps); predictions shown are that member's
    Fg.gradcam_grid("m6_cv_convnext_t_f0", "test", F6 / "gradcam_correct.png", n_per_class=2, seed=0, only_errors=False)
    Fg.gradcam_grid("m6_cv_convnext_t_f0", "test", F6 / "gradcam_errors.png", n_per_class=1, seed=0, only_errors=True)
    print("figures written")


if __name__ == "__main__":
    main()
