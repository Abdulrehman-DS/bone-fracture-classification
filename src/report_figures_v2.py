"""Figures for the version-2 update (label cleaning; second test read-out). Reads saved probabilities/metrics only.

Run after oof_v2.py --freeze and final_evaluation.py --v2 / test_analysis.py --v2.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as C
import figures as Fg

V2 = C.ROOT / "reports" / "tables" / "final_v2"
V1 = C.ROOT / "reports" / "tables" / "final"
F = Fg.FIG / "m6_v2"


def main():
    F.mkdir(parents=True, exist_ok=True)
    sel = json.loads((C.RUNS / "selection_v2.json").read_text())
    fk = sel["final"]
    yt = np.load(V2 / "labels_test_clean.npy")
    Fg.confusion(V2 / f"confusion_{fk}.csv", F / "final_v2_confusion.png", "Final model v2 (label-cleaned) - cleaned test set")
    Fg.reliability(np.load(V2 / f"probs_test_clean_{fk}.npy"), yt, F / "final_v2_reliability.png", "Final model v2 calibration (cleaned test)")
    Fg.misclassified_grid(V2 / f"probs_test_clean_{fk}.npy", V2 / "labels_test_clean.npy", 224, "test", F / "final_v2_errors.png")
    Fg.sample_predictions(V2 / f"probs_test_clean_{fk}.npy", V2 / "labels_test_clean.npy", 224, "test", F / "final_v2_samples.png")

    # Comparison figures used by M5 and the M6 appendix, redrawn with both final versions (v1 relabelled, v2 = final).
    # These overwrite the v1-only versions written by report_figures.py.
    sel1 = json.loads((C.RUNS / "selection.json").read_text())
    t1 = pd.read_csv(V1 / "test_metrics.csv").set_index("key")
    t2v = pd.read_csv(V2 / "test_metrics.csv").set_index("key")
    cb1 = json.loads((V1 / "test_analysis.json").read_text())["cluster_bootstrap"]
    cb2 = json.loads((V2 / "test_analysis.json").read_text())["cluster_bootstrap"]
    orig = pd.read_csv(C.RUNS / "original_keras_rescored" / "rescored_metrics.csv")
    ot = orig[(orig.split == "test") & (orig.subset == "clean")].set_index("model")
    short = {k: v["short"] for k, v in sel1["models"].items()}
    short["m6_final"] = "M6 v1\nCV ensemble"
    keys1 = list(sel1["models"])
    labels = ["Original M4\n(Keras, 12 ep)", "Original M5\nImpr. 2 (Keras)"] + [short[k] for k in keys1] + ["Final model\n(M6 v2)"]
    vals = [100 * ot.loc["M4_baseline (original)", "accuracy"], 100 * ot.loc["M5_improvement2 (original)", "accuracy"]] + \
           [100 * t1.loc[k, "test_accuracy"] for k in keys1] + [100 * t2v.loc[fk, "test_accuracy"]]
    errs = [(vals[0], vals[0]), (vals[1], vals[1])] + [tuple(100 * np.array(cb1[k]["ci95"])) for k in keys1] + [tuple(100 * np.array(cb2[fk]["ci95"]))]
    Fg.bars(labels, vals, Fg.FIG / "m6" / "accuracy_progression.png", "Accuracy (%)",
            "Six-class accuracy, cleaned test set (955 crops / 59 picture groups); 95% group-bootstrap CI; v2 = second read-out",
            highlight=[len(labels) - 1], errors=errs, ylim=(0, 100), ref=(100 * np.bincount(yt).max() / len(yt), "majority class"))
    pcs = {short[k].replace("\n", " "): pd.read_csv(V1 / f"per_class_{k}.csv", index_col=0) for k in keys1}
    pcs["Final model (M6 v2)"] = pd.read_csv(V2 / f"per_class_{fk}.csv", index_col=0)
    Fg.per_class_bars(pcs, Fg.FIG / "m5" / "m5_per_class_f1.png")

    # out-of-fold accuracy of every CV family (selection evidence; no test data)
    oof = json.loads((V2 / "oof_v2_summary.json").read_text())["families"]
    order = ["swin_t", "convnext_t", "convnext_t_320", "convnext_s", "convnext_t_clname", "convnext_t_cl"]
    short = {"swin_t": "Swin-T", "convnext_t": "ConvNeXt-T\n(v1 final)", "convnext_t_320": "ConvNeXt-T\n320 px",
             "convnext_s": "ConvNeXt-S", "convnext_t_clname": "ConvNeXt-T\nclean (CL+name)", "convnext_t_cl": "ConvNeXt-T\nclean (CL)"}
    order = [k for k in order if k in oof]
    Fg.bars([short[k] for k in order], [100 * oof[k]["oof_accuracy"] for k in order], F / "oof_families.png", "OOF accuracy (%)",
            "Out-of-fold accuracy of each 5-fold CV configuration (6,143 train+val crops, TTA x8)",
            highlight=[order.index("convnext_t_cl")], ylim=(60, 90))

    # v1 vs v2 on the cleaned test set, several metrics
    t1 = pd.read_csv(V1 / "test_metrics.csv").set_index("key")
    t2 = pd.read_csv(V2 / "test_metrics.csv").set_index("key")
    metrics = [("test_accuracy", "Six-class\naccuracy"), ("test_type_accuracy_5way", "Fracture-type\naccuracy"),
               ("test_macro_f1", "Macro F1"), ("test_binary_accuracy", "Fracture vs\nhealthy"), ("test_top2_accuracy", "Top-2\naccuracy"),
               ("testfull_accuracy", "Full test\naccuracy"), ("ext_accuracy", "FracAtlas\n(external)")]
    v1 = [100 * t1.loc["m6_final", m] for m, _ in metrics]
    v2 = [100 * t2.loc[fk, m] for m, _ in metrics]
    import matplotlib.pyplot as plt
    Fg.apply_style()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(metrics)); w = 0.38
    for k, (vals, lab) in enumerate([(v1, "v1 final (ConvNeXt-T CV)"), (v2, "v2 final (label-cleaned)")]):
        ax.bar(x + (k - 0.5) * w, vals, w, label=lab, color=Fg.PALETTE[k])
        for i, v in enumerate(vals):
            ax.text(x[i] + (k - 0.5) * w, v + 1, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [l for _, l in metrics]); ax.set_ylim(0, 105); ax.set_ylabel("%")
    ax.set_title("v1 vs v2 final model (cleaned test set unless noted)"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "v1_vs_v2_metrics.png"); plt.close(fig)
    Fg.cv_curves({"ConvNeXt-T label-cleaned": "m6v2_cv_convnext_t_cl_f{}"}, F / "cv_curves_v2.png")
    Fg.gradcam_grid("m6v2_cv_convnext_t_cl_f0", "test", F / "gradcam_v2_correct.png", n_per_class=2, seed=0, only_errors=False)
    Fg.gradcam_grid("m6v2_cv_convnext_t_cl_f0", "test", F / "gradcam_v2_errors.png", n_per_class=1, seed=0, only_errors=True)
    print("v2 figures written")


if __name__ == "__main__":
    main()
