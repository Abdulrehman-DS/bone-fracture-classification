"""Regenerate every learning-curve figure from the saved per-epoch histories (no training, no test data).

* reports/figures/m4/baseline_curves.png          baseline CNN
* reports/figures/m5/curves_<run>.png             every baseline and improvement run listed in reports/tables/m5/validation_analysis.csv
* reports/figures/m5/curves_overlay.png           baseline vs Improvement 1 vs Improvement 2 (validation accuracy and loss)
* reports/figures/m6/cv_curves.png                v1 cross-validation fold models (Swin-T and ConvNeXt-T)
* reports/figures/m6_v2/cv_curves_v2.png          v2 (label-cleaned ConvNeXt-T) fold models
Each figure states the best (checkpointed) epoch, the epochs actually run, the 150-epoch budget and the early-stopping
patience read from the run's own config.json, and that training accuracy is measured in evaluation mode on a
1,000-crop training subset.
"""
import json

import pandas as pd

import common as C
import figures as Fg


def main():
    va = pd.read_csv(C.ROOT / "reports/tables/m5/validation_analysis.csv").set_index("run")
    Fg.learning_curves("m4_baseline_cnn", Fg.FIG / "m4" / "baseline_curves.png", "Baseline CNN (from scratch)")
    for run, x in va.iterrows():
        if run != "m4_baseline_cnn" and (C.RUNS / run / "history.csv").exists():
            Fg.learning_curves(run, Fg.FIG / "m5" / f"curves_{run}.png", x.label)
    sel = json.loads((C.RUNS / "selection.json").read_text())["models"]
    Fg.compare_curves({"Baseline CNN": "m4_baseline_cnn", "Impr. 1: " + sel["m5_imp1_ft"]["label"]: sel["m5_imp1_ft"]["runs"][0],
                       "Impr. 2: " + sel["m5_imp2_reg"]["label"]: sel["m5_imp2_reg"]["runs"][0]}, Fg.FIG / "m5" / "curves_overlay.png")
    Fg.cv_curves({"Swin-T": "m6_cv_swin_t_f{}", "ConvNeXt-T": "m6_cv_convnext_t_f{}"}, Fg.FIG / "m6" / "cv_curves.png")
    Fg.cv_curves({"ConvNeXt-T, label-cleaned (v2 final)": "m6v2_cv_convnext_t_cl_f{}"}, Fg.FIG / "m6_v2" / "cv_curves_v2.png")
    print("curve figures written")


if __name__ == "__main__":
    main()
