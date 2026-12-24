"""Validation-only analysis: peak accuracy, plateau accuracy, calibration, convergence for every
fixed-split run. Writes reports/tables/m5/validation_analysis.csv (no test data used).

* peak = cleaned-validation accuracy of the selected (best) checkpoint
* plateau = mean validation accuracy over the 10 epochs starting at the selected epoch (robustness to selection noise)
* NLL / ECE = negative log-likelihood and expected calibration error of the selected checkpoint
* convergence = selected epoch, epochs run, wall-clock minutes, and minutes to reach the selected epoch
"""
import json

import numpy as np
import pandas as pd

import common as C

LABELS = {
    "m4_baseline_cnn": ("Baseline CNN (scratch)", "M4 baseline"),
    "m5_frozen_mobilenetv2": ("MobileNetV2 frozen + head", "Impr. 1a: frozen ImageNet features"),
    "m5_frozen_convnext_t": ("ConvNeXt-T frozen + head", "Impr. 1a: frozen ImageNet features"),
    "m5_ft_mobilenetv2": ("MobileNetV2 fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_ft_resnet50": ("ResNet-50 fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_ft_densenet121": ("DenseNet-121 fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_ft_effv2s": ("EfficientNetV2-S fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_ft_convnext_t": ("ConvNeXt-T fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_ft_vit_s_dinov2": ("ViT-S/14 DINOv2 fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_ft_swin_t": ("Swin-T fine-tuned", "Impr. 1b: full fine-tuning"),
    "m5_aug_convnext_t": ("ConvNeXt-T + strong aug. only", "Impr. 2 ablation"),
    "m5_reg_convnext_t": ("ConvNeXt-T + full recipe", "Impr. 2: regularised recipe"),
    "m5_reg_effv2s": ("EfficientNetV2-S + full recipe", "Impr. 2: regularised recipe"),
    "m5_reg_swin_t": ("Swin-T + full recipe", "Impr. 2: regularised recipe"),
    "m5_reg_densenet121": ("DenseNet-121 + full recipe", "Impr. 2: regularised recipe"),
    "m5_reg_vit_s_dinov2": ("ViT-S/14 DINOv2 + full recipe", "Impr. 2: regularised recipe"),
    "m5_reg_convnext_t_320": ("ConvNeXt-T + recipe, 320 px", "Impr. 3: data-centric"),
    "m5_reg_convnext_t_clahe": ("ConvNeXt-T + recipe, CLAHE", "Impr. 3: data-centric"),
    "m5_reg_convnext_t_cleantrain": ("ConvNeXt-T + recipe, label-noise removal", "Impr. 3: data-centric"),
}


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    d = C.load_cache(224)
    y = d["labels"][(d["split"] == "val") & ~d["quarantined"]]
    rows = []
    for run, (label, group) in LABELS.items():
        rd = C.RUNS / run
        if not (rd / "val_result.json").exists():
            continue
        res = json.loads((rd / "val_result.json").read_text())
        cfg = json.loads((rd / "config.json").read_text())
        h = pd.read_csv(rd / "history.csv")
        p = np.load(rd / "val_probs_tta1.npy")
        p8 = np.load(rd / "val_probs_tta8.npy")
        b = res["best_epoch"]
        rows.append(dict(run=run, label=label, group=group, model=cfg["model"], size=cfg["size"],
                         params_m=cfg["params_total"] / 1e6, trainable_m=cfg["params_trainable"] / 1e6,
                         val_acc=float((p.argmax(1) == y).mean()), val_acc_tta8=float((p8.argmax(1) == y).mean()),
                         val_f1=res["val_tta1"]["f1"], val_nll=res["val_tta1"]["loss"], val_ece=ece(p, y),
                         plateau_acc=float(h.val_acc.iloc[b - 1:b + 9].mean()),
                         best_epoch=b, epochs=res["epochs_completed"], minutes=res["train_seconds"] / 60,
                         minutes_to_best=float(h.seconds.iloc[b - 1] / 60),
                         final_train_acc=float(h.train_acc.iloc[-1]), train_acc_at_best=float(h.train_acc.iloc[b - 1])))
    df = pd.DataFrame(rows)
    out = C.ROOT / "reports" / "tables" / "m5"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "validation_analysis.csv", index=False)
    print(df[["run", "val_acc", "val_acc_tta8", "plateau_acc", "val_nll", "val_ece", "best_epoch", "epochs", "minutes"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
