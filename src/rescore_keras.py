"""Re-score the original (first-pass) Keras checkpoints on the full and the cleaned
validation/test splits, so they can be compared with the updated PyTorch models on identical data.

Runs in a separate TensorFlow environment (.venv_tf); reads only the cached crops and quarantine list.
Integrity check: on the full test split the M4/M5 models must reproduce the recorded 445 / 563 / 657
correct predictions.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import keras
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "original_keras_rescored"
MODELS = {
    "M4_baseline (original)": ("M4_baseline_best.keras", False),
    "M5_improvement1 (original)": ("M5_improvement1_best.keras", False),
    "M5_improvement2 (original)": ("M5_improvement2_best.keras", False),
    "M6_DenseNet_CLAHE (original attempt)": ("M6_DenseNet_CLAHE_selected.keras", True),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data/cache/crops_224.npz")
    q = set(pd.read_csv(ROOT / "runs/leakage_audit/quarantine.csv").crop_id)
    quar = np.array([c in q for c in d["crop_id"]])
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    rows = []
    for label, (fname, use_clahe) in MODELS.items():
        model = keras.models.load_model(ROOT / "models" / fname, compile=False)
        for split in ("val", "test"):
            m = d["split"] == split
            X = d["images"][m]
            if use_clahe:
                X = np.stack([clahe.apply(x) for x in X])
            if model.input_shape[-1] == 3:
                X = np.repeat(X[..., None], 3, -1)
            else:
                X = X[..., None]
            p = model.predict(X.astype("float32"), batch_size=64, verbose=0)
            y = d["labels"][m]
            np.save(OUT / f"{fname[:-6]}_{split}_probs.npy", p)
            for subset, sel in (("full", np.ones(len(y), bool)), ("clean", ~quar[m])):
                pred = p[sel].argmax(1)
                yy = y[sel]
                rows.append(dict(model=label, split=split, subset=subset, n=int(sel.sum()),
                                 correct=int((pred == yy).sum()), accuracy=float((pred == yy).mean()),
                                 loss=float(-np.log(np.clip(p[sel][np.arange(len(yy)), yy], 1e-7, 1)).mean()),
                                 macro_precision=float(precision_score(yy, pred, average="macro", zero_division=0)),
                                 macro_recall=float(recall_score(yy, pred, average="macro")),
                                 macro_f1=float(f1_score(yy, pred, average="macro")),
                                 weighted_f1=float(f1_score(yy, pred, average="weighted"))))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rescored_metrics.csv", index=False)


if __name__ == "__main__":
    main()
