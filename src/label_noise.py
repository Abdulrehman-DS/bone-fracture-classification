"""Label-noise detection on train+val with confident learning (Northcutt, Jiang & Chuang, JAIR 2021).

Uses only out-of-fold (OOF) probabilities of the final cross-validation models (Swin-T + ConvNeXt-T,
8-view TTA): every train+val crop is scored by two models that never trained on it. The test split is not read.

A crop labelled i is flagged when its OOF prediction is another class j with p_j >= t_j, where t_j is the mean
OOF probability of class j over crops labelled j (the per-class confidence threshold of confident learning).
Flagged crops are only ever *removed from training folds*; evaluation (OOF accuracy) keeps every crop with its
original label, so a configuration cannot look better simply by deleting hard validation examples.

Writes runs/label_noise/flagged.csv (crop_id, label, predicted, p_label, p_pred, name_disagrees) and summary.json.
"""
import json

import numpy as np
import pandas as pd

import common as C
from oof_analysis import oof
from train import label_noise_mask

OUT = C.RUNS / "label_noise"


def main():
    d = C.load_cache(224)
    y = d["labels"]
    pool = np.isin(d["split"], ["train", "val"])
    P = (oof("swin_t", 8) + oof("convnext_t", 8)) / 2
    assert not np.isnan(P[pool]).any()
    idx = np.where(pool)[0]
    Pp, yp = P[idx], y[idx]
    K = len(C.CLASSES)
    thr = np.array([Pp[yp == j, j].mean() for j in range(K)])
    pred = Pp.argmax(1)
    flag = (pred != yp) & (Pp[np.arange(len(yp)), pred] >= thr[pred])
    name_dis = label_noise_mask(pool)[idx]
    rows = pd.DataFrame(dict(
        crop_id=d["crop_id"][idx], label=np.array(C.CLASSES)[yp], predicted=np.array(C.CLASSES)[pred],
        p_label=Pp[np.arange(len(yp)), yp], p_pred=Pp[np.arange(len(yp)), pred], group=d["group"][idx],
        name_disagrees=name_dis, flagged=flag))
    OUT.mkdir(parents=True, exist_ok=True)
    fl = rows[rows.flagged].sort_values("p_pred", ascending=False)
    fl.to_csv(OUT / "flagged.csv", index=False)
    summ = dict(
        method="confident learning on OOF probabilities (Swin-T + ConvNeXt-T CV, TTA x8)",
        thresholds={C.CLASSES[j]: float(thr[j]) for j in range(K)},
        n_pool=int(len(yp)), n_flagged=int(flag.sum()), frac_flagged=float(flag.mean()),
        flagged_by_label=fl.label.value_counts().to_dict(),
        flagged_label_to_pred={f"{a}->{b}": int(n) for (a, b), n in
                               fl.groupby(["label", "predicted"]).size().sort_values(ascending=False).items()},
        n_name_disagrees=int(name_dis.sum()), n_name_disagrees_flagged=int((name_dis & flag).sum()),
        n_groups_flagged=int(fl.group.nunique()))
    C.save_json(summ, OUT / "summary.json")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
