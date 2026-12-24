"""Post-hoc statistics for the v2 final model, computed ONLY from saved test predictions (no model is run, the test
split is not re-evaluated). Added 2026-11-28 in response to an independent review.

* Paired picture-group (cluster) bootstrap of v2 against every earlier selected model: six-class accuracy and macro F1.
  Same resampling unit as test_analysis.py (59 test picture groups); 5,000 resamples for accuracy, 2,000 for macro F1.
* Stage 1 (fracture vs healthy) under the two possible decision rules:
  - threshold rule used throughout the reports: fracture if P(fracture) = 1 - P(no_fracture) >= 0.5;
  - argmax-collapse rule: fracture if the six-class prediction is any fracture type.
A non-significant difference is NOT evidence of equivalence; the CIs show which differences the data cannot exclude.
Writes reports/tables/final_v2/paired_v2.json
"""
import json

import numpy as np
from sklearn.metrics import f1_score

import common as C

F1, F2 = C.ROOT / "reports/tables/final", C.ROOT / "reports/tables/final_v2"
OTHERS = ["m5_imp1_ft", "m5_imp2_reg", "m6_final", "m5_imp1_frozen", "m4_baseline"]


def main():
    d = C.load_cache(224)
    m = (d["split"] == "test") & ~d["quarantined"]
    y, groups = d["labels"][m], d["group"][m]
    assert (np.load(F2 / "labels_test_clean.npy") == y).all()
    P = {k: np.load(F1 / f"probs_test_clean_{k}.npy") for k in OTHERS}
    P["m6_final_v2"] = np.load(F2 / "probs_test_clean_m6_final_v2.npy")
    pred = {k: p.argmax(1) for k, p in P.items()}
    ug = np.unique(groups)
    idx = [np.where(groups == u)[0] for u in ug]

    def boot(a, b, metric, n, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            s = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
            if metric == "accuracy":
                out.append((pred[a][s] == y[s]).mean() - (pred[b][s] == y[s]).mean())
            else:
                out.append(f1_score(y[s], pred[a][s], average="macro", labels=range(6), zero_division=0)
                           - f1_score(y[s], pred[b][s], average="macro", labels=range(6), zero_division=0))
        out = np.array(out)
        obs = ((pred[a] == y).mean() - (pred[b] == y).mean()) if metric == "accuracy" else \
            (f1_score(y, pred[a], average="macro") - f1_score(y, pred[b], average="macro"))
        p = 2 * min((out <= 0).mean(), (out >= 0).mean())
        return dict(diff=float(obs), ci95=[float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))],
                    p_two_sided=float(min(1.0, p)), p_resolution=1.0 / n, n_resamples=n)

    res = dict(n_test_crops=int(len(y)), n_picture_groups=int(len(ug)), paired={}, stage1={})
    for b in OTHERS:
        res["paired"][f"m6_final_v2 - {b}"] = dict(accuracy=boot("m6_final_v2", b, "accuracy", 5000),
                                                     macro_f1=boot("m6_final_v2", b, "macro_f1", 2000))
    nf = C.NORMAL_IDX
    yb = y != nf
    for k, p in P.items():
        thr = (1 - p[:, nf]) >= 0.5
        col = pred[k] != nf
        res["stage1"][k] = {rule: dict(accuracy=float((r == yb).mean()), sensitivity=float((r & yb).sum() / yb.sum()),
                                       specificity=float((~r & ~yb).sum() / (~yb).sum()), healthy_correct=int((~r & ~yb).sum()),
                                       healthy_total=int((~yb).sum()))
                            for rule, r in (("threshold_0.5", thr), ("argmax_collapse", col))}
    C.save_json(res, F2 / "paired_v2.json")
    for k, v in res["paired"].items():
        a, f = v["accuracy"], v["macro_f1"]
        print(f"{k:32s} acc {100 * a['diff']:+.1f} ({100 * a['ci95'][0]:+.1f}..{100 * a['ci95'][1]:+.1f}) p={a['p_two_sided']:.3f} | "
              f"F1 {100 * f['diff']:+.1f} ({100 * f['ci95'][0]:+.1f}..{100 * f['ci95'][1]:+.1f}) p={f['p_two_sided']:.3f}")
    s = res["stage1"]["m6_final_v2"]
    print("v2 stage 1:", {r: {k: round(x, 4) for k, x in v.items()} for r, v in s.items()})


if __name__ == "__main__":
    main()
