"""Version-2 model selection (after the first, frozen test read-out of 2026-11-27): out-of-fold (OOF) comparison of
all 5-fold cross-validation families, plus greedy ensemble selection over families. Test data is never read.

Every train+val crop is predicted by the fold model(s) that never trained on it; OOF metrics use every crop with its
original label (flagged crops are removed only from *training* folds). Uncertainty: paired bootstrap over merged
picture groups, relative to the v1 final configuration (ConvNeXt-T, TTA x8).

Caveat for the label-cleaned families: the flags were computed from v1 OOF predictions, i.e. by models that saw the
other folds' labels, so their OOF estimate can be slightly optimistic (second-order leakage). The test set is unaffected.

Writes reports/tables/final_v2/oof_v2_summary.json and runs/selection_v2.json.
"""
import datetime as dt
import json

import numpy as np
from sklearn.metrics import f1_score

import common as C

FAMILIES = {
    "swin_t": ("m6_cv_swin_t_f{}", "Swin-T"),
    "convnext_t": ("m6_cv_convnext_t_f{}", "ConvNeXt-T"),
    "convnext_t_cl": ("m6v2_cv_convnext_t_cl_f{}", "ConvNeXt-T, label-cleaned (CL)"),
    "convnext_t_clname": ("m6v2_cv_convnext_t_clname_f{}", "ConvNeXt-T, label-cleaned (CL + file name)"),
    "convnext_s": ("m6v2_cv_convnext_s_f{}", "ConvNeXt-S"),
    "convnext_t_320": ("m6v2_cv_convnext_t_320_f{}", "ConvNeXt-T, 320 px"),
}
OUT = C.ROOT / "reports" / "tables" / "final_v2"
TTA = 8


def oof(fam, n=7394, k=5):
    P = np.full((n, 6), np.nan)
    for f in range(k):
        rd = C.RUNS / FAMILIES[fam][0].format(f)
        if not (rd / f"val_probs_tta{TTA}.npy").exists():
            return None
        P[np.load(rd / "val_index.npy")] = np.load(rd / f"val_probs_tta{TTA}.npy")
    return P


def metrics(P, y):
    pred = P.argmax(1)
    nf = C.CLASSES.index("no_fracture")
    return dict(oof_accuracy=float((pred == y).mean()), oof_macro_f1=float(f1_score(y, pred, average="macro")),
                oof_nll=float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean()),
                oof_top2=float((np.argsort(P, 1)[:, -2:] == y[:, None]).any(1).mean()),
                oof_stage1_acc=float(((pred == nf) == (y == nf)).mean()))


def paired_boot(c_a, c_b, groups, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = [np.where(groups == g)[0] for g in ug]
    sa = np.array([c_a[i].sum() for i in idx_by_g]); sb = np.array([c_b[i].sum() for i in idx_by_g])
    cnt = np.array([len(i) for i in idx_by_g])
    d = []
    for _ in range(n):
        s = rng.integers(0, len(ug), len(ug))
        d.append((sa[s].sum() - sb[s].sum()) / cnt[s].sum())
    d = np.array(d)
    return dict(diff=float(c_a.mean() - c_b.mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p_two_sided=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))


def main():
    d = C.load_cache(224)
    pool = np.isin(d["split"], ["train", "val"])
    y = d["labels"][pool]
    groups = C.merged_groups(d["group"])[pool]
    probs = {}
    for fam in FAMILIES:
        P = oof(fam)
        if P is not None:
            probs[fam] = P[pool]
    base = probs["convnext_t"].argmax(1) == y
    summ = {"families": {}, "protocol": __doc__.strip().splitlines()[0]}
    for fam, P in probs.items():
        summ["families"][fam] = dict(label=FAMILIES[fam][1], **metrics(P, y),
                                     vs_v1_final=paired_boot(P.argmax(1) == y, base, groups))
    # greedy forward ensemble selection over families (with replacement not allowed), on OOF accuracy then NLL
    chosen, best = [], (-1, 0)
    while True:
        cand = None
        for fam in probs:
            if fam in chosen:
                continue
            P = np.mean([probs[f] for f in chosen + [fam]], 0)
            m = metrics(P, y)
            score = (round(m["oof_accuracy"], 6), -m["oof_nll"])
            if score > best and (cand is None or score > cand[0]):
                cand = (score, fam)
        if cand is None:
            break
        best, chosen = cand[0], chosen + [cand[1]]
    P = np.mean([probs[f] for f in chosen], 0)
    summ["greedy_ensemble"] = dict(families=chosen, **metrics(P, y),
                                   vs_v1_final=paired_boot(P.argmax(1) == y, base, groups))
    OUT.mkdir(parents=True, exist_ok=True)
    C.save_json(summ, OUT / "oof_v2_summary.json")
    for fam, m in summ["families"].items():
        print(f"{fam:20s} acc {m['oof_accuracy']:.4f} F1 {m['oof_macro_f1']:.4f} NLL {m['oof_nll']:.3f} "
              f"top2 {m['oof_top2']:.4f} stage1 {m['oof_stage1_acc']:.4f}  diff {m['vs_v1_final']['diff']:+.4f} "
              f"CI {m['vs_v1_final']['ci95'][0]:+.4f}..{m['vs_v1_final']['ci95'][1]:+.4f}")
    g = summ["greedy_ensemble"]
    print("greedy", g["families"], f"acc {g['oof_accuracy']:.4f} diff {g['vs_v1_final']['diff']:+.4f} CI {g['vs_v1_final']['ci95']}")
    return summ


def freeze():
    """Write runs/selection_v2.json from the OOF summary (call only after every family has finished)."""
    summ = main()
    g = summ["greedy_ensemble"]
    runs = [FAMILIES[f][0].format(k) for f in g["families"] for k in range(5)]
    label = "CV ensemble (" + " + ".join(FAMILIES[f][1] for f in g["families"]) + f", {len(runs)} models, TTA x{TTA})"
    v1 = json.loads((C.RUNS / "selection.json").read_text())
    models = {"m6_final": v1["models"]["m6_final"],
              "m6_final_v2": dict(label=label, milestone="M6 v2", runs=runs, tta=TTA, short="Final v2\nCV ensemble",
                                  reason=f"greedy OOF ensemble selection ({g['oof_accuracy']:.4f} OOF accuracy)")}
    sel = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), final="m6_final_v2",
               protocol="Second test read-out. Chosen on out-of-fold predictions only, frozen before the test split is read.",
               oof=g, models=models)
    C.save_json(sel, C.RUNS / "selection_v2.json")
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    import sys
    freeze() if "--freeze" in sys.argv else main()
