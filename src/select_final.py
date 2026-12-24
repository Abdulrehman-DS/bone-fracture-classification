"""Freeze the model selection for every development step BEFORE the test set is read (writes runs/selection.json).

Rules (validation-type data only):
* M4 baseline: the baseline run.
* M5 Improvement 1a / 1b / 2: within each group, highest cleaned-validation accuracy; ties -> lower validation NLL.
* M6 final: the cross-validation configuration (backbone family set x TTA) with the highest out-of-fold accuracy
  (ties -> lower OOF NLL), as computed by oof_analysis.py.
"""
import datetime as dt
import json

import pandas as pd

import common as C
import m5_analysis
import oof_analysis

SHORT = {"m4_baseline": "New baseline\n(150-ep protocol)", "m5_imp1_frozen": "Impr. 1a\nfrozen features",
         "m5_imp1_ft": "Impr. 1b\nfine-tuning", "m5_imp2_reg": "Impr. 2\nregularised", "m6_final": "Final M6\nCV ensemble"}


def pick(va, group_prefix):
    g = va[va.group.str.startswith(group_prefix)]
    return g.sort_values(["val_acc", "val_nll"], ascending=[False, True]).index[0]


def main():
    m5_analysis.main()
    oof_analysis.main()
    va = pd.read_csv(C.ROOT / "reports/tables/m5/validation_analysis.csv").set_index("run")
    oof = json.loads((C.ROOT / "reports/tables/final/oof_summary.json").read_text())
    cfg = oof["selected_config"]                       # e.g. "both_tta8"
    fam, tta = cfg.rsplit("_tta", 1)
    fams = {"both": ["swin_t", "convnext_t"]}.get(fam, [fam])
    final_runs = [oof_analysis.FAMILIES[f_].format(k) for f_ in fams for k in range(5)]
    r1f, r1, r2 = pick(va, "Impr. 1a"), pick(va, "Impr. 1b"), pick(va, "Impr. 2: regularised")
    models = {
        "m4_baseline": dict(label="Baseline CNN (from scratch)", milestone="M4", runs=["m4_baseline_cnn"], tta=1,
                            reason="baseline reference model"),
        "m5_imp1_frozen": dict(label=va.loc[r1f, "label"], milestone="M5", runs=[r1f], tta=1,
                               reason=f"highest val acc among frozen backbones ({va.loc[r1f, 'val_acc']:.4f})"),
        "m5_imp1_ft": dict(label=va.loc[r1, "label"], milestone="M5", runs=[r1], tta=1,
                           reason=f"highest val acc among fully fine-tuned backbones ({va.loc[r1, 'val_acc']:.4f})"),
        "m5_imp2_reg": dict(label=va.loc[r2, "label"], milestone="M5", runs=[r2], tta=1,
                            reason=f"highest val acc among regularised-recipe runs ({va.loc[r2, 'val_acc']:.4f}, NLL {va.loc[r2, 'val_nll']:.3f})"),
        "m6_final": dict(label=f"CV ensemble ({' + '.join(f_.replace('_t', '-T').replace('swin', 'Swin').replace('convnext', 'ConvNeXt') for f_ in fams)}, "
                               f"{len(final_runs)} models, TTA x{tta})", milestone="M6", runs=final_runs, tta=int(tta),
                         reason=f"highest out-of-fold accuracy among CV configurations ({oof[cfg]['oof_accuracy']:.4f})"),
    }
    for k in models:
        models[k]["short"] = SHORT[k]
    sel = dict(frozen_at=dt.datetime.now().isoformat(timespec="seconds"), final="m6_final", oof_config=cfg,
               protocol="All choices use cleaned-validation or out-of-fold predictions only; final_evaluation.py reads the test split afterwards, once.",
               models=models)
    C.save_json(sel, C.RUNS / "selection.json")
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
