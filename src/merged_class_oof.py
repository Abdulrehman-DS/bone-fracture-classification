"""How high can accuracy go if the task is coarser? Out-of-fold (train+val, no test) accuracy of the v1 and v2 final
configurations when classes are merged after prediction (probabilities summed). Answers the '>90%' question with
validation-type data only. Writes reports/tables/final_v2/merged_class_oof.json.
"""
import numpy as np

import common as C
from oof_v2 import FAMILIES, oof

TASKS = {
    "6 classes (project task)": [["comminuted"], ["greenstick"], ["oblique"], ["spiral"], ["transverse"], ["no_fracture"]],
    "5 classes (oblique + transverse merged)": [["comminuted"], ["greenstick"], ["oblique", "transverse"], ["spiral"], ["no_fracture"]],
    "4 classes (oblique + transverse + spiral merged)": [["comminuted"], ["greenstick"], ["oblique", "transverse", "spiral"], ["no_fracture"]],
    "2 classes (fracture vs healthy)": [["comminuted", "greenstick", "oblique", "spiral", "transverse"], ["no_fracture"]],
}


def merged_acc(P, y, groups):
    M = np.zeros((6, len(groups)))
    for gi, g in enumerate(groups):
        for c in g:
            M[C.CLASSES.index(c), gi] = 1
    return float(((P @ M).argmax(1) == (np.eye(6)[y] @ M).argmax(1)).mean())


def main():
    d = C.load_cache(224)
    pool = np.isin(d["split"], ["train", "val"])
    y = d["labels"][pool]
    out = {}
    for fam, name in [("convnext_t", "v1 final"), ("convnext_t_cl", "v2 final")]:
        P = oof(fam)[pool]
        out[name] = {t: merged_acc(P, y, g) for t, g in TASKS.items()}
        out[name]["top-2 (6 classes)"] = float((np.argsort(P, 1)[:, -2:] == y[:, None]).any(1).mean())
    C.save_json(out, C.ROOT / "reports" / "tables" / "final_v2" / "merged_class_oof.json")
    for k, v in out.items():
        print(k, {t: round(a, 4) for t, a in v.items()})


if __name__ == "__main__":
    main()
